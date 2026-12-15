"""Bounded Coinbase own-history acquisition; no targets or H2 source requests."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import urllib.error
import urllib.request
import numpy as np
from . import coinbase_highres as transport
from .coinbase import API, _iso
from .highres_contracts import HighResGrid, GRANULARITY
from .multiasset_contracts import (PRODUCTS, SOURCE_START, SOURCE_END, VENUE,
                                   VERSION, HTTP_ATTEMPT_LIMIT, product_identity)
SCHEMA = 'coinbase-multiasset-cache-v1'
# Official conditional launch-day hints; exact first candle is established by raw acquisition.
LAUNCH_HINTS = {'ADA-USD':'2021-03-18', 'DOGE-USD':'2021-06-03', 'SOL-USD':'2021-06-17', 'DOT-USD':'2021-06-16', 'LINK-USD':'2019-06-26'}

def _launch_sample(product):
    # LINK: transfers June26 10amPT, at least12h before matching; June27 sample.
    return _launch_day(product)+(40 if product=='LINK-USD' else 16)*3600

def _launch_day(product):
    return int(datetime.fromisoformat(LAUNCH_HINTS[product]).replace(tzinfo=timezone.utc).timestamp())


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.pending-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_DIRECTORY)
        try: os.fsync(directory)
        finally: os.close(directory)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)


@contextmanager
def _locked(path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _immutable(path, value):
    path=Path(path)
    with _locked(path.with_suffix(path.suffix+'.lock')):
        if path.exists():
            if json.loads(path.read_text())!=value: raise ValueError('Immutable manifest already exists with different content')
        else: _atomic(path,value)


class BudgetExhausted(RuntimeError):
    """The milestone cap is terminal, never a retryable transport failure."""


class AcquisitionWindowError(RuntimeError):
    """A failed source window with durable evidence and the original root cause."""
    def __init__(self, product, entry, error):
        self.failure = dict(product_id=product, start_open=entry['start'],
                            end_open_exclusive=entry['end'],
                            **error.transport_failure)
        super().__init__(json.dumps(self.failure, sort_keys=True))


class AttemptBudget:
    """One durable, precharged public-HTTP budget across processes/worktrees.

    Missing/corrupt state blocks attempts. Initialization is explicit and cannot
    reset an existing state. Holding the lock through transport enforces spacing.
    A crash after precharge consumes an attempt conservatively.
    """
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.state_path = self.root / 'http-budget.json'
        self.lock_path = self.root / 'http-budget.lock'

    def initialize(self):
        with _locked(self.lock_path):
            if self.state_path.exists(): return self.read()
            if (self.root/'attempts').exists(): raise ValueError('Missing budget state with existing evidence')
            (self.root/'attempts').mkdir()
            _atomic(self.state_path, dict(schema=SCHEMA, limit=HTTP_ATTEMPT_LIMIT, attempts=0, last_request=0.0))
        return self.read()

    def read(self):
        state = json.loads(self.state_path.read_text())
        if state.get('schema') != SCHEMA or state.get('limit') != HTTP_ATTEMPT_LIMIT or type(state.get('attempts')) is not int or not 0 <= state['attempts'] <= HTTP_ATTEMPT_LIMIT or type(state.get('last_request')) not in (int,float) or not np.isfinite(state['last_request']) or state['last_request']<0:
            raise ValueError('Invalid shared HTTP budget')
        return state

    @contextmanager
    def attempt(self, url, retry):
        with _locked(self.lock_path):
            state = self.read()
            if state['attempts'] >= state['limit']: raise BudgetExhausted('Shared HTTP attempt budget exhausted')
            time.sleep(max(0, 1.05 - (time.time()-state['last_request'])))
            state.update(attempts=state['attempts']+1, last_request=time.time())
            _atomic(self.state_path, state)  # durable charge BEFORE any network
            path = self.root/'attempts'/f"{state['attempts']:05d}.json"
            if path.exists(): raise ValueError('Budget evidence collision')
            record = dict(number=state['attempts'], url=url, retry=retry, charged_at=_iso(time.time()), status='precharged')
            _atomic(path, record)
            try:
                yield
            except BaseException as error:
                record.update(status='failed', error_type=type(error).__name__, error=str(error))
                _atomic(path, record)
                raise
            else:
                record['status']='transport_completed'; _atomic(path, record)


def _bounds(start, end):
    if type(start) is not int or type(end) is not int or not SOURCE_START <= start < end <= SOURCE_END or start % GRANULARITY or end % GRANULARITY:
        raise ValueError('Source range outside approved pre-H2 aligned window')


def _asset_dir(root, product):
    product_identity(product)
    return Path(root)/product


def _page_key(start, end): return f'{start}_{end}'


def _cached_page(directory, product, start, end):
    raw = Path(directory)/'raw'/f'{product}_{start}_{end}.json'
    if not raw.is_file() or not raw.with_suffix('.meta.json').is_file():
        raise ValueError('Incomplete published page; explicit recovery required')
    return transport._page(directory,product,start,end)


def page(root, product, start, end, budget):
    """Stage existing downloader output, then atomically publish its directory."""
    _bounds(start,end)
    directory = _asset_dir(root, product)/'pages'/_page_key(start,end)
    with _locked(Path(root)/'cache-write.lock'):
        if directory.exists():
            return _cached_page(directory,product,start,end)
        directory.parent.mkdir(parents=True,exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix='.pending-',dir=directory.parent))
        try:
            rows, meta = transport._page(staging,product,start,end,budget.attempt)
            os.rename(staging,directory)
            return rows,meta
        except BaseException:
            # Keep failures/incomplete responses as immutable evidence; a new
            # attempt stages elsewhere rather than treating them as good pages.
            raise


def _metadata(root, product, budget):
    identity = product_identity(product)
    directory = _asset_dir(root,product); directory.mkdir(parents=True,exist_ok=True)
    path = directory/'product.json'
    with _locked(Path(root)/'cache-write.lock'):
        if path.exists():
            evidence = json.loads(path.read_text())
            raw = bytes.fromhex(evidence['raw_hex'])
            if hashlib.sha256(raw).hexdigest()!=evidence['sha256']: raise ValueError('Product metadata hash mismatch')
        else:
            request = urllib.request.Request(f'{API}/products/{product}',headers={'User-Agent':'crypto-predictor-research/0.1','Accept':'application/json'})
            raw,status,headers,requested = transport._request_bytes(request,directory,budget.attempt)
            if status != 200: raise ValueError('Unexpected product metadata HTTP status')
            evidence = dict(raw_hex=raw.hex(),sha256=hashlib.sha256(raw).hexdigest(),url=request.full_url,http_status=status,requested_at=requested,response_headers=headers)
            _atomic(path,evidence)
        metadata=json.loads(raw)
        if any(metadata.get(k)!=identity[k] for k in ('base_currency','quote_currency')) or metadata.get('id')!=product:
            raise ValueError('Product USD/base identity mismatch')
        return dict(**identity,verified=True,product_metadata_sha256=evidence['sha256'],current_product_status=metadata.get('status'),listing_date=None,listing_date_status='unknown; product metadata is not listing history')


def discover(root):
    """Exactly metadata + early/late samples per asset, resumable, bounded."""
    budget=AttemptBudget(root); budget.initialize()
    registry=[]
    for product in PRODUCTS:
        result=product_identity(product)
        try:
            result.update(_metadata(root,product,budget))
            samples=[]
            starts=[SOURCE_START,SOURCE_END-24*GRANULARITY]
            if product in LAUNCH_HINTS:
                day=_launch_day(product); starts.extend([day-7200,_launch_sample(product)])
            for start in starts:
                rows,meta=page(root,product,start,start+24*GRANULARITY,budget)
                retained=sorted(t for t in transport._validate_rows(rows) if start<=t<start+24*GRANULARITY)
                samples.append(dict(start_open=start,end_open_exclusive=start+24*GRANULARITY,observed_rows=len(retained),first_observed_open=min(retained) if retained else None,status='observed' if retained else 'empty_no_ticks_or_unavailable',sha256=meta['sha256']))
            observed=[s['first_observed_open'] for s in samples if s['first_observed_open'] is not None]
            result.update(status='identity_verified_samples_complete',samples=samples,first_sample_observed_open=min(observed) if observed else None,coverage_status='bounded samples only; empty periods do not prove prelisting or full unavailability')
        except urllib.error.HTTPError as error:
            result.update(status='unsupported' if error.code==404 else 'api_error',http_status=error.code,error=str(error))
        except urllib.error.URLError as error:
            result.update(status='environment_error',error=str(error))
        except ValueError as error:
            result.update(status='api_error',error=str(error))
        if product in LAUNCH_HINTS:
            result['conditional_launch_day_hint']=LAUNCH_HINTS[product]
            result['launch_hint_source']='runs/multiasset-expansion/historical-market-metadata.json; primary scheduled trading, not proof of exact listing'
        registry.append(result)
        _atomic(Path(root)/'registry.json',dict(schema=SCHEMA,products=registry,complete=len(registry)==len(PRODUCTS)))
        if result['status']=='environment_error':
            raise RuntimeError('Shared network transport failed; stop discovery instead of repeating across products')
    return registry


def _reuse_pages(root,product):
    if product != 'LTC-USD': return []
    old=Path(root).resolve().parent/'coinbase-ltc-5m'
    if not (old/'manifest.json').exists(): return []
    manifest=json.loads((old/'manifest.json').read_text())
    if manifest.get('asset')!=product or manifest.get('schema_version')!=transport.SCHEMA_VERSION or manifest.get('granularity_seconds')!=GRANULARITY:
        raise ValueError('Prior LTC manifest scope mismatch')
    result=[]
    # Scope filtering happens BEFORE raw reads: H2 rows/pages are never read.
    for meta in manifest['pages']:
        start,end=meta['start_open'],meta['end_open_exclusive']
        if SOURCE_START<=start<end<=SOURCE_END:
            _read_entry(root,product,dict(start=start,end=end,reused=True,metadata=meta))
            result.append(dict(start=start,end=end,reused=True,metadata=meta))
    return result


def _segments(root,product,start=SOURCE_START):
    reused=_reuse_pages(root,product)
    cursor=start; entries=[]
    for entry in reused:
        if entry['start']<cursor: raise ValueError('Prior pages overlap/disorder')
        while cursor<entry['start']:
            end=min(entry['start'],cursor+transport.PAGE_BUCKETS*GRANULARITY)
            entries.append(dict(start=cursor,end=end,reused=False));cursor=end
        entries.append(entry);cursor=entry['end']
    while cursor<SOURCE_END:
        end=min(SOURCE_END,cursor+transport.PAGE_BUCKETS*GRANULARITY)
        entries.append(dict(start=cursor,end=end,reused=False));cursor=end
    return entries


def _read_entry(root,product,entry):
    start,end=entry['start'],entry['end'];_bounds(start,end)
    meta=entry['metadata']
    directory=(Path(root).resolve().parent/'coinbase-ltc-5m') if entry['reused'] else _asset_dir(root,product)/'pages'/_page_key(start,end)
    relative=Path(meta['raw_file'])
    if relative.is_absolute() or '..' in relative.parts or relative.parts[0]!='raw': raise ValueError('Unsafe page path')
    if meta.get('asset')!=product or meta.get('start_open')!=start or meta.get('end_open_exclusive')!=end or meta.get('granularity_seconds')!=GRANULARITY or meta.get('http_status')!=200: raise ValueError('Page scope mismatch')
    raw=(directory/relative).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=meta['sha256']: raise ValueError('Raw hash mismatch')
    if json.loads((directory/relative.with_suffix('.meta.json')).read_text())!=meta: raise ValueError('Sidecar mismatch')
    return transport._validate_rows(json.loads(raw))


def plan(root,output):
    registry=json.loads((Path(root)/'registry.json').read_text())
    if not registry.get('complete') or [r['product_id'] for r in registry['products']]!=list(PRODUCTS): raise ValueError('Complete explicit registry required')
    estimates=[]
    for item in registry['products']:
        product=item['product_id']; begin=SOURCE_START
        if product in LAUNCH_HINTS and item['status']=='identity_verified_samples_complete':
            day=_launch_day(product)
            prior=next(s for s in item['samples'] if s['start_open']==day-7200)
            launch=next(s for s in item['samples'] if s['start_open']==_launch_sample(product))
            if prior['observed_rows']==0 and launch['observed_rows']>0: begin=day
        entries=_segments(root,product,begin)
        cached=sum(e['reused'] or (_asset_dir(root,product)/'pages'/_page_key(e['start'],e['end'])).exists() for e in entries)
        estimates.append(dict(product_id=product,status=item['status'],start=begin,end=SOURCE_END,pages=len(entries),reused_pages=sum(e['reused'] for e in entries),cached_pages=cached,new_pages=len(entries)-cached,candles=(SOURCE_END-begin)//GRANULARITY,entries=entries))
    attempts=AttemptBudget(root).read()['attempts'];new=sum(e['new_pages'] for e in estimates)
    manifest=dict(schema=SCHEMA,version=VERSION,source_start=SOURCE_START,source_end=SOURCE_END,registry_sha256=hashlib.sha256((Path(root)/'registry.json').read_bytes()).hexdigest(),actual_attempts=attempts,http_attempt_limit=HTTP_ATTEMPT_LIMIT,new_pages=new,minimum_total_attempts=attempts+new,worst_case_total_attempts=attempts+3*new,minimum_spacing_seconds=1.05,minimum_network_hours=1.05*new/3600,timeout_retry_upper_hours=(3*30+3+3*1.05)*new/3600,estimated_raw_bytes=sum(e['candles'] for e in estimates)*110,estimated_float64_grid_bytes=sum(e['candles'] for e in estimates)*48,products=estimates,bulk_allowed=False,availability_warning='Full approved window retained except primary conditional launch-day bounds with preceding empty/day observed samples; exact listing unknown. Sparse empty intervals remain missing; not invented observations.',retry_policy='Up to3 attempts per page; global hard cap may stop incomplete acquisition. Worst case cannot be promised within cap.',staged_plan='Execute one product at a time after overseer estimate approval; stop on budget exhaustion; never expand cap.')
    manifest['plan_sha256']=_digest(manifest)
    _immutable(output,manifest)
    return manifest


def acquire(root,plan_path,approval_path,product):
    product_identity(product)
    manifest=json.loads(Path(plan_path).read_text());proof=manifest.pop('plan_sha256')
    if _digest(manifest)!=proof: raise ValueError('Acquisition plan hash mismatch')
    approval=json.loads(Path(approval_path).read_text())
    if approval.get('plan_sha256')!=proof or approval.get('approved') is not True: raise ValueError('Explicit matching overseer estimate approval required')
    if manifest['minimum_total_attempts']>HTTP_ATTEMPT_LIMIT: raise ValueError('Acquisition estimate exceeds attempt cap')
    if hashlib.sha256((Path(root)/'registry.json').read_bytes()).hexdigest()!=manifest['registry_sha256']: raise ValueError('Registry changed after plan')
    spec=next(p for p in manifest['products'] if p['product_id']==product)
    if spec['status']!='identity_verified_samples_complete': raise ValueError('Product identity/sample status blocks acquisition')
    # Validate the entire plan and every already saved page before dispatching.
    cursor=spec['start']
    if spec['end'] != SOURCE_END: raise ValueError('Plan source end mismatch')
    for item in spec['entries']:
        _bounds(item['start'],item['end'])
        if item['start'] != cursor: raise ValueError('Incomplete/disordered plan coverage')
        cursor=item['end']
        if item['reused']:
            _read_entry(root,product,item)
        else:
            directory=_asset_dir(root,product)/'pages'/_page_key(item['start'],item['end'])
            if directory.exists():
                _cached_page(directory,product,item['start'],item['end'])
    if cursor != SOURCE_END: raise ValueError('Incomplete plan coverage')
    budget=AttemptBudget(root);budget.read();entries=[]
    for item in spec['entries']:
        entry=dict(item)
        if not entry['reused']:
            try:
                _,meta=page(root,product,entry['start'],entry['end'],budget)
            except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError) as error:
                if not hasattr(error,'transport_failure'): raise
                raise AcquisitionWindowError(product,entry,error) from error
            entry['metadata']=meta
        _read_entry(root,product,entry);entries.append(entry)
    record=dict(schema=SCHEMA,**product_identity(product),asset=product,start_open=spec['start'],end_open_exclusive=SOURCE_END,granularity_seconds=GRANULARITY,pages=entries,plan_sha256=proof,registry_sha256=manifest['registry_sha256'],availability='assumed close+60s; not measured historical publication',listing_date=None,listing_date_status='unknown',data_version=_digest(entries))
    _immutable(_asset_dir(root,product)/'manifest.json',record)
    return load_asset_grid(root,product)


def load_asset_grid(cache_root,product_id):
    identity=product_identity(product_id);root=Path(cache_root)
    path=_asset_dir(root,product_id)/'manifest.json';manifest=json.loads(path.read_text())
    if hashlib.sha256((root/'registry.json').read_bytes()).hexdigest()!=manifest['registry_sha256']: raise ValueError('Registry hash mismatch')
    if any(manifest.get(k)!=v for k,v in identity.items()) or manifest.get('schema')!=SCHEMA or manifest.get('granularity_seconds')!=GRANULARITY: raise ValueError('Asset manifest identity/scope mismatch')
    start,end=manifest['start_open'],manifest['end_open_exclusive'];_bounds(start,end)
    if _digest(manifest['pages'])!=manifest['data_version']: raise ValueError('Asset manifest version mismatch')
    opens=np.arange(start,end,GRANULARITY,dtype=np.int64);candles=np.full((len(opens),5),np.nan);seen={};cursor=start
    for entry in manifest['pages']:
        if entry['start']!=cursor or entry['end']>end: raise ValueError('Incomplete/disordered page coverage')
        cursor=entry['end']
        for stamp,row in _read_entry(root,product_id,entry).items():
            if not entry['start']<=stamp<entry['end']: continue
            if stamp in seen and seen[stamp]!=row: raise ValueError('Conflicting overlap')
            seen[stamp]=row;candles[(stamp-start)//GRANULARITY]=row[1:]
    if cursor!=end: raise ValueError('Incomplete page coverage')
    metadata=dict(manifest,asset=product_id,verified=True,first_verified_open=min(seen) if seen else None,provenance=dict(manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),registry_sha256=manifest['registry_sha256'],source_sha256=[e['metadata']['sha256'] for e in manifest['pages']],listing_date='unknown; first_verified_open is observed cache history only'),statistics=dict(observed_buckets=len(seen),expected_buckets=len(opens),missing_buckets=len(opens)-len(seen)))
    return HighResGrid(opens,candles,manifest['data_version'],metadata)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-root',type=Path,required=True)
    sub=parser.add_subparsers(dest='action',required=True)
    sub.add_parser('discover')
    p=sub.add_parser('plan');p.add_argument('--output',type=Path,required=True)
    p=sub.add_parser('acquire');p.add_argument('--plan',type=Path,required=True);p.add_argument('--approval',type=Path,required=True);p.add_argument('--product',choices=PRODUCTS,required=True)
    args=parser.parse_args()
    if args.action=='discover': result=discover(args.cache_root);print(json.dumps(result,indent=2))
    elif args.action=='plan': result=plan(args.cache_root,args.output);print(json.dumps({k:v for k,v in result.items() if k!='products'},indent=2))
    else: result=acquire(args.cache_root,args.plan,args.approval,args.product);print(json.dumps(result.metadata['statistics']))

if __name__=='__main__': main()
