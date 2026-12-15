"""Independent immutable Litecoin five-minute cache; public candles only.

Coinbase may return descending, end-inclusive, or pre-start candles. Preserve
responses exactly, deduplicate identical timestamps, and trim to the requested
half-open source range. Missing observations remain NaN, never interpolated.
"""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import errno
from email.utils import parsedate_to_datetime
import random
import socket
import ssl
import json
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import numpy as np
from .coinbase import API, DOCS, _iso, _exclusive_json
from .highres_contracts import ASSET, GRANULARITY, SOURCE_START, END, START, HighResGrid

_LAST_REQUEST = 0.0
PAGE_BUCKETS = 240
SCHEMA_VERSION = 'ltc-five-minute-cache-v1'


def _validate_rows(rows):
    if not isinstance(rows, list) or len(rows) > 300:
        raise ValueError('Expected list of at most 300 candles')
    seen = {}
    for row in rows:
        if not isinstance(row, list) or len(row) != 6:
            raise ValueError('Expected [open_time,low,high,open,close,volume]')
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in row):
            raise ValueError('Candle values must be numbers')
        stamp, low, high, opening, close, volume = row
        if not np.isfinite(row).all() or stamp != int(stamp) or int(stamp) % GRANULARITY:
            raise ValueError('Nonfinite or unaligned five-minute candle')
        if min(low, high, opening, close) <= 0 or volume < 0 or not low <= min(opening, close) <= max(opening, close) <= high:
            raise ValueError('Invalid candle OHLCV')
        stamp = int(stamp)
        if stamp in seen and seen[stamp] != row:
            raise ValueError('Conflicting duplicate candle')
        seen[stamp] = row
    return seen


def _check_scope(cache_dir):
    for name in ('manifest.json', 'sample_report.json'):
        path = Path(cache_dir) / name
        if path.exists():
            content = json.loads(path.read_text())
            if content.get('schema_version') != SCHEMA_VERSION or content.get('asset') != ASSET or content.get('granularity_seconds') != GRANULARITY:
                raise ValueError('Cache scope mismatch')


MAX_ATTEMPTS = 3
MAX_RETRY_PAUSE = 60.0
MAX_BACKOFF = 8.0


def _temporary_transport(error):
    """Only known transient transport failures qualify; unknown errors fail shut."""
    reason = error.reason if isinstance(error, urllib.error.URLError) else error
    if isinstance(reason, (ssl.SSLCertVerificationError, ssl.CertificateError)):
        return False
    if isinstance(reason, (TimeoutError, ConnectionResetError, ConnectionAbortedError)):
        return True
    if isinstance(reason, socket.gaierror):
        return reason.errno == socket.EAI_AGAIN
    if isinstance(reason, OSError) and reason.errno in (
            errno.ETIMEDOUT, errno.ECONNRESET, errno.ECONNABORTED,
            errno.ECONNREFUSED, errno.EPIPE):
        return True
    # CPython wraps TLS handshake timeout in URLError.reason as a string.
    text = str(reason).lower()
    return ('handshake operation timed out' in text
            or text in ('timed out', 'connection reset by peer'))


def _retry_pause(error, attempt):
    delay = min(MAX_BACKOFF, 2 ** (attempt - 1) + random.uniform(0, 1))
    if isinstance(error, urllib.error.HTTPError):
        value = error.headers.get('Retry-After') if error.headers else None
        if value is not None:
            try:
                pause = float(value)
            except ValueError:
                try:
                    pause = parsedate_to_datetime(value).timestamp() - time.time()
                except (ValueError, TypeError, OverflowError):
                    raise ValueError('Invalid Retry-After; transport stopped') from error
            if not np.isfinite(pause) or pause > MAX_RETRY_PAUSE:
                raise ValueError('Retry-After exceeds maximum pause; explicit resume required') from error
            delay = max(delay, max(0.0, pause))
    return min(MAX_RETRY_PAUSE, delay)


def _request_bytes(request, raw_dir, attempt_context=None):
    """The sole retry loop: at most three charged dispatches for one window.

    Failure files survive in the caller's staging directory. Exceptions retain
    their original type plus structured transport evidence for acquisition.
    """
    global _LAST_REQUEST
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    url = request.full_url
    evidence = []
    for attempt in range(1, MAX_ATTEMPTS + 1):
        requested_at = _iso(time.time())
        try:
            with attempt_context(url, attempt) if attempt_context else nullcontext():
                time.sleep(max(0, 1.05-(time.monotonic()-_LAST_REQUEST)))
                _LAST_REQUEST = time.monotonic()
                requested_at = _iso(time.time())
                with urllib.request.urlopen(request, timeout=30) as response:
                    raw, status, headers = response.read(), response.status, dict(response.headers)
            return raw, status, headers, requested_at
        except (urllib.error.URLError, TimeoutError, ConnectionError, ssl.SSLError) as error:
            http = isinstance(error, urllib.error.HTTPError)
            temporary = error.code in (429, 500, 502, 503, 504) if http else _temporary_transport(error)
            failure = dict(url=url, requested_at=requested_at,
                           http_status=error.code if http else None,
                           error_type=type(error).__name__, error=str(error),
                           root_cause=str(getattr(error, 'reason', error)),
                           temporary=temporary, attempt=attempt)
            if http:
                failure['body'] = error.read().decode('utf-8', 'replace')
            path = raw_dir / f'failure_{uuid.uuid4().hex}.json'
            _exclusive_json(path, failure)
            evidence.append(str(path.resolve()))
            error.transport_failure = dict(failure, evidence_paths=list(evidence),
                                           exhausted=temporary and attempt == MAX_ATTEMPTS)
            if not temporary or attempt == MAX_ATTEMPTS:
                raise
            try:
                pause = _retry_pause(error, attempt)
            except ValueError as policy_error:
                policy_error.transport_failure = dict(error.transport_failure,
                    root_cause=str(policy_error), temporary=False, exhausted=False)
                raise
            time.sleep(pause)


def _page(cache_dir, asset, start, end, attempt_context=None):
    global _LAST_REQUEST
    cache_dir = Path(cache_dir)
    raw_dir = cache_dir / 'raw'
    raw_dir.mkdir(parents=True, exist_ok=True)
    key = f'{asset}_{start}_{end}'
    raw_path = raw_dir / f'{key}.json'
    meta_path = raw_dir / f'{key}.meta.json'
    if raw_path.exists():
        if not meta_path.exists():
            raise ValueError(f'Incomplete immutable page: {raw_path}')
        raw = raw_path.read_bytes()
        metadata = json.loads(meta_path.read_text())
        if hashlib.sha256(raw).hexdigest() != metadata['sha256']:
            raise ValueError(f'Raw hash mismatch: {raw_path}')
        if metadata['asset'] != asset or metadata['start_open'] != start or metadata['end_open_exclusive'] != end or metadata['http_status'] != 200 or metadata.get('granularity_seconds') != GRANULARITY:
            raise ValueError('Cached request metadata mismatch')
        rows = json.loads(raw)
        _validate_rows(rows)
        return rows, metadata
    query = urllib.parse.urlencode({'start': _iso(start), 'end': _iso(end), 'granularity': GRANULARITY})
    url = f'{API}/products/{asset}/candles?{query}'
    request = urllib.request.Request(url, headers={'User-Agent': 'crypto-predictor-research/0.1', 'Accept': 'application/json'})
    raw, status, headers, requested_at = _request_bytes(request, raw_dir, attempt_context)
    try:
        rows = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        rows = None
    metadata = {'asset': asset, 'url': url, 'start_open': start, 'end_open_exclusive': end,
                'granularity_seconds': GRANULARITY, 'requested_at': requested_at,
                'received_at': _iso(time.time()), 'http_status': status,
                'response_headers': headers, 'sha256': hashlib.sha256(raw).hexdigest(),
                'raw_file': str(raw_path.relative_to(cache_dir)),
                'returned_rows': len(rows) if isinstance(rows, list) else None,
                'documentation': DOCS}
    with raw_path.open('xb') as handle:
        handle.write(raw)
    _exclusive_json(meta_path, metadata)
    if status != 200:
        raise ValueError(f'Unexpected candle response HTTP {status}')
    _validate_rows(rows)
    return rows, metadata


def _version(pages):
    return hashlib.sha256(json.dumps([(p['asset'], p['start_open'], p['end_open_exclusive'], p['sha256']) for p in pages], separators=(',', ':')).encode()).hexdigest()


def fetch_sample(cache_dir):
    _check_scope(cache_dir)
    reports = []
    for start in (SOURCE_START, int(datetime(2025, 12, 30, tzinfo=timezone.utc).timestamp())):
        end = start + 24 * GRANULARITY
        rows, meta = _page(cache_dir, ASSET, start, end)
        parsed = _validate_rows(rows)
        stamps = [r[0] for r in rows]
        retained = sorted(t for t in parsed if start <= t < end)
        reports.append(dict(start_open=start, end_open_exclusive=end, returned_rows=len(rows), retained_rows=len(retained), expected_rows=24,
                            order='descending' if all(a > b for a,b in zip(stamps, stamps[1:])) else 'ascending' if all(a < b for a,b in zip(stamps, stamps[1:])) else 'mixed_or_duplicate',
                            end_inclusive=end in parsed, before_start_rows=sum(t < start for t in parsed),
                            identical_duplicates=len(rows)-len(parsed), missing_opens=sorted(set(range(start,end,GRANULARITY))-set(retained)), sha256=meta['sha256'], raw_file=meta['raw_file']))
    report = dict(schema_version=SCHEMA_VERSION, asset=ASSET, granularity_seconds=GRANULARITY, samples=reports,
                  historical_coverage_warning='Coinbase historical rates may be incomplete; samples do not establish full coverage', documentation=DOCS)
    _exclusive_json(Path(cache_dir)/'sample_report.json', report)
    return report


def fetch_history(cache_dir, start=SOURCE_START, end=END):
    _check_scope(cache_dir)
    if not isinstance(start,int) or not isinstance(end,int) or start >= end or start % GRANULARITY or end % GRANULARITY:
        raise ValueError('Require aligned increasing five-minute boundaries')
    manifest_path = Path(cache_dir)/'manifest.json'
    if manifest_path.exists():
        grid = load_grid(cache_dir)
        if grid.metadata['start_open'] != start or grid.metadata['end_open_exclusive'] != end:
            raise ValueError('Immutable cache range mismatch')
        return manifest_path
    pages, seen, duplicates = [], {}, 0
    for page_start in range(start, end, PAGE_BUCKETS*GRANULARITY):
        page_end = min(end, page_start+PAGE_BUCKETS*GRANULARITY)
        rows, meta = _page(cache_dir, ASSET, page_start, page_end)
        for stamp,row in _validate_rows(rows).items():
            if not start <= stamp < end:
                continue
            if stamp in seen:
                duplicates += 1
                if seen[stamp] != row:
                    raise ValueError('Conflicting page overlap')
            seen[stamp] = row
        pages.append(meta)
        if len(pages) % 50 == 0:
            print(f'{_iso(time.time())} fetched or verified {len(pages)} pages; observed {len(seen)}', flush=True)
    expected = (end-start)//GRANULARITY
    manifest = dict(schema_version=SCHEMA_VERSION, venue='coinbase-exchange', asset=ASSET, start_open=start, end_open_exclusive=end,
                    granularity_seconds=GRANULARITY, timestamp_semantics='UTC Unix seconds candle open; close=open+300',
                    availability='assumed close+60s, not measured', context_only_before_open=START,
                    page_bucket_limit=PAGE_BUCKETS, data_version=_version(pages), pages=pages,
                    statistics=dict(observed_buckets=len(seen),expected_buckets=expected,missing_buckets=expected-len(seen),identical_overlap_rows=duplicates), documentation=DOCS)
    _exclusive_json(manifest_path, manifest)
    return manifest_path


def load_grid(cache):
    cache = Path(cache)
    _check_scope(cache)
    manifest = json.loads((cache/'manifest.json').read_text())
    start,end = manifest['start_open'],manifest['end_open_exclusive']
    if not isinstance(start,int) or not isinstance(end,int) or start >= end or start % GRANULARITY or end % GRANULARITY:
        raise ValueError('Invalid cache boundaries')
    expected_pages = [(s,min(end,s+PAGE_BUCKETS*GRANULARITY)) for s in range(start,end,PAGE_BUCKETS*GRANULARITY)]
    if [(p['start_open'],p['end_open_exclusive']) for p in manifest['pages']] != expected_pages:
        raise ValueError('Missing or disordered page coverage')
    if _version(manifest['pages']) != manifest['data_version']:
        raise ValueError('Manifest data version mismatch')
    seen,duplicates = {},0
    for page in manifest['pages']:
        relative=Path(page['raw_file'])
        if relative.is_absolute() or '..' in relative.parts or relative.parts[0] != 'raw':
            raise ValueError('Unsafe raw path')
        if page['asset'] != ASSET or page['granularity_seconds'] != GRANULARITY or page['http_status'] != 200:
            raise ValueError('Page provenance mismatch')
        raw=(cache/relative).read_bytes()
        if hashlib.sha256(raw).hexdigest() != page['sha256']:
            raise ValueError('Raw hash mismatch')
        sidecar=json.loads((cache/relative.with_suffix('.meta.json')).read_text())
        if sidecar != page:
            raise ValueError('Page sidecar mismatch')
        for stamp,row in _validate_rows(json.loads(raw)).items():
            if not start <= stamp < end:
                continue
            if stamp in seen:
                duplicates += 1
                if seen[stamp] != row:
                    raise ValueError('Conflicting duplicate candle')
            seen[stamp]=row
    opens=np.arange(start,end,GRANULARITY,dtype=np.int64)
    candles=np.full((len(opens),5),np.nan)
    for stamp,row in seen.items():
        candles[(stamp-start)//GRANULARITY]=row[1:]
    stats=dict(observed_buckets=len(seen),expected_buckets=len(opens),missing_buckets=len(opens)-len(seen),identical_overlap_rows=duplicates)
    if stats != manifest['statistics']:
        raise ValueError('Manifest statistics mismatch')
    return HighResGrid(opens,candles,manifest['data_version'],manifest)


def audit_cache(cache):
    grid=load_grid(cache)
    observed=np.isfinite(grid.candles).all(axis=1)
    missing=grid.open_seconds[~observed]
    starts=np.flatnonzero(np.r_[True,np.diff(missing)!=GRANULARITY]) if len(missing) else np.array([],dtype=int)
    stops=np.r_[starts[1:]-1,len(missing)-1] if len(missing) else np.array([],dtype=int)
    partitions={}
    for name,left,right in [('context',SOURCE_START,START),('forecast_history',START,1751328000),('holdout_availability_only',1751328000,END)]:
        select=(grid.open_seconds>=left)&(grid.open_seconds<right)
        partitions[name]=dict(expected=int(select.sum()),observed=int((select&observed).sum()),missing=int((select&~observed).sum()))
    return dict(data_version=grid.data_version,source_start=grid.metadata['start_open'],end_open_exclusive=grid.metadata['end_open_exclusive'],
                statistics=grid.metadata['statistics'],partitions=partitions,
                missing_runs=[dict(first_open=int(missing[a]),last_open=int(missing[b]),buckets=int(b-a+1)) for a,b in zip(starts,stops)],
                no_fill=True,availability='assumed close+60s, not measured',holdout='availability audit only; no targets or scores')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir',type=Path,required=True)
    parser.add_argument('action',choices=['sample','fetch','audit'])
    parser.add_argument('--report',type=Path)
    args=parser.parse_args()
    result=fetch_sample(args.cache_dir) if args.action=='sample' else str(fetch_history(args.cache_dir)) if args.action=='fetch' else audit_cache(args.cache_dir)
    if args.report:
        args.report.parent.mkdir(parents=True,exist_ok=True)
        _exclusive_json(args.report,result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    main()
