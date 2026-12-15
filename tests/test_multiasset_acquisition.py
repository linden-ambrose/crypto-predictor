"""CPU-only transport/supervisor fixtures; no historical performance claims."""
import errno
import hashlib
import io
import json
import multiprocessing
from pathlib import Path
import socket
import ssl
from types import SimpleNamespace
import urllib.error

import pytest
from crypto_predictor import coinbase_highres as t
from crypto_predictor import multiasset_ingestion as m
from crypto_predictor import multiasset_acquisition as a


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(t.time, 'sleep', lambda _: None)


class Response:
    status = 200
    headers = {}
    def read(self): return b'[]'
    def __enter__(self): return self
    def __exit__(self, *args): pass


def dispatch(tmp_path, monkeypatch, errors):
    b = m.AttemptBudget(tmp_path); b.initialize()
    calls = []
    def request(*args, **kwargs):
        calls.append(1)
        if errors: raise errors.pop(0)
        return Response()
    monkeypatch.setattr(t.urllib.request, 'urlopen', request)
    return b, calls, lambda: t._request_bytes(t.urllib.request.Request('https://example.test'), tmp_path/'raw', b.attempt)


@pytest.mark.parametrize('reason', [TimeoutError('timeout'),ConnectionResetError('reset'),
    OSError(errno.ECONNRESET,'reset'),socket.gaierror(socket.EAI_AGAIN,'again'),
    '_ssl.c:983: The handshake operation timed out'])
def test_temporary_retries_three_charged(tmp_path, monkeypatch, reason):
    b,calls,run = dispatch(tmp_path,monkeypatch,[urllib.error.URLError(reason) for _ in range(3)])
    with pytest.raises(urllib.error.URLError) as found: run()
    assert len(calls)==b.read()['attempts']==3
    failure = found.value.transport_failure
    assert failure['exhausted'] and failure['attempt']==3
    assert len(failure['evidence_paths'])==3
    assert all(Path(p).is_file() for p in failure['evidence_paths'])


@pytest.mark.parametrize('reason', [ssl.SSLCertVerificationError('certificate'),
    socket.gaierror(socket.EAI_NONAME,'unknown host'), 'offline',ssl.SSLError('wrong version')])
def test_permanent_transport_one_attempt(tmp_path,monkeypatch,reason):
    b,calls,run = dispatch(tmp_path,monkeypatch,[urllib.error.URLError(reason)])
    with pytest.raises(urllib.error.URLError): run()
    assert len(calls)==b.read()['attempts']==1


def test_retry_success_and_bounded_backoff(tmp_path,monkeypatch):
    b,calls,run = dispatch(tmp_path,monkeypatch,[TimeoutError(),ConnectionResetError()])
    sleeps=[];monkeypatch.setattr(t.time,'sleep',sleeps.append)
    monkeypatch.setattr(t.random,'uniform',lambda *args:1.0)
    assert run()[0]==b'[]'
    assert len(calls)==b.read()['attempts']==3
    assert 2 in sleeps and 3 in sleeps and max(sleeps)<=t.MAX_BACKOFF


def http(code, retry=None):
    return urllib.error.HTTPError('https://example.test',code,'error',
                                  {} if retry is None else {'Retry-After':retry},io.BytesIO(b'failure'))


@pytest.mark.parametrize('retry', ['600','NaN','invalid'])
def test_retryafter_fail_closed(tmp_path,monkeypatch,retry):
    b,calls,run=dispatch(tmp_path,monkeypatch,[http(429,retry)])
    with pytest.raises(ValueError,match='Retry-After'):run()
    assert len(calls)==b.read()['attempts']==1
    assert len(list((tmp_path/'raw').glob('failure_*.json')))==1


def test_retryafter_respected_and_auth_not_retried(tmp_path,monkeypatch):
    b,calls,run=dispatch(tmp_path,monkeypatch,[http(503,'20')])
    sleeps=[];monkeypatch.setattr(t.time,'sleep',sleeps.append)
    run();assert 20 in sleeps and b.read()['attempts']==2
    b,calls,run=dispatch(tmp_path/'other',monkeypatch,[http(401)])
    with pytest.raises(urllib.error.HTTPError):run()
    assert len(calls)==b.read()['attempts']==1


def test_budget_exhaustion_no_dispatch(tmp_path,monkeypatch):
    b,calls,run=dispatch(tmp_path,monkeypatch,[])
    state=b.read();state['attempts']=m.HTTP_ATTEMPT_LIMIT;m._atomic(b.state_path,state)
    with pytest.raises(m.BudgetExhausted):run()
    assert not calls and not list((tmp_path/'raw').glob('failure_*.json'))


def fixture_supervisor(tmp_path,monkeypatch,products=('BTC-USD','ETH-USD')):
    # The data worktree intentionally owns no store module. Test harness may
    # append the root's reviewed dependency directory without changing files.
    import crypto_predictor
    root=Path('/home/linde/Desktop/crypto-predictor/crypto_predictor')
    if str(root) not in crypto_predictor.__path__:crypto_predictor.__path__.append(str(root))
    from crypto_predictor import multiasset_store as stores
    cache=tmp_path/'cache';m.AttemptBudget(cache).initialize()
    m._atomic(cache/'registry.json',dict(fixture=True))
    registry=hashlib.sha256((cache/'registry.json').read_bytes()).hexdigest()
    plan=dict(minimum_total_attempts=1,registry_sha256=registry,
              products=[dict(product_id=p) for p in products])
    plan['plan_sha256']=m._digest(plan)
    m._atomic(tmp_path/'plan.json',plan)
    m._atomic(tmp_path/'approval.json',dict(approved=True,plan_sha256=plan['plan_sha256']))
    freeze=tmp_path/'freeze.json';m._atomic(freeze,a.source_hashes())
    def acquire(cache,plan,approval,product):
        path=Path(cache)/product/'manifest.json';m._immutable(path,dict(product=product))
        return SimpleNamespace(data_version='v-'+product, metadata=dict(provenance=dict(product=product)))
    def build(grid,destination,product,chunk_size):
        meta=dict(complete=True,data_version=grid.data_version,source_metadata=grid.metadata,
                  preprocessing_hash='fit-only',payloads={},metrics={})
        m._atomic(Path(destination)/'metadata.json',meta)
        return dict(metadata=meta)
    monkeypatch.setattr(m,'acquire',acquire)
    monkeypatch.setattr(stores,'build_asset_store',build)
    monkeypatch.setattr(stores,'load_asset_store',lambda path,product:dict(metadata=json.loads((Path(path)/'metadata.json').read_text())))
    def run(**kwargs):
        return a.supervise(cache,tmp_path/'stores',tmp_path/'plan.json',tmp_path/'approval.json',
                           tmp_path/'runs',products,source_freeze=freeze,**kwargs)
    return cache,stores,run


def test_complete_resume_fresh_receipt_and_logs(tmp_path,monkeypatch):
    cache,stores,run=fixture_supervisor(tmp_path,monkeypatch)
    first=run(); assert first['outcome']=='complete'
    monkeypatch.setattr(stores,'build_asset_store',lambda *args,**kw:pytest.fail('rebuilt complete store'))
    second=run();assert second['outcome']=='complete'
    assert first['invocation_id']!=second['invocation_id']
    for record in (first,second):
        assert record['budget']==dict(before=0,after=0,limit=35000)
        assert record['finished_at_utc'] and all(Path(p).exists() for p in record['evidence_paths'])
        saved=json.loads(Path(record['evidence_paths'][1]).read_text());assert saved==record


def test_exhausted_asset_continues_without_refresh(tmp_path,monkeypatch):
    cache,stores,run=fixture_supervisor(tmp_path,monkeypatch)
    original=m.acquire;calls=[]
    def acquire(*args):
        product=args[-1];calls.append(product)
        if product=='BTC-USD':
            error=urllib.error.URLError('timeout')
            error.transport_failure=dict(exhausted=True,temporary=True,root_cause='timeout',evidence_paths=[])
            raise m.AcquisitionWindowError(product,dict(start=m.SOURCE_START,end=m.SOURCE_START+300),error)
        return original(*args)
    monkeypatch.setattr(m,'acquire',acquire)
    record=run()
    assert record['outcome']=='partial' and calls==['BTC-USD','ETH-USD']
    assert [p['status'] for p in record['products']]==['window_failed','complete']


@pytest.mark.parametrize('error',[m.BudgetExhausted('exhausted'),ValueError('hash mismatch')])
def test_fatal_stops_independent_assets(tmp_path,monkeypatch,error):
    cache,stores,run=fixture_supervisor(tmp_path,monkeypatch)
    calls=[]
    def acquire(*args):calls.append(args[-1]);raise error
    monkeypatch.setattr(m,'acquire',acquire)
    record=run()
    assert record['outcome']=='failed' and calls==['BTC-USD']
    assert record['failure']['error_type']==type(error).__name__
    assert [p['status'] for p in record['products']]==['failed','unattempted']


def test_store_mismatch_fails_closed(tmp_path,monkeypatch):
    cache,stores,run=fixture_supervisor(tmp_path,monkeypatch)
    first=run();assert first['outcome']=='complete'
    path=tmp_path/'stores'/'BTC-USD'/'metadata.json'
    value=json.loads(path.read_text());value['data_version']='tampered';m._atomic(path,value)
    result=run();assert result['outcome']=='failed'
    assert 'does not match' in result['failure']['error']
    assert [p['status'] for p in result['products']]==['failed','unattempted']


def test_source_freeze_blocks_before_dispatch(tmp_path,monkeypatch):
    cache,stores,run=fixture_supervisor(tmp_path,monkeypatch)
    freeze=tmp_path/'freeze.json';value=json.loads(freeze.read_text());value['crypto_predictor/coinbase_highres.py']='bad';m._atomic(freeze,value)
    monkeypatch.setattr(m,'acquire',lambda *args:pytest.fail('dispatch happened'))
    with pytest.raises(ValueError,match='source freeze'):run()
    assert not (tmp_path/'runs').exists()


def _try_lock(root,queue):
    try:
        with a.supervisor_lock(root):queue.put('acquired')
    except RuntimeError:queue.put('blocked')


def test_supervisor_lock_excludes_process(tmp_path):
    ctx=multiprocessing.get_context('fork');queue=ctx.Queue()
    with a.supervisor_lock(tmp_path):
        child=ctx.Process(target=_try_lock,args=(tmp_path,queue));child.start();child.join(5)
        assert child.exitcode==0 and queue.get(timeout=1)=='blocked'
    with a.supervisor_lock(tmp_path):pass


def test_index_requires_all_products_and_no_overwrite(tmp_path,monkeypatch):
    cache,stores,run=fixture_supervisor(tmp_path,monkeypatch)
    with pytest.raises(ValueError,match='every canonical product'):run(artifact_index=tmp_path/'index.json')
    cache,stores,run=fixture_supervisor(tmp_path/'all',monkeypatch,a.contracts.PRODUCTS)
    index=tmp_path/'index.json';record=run(artifact_index=index)
    assert record['outcome']=='complete'
    value=json.loads(index.read_text())
    assert len(value['products'])==12 and value['receipt']['sha256']==a._file(value['receipt']['path'])['sha256']
    before=index.read_bytes()
    with pytest.raises(FileExistsError):run(artifact_index=index)
    assert index.read_bytes()==before


def test_acquire_structured_window_and_no_partial_manifest(tmp_path,monkeypatch):
    cache=tmp_path/'cache';b=m.AttemptBudget(cache);b.initialize()
    start=m.SOURCE_START;end=start+600
    monkeypatch.setattr(m,'SOURCE_END',end)
    m._atomic(cache/'registry.json',dict(fixture=True))
    plan=dict(minimum_total_attempts=1,registry_sha256=a._file(cache/'registry.json')['sha256'],
              products=[dict(product_id='BTC-USD',status='identity_verified_samples_complete',
                             start=start,end=end,entries=[dict(start=start,end=end,reused=False)])])
    plan['plan_sha256']=m._digest(plan)
    m._atomic(tmp_path/'plan.json',plan)
    m._atomic(tmp_path/'approval.json',dict(approved=True,plan_sha256=plan['plan_sha256']))
    def fail(*args,**kwargs):raise urllib.error.URLError('_ssl.c:983: The handshake operation timed out')
    monkeypatch.setattr(t.urllib.request,'urlopen',fail)
    with pytest.raises(m.AcquisitionWindowError) as found:
        m.acquire(cache,tmp_path/'plan.json',tmp_path/'approval.json','BTC-USD')
    failure=found.value.failure
    assert failure['start_open']==start and failure['end_open_exclusive']==end
    assert failure['exhausted'] and len(failure['evidence_paths'])==3
    assert b.read()['attempts']==3
    assert not (cache/'BTC-USD'/'manifest.json').exists()
    assert len(list((cache/'BTC-USD'/'pages').glob('.pending-*')))==1


def test_partial_never_publishes_artifact_index(tmp_path,monkeypatch):
    cache,stores,run=fixture_supervisor(tmp_path,monkeypatch,a.contracts.PRODUCTS)
    def fail(*args):raise m.BudgetExhausted('exhausted')
    monkeypatch.setattr(m,'acquire',fail)
    index=tmp_path/'index.json';record=run(artifact_index=index)
    assert record['outcome']=='failed' and not index.exists()
    assert len(record['products'])==12
    assert all(p['status']=='unattempted' for p in record['products'][1:])


def test_cancellation_writes_terminal_receipt(tmp_path,monkeypatch):
    cache,stores,run=fixture_supervisor(tmp_path,monkeypatch)
    def cancel(*args):raise KeyboardInterrupt()
    monkeypatch.setattr(m,'acquire',cancel)
    with pytest.raises(KeyboardInterrupt):run()
    receipts=list((tmp_path/'runs').glob('*/receipt.json'))
    assert len(receipts)==1
    record=json.loads(receipts[0].read_text())
    assert record['outcome']=='failed' and record['finished_at_utc']
