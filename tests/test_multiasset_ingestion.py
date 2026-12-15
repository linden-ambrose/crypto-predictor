import hashlib
import io
import json
from pathlib import Path
import urllib.error
import pytest
from crypto_predictor import multiasset_ingestion as m


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    monkeypatch.setattr(m.time,'sleep',lambda _:None)


class Response:
    status=200
    headers={}
    def __init__(self,rows): self.raw=json.dumps(rows).encode()
    def read(self): return self.raw
    def __enter__(self): return self
    def __exit__(self,*args): pass


def rows(start):
    return [[start,9,11,10,10,2],[start+300,9,11,10,10,2]]


def budget(tmp_path):
    b=m.AttemptBudget(tmp_path);b.initialize();return b


def test_budget_shared_and_failclosed(tmp_path):
    b=budget(tmp_path);other=m.AttemptBudget(tmp_path)
    with b.attempt('https://example.test',1): pass
    assert other.read()['attempts']==1
    state=other.read();state['attempts']=m.HTTP_ATTEMPT_LIMIT;m._atomic(b.state_path,state)
    with pytest.raises(RuntimeError):
        with b.attempt('https://example.test',1): pytest.fail('attempt executed')
    b.state_path.unlink()
    with pytest.raises(FileNotFoundError):
        with other.attempt('https://example.test',1): pass
    with pytest.raises(ValueError): other.initialize()


def test_page_cache_roundtrip_and_tamper(tmp_path,monkeypatch):
    start=m.SOURCE_START;b=budget(tmp_path)
    monkeypatch.setattr(m.transport.urllib.request,'urlopen',lambda *a,**kw:Response(rows(start)+[rows(start)[0],[start+600,9,11,10,10,2]]))
    first,meta=m.page(tmp_path,'BTC-USD',start,start+600,b)
    assert len(first)==4
    m.page(tmp_path,'BTC-USD',start,start+600,b)
    assert b.read()['attempts']==1
    location=tmp_path/'BTC-USD'/'pages'/m._page_key(start,start+600)/meta['raw_file']
    location.write_text('[]')
    with pytest.raises(ValueError,match='hash'): m.page(tmp_path,'BTC-USD',start,start+600,b)


def test_retry_counts_every_attempt(tmp_path,monkeypatch):
    start=m.SOURCE_START;b=budget(tmp_path);calls=[]
    def request(*args,**kwargs):
        calls.append(1)
        if len(calls)<3: raise urllib.error.HTTPError('https://example.test',503,'busy',{},io.BytesIO(b'busy'))
        return Response(rows(start))
    monkeypatch.setattr(m.transport.urllib.request,'urlopen',request)
    m.page(tmp_path,'BTC-USD',start,start+600,b)
    assert b.read()['attempts']==3
    assert len(list((tmp_path/'attempts').glob('*.json')))==3
    assert len(list((tmp_path/'BTC-USD'/'pages').rglob('failure_*.json')))==2


def test_metadata_identity(tmp_path,monkeypatch):
    b=budget(tmp_path)
    monkeypatch.setattr(m.transport.urllib.request,'urlopen',lambda *a,**kw:Response(dict(id='BTC-USD',base_currency='BTC',quote_currency='USD',status='offline')))
    result=m._metadata(tmp_path,'BTC-USD',b)
    assert result['volume_unit']=='BTC' and result['listing_date'] is None
    assert result['current_product_status']=='offline'
    assert m._metadata(tmp_path,'BTC-USD',b)==result
    assert b.read()['attempts']==1


def test_invalid_identity(tmp_path,monkeypatch):
    b=budget(tmp_path)
    monkeypatch.setattr(m.transport.urllib.request,'urlopen',lambda *a,**kw:Response(dict(id='BTC-USDC',base_currency='BTC',quote_currency='USDC')))
    with pytest.raises(ValueError,match='identity'): m._metadata(tmp_path,'BTC-USD',b)
    with pytest.raises(ValueError): m.page(tmp_path,'BTC-USDC',m.SOURCE_START,m.SOURCE_START+600,b)


def test_holdout_bounds(tmp_path):
    b=budget(tmp_path)
    for start,end in [(m.SOURCE_END,m.SOURCE_END+600),(m.SOURCE_START-300,m.SOURCE_START+300),(m.SOURCE_START,m.SOURCE_START+601)]:
        with pytest.raises(ValueError): m.page(tmp_path,'BTC-USD',start,end,b)
    assert b.read()['attempts']==0


def fixture_manifest(tmp_path,monkeypatch):
    start=m.SOURCE_START;end=start+1200;b=budget(tmp_path)
    # End-inclusive and before-start rows are trimmed; middle gap stays NaN.
    source=[rows(start)[0],[start-300,9,11,10,10,2],[start+900,9,11,10,10,2],[end,9,11,10,10,2]]
    monkeypatch.setattr(m.transport.urllib.request,'urlopen',lambda *a,**kw:Response(source))
    _,meta=m.page(tmp_path,'BTC-USD',start,end,b)
    entries=[dict(start=start,end=end,reused=False,metadata=meta)]
    m._atomic(tmp_path/'registry.json',dict(fixture=True))
    registry_hash=hashlib.sha256((tmp_path/'registry.json').read_bytes()).hexdigest()
    record=dict(schema=m.SCHEMA,**m.product_identity('BTC-USD'),granularity_seconds=300,start_open=start,end_open_exclusive=end,pages=entries,data_version=m._digest(entries),registry_sha256=registry_hash)
    m._atomic(tmp_path/'BTC-USD'/'manifest.json',record)
    return record


def test_load_trim_gaps_provenance(tmp_path,monkeypatch):
    fixture_manifest(tmp_path,monkeypatch)
    grid=m.load_asset_grid(tmp_path,'BTC-USD')
    assert grid.candles.shape==(4,5)
    assert m.np.isnan(grid.candles[1:3]).all()
    assert grid.metadata['verified'] is True
    assert grid.metadata['asset']==grid.metadata['product_id']=='BTC-USD'
    assert grid.metadata['venue']=='coinbase_exchange'
    assert grid.metadata['first_verified_open']==m.SOURCE_START
    assert grid.metadata['statistics']['observed_buckets']==2
    path=tmp_path/'BTC-USD'/'manifest.json';data=json.loads(path.read_text());data['data_version']='bad';m._atomic(path,data)
    with pytest.raises(ValueError,match='version'): m.load_asset_grid(tmp_path,'BTC-USD')


def test_conflicting_duplicate_rejected(tmp_path,monkeypatch):
    b=budget(tmp_path);start=m.SOURCE_START
    monkeypatch.setattr(m.transport.urllib.request,'urlopen',lambda *a,**kw:Response([rows(start)[0],[start,9,11,10,11,2]]))
    with pytest.raises(ValueError,match='Conflicting'):m.page(tmp_path,'BTC-USD',start,start+600,b)
    assert not (tmp_path/'BTC-USD'/'pages'/m._page_key(start,start+600)).exists()
    assert list((tmp_path/'BTC-USD'/'pages').glob('.pending-*'))


def test_transport_error_preserved(tmp_path,monkeypatch):
    b=budget(tmp_path)
    def fail(*a,**kw):raise urllib.error.URLError('offline')
    monkeypatch.setattr(m.transport.urllib.request,'urlopen',fail)
    with pytest.raises(urllib.error.URLError):m.page(tmp_path,'BTC-USD',m.SOURCE_START,m.SOURCE_START+600,b)
    assert b.read()['attempts']==1
    assert json.loads(next((tmp_path/'attempts').glob('*.json')).read_text())['status']=='failed'


def test_bulk_requires_approved_plan(tmp_path):
    plan=dict(schema=m.SCHEMA,minimum_total_attempts=0)
    plan['plan_sha256']=m._digest(plan);m._atomic(tmp_path/'plan.json',plan)
    m._atomic(tmp_path/'approval.json',dict(approved=False))
    with pytest.raises(ValueError,match='approval'):m.acquire(tmp_path,tmp_path/'plan.json',tmp_path/'approval.json','BTC-USD')


def test_shared_network_failure_stops_discovery(tmp_path,monkeypatch):
    def fail(*a,**kw): raise urllib.error.URLError('DNS unavailable')
    monkeypatch.setattr(m.transport.urllib.request,'urlopen',fail)
    with pytest.raises(RuntimeError,match='Shared network'):m.discover(tmp_path)
    assert m.AttemptBudget(tmp_path).read()['attempts']==1
    registry=json.loads((tmp_path/'registry.json').read_text())
    assert registry['complete'] is False and len(registry['products'])==1
    assert registry['products'][0]['status']=='environment_error'


def test_immutable_publication(tmp_path):
    path=tmp_path/'manifest.json';m._immutable(path,dict(x=1));m._immutable(path,dict(x=1))
    with pytest.raises(ValueError,match='Immutable'):m._immutable(path,dict(x=2))


def _parallel_charge(root):
    b=m.AttemptBudget(root)
    for _ in range(3):
        with b.attempt('https://example.test/process',1): pass


def test_budget_is_process_shared(tmp_path):
    import multiprocessing
    b=budget(tmp_path)
    ctx=multiprocessing.get_context('fork')
    workers=[ctx.Process(target=_parallel_charge,args=(str(tmp_path),))for _ in range(2)]
    for worker in workers:worker.start()
    for worker in workers:
        worker.join(10)
        assert worker.exitcode==0
    assert b.read()['attempts']==6
    assert sorted(p.name for p in (tmp_path/'attempts').glob('*.json'))==[f'{i:05d}.json'for i in range(1,7)]


def test_sidecar_and_registry_tamper(tmp_path,monkeypatch):
    record=fixture_manifest(tmp_path,monkeypatch)
    entry=record['pages'][0]
    sidecar=tmp_path/'BTC-USD'/'pages'/m._page_key(entry['start'],entry['end'])/Path(entry['metadata']['raw_file']).with_suffix('.meta.json')
    saved=sidecar.read_text();sidecar.write_text('{}')
    with pytest.raises(ValueError,match='Sidecar'):m.load_asset_grid(tmp_path,'BTC-USD')
    sidecar.write_text(saved);(tmp_path/'registry.json').write_text('{}')
    with pytest.raises(ValueError,match='Registry hash'):m.load_asset_grid(tmp_path,'BTC-USD')


def test_approved_acquisition_resume_roundtrip(tmp_path,monkeypatch):
    start=m.SOURCE_START;end=start+1200
    monkeypatch.setattr(m,'SOURCE_END',end)
    b=budget(tmp_path)
    m._atomic(tmp_path/'registry.json',dict(fixture=True))
    registry_hash=hashlib.sha256((tmp_path/'registry.json').read_bytes()).hexdigest()
    spec=dict(product_id='BTC-USD',status='identity_verified_samples_complete',start=start,end=end,entries=[dict(start=start,end=end,reused=False)])
    plan=dict(schema=m.SCHEMA,minimum_total_attempts=1,registry_sha256=registry_hash,products=[spec])
    plan['plan_sha256']=m._digest(plan)
    m._atomic(tmp_path/'plan.json',plan)
    m._atomic(tmp_path/'approval.json',dict(approved=True,plan_sha256=plan['plan_sha256']))
    monkeypatch.setattr(m.transport.urllib.request,'urlopen',lambda *a,**kw:Response(rows(start)))
    grid=m.acquire(tmp_path,tmp_path/'plan.json',tmp_path/'approval.json','BTC-USD')
    assert grid.metadata['statistics']['observed_buckets']==2
    assert grid.metadata['verified']
    assert b.read()['attempts']==1
    assert m.acquire(tmp_path,tmp_path/'plan.json',tmp_path/'approval.json','BTC-USD').data_version==grid.data_version
    assert b.read()['attempts']==1


def test_published_empty_page_is_integrity_failure_not_refresh(tmp_path,monkeypatch):
    b=budget(tmp_path);start=m.SOURCE_START;end=start+600
    directory=tmp_path/'BTC-USD'/'pages'/m._page_key(start,end)
    directory.mkdir(parents=True)
    monkeypatch.setattr(m.transport.urllib.request,'urlopen',lambda *a,**kw:pytest.fail('corrupt cache refreshed'))
    with pytest.raises(ValueError,match='Incomplete published page'):
        m.page(tmp_path,'BTC-USD',start,end,b)
    assert b.read()['attempts']==0
