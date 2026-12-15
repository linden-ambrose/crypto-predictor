import hashlib
import json
import numpy as np
import pytest
from crypto_predictor import coinbase_highres as c


def row(t,close=10):
    return [t,9,11,10,close,2]


def test_five_minute_order_duplicates_and_validation():
    assert sorted(c._validate_rows([row(300),row(0),row(300)]))==[0,300]
    for invalid in ([row(1)],[row(0,float('nan'))],[row(0,12)],[row(0),row(0,10.5)], [row(0)]*301, [[True,9,11,10,10,2]]):
        with pytest.raises(ValueError):
            c._validate_rows(invalid)


def fixture_cache(tmp_path,monkeypatch):
    def page(cache,asset,start,end):
        rows=[row(t) for t in range(end,start-301,-300) if t != 600]
        raw=json.dumps(rows).encode()
        relative=f'raw/{asset}_{start}_{end}.json'
        path=tmp_path/relative
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(raw)
        meta=dict(asset=asset,start_open=start,end_open_exclusive=end,granularity_seconds=300,http_status=200,sha256=hashlib.sha256(raw).hexdigest(),raw_file=relative)
        c._exclusive_json(path.with_suffix('.meta.json'),meta)
        return rows,meta
    monkeypatch.setattr(c,'_page',page)
    c.fetch_history(tmp_path,0,144000)
    return c.load_grid(tmp_path)


def test_immutable_roundtrip_trim_overlap_missing(tmp_path,monkeypatch):
    grid=fixture_cache(tmp_path,monkeypatch)
    assert grid.candles.shape==(480,5)
    assert np.isnan(grid.candles[2]).all()
    assert grid.metadata['statistics']==dict(observed_buckets=479,expected_buckets=480,missing_buckets=1,identical_overlap_rows=2)
    assert np.all(grid.candles[3]==[9,11,10,10,2])
    c.fetch_history(tmp_path,0,144000)
    with pytest.raises(ValueError,match='range mismatch'):
        c.fetch_history(tmp_path,0,300)
    path=tmp_path/grid.metadata['pages'][0]['raw_file']
    path.write_bytes(path.read_bytes()+b' ')
    with pytest.raises(ValueError,match='hash mismatch'):
        c.load_grid(tmp_path)


def test_manifest_missing_page_and_wrong_scope(tmp_path,monkeypatch):
    fixture_cache(tmp_path,monkeypatch)
    path=tmp_path/'manifest.json'
    manifest=json.loads(path.read_text())
    manifest['pages'].pop()
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='page coverage'):
        c.load_grid(tmp_path)
    manifest['granularity_seconds']=3600
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='scope mismatch'):
        c.load_grid(tmp_path)


def test_sample_actual_semantics_report(tmp_path,monkeypatch):
    def page(cache,asset,start,end):
        rows=[row(t) for t in range(end,start-1,-300)]
        return rows,dict(sha256='test',raw_file='raw/test.json')
    monkeypatch.setattr(c,'_page',page)
    report=c.fetch_sample(tmp_path)
    assert all(s['end_inclusive'] and s['order']=='descending' and s['retained_rows']==24 and not s['missing_opens'] for s in report['samples'])


def test_no_transport_retry_for_url_failure(tmp_path,monkeypatch):
    calls=[]
    def fail(*args,**kwargs):
        calls.append(1)
        raise c.urllib.error.URLError('DNS failure')
    monkeypatch.setattr(c.urllib.request,'urlopen',fail)
    monkeypatch.setattr(c.time,'sleep',lambda _:None)
    with pytest.raises(c.urllib.error.URLError):
        c._page(tmp_path,c.ASSET,0,300)
    assert len(calls)==1
    assert len(list((tmp_path/'raw').glob('failure_*.json')))==1
