import json
import numpy as np
import pytest

from crypto_predictor.highres_contracts import LEFT, RIGHT, START, SOURCE_START
from crypto_predictor import highres_features as hf


def fixture(hours=48):
    opens = np.arange(SOURCE_START, START + hours*3600, 300, dtype=np.int64)
    close = np.exp(np.arange(len(opens))*1e-5 + 4)
    candles = np.column_stack((close*.99, close*1.01, close, close, np.full(len(opens), 3.)))
    return hf.FixtureHighResGrid(opens, candles, 'synthetic-test', {'synthetic': True})


def origin(builder, timestamp=START):
    return int((timestamp-builder.closes[0])//300)


def test_exact_tiling_and_formulas():
    builder = hf.FeatureBuilder(fixture())
    values, masks = builder.features([origin(builder)])
    widths = (RIGHT-LEFT)//300
    assert len(widths) == 880 and widths.sum() == 17280
    assert np.array_equal(RIGHT[:-1], LEFT[1:])
    assert not masks.any()
    np.testing.assert_allclose(values[0,:,0:4], 1e-5, atol=1e-14)
    np.testing.assert_allclose(values[0,:,4], widths*1e-5, atol=1e-13)
    np.testing.assert_allclose(values[0,:,5], np.sqrt(widths)*1e-5, atol=1e-13)
    np.testing.assert_allclose(values[0,:,6], np.log(4), atol=1e-10)
    np.testing.assert_allclose(values[0,:,7], 1)
    np.testing.assert_allclose(values[0,:,8], widths/12)
    np.testing.assert_allclose(values[0,:,9], .02, atol=1e-12)


def test_gaps_never_bridge_and_structural_fields_remain_available():
    grid = fixture()
    t_index = origin(hf.FeatureBuilder(grid))
    grid.candles[t_index-2] = np.nan
    builder = hf.FeatureBuilder(grid)
    assert np.isnan(builder.returns[t_index-2:t_index]).all()
    values, mask = builder.features([t_index])
    assert mask[0,-3,:6].all() and mask[0,-2,:6].all()
    assert mask[0,-3,6] and mask[0,-3,9]
    assert not mask[0,-3,7:9].any()
    assert values[0,-3,7] == 0 and values[0,-3,8] == 1/12
    assert values[0,-2,6] == pytest.approx(np.log(4))


def test_causality_and_first_last_available():
    grid = fixture()
    builder = hf.FeatureBuilder(grid)
    i = origin(builder)
    # Oldest E bucket: first and final observations absent, use interior returns.
    first = i + LEFT[0]//300 + 1
    end = i + RIGHT[0]//300 + 1
    grid.candles[first,3] = np.nan
    grid.candles[end-1,3] = np.nan
    baseline = hf.FeatureBuilder(grid).features([i])
    grid.candles[i+1:,3] *= 999
    changed = hf.FeatureBuilder(grid).features([i])
    np.testing.assert_array_equal(baseline[0], changed[0])
    np.testing.assert_array_equal(baseline[1], changed[1])
    assert baseline[0][0,0,0] == pytest.approx(1e-5)
    assert baseline[0][0,0,1] == pytest.approx(1e-5)
    assert baseline[0][0,0,4] == pytest.approx((72-3)*1e-5)


def test_origin_gates_current_close_coverage_and_predecessor():
    grid = fixture(hours=3)
    builder = hf.FeatureBuilder(grid)
    indices, exclusions = builder.origin_indices()
    assert builder.closes[indices[0]] == START
    assert exclusions['eligible_origins'] == 4 # source final close at 03:00
    short = hf.FixtureHighResGrid(grid.open_seconds[1:],grid.candles[1:],'short',{})
    assert hf.FeatureBuilder(short).origin_indices()[1]['incomplete_grid'] > exclusions['incomplete_grid']
    grid.candles[-1] = np.nan
    assert hf.FeatureBuilder(grid).origin_indices()[1]['current_close_missing'] == 1
    grid.candles[:1000] = np.nan
    assert hf.FeatureBuilder(grid).origin_indices()[1]['return_coverage_below_threshold'] == 4


def test_store_fit_only_missing_zero_and_strict_labels(tmp_path, monkeypatch):
    monkeypatch.setattr(hf,'PARTITIONS',(('fit',START,START+24*3600),('dev',START+24*3600,START+48*3600)))
    grid = fixture(hours=72)
    i = origin(hf.FeatureBuilder(grid))
    grid.candles[i-2] = np.nan
    store = hf.build_store(grid,tmp_path/'a',chunk_size=7)
    assert isinstance(store['features'], np.memmap)
    assert store['features'].shape[1:] == (880,10)
    assert np.all(store['features'][store['missingness']] == 0)
    assert np.all(store['forecasts']-store['origins'] == 60)
    assert not store['validlabels'][store['partitions'] == -1].any()
    assert not store['targets'][store['partitions'] == -1].any()
    at21 = np.flatnonzero(store['origins'] == START+21*3600)[0]
    assert not store['validlabels'][at21,0] # endpoint equals partition end
    assert store['validlabels'][at21-1,0]
    # Change only closes strictly after the last fit origin.
    cutoff = START+23*3600
    grid.candles[grid.open_seconds+300 > cutoff,3] *= 2
    second = hf.build_store(grid,tmp_path/'b',chunk_size=13)
    np.testing.assert_allclose(store['mean'],second['mean'],atol=1e-14)
    np.testing.assert_allclose(store['std'],second['std'],atol=1e-14)
    assert store['metadata']['preprocessing_hash'] == second['metadata']['preprocessing_hash']
    assert store['metadata']['data_hash'] != second['metadata']['data_hash']
    assert not store['missingness'][...,7:9].any()
    with pytest.raises(FileExistsError):
        hf.build_store(grid,tmp_path/'a')


def test_flatten_bucket_major():
    x = np.arange(2*880*10,dtype=np.float32).reshape(2,880,10)
    m = (x%2 == 0)
    flat = hf.flatten_inputs(x,m)
    assert flat.shape == (2,17600)
    np.testing.assert_array_equal(flat[0,:10],x[0,0])
    np.testing.assert_array_equal(flat[0,10:20],m[0,0])
    with pytest.raises(ValueError):
        hf.flatten_inputs(x,m[:1])


def test_all_buckets_match_direct_gap_aware_oracle():
    grid = fixture(hours=1)
    rng = np.random.default_rng(19)
    close = np.exp(4 + np.cumsum(rng.normal(0,.001,len(grid.open_seconds))))
    grid.candles[:,3] = close
    grid.candles[:,0] = close*.99
    grid.candles[:,1] = close*1.01
    grid.candles[:,4] = rng.uniform(0,100,len(close))
    grid.candles[rng.random(len(close)) < .02] = np.nan
    builder = hf.FeatureBuilder(grid)
    i = origin(builder)
    values, masks = builder.features([i])
    for bucket,(left,right) in enumerate(zip(LEFT,RIGHT)):
        a,b = i+left//300+1,i+right//300+1
        previous = grid.candles[a-1:b-1,3]
        current = grid.candles[a:b,3]
        valid = np.isfinite(previous) & np.isfinite(current)
        returns = np.log(current[valid]) - np.log(previous[valid])
        expected = np.zeros(10)
        if len(returns):
            expected[:6] = (returns[0],returns[-1],returns.min(),returns.max(),returns.sum(),np.sqrt(np.square(returns).sum()))
        available = np.isfinite(current)
        if available.any():
            expected[6] = np.log1p(grid.candles[a:b,4][available]).mean()
            expected[9] = ((grid.candles[a:b,1][available]-grid.candles[a:b,0][available])/current[available]).mean()
        expected[7] = len(returns)/(b-a)
        expected[8] = (b-a)/12
        np.testing.assert_allclose(values[0,bucket],expected,atol=1e-10)
        np.testing.assert_array_equal(masks[0,bucket,:6],not len(returns))


@pytest.mark.parametrize('name',tuple(hf._array_contract(1)))
def test_load_rejects_tampered_payload(tmp_path,name):
    hf.build_store(fixture(hours=1),tmp_path/'store')
    path = tmp_path/'store'/(name+'.npy')
    array = np.load(path,mmap_mode='r+')
    if array.dtype == bool:
        array.flat[0] = not array.flat[0]
    else:
        array.flat[0] += 1
    array.flush()
    del array
    with pytest.raises(ValueError,match='Payload integrity failure'):
        hf.load_store(tmp_path/'store')


@pytest.mark.parametrize('change',('layout','preprocessing_hash','shape','missing_manifest'))
def test_load_rejects_corrupt_metadata(tmp_path,change):
    hf.build_store(fixture(hours=1),tmp_path/'store')
    path = tmp_path/'store'/'metadata.json'
    metadata = json.loads(path.read_text())
    if change == 'layout':
        metadata['layout']['feature_order'][0] = 'changed'
    elif change == 'preprocessing_hash':
        metadata['preprocessing_hash'] = '0'*64
    elif change == 'shape':
        metadata['shape'] = [2,880,11]
    else:
        metadata['payloads'].pop('mean')
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError):
        hf.load_store(tmp_path/'store')


@pytest.mark.parametrize('change',('shape','dtype'))
def test_payload_contract_rejects_rehashed_wrong_array(tmp_path,change):
    hf.build_store(fixture(hours=1),tmp_path/'store')
    array_path = tmp_path/'store'/'mean.npy'
    array = np.zeros((880,9) if change == 'shape' else (880,10), dtype='float32' if change == 'dtype' else 'float64')
    np.save(array_path,array)
    metadata_path = tmp_path/'store'/'metadata.json'
    metadata = json.loads(metadata_path.read_text())
    metadata['payloads']['mean']['sha256'] = hf._hash_file(array_path)
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError,match='shape/dtype'):
        hf.load_store(tmp_path/'store')


def test_preprocessing_hash_rejects_rehashed_scaler(tmp_path):
    hf.build_store(fixture(hours=1),tmp_path/'store')
    path = tmp_path/'store'/'mean.npy'
    array = np.load(path,mmap_mode='r+')
    array[0,0] += 1
    array.flush()
    del array
    metadata_path = tmp_path/'store'/'metadata.json'
    metadata = json.loads(metadata_path.read_text())
    metadata['payloads']['mean']['sha256'] = hf._hash_file(path)
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError,match='Preprocessing integrity'):
        hf.load_store(tmp_path/'store')


def test_truncated_and_incomplete_stores_rejected(tmp_path,monkeypatch):
    hf.build_store(fixture(hours=1),tmp_path/'truncated')
    path = tmp_path/'truncated'/'features.npy'
    path.write_bytes(path.read_bytes()[:32])
    with pytest.raises(ValueError,match='integrity'):
        hf.load_store(tmp_path/'truncated')
    save = hf._save
    def interrupted_save(output,name,value):
        if name == 'std':
            raise OSError('simulated interrupted build')
        save(output,name,value)
    monkeypatch.setattr(hf,'_save',interrupted_save)
    with pytest.raises(OSError,match='interrupted'):
        hf.build_store(fixture(hours=1),tmp_path/'incomplete')
    assert not (tmp_path/'incomplete'/'metadata.json').exists()
    with pytest.raises(ValueError,match='Incomplete'):
        hf.load_store(tmp_path/'incomplete')
