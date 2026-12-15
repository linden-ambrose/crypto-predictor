"""Parameterized synthetic correctness tests; no performance claims."""
import json
import numpy as np
import pytest
from crypto_predictor import multiasset_contracts as C
from crypto_predictor.highres_contracts import HighResGrid
from crypto_predictor.highres_features import FeatureBuilder, flatten_inputs
from crypto_predictor.multiasset_store import (build_asset_store,load_asset_store,load_batch,
    balanced_epoch,evaluation_batches,estimate_resources,_labels,_candidates)

@pytest.fixture
def scope(monkeypatch):
    start = C.START
    parts = (('fit',start,start+200*3600),('dev',start+200*3600,start+224*3600),
             ('calibration',start+224*3600,start+248*3600),('validation',start+248*3600,start+280*3600))
    monkeypatch.setattr(C,'PARTITIONS',parts)
    monkeypatch.setattr(C,'VALIDATION_END',parts[-1][2])
    monkeypatch.setattr(C,'SOURCE_END',parts[-1][2])
    return start


def grid(start,product='LTC-USD',slope=.00001):
    opens = np.arange(start-1440*3600-300,start+280*3600,300,dtype=np.int64)
    x = np.arange(len(opens))
    close = np.exp(4+slope*x+1e-4*np.sin(x/17))
    candles = np.column_stack((close*.999,close*1.001,close,close,100+x%23))
    return HighResGrid(opens,candles,'fixture-v1',dict(product_id=product,asset=product,
        venue=C.VENUE,verified=True,first_verified_open=int(opens[0]),
        provenance={'manifest_sha256':'fixture-only'}))


def test_resource_estimates():
    estimate = estimate_resources(100,20,2)
    assert estimate['estimated_disk_bytes'] > 20*44000
    assert estimate['estimated_peak_ram_bytes'] == 100*320+2*880*10*160
    with pytest.raises(ValueError): estimate_resources(1,2,0)

@pytest.mark.parametrize('product',['LTC-USD','BTC-USD'])
def test_formula_scaler_labels_flags(scope,tmp_path,product):
    g = grid(scope,product)
    store = build_asset_store(g,tmp_path/product,product,chunk_size=17)
    builder = FeatureBuilder(g)
    indices, _ = _candidates(builder)
    raw, masks = builder.features(indices)
    fit = (store['partitions']==0) & store['validlabels'].any(axis=1)
    expected_mean = np.sum(np.where(masks[fit],0,raw[fit]),axis=0)/np.maximum((~masks[fit]).sum(axis=0),1)
    np.testing.assert_allclose(store['mean'],expected_mean,rtol=1e-9,atol=1e-12)
    # Independent cumulative return formula for newest bucket.
    ix = indices[0]
    expected_return = np.log(g.candles[ix,3])-np.log(g.candles[ix-1,3])
    assert raw[0,-1,4] == pytest.approx(expected_return)
    assert raw[0,-1,5] == pytest.approx(abs(expected_return),abs=1e-10)
    for h,horizon in enumerate(C.HORIZONS):
        rows = np.flatnonzero(store['validlabels'][:,h])
        future = indices[rows]+horizon*12
        expected = np.log(g.candles[future,3])-np.log(g.candles[indices[rows],3])
        np.testing.assert_allclose(store['targets'][rows,h],expected)
        for p,(_,_,cutoff) in enumerate(C.PARTITIONS):
            assert np.all(store['label_available_at'][rows[store['partitions'][rows]==p],h] < cutoff)
    valid = store['validlabels'][fit]
    expected_scales = np.maximum(np.sqrt((store['targets'][fit]**2*valid).sum(axis=0)/valid.sum(axis=0)),1e-4)
    np.testing.assert_allclose(store['target_scales'],expected_scales)
    batch = load_batch(store,[0,1],flatten=True)
    assert batch['inputs'].shape == (2,17600)
    assert store['missingness'].dtype == np.bool_
    np.testing.assert_array_equal(batch['inputs'].reshape(2,880,20)[...,:10],batch['features'])
    np.testing.assert_array_equal(batch['inputs'].reshape(2,880,20)[...,10:],batch['missingness'])
    assert set(C.SAMPLE_FIELDS) <= set(batch)
    assert np.max(store['origins']) < C.VALIDATION_END


def test_gap_and_exact_missing_endpoint(scope):
    g = grid(scope)
    i = 17280
    g.candles[i+1,:] = np.nan
    builder = FeatureBuilder(g)
    assert np.isnan(builder.returns[i+1]) and np.isnan(builder.returns[i+2])
    # A future endpoint cannot borrow the previous close.
    g.candles[i+3*12,:] = np.nan
    builder = FeatureBuilder(g)
    labels = _labels(g,builder,np.array([i]))
    assert not labels['validlabels'][0,0]
    assert labels['targets'][0,0] == 0


def test_missing_predecessor_and_later_listing(scope):
    g = grid(scope)
    builder = FeatureBuilder(g)
    ix,_ = _candidates(builder)
    assert builder.closes[ix[0]] == scope
    # Removing the predecessor grid row postpones first admissible origin.
    g.open_seconds = g.open_seconds[1:]
    g.candles = g.candles[1:]
    g.metadata['first_verified_open'] = int(g.open_seconds[0])
    ix,_ = _candidates(FeatureBuilder(g))
    assert g.open_seconds[ix[0]]+300 == scope+3600
    g.metadata['first_verified_open'] = int(g.open_seconds[1])
    with pytest.raises(ValueError,match='prelisting'):
        build_asset_store(g,'/tmp/never-written-multiasset-fixture','LTC-USD')


def test_fit_only_and_future_invariance(scope,tmp_path):
    original = grid(scope)
    changed = grid(scope)
    future = changed.open_seconds+300 >= scope+200*3600
    changed.candles[future,:4] *= 10
    a = build_asset_store(original,tmp_path/'a','LTC-USD')
    b = build_asset_store(changed,tmp_path/'b','LTC-USD')
    for key in ('mean','std','fit_counts','target_scales'):
        np.testing.assert_array_equal(a[key],b[key])
    past = a['origins'] < scope+200*3600
    np.testing.assert_array_equal(a['features'][past],b['features'][past])

@pytest.mark.parametrize('bad',['product_id','venue','verified','provenance'])
def test_registry_rejects(scope,tmp_path,bad):
    g = grid(scope)
    g.metadata[bad] = None
    with pytest.raises(ValueError,match='registry'):
        build_asset_store(g,tmp_path/bad,'LTC-USD')

@pytest.mark.parametrize('target',['manifest','payload','identity'])
def test_tamper(scope,tmp_path,target):
    output = tmp_path/'store'
    build_asset_store(grid(scope),output,'LTC-USD')
    if target == 'payload':
        array = np.load(output/'features.npy',mmap_mode='r+')
        array[0,0,0] += 1
        array.flush()
    else:
        meta = json.loads((output/'metadata.json').read_text())
        if target == 'manifest': meta['data_version'] = 'tampered'
        else: meta['identity']['product_id'] = 'BTC-USD'
        (output/'metadata.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError,match='integrity'):
        load_asset_store(output)


def test_insufficient_fit_explicit(scope,tmp_path):
    g = grid(scope)
    # Later history has no usable fit origin; no invented fit fallback.
    start = np.searchsorted(g.open_seconds,scope+200*3600)
    g.open_seconds,g.candles = g.open_seconds[start:],g.candles[start:]
    g.metadata['first_verified_open'] = int(g.open_seconds[0])
    store = build_asset_store(g,tmp_path/'insufficient','LTC-USD')
    assert store['metadata']['status'] == 'insufficient_fit_or_horizon_labels'
    with pytest.raises(ValueError,match='Incomplete'):
        load_asset_store(tmp_path/'insufficient')


def test_sampler_and_evaluation_once(scope,tmp_path):
    stores = {p:build_asset_store(grid(scope,p,slope=s),tmp_path/p,p)
              for p,s in [('LTC-USD',.00001),('BTC-USD',.00002)]}
    def sequence(epoch):
        return [(row['product_id'],int(row['origin'][0])) for batch in balanced_epoch(stores,17,7,epoch) for row in batch]
    expected=[]
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([7,0])))
    assets=sorted(stores)
    for _ in range(2*max(len(s['partitionindices']['fit']) for s in stores.values())):
        asset=assets[int(rng.integers(2))]
        rows=stores[asset]['partitionindices']['fit']
        row=rows[int(rng.integers(len(rows)))]
        expected.append((asset,int(stores[asset]['origins'][row])))
    assert not np.array_equal(stores['LTC-USD']['mean'],stores['BTC-USD']['mean'])
    for batch in balanced_epoch(stores,17):
        for sample in batch:
            source=stores[sample['product_id']]
            row=np.searchsorted(source['origins'],sample['origin'][0])
            np.testing.assert_array_equal(sample['features'][0],source['features'][row])
    with pytest.raises(ValueError,match='registry'):
        list(balanced_epoch({'ETH-USD':stores['LTC-USD']}))
    assert sequence(0)==expected
    assert sequence(0)==sequence(0) and sequence(0)!=sequence(1)
    assert len(set(sequence(0))) < len(sequence(0))  # actual replacement
    batches=list(evaluation_batches(stores,'dev',7))
    for asset,store in stores.items():
        seen=np.concatenate([b['origin'] for b in batches if b['product_id']==asset])
        np.testing.assert_array_equal(seen,store['origins'][store['partitionindices']['dev']])


def test_leading_empty_prelisting_cannot_count_as_history(scope,tmp_path):
    g = grid(scope)
    # A leading three-day empty grid cannot be counted toward sixty days.
    g.candles[:864,:] = np.nan
    g.metadata['first_verified_open'] = int(g.open_seconds[864])
    ix,counts = _candidates(FeatureBuilder(g))
    assert g.open_seconds[ix[0]]+300 == scope+72*3600
    assert counts['fit']['incomplete_grid'] == 72


def test_missing_flags_excluded_from_moments(scope,tmp_path):
    g = grid(scope)
    position = np.searchsorted(g.open_seconds,scope-600)
    g.candles[position,:] = np.nan
    store=build_asset_store(g,tmp_path/'gapped','LTC-USD',chunk_size=19)
    indices,_=_candidates(FeatureBuilder(g))
    raw,mask=FeatureBuilder(g).features(indices)
    fit=(store['partitions']==0)&store['validlabels'].any(axis=1)
    expected_count=(~mask[fit]).sum(axis=0)
    np.testing.assert_array_equal(store['fit_counts'],expected_count)
    assert mask.any()
    np.testing.assert_array_equal(store['features'][store['missingness']],0)
    for h in range(3):
        fitvalid=np.flatnonzero((store['partitions']==0)&store['validlabels'][:,h])
        assert store['label_available_at'][fitvalid[-1],h] < C.PARTITIONS[0][2]
        assert store['label_endpoints'][fitvalid[-1],h] <= C.PARTITIONS[0][2]-3600


@pytest.mark.parametrize('column',[0,120,304,400,592,879])
def test_independent_ten_feature_formulas(scope,column):
    from crypto_predictor.highres_contracts import LEFT,RIGHT
    g=grid(scope)
    origin_index=17280
    # One interior missing candle also invalidates its following return.
    g.candles[origin_index-500,:]=np.nan
    values,masks=FeatureBuilder(g).features([origin_index])
    a=origin_index+int(LEFT[column]//300)+1
    b=origin_index+int(RIGHT[column]//300)+1
    close=g.candles[:,3]
    returns=[]
    for i in range(a,b):
        if np.isfinite(close[i]) and close[i]>0 and np.isfinite(close[i-1]) and close[i-1]>0:
            returns.append(np.log(close[i])-np.log(close[i-1]))
    candles=g.candles[a:b]
    good=np.isfinite(candles[:,3])&(candles[:,3]>0)
    vg=good&np.isfinite(candles[:,4])&(candles[:,4]>=0)
    rg=good&np.isfinite(candles[:,0])&np.isfinite(candles[:,1])&(candles[:,0]>0)&(candles[:,1]>=candles[:,0])
    expected=[returns[0],returns[-1],min(returns),max(returns),sum(returns),
              np.sqrt(sum(r*r for r in returns)),np.mean(np.log1p(candles[vg,4])),
              len(returns)/(b-a),(b-a)/12,np.mean((candles[rg,1]-candles[rg,0])/candles[rg,3])]
    np.testing.assert_allclose(values[0,column],expected,rtol=1e-8,atol=1e-10)
    assert not masks[0,column].any()


def test_coverage_and_current_close_gates(scope):
    g=grid(scope)
    g.candles[2000:2900,:]=np.nan
    ix,counts=_candidates(FeatureBuilder(g))
    assert counts['fit']['return_coverage_below_threshold'] > 0
    assert not np.any(g.open_seconds[ix]+300==scope)
    g=grid(scope)
    g.candles[17280,:]=np.nan
    ix,counts=_candidates(FeatureBuilder(g))
    assert counts['fit']['current_close_missing'] == 1
    assert not np.any(g.open_seconds[ix]+300==scope)


def test_insufficient_long_horizon_is_explicit(scope,tmp_path,monkeypatch):
    parts=list(C.PARTITIONS)
    parts[0]=('fit',scope,scope+100*3600)
    parts[1]=('dev',scope+100*3600,parts[1][2])
    monkeypatch.setattr(C,'PARTITIONS',tuple(parts))
    store=build_asset_store(grid(scope),tmp_path/'short-fit','LTC-USD')
    assert store['metadata']['status']=='insufficient_fit_or_horizon_labels'
    assert store['metadata']['target_counts'][0]>0
    assert store['metadata']['target_counts'][2]==0
