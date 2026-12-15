import copy
import json
import math

import numpy as np
import pytest

from crypto_predictor.highres_contracts import HighResGrid,HORIZONS
from crypto_predictor import ltc_target_comparison as tc


def fixture():
    t = tc.VALIDATION_BEGIN
    opens = np.arange(t-3600,t+240*3600,3600,dtype=np.int64)
    five = np.arange(opens[0],opens[-1]+3600,300,dtype=np.int64)
    close = np.exp(4+np.arange(len(five))*1e-5)
    candles = np.column_stack((close*.99,close*1.01,close,close,np.ones(len(close))))
    grid = HighResGrid(five,candles,'five-source',{'statistics':{'missing_buckets':0}})
    price = close[11::12].copy()
    price[3] *= 1.0015
    hourly = np.column_stack((price*.99,price*1.01,price,price,np.ones(len(price))))[:,None,:]
    times = np.array([t,t+3600],dtype=np.int64)
    b = np.searchsorted(five+300,times)
    targets = np.stack([np.log(close[b+h*12])-np.log(close[b]) for h in HORIZONS],axis=1)
    store = dict(origins=times,targets=targets,validlabels=np.ones_like(targets,dtype=bool),
        label_endpoints=times[:,None]+np.array(HORIZONS)[None,:]*3600,
        metadata=dict(data_version='five-source',data_hash='data',layout_hash='layout',preprocessing_hash='pre'))
    manifest = dict(data_version='hourly-source',statistics={'missing_hours':0})
    report = tc._audit_loaded(opens,hourly,manifest,grid,store)
    return opens,hourly,manifest,grid,store,report


def prediction_files(tmp_path,models=('zero_return','ridge','gaussian')):
    opens,hourly,manifest,grid,store,report = fixture()
    records = []
    for model in models:
        for t in store['origins']:
            index = int(np.searchsorted(opens+3600,t))
            for h in HORIZONS:
                target = float(np.float32(np.log(hourly[index+h,0,3]/hourly[index,0,3])))
                rec = dict(asset='LTC-USD',horizon=h,origin_timestamp=int(t),forecast_timestamp=int(t+60),
                    label_endpoint=int(t+h*3600),label_available=int(t+h*3600+60),label_valid=True,
                    center=0. if model == 'zero_return' else .005, lower=-.01,upper=.02,target=target,
                    model_id=model,dataset_id='hourly-source',split_id='validation-2025H1',mode='raw')
                if model == 'gaussian':
                    rec['sigma'] = .01
                records.append(rec)
    path = tmp_path/'predictions.jsonl'
    path.write_text(''.join(json.dumps(r)+'\n' for r in records))
    return path,records,store,report


def test_audit_separates_source_closes_and_rounding():
    *_,report = fixture()
    assert report['status'] == 'PASS'
    assert report['common_origins'] == 2
    assert report['by_horizon']['3']['raw_source_max_abs_delta'] > .001
    assert report['by_horizon']['3']['legacy_float32_rounding_max_abs'] < 1e-8
    assert report['by_horizon']['3']['stored_canonical_max_abs_error'] == 0
    case = report['bounded_cases'][0]
    for endpoint in case['prices'].values():
        assert endpoint['hourly_open']+3600 == endpoint['close_time']
        assert endpoint['five_open']+300 == endpoint['close_time']
        assert endpoint['five_available_in_hour'] == endpoint['five_candles_in_hour'] == 12


@pytest.mark.parametrize('change',('target','missing','timestamp'))
def test_audit_blocks_local_defects(change):
    opens,hourly,manifest,grid,store,_ = fixture()
    if change == 'target':
        store['targets'][0,0] += .001
    elif change == 'missing':
        hourly[3,0,3] = np.nan
    else:
        store['origins'] += 300
    with pytest.raises(ValueError):
        tc._audit_loaded(opens,hourly,manifest,grid,store)


def test_canonical_preserves_forecasts_and_original_provenance(tmp_path):
    path,original,store,report = prediction_files(tmp_path)
    before = path.read_bytes()
    records = tc.canonical_records([path],store,report)
    assert path.read_bytes() == before
    assert len(records) == len(original)
    for old,new in zip(original,records):
        for field in ('center','lower','upper','forecast_timestamp','label_endpoint','label_available'):
            assert old[field] == new[field]
        assert new['original_target'] == old['target']
        assert new['original_dataset_id'] == 'hourly-source'
        assert new['target_dataset_id'] == 'five-source'
        assert new['comparison_provenance']['original_sha256'] == tc._hash(path)
        if 'sigma' in old:
            assert old['sigma'] == new['sigma']
    assert any(r['original_target'] != r['target'] for r in records)
    assert all(r.get('zero_baseline_recomputed_on_canonical_target') for r in records if r['model_id'] == 'zero_return')


@pytest.mark.parametrize('change',('old_target','duplicate','population','holdout','availability','identity','audit_fail'))
def test_canonical_rejects_invalid_sources_or_records(tmp_path,change):
    path,rows,store,report = prediction_files(tmp_path)
    if change == 'old_target':
        rows[0]['target'] += .01
    elif change == 'duplicate':
        rows.append(rows[0])
    elif change == 'population':
        rows.pop()
    elif change == 'holdout':
        rows[0]['origin_timestamp'] = tc.VALIDATION_END
    elif change == 'availability':
        rows[0]['forecast_timestamp'] += 1
    elif change == 'identity':
        report['canonical_data_hash'] = 'different'
    else:
        report['status'] = 'FAIL'
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with pytest.raises(ValueError):
        tc.canonical_records([path],store,report)


def test_metrics_gaussian_only_explicit_and_separate_truth(tmp_path):
    path,_,store,report = prediction_files(tmp_path)
    rows = tc.canonical_records([path],store,report)
    result = tc.metrics(rows)
    for model in ('zero_return','ridge','gaussian'):
        entry = result['by_model'][model]['3']
        assert entry['canonical_truth']['n'] == 2
        assert 'original_truth' in entry
        assert ('gaussian_nll' in entry['canonical_truth']) == (model == 'gaussian')
        assert entry['canonical_truth']['mae'] != entry['original_truth']['mae']
    one = next(r for r in rows if r['model_id'] == 'gaussian')
    losses = tc._losses(one,one['target'])
    expected = .5*math.log(2*math.pi)+math.log(one['sigma'])+.5*((one['center']-one['target'])/one['sigma'])**2
    assert losses['gaussian_nll'] == pytest.approx(expected)
    assert tc._losses(dict(center=0,lower=-1,upper=1),2)['interval_score'] == 12


def test_metrics_rejects_mixed_truth_and_floor_only_explicit_raw(tmp_path):
    path,_,store,report = prediction_files(tmp_path)
    rows = tc.canonical_records([path],store,report)
    for row in rows:
        if row['model_id'] == 'gaussian':
            row['variance_floor_saturated'] = True
    assert tc.metrics(rows)['by_model']['gaussian']['3']['raw_variance_floor_saturation_fraction'] == 1
    changed = copy.deepcopy(rows)
    changed[0]['target'] += .01
    with pytest.raises(ValueError,match='identical canonical'):
        tc.metrics(changed)


def test_paired_bootstrap_seeded_identical_models_have_zero_delta(tmp_path):
    path,_,store,report = prediction_files(tmp_path,models=('ridge',))
    rows = tc.canonical_records([path],store,report)
    clone = copy.deepcopy(rows)
    for row in clone:
        row['model_id'] = 'ridge-clone'
    joined = rows+clone
    result = tc.paired_block_differences(joined,repetitions=20)
    assert result == tc.paired_block_differences(joined,repetitions=20)
    for pair in result['paired'].values():
        assert 'gaussian_nll' not in pair
        for metric in pair.values():
            assert metric['estimate'] == 0 and metric['ci95'] == [0,0]
    assert tc.paired_block_differences(joined,block_hours=168,repetitions=20)['block_hours'] == 168
    with pytest.raises(ValueError):
        tc.paired_block_differences(joined,block_hours=24)


@pytest.mark.parametrize('field',('origin_timestamp','forecast_timestamp','label_endpoint','label_available','horizon'))
@pytest.mark.parametrize('kind',('fractional_float','integral_float','boolean'))
def test_timestamp_and_horizon_types_rejected_before_cast(tmp_path,field,kind):
    _,rows,_,_ = prediction_files(tmp_path,models=('ridge',))
    row = rows[0]
    value = row[field]
    row[field] = float(value)+.5 if kind == 'fractional_float' else float(value) if kind == 'integral_float' else True
    with pytest.raises(ValueError,match='nonboolean integer'):
        tc._valid_record(row)


def test_off_grid_integer_origin_and_boolean_horizon_rejected(tmp_path):
    _,rows,_,_ = prediction_files(tmp_path,models=('ridge',))
    row = rows[0]
    for field in ('origin_timestamp','forecast_timestamp','label_endpoint','label_available'):
        row[field] += 1
    with pytest.raises(ValueError,match='timestamp/availability'):
        tc._valid_record(row)


def test_numpy_integer_fields_valid_without_changing_key(tmp_path):
    _,rows,_,_ = prediction_files(tmp_path,models=('ridge',))
    row = rows[0]
    expected = tc._valid_record(row)
    for field in ('origin_timestamp','forecast_timestamp','label_endpoint','label_available','horizon'):
        row[field] = np.int64(row[field])
    assert tc._valid_record(row) == expected


def test_complete_12528_cell_population_fractional_timestamp_bypass(tmp_path):
    _,examples,store,report = prediction_files(tmp_path,models=('ridge',))
    times = np.arange(tc.VALIDATION_BEGIN,tc.VALIDATION_BEGIN+4176*3600,3600,dtype=np.int64)
    store['origins'] = times
    store['targets'] = np.zeros((4176,3))
    store['validlabels'] = np.ones((4176,3),dtype=bool)
    store['label_endpoints'] = times[:,None]+np.array(HORIZONS)[None,:]*3600
    report['common_origin_timestamps'] = times.tolist()
    report['common_origins'] = len(times)
    report['legacy_targets_float32_sha256'] = tc._target_hash(store['targets'])
    records = []
    for t in times:
        for h in HORIZONS:
            row = copy.deepcopy(examples[0])
            row.update(origin_timestamp=int(t),forecast_timestamp=int(t+60),horizon=h,
                label_endpoint=int(t+h*3600),label_available=int(t+h*3600+60),target=0.)
            records.append(row)
    assert len(records) == 12528
    path = tmp_path/'full-population.jsonl'
    path.write_text(''.join(json.dumps(r)+'\n' for r in records))
    assert len(tc.canonical_records([path],store,report)) == 12528
    # Previous code accepted this cell after int() hid the fractional origin.
    for field in ('origin_timestamp','forecast_timestamp','label_endpoint','label_available'):
        records[9][field] += .5
    path.write_text(''.join(json.dumps(r)+'\n' for r in records))
    with pytest.raises(ValueError,match='nonboolean integer'):
        tc.canonical_records([path],store,report)
