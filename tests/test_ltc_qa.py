"""Independent LTC adversarial QA. Fixtures establish correctness, never skill."""
import copy
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from crypto_predictor.experiment_contracts import DEV_CUTOFF, FIT_CUTOFF
from crypto_predictor.pilot_contracts import PilotArrays, HORIZONS, TRAIN_CUTOFF, VALIDATION_CUTOFF
from crypto_predictor.ltc_pilot import (
    ASSETS, FIT_START, CACHE_END, _small, matched_arrays, matched_baselines,
    matched_metrics, evaluate_saved, audit_arrays,
)
from crypto_predictor.learned_train import prepare_data
from crypto_predictor.real_features import build_arrays


def fixture(hourly=False):
    times = np.arange(FIT_START+3600, CACHE_END+1, 3600 if hourly else 86400)
    rng = np.random.default_rng(818)
    features = rng.normal(size=(len(times), 1, 3, 2)).astype(np.float32)
    targets = rng.normal(0, .02, size=(len(times), 1, 3)).astype(np.float32)
    endpoints = times[:, None]+np.array(HORIZONS)[None]*3600
    return PilotArrays(times, times+60, features, np.zeros_like(features, bool),
                       targets, endpoints, endpoints+60,
                       np.broadcast_to((endpoints<CACHE_END)[:, None], targets.shape).copy(),
                       np.ones((len(times), 1), bool), np.full((len(times), 1), .003),
                       ASSETS, 'independent-synthetic-qa', {})


def test_exact_ltc_prices_missing_endpoint_and_future_candle_poison():
    opens = FIT_START+np.arange(600)*3600
    close = 100*np.exp(np.arange(600)*.0003 + np.sin(np.arange(600)/10)*.01)
    candles = np.stack((close*.99, close*1.01, close, close, np.ones(600)), axis=-1)[:, None]
    candles[180] = np.nan
    arrays = build_arrays(opens, candles, ASSETS)
    for j, horizon in enumerate(HORIZONS):
        np.testing.assert_allclose(arrays.targets[10, 0, j], np.log(close[10+horizon]/close[10]), rtol=1e-6)
        assert arrays.label_endpoints[10, j] == opens[10]+3600+horizon*3600
        assert arrays.label_available[10, j] == arrays.label_endpoints[10, j]+60
        assert not arrays.label_valid[180-horizon, 0, j]
    changed = candles.copy()
    changed[301:, :, :4] *= 50
    poisoned = build_arrays(opens, changed, ASSETS)
    np.testing.assert_array_equal(arrays.features[:301], poisoned.features[:301])
    np.testing.assert_array_equal(arrays.missingness[:301], poisoned.missingness[:301])


def test_every_partition_strictly_purges_endpoint_and_availability():
    arrays = fixture()
    for cutoff in (DEV_CUTOFF, FIT_CUTOFF, TRAIN_CUTOFF, VALIDATION_CUTOFF):
        row = np.flatnonzero(arrays.forecast_times < cutoff)[-4]
        arrays.label_available[row, 0] = cutoff
        arrays.label_endpoints[row, 1] = cutoff
    data = prepare_data(matched_arrays(arrays))
    for name, start, cutoff in [('fit', FIT_START, DEV_CUTOFF), ('dev', DEV_CUTOFF, FIT_CUTOFF),
                               ('calibration', FIT_CUTOFF, TRAIN_CUTOFF),
                               ('validation', TRAIN_CUTOFF, VALIDATION_CUTOFF)]:
        part = data['partitions'][name]
        indices = part['indices']
        assert ((data['times'][indices]>=start)&(data['times'][indices]<cutoff)).all()
        masks = part['valid'][indices, 0].numpy()
        assert (data['endpoints'][indices][masks]<cutoff).all()
        assert (data['available'][indices][masks]<cutoff).all()
        bad = np.flatnonzero(arrays.forecast_times < cutoff)[-4]
        assert not part['valid'][bad, 0, 0]
        assert not part['valid'][bad, 0, 1]


def test_fit_only_scalers_and_rms_with_independent_calculation():
    arrays = matched_arrays(fixture())
    data = prepare_data(arrays)
    indices = data['partitions']['fit']['indices']
    values = arrays.features[indices].astype(float)
    np.testing.assert_allclose(data['means'], values.mean(axis=0), rtol=1e-12)
    np.testing.assert_allclose(data['std'], values.std(axis=0), rtol=1e-12)
    for h in range(3):
        mask = data['partitions']['fit']['valid'][indices, 0, h].numpy()
        expected = np.sqrt(np.mean(arrays.targets[indices, 0, h][mask].astype(float)**2))
        assert data['scales'][h] == pytest.approx(expected, rel=1e-6)
    later = arrays.forecast_times >= DEV_CUTOFF
    arrays.features[later] = 1e6
    arrays.targets[later] = -1e6
    changed = prepare_data(arrays)
    for key in ('means', 'std', 'scales'):
        np.testing.assert_array_equal(data[key], changed[key])


def test_holdout_outcomes_cannot_change_audit():
    arrays = fixture(hourly=True)
    expected = audit_arrays(arrays)
    holdout = arrays.forecast_times >= VALIDATION_CUTOFF
    arrays.targets[holdout] = np.nan
    arrays.label_valid[holdout] = False
    arrays.label_available[holdout] = 0
    arrays.label_endpoints[holdout] = 0
    assert audit_arrays(arrays) == expected
    assert expected['partitions']['holdout_availability_only']['matured_labels'] is None


def test_small_fit_and_calibration_ignore_validation_and_holdout_outcomes(tmp_path):
    import torch
    arrays = matched_arrays(fixture())
    changed = copy.deepcopy(arrays)
    future = changed.forecast_times >= VALIDATION_CUTOFF
    changed.features[future] = 1e20
    changed.targets[future] = np.nan
    validation = (changed.forecast_times >= TRAIN_CUTOFF) & ~future
    changed.targets[validation] += 100
    first, second = tmp_path/'first', tmp_path/'second'
    first.mkdir(); second.mkdir()
    with patch('crypto_predictor.learned_train.EPOCH_CAP', 1):
        rows, report = _small(prepare_data(arrays), first)
        poisoned_rows, poisoned_report = _small(prepare_data(changed), second)
    fields = ('asset','forecast_timestamp','horizon','center','lower','upper','mode')
    assert [[r[k] for k in fields] for r in rows] == [[r[k] for k in fields] for r in poisoned_rows]
    assert report['history'] == poisoned_report['history']
    assert report['calibration_adjustments'] == poisoned_report['calibration_adjustments']
    assert all(x > 0 for x in report['encoder_first_gradient_norms'].values())
    state = torch.load(first/'checkpoint.pt', weights_only=False)
    other = torch.load(second/'checkpoint.pt', weights_only=False)
    assert all(torch.equal(value, other['model'][key]) for key,value in state['model'].items())
    baseline = matched_baselines(arrays)['predictions']
    (first/'baseline-predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in baseline))
    (first/'small-predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    result = evaluate_saved(first, first/'evaluation.json')
    assert len(result['prediction_sha256']) == 2
    assert result['bootstrap']['block_hours'] == 336
    assert result['bootstrap']['draws'] == 1000
    assert result['bootstrap']['seed'] == 2026
    assert result['bootstrap']['missing_calendar_hours'] > 0
    # Independent scalar formulas, separate from production event_scores.
    for model in {r['model_id'] for r in rows+baseline}:
        for horizon in HORIZONS:
            chosen = [r for r in rows+baseline if r['model_id']==model and r['horizon']==horizon]
            y,c,l,u = np.array([[r[k] for k in ('target','center','lower','upper')] for r in chosen]).T
            expected = dict(mae=np.abs(y-c).mean(), width=(u-l).mean(),
                            coverage=((y>=l)&(y<=u)).mean(),
                            interval_score=(u-l+10*np.where(y<l,l-y,0)+10*np.where(y>u,y-u,0)).mean())
            losses = []
            for q,p in ((.1,l),(.5,c),(.9,u)):
                losses.append(np.where(y>=p,q*(y-p),(1-q)*(p-y)).mean())
                expected[f'pinball_{q}'] = losses[-1]
            expected['quantile_loss'] = sum(losses)/3
            actual = result['metrics'][model][str(horizon)]
            for key,value in expected.items():
                assert actual[key] == pytest.approx(value, rel=1e-12, abs=1e-14)


@pytest.mark.parametrize('field,value', [('asset','BTC-USD'), ('label_available',VALIDATION_CUTOFF),
                                        ('forecast_timestamp',VALIDATION_CUTOFF), ('fit_cutoff',FIT_CUTOFF)])
def test_saved_record_invalid_identity_or_chronology_rejected(field,value):
    records = matched_baselines(matched_arrays(fixture()))['predictions']
    records[0][field] = value
    with pytest.raises(ValueError, match='Invalid matched'):
        matched_metrics(records)
