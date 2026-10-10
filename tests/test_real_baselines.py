"""Independent chronological fitting/calibration gates, no network or GPU."""
from dataclasses import replace
import copy
import json
import unittest
import numpy as np
from crypto_predictor.pilot_contracts import (
    PilotArrays, HORIZONS, ASSETS, CALIBRATION_CUTOFF, TRAIN_CUTOFF, VALIDATION_CUTOFF)
from crypto_predictor.real_baselines import evaluate_baselines
from verify_real_metrics import verify_result


def fixture():
    times = np.arange(1672531200, 1767225600, 86400, dtype=np.int64)
    rng = np.random.default_rng(381)
    features = rng.normal(size=(len(times), 2, 3, 8)).astype(np.float32)
    targets = rng.normal(scale=.025, size=(len(times), 2, 3)).astype(np.float32)
    endpoints = times[:, None] + np.array(HORIZONS)[None] * 3600
    valid = endpoints[..., None] < 1767225600
    valid = np.broadcast_to(valid[:, :, 0][:, None, :], targets.shape).copy()
    targets[~valid] = 0
    return PilotArrays(times, times + 60, features, np.zeros_like(features, dtype=bool),
        targets, endpoints, endpoints + 60, valid, np.ones((len(times), 2), dtype=bool),
        np.full((len(times), 2), .005), ASSETS, 'independent-fixture',
        {'latency_seconds': 60, 'source': 'independent-fixture'})


def canonical(value):
    return json.dumps(value, sort_keys=True, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))


class RealBaselineGates(unittest.TestCase):
    def test_preprocessing_matches_only_matured_observed_fit_values(self):
        arrays = fixture()
        arrays.features[30:50, 0, 0, 0] = 1e9
        arrays.missingness[30:50, 0, 0, 0] = True
        result = evaluate_baselines(arrays)
        for a, asset in enumerate(ASSETS):
            for hi, horizon in enumerate(HORIZONS):
                selected = (arrays.forecast_times < CALIBRATION_CUTOFF) & (arrays.label_available[:, hi] < CALIBRATION_CUTOFF) & arrays.label_valid[:, a, hi] & arrays.origin_valid[:, a]
                values = arrays.features[selected, a].reshape(selected.sum(), -1).astype(float)
                unavailable = arrays.missingness[selected, a].reshape(selected.sum(), -1) | ~np.isfinite(values)
                means = np.array([values[~unavailable[:, j], j].mean() if (~unavailable[:, j]).any() else 0 for j in range(values.shape[1])])
                expected_scale = np.where(unavailable, means, values).std(axis=0)
                expected_scale[expected_scale <= 1e-12] = 1
                state = result['state']['models'][asset][str(horizon)]
                np.testing.assert_allclose(state['imputation_mean'], means, atol=1e-12, rtol=1e-12)
                np.testing.assert_allclose(state['scale'], expected_scale, atol=1e-12, rtol=1e-12)
                self.assertEqual(state['counts']['fit'], int(selected.sum()))
                self.assertLess(state['latest_fit_label_endpoint'], CALIBRATION_CUTOFF)

    def test_calibration_changes_intervals_but_not_fitted_coefficients(self):
        arrays = fixture()
        original = evaluate_baselines(arrays)
        poisoned = copy.deepcopy(arrays)
        calibration = (arrays.forecast_times >= CALIBRATION_CUTOFF) & (arrays.forecast_times < TRAIN_CUTOFF)
        poisoned.targets[calibration] += 5
        changed = evaluate_baselines(poisoned)
        for asset in ASSETS:
            for h in HORIZONS:
                before = original['state']['models'][asset][str(h)]
                after = changed['state']['models'][asset][str(h)]
                for key in ('imputation_mean', 'scale', 'coefficients', 'intercept'):
                    self.assertEqual(canonical(before[key]), canonical(after[key]), key)
                self.assertNotEqual(before['residual_upper'], after['residual_upper'])

    def test_calibration_unmatured_labels_and_exact_cutoff_excluded(self):
        arrays = fixture()
        idx = np.flatnonzero((arrays.forecast_times >= CALIBRATION_CUTOFF) & (arrays.forecast_times < TRAIN_CUTOFF))[-1]
        arrays.label_available[idx, 0] = TRAIN_CUTOFF
        original = evaluate_baselines(arrays)
        poisoned = copy.deepcopy(arrays)
        unmatured = ((arrays.forecast_times >= CALIBRATION_CUTOFF) & (arrays.forecast_times < TRAIN_CUTOFF))[:, None, None] & (arrays.label_available >= TRAIN_CUTOFF)[:, None, :]
        poisoned.targets[np.broadcast_to(unmatured, arrays.targets.shape)] = 1e9
        changed = evaluate_baselines(poisoned)
        self.assertEqual(canonical(original['state']), canonical(changed['state']))

    def test_metrics_and_common_evaluation_mask(self):
        arrays = fixture()
        arrays.trailing_volatility[740, 0] = np.nan
        arrays.label_valid[741, 1, 0] = False
        verify_result(evaluate_baselines(arrays))

    def test_holdout_poison_cannot_change_fit_calibration_or_validation(self):
        arrays = fixture()
        original = evaluate_baselines(arrays)
        poisoned = copy.deepcopy(arrays)
        future = arrays.forecast_times >= VALIDATION_CUTOFF
        poisoned.features[future] = 1e20
        poisoned.targets[future] = -1e10
        poisoned.trailing_volatility[future] = 1e12
        poisoned.missingness[future] = True
        poisoned.origin_valid[future] = False
        changed = evaluate_baselines(poisoned)
        for key in ('state', 'metrics', 'predictions'):
            self.assertEqual(canonical(original[key]), canonical(changed[key]), key)

    def test_validation_poison_does_not_fit_preprocessing_or_calibration(self):
        arrays = fixture()
        original = evaluate_baselines(arrays)
        poisoned = copy.deepcopy(arrays)
        validation = (arrays.forecast_times >= TRAIN_CUTOFF) & (arrays.forecast_times < VALIDATION_CUTOFF)
        poisoned.features[validation] = 1e10
        poisoned.targets[validation] = -100
        changed = evaluate_baselines(poisoned)
        self.assertEqual(canonical(original['state']), canonical(changed['state']))

    def test_future_labels_at_calibration_cutoff_cannot_enter_fit(self):
        arrays = fixture()
        original = evaluate_baselines(arrays)
        poisoned = copy.deepcopy(arrays)
        unmatured = (arrays.forecast_times < CALIBRATION_CUTOFF)[:, None, None] & (arrays.label_available >= CALIBRATION_CUTOFF)[:, None, :]
        mask = np.broadcast_to(unmatured, arrays.targets.shape)
        self.assertTrue(mask.any())
        poisoned.targets[mask] = 1e8
        changed = evaluate_baselines(poisoned)
        self.assertEqual(canonical(original['state']), canonical(changed['state']))

    def test_validation_only_records_and_ordered_intervals(self):
        result = evaluate_baselines(fixture())
        self.assertTrue(result['predictions'])
        for row in result['predictions']:
            self.assertGreaterEqual(row['forecast_timestamp'], TRAIN_CUTOFF)
            self.assertLess(row['forecast_timestamp'], VALIDATION_CUTOFF)
            self.assertLessEqual(row['lower'], row['center'])
            self.assertLessEqual(row['center'], row['upper'])
            self.assertTrue(np.isfinite([row['center'], row['lower'], row['upper']]).all())


if __name__ == '__main__':
    unittest.main()
