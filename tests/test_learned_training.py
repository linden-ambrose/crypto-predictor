"""Independent fitting, maturity and early-stop chronology checks."""
import copy
import unittest
from unittest.mock import patch
import numpy as np
import torch
from test_real_baselines import fixture
from crypto_predictor.learned_train import prepare_data, _fit
from crypto_predictor.experiment_contracts import DEV_CUTOFF, FIT_CUTOFF
from crypto_predictor.pilot_contracts import TRAIN_CUTOFF, VALIDATION_CUTOFF


class LearnedTrainingGates(unittest.TestCase):
    def test_final_holdout_never_enters_prepared_data_and_fitted_scaler(self):
        arrays = fixture()
        before = prepare_data(arrays)
        poisoned = copy.deepcopy(arrays)
        future = arrays.forecast_times >= VALIDATION_CUTOFF
        poisoned.features[future] = 1e20
        poisoned.targets[future] = 1e20
        poisoned.origin_valid[future] = False
        after = prepare_data(poisoned)
        for key in ('means', 'std', 'scales', 'times'):
            np.testing.assert_array_equal(before[key], after[key])
        for key in ('features', 'targets', 'missingness', 'origin_valid'):
            torch.testing.assert_close(before[key], after[key], atol=0, rtol=0)
        self.assertTrue((before['times'] < VALIDATION_CUTOFF).all())

    def test_all_partitions_purge_unmatured_and_exact_boundary_labels(self):
        arrays = fixture()
        # Exactly at cutoff must be excluded even when forecast precedes it.
        last_fit = np.flatnonzero(arrays.forecast_times < DEV_CUTOFF)[-1]
        arrays.label_available[last_fit, 0] = DEV_CUTOFF
        data = prepare_data(arrays)
        for name, lower, cutoff in [('fit', 0, DEV_CUTOFF), ('dev', DEV_CUTOFF, FIT_CUTOFF),
                                     ('calibration', FIT_CUTOFF, TRAIN_CUTOFF),
                                     ('validation', TRAIN_CUTOFF, VALIDATION_CUTOFF)]:
            partition = data['partitions'][name]
            rows = partition['indices']
            mask = partition['valid'][rows].numpy()
            self.assertTrue(len(rows))
            self.assertTrue(((data['times'][rows] >= lower) & (data['times'][rows] < cutoff)).all())
            self.assertTrue((np.broadcast_to(data['available'][rows, None, :], mask.shape)[mask] < cutoff).all())
            self.assertTrue((np.broadcast_to(data['endpoints'][rows, None, :], mask.shape)[mask] < cutoff).all())
        self.assertFalse(data['partitions']['fit']['valid'][last_fit, :, 0].any())

    def test_scaler_and_rms_only_matured_training(self):
        arrays = fixture()
        before = prepare_data(arrays)
        poisoned = copy.deepcopy(arrays)
        future = arrays.forecast_times >= DEV_CUTOFF
        poisoned.features[future] = 1e15
        poisoned.targets[future] = 1e15
        changed = prepare_data(poisoned)
        for key in ('means', 'std', 'scales'):
            np.testing.assert_array_equal(before[key], changed[key])
        fit = before['partitions']['fit']
        rows = fit['indices']
        mask = fit['valid'][rows].numpy()
        target = before['targets'][rows].numpy()
        expected = np.sqrt(np.where(mask, target**2, 0).sum(axis=(0, 1)) / mask.sum(axis=(0, 1))).clip(1e-4)
        np.testing.assert_allclose(before['scales'], expected, atol=0, rtol=0)

    def test_training_selection_ignores_calibration_and_validation(self):
        arrays = fixture()
        before = prepare_data(arrays)
        poisoned = copy.deepcopy(arrays)
        future = arrays.forecast_times >= FIT_CUTOFF
        poisoned.features[future] = 1e10
        poisoned.targets[future] = -100
        changed = prepare_data(poisoned)
        # Two bounded CPU epochs verify actual optimizer/selection rather than
        # merely checking preprocessing arrays.
        with patch('crypto_predictor.learned_train.EPOCH_CAP', 2):
            _, state_a, manifest_a = _fit(before, 'independent', 7, 'cpu')
            _, state_b, manifest_b = _fit(changed, 'independent', 7, 'cpu')
        self.assertEqual(state_a['epoch'], state_b['epoch'])
        self.assertEqual(manifest_a['history'], manifest_b['history'])
        self.assertEqual(manifest_a['best_dev_loss'], manifest_b['best_dev_loss'])
        for key, value in state_a['model'].items():
            torch.testing.assert_close(value, state_b['model'][key], atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
