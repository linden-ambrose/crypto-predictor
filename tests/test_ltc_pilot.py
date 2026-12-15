"""LTC chronology/coverage tests; synthetic fixtures do not measure forecast skill."""
from dataclasses import replace
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from crypto_predictor.pilot_contracts import PilotArrays, HORIZONS, TRAIN_CUTOFF, VALIDATION_CUTOFF
from crypto_predictor.experiment_contracts import DEV_CUTOFF, FIT_CUTOFF
from crypto_predictor.ltc_pilot import (ASSETS, FIT_START, CACHE_END, audit_arrays, matched_arrays,
    matched_baselines, matched_metrics, evaluate_saved, load_verified, run)


def fixture(hourly=False):
    times = np.arange(FIT_START+3600, CACHE_END+1, 3600 if hourly else 86400, dtype=np.int64)
    rng = np.random.default_rng(381)
    features = rng.normal(size=(len(times),1,3,2)).astype(np.float32)
    targets = rng.normal(scale=.025, size=(len(times),1,3)).astype(np.float32)
    ends = times[:,None] + np.array(HORIZONS)[None]*3600
    valid = np.broadcast_to((ends < CACHE_END)[:,None,:], targets.shape).copy()
    return PilotArrays(times,times+60,features,np.zeros_like(features,dtype=bool),targets,ends,ends+60,
                       valid,np.ones((len(times),1),dtype=bool),np.full((len(times),1),.005),
                       ASSETS,'synthetic-ltc-fixture',{'source':'synthetic','manifest':{
                           'venue':'coinbase-exchange','asset_ids':list(ASSETS),'granularity_seconds':3600,
                           'start_open':FIT_START,'end_open_exclusive':CACHE_END}})


class LTCPilotTests(unittest.TestCase):
    def test_audit_rejects_assets_incomplete_grid_and_missing_boundaries(self):
        arrays = fixture(hourly=True)
        self.assertTrue(audit_arrays(arrays)['passed'])
        report = audit_arrays(arrays)
        self.assertIsNone(report['partitions']['holdout_availability_only']['matured_labels'])
        with self.assertRaisesRegex(ValueError,'sole'):
            audit_arrays(replace(arrays,asset_ids=('BTC-USD',)))
        with self.assertRaisesRegex(ValueError,'dense'):
            audit_arrays(fixture())
        arrays.origin_valid[0,0] = False
        report = audit_arrays(arrays)
        self.assertFalse(report['passed'])
        self.assertTrue(report['partitions']['fit']['boundary_missing'])
        self.assertEqual(report['partitions']['fit']['missing_hours'],1)

    def test_audit_reports_long_gaps_even_above_95_percent(self):
        arrays = fixture(hourly=True)
        arrays.origin_valid[200:230,0] = False
        report = audit_arrays(arrays)
        self.assertFalse(report['passed'])
        self.assertGreater(report['partitions']['fit']['origin_coverage'],.95)
        self.assertEqual(report['partitions']['fit']['maximum_gap_hours'],30)

    def test_common_origin_mask_drops_all_horizons(self):
        arrays = fixture()
        row = np.flatnonzero(arrays.forecast_times >= TRAIN_CUTOFF)[5]
        arrays.label_valid[row,0,1] = False
        matched = matched_arrays(arrays)
        self.assertFalse(matched.label_valid[row].any())
        result = matched_baselines(matched)
        evaluation = matched_metrics(result['predictions'])
        self.assertEqual(evaluation['common_events'],3*evaluation['eligible_origins'])
        for model in evaluation['metrics'].values():
            self.assertEqual(len({v['n'] for v in model.values()}),1)

    def test_fit_cutoff_and_development_poison_invariance(self):
        arrays = matched_arrays(fixture())
        original = matched_baselines(arrays)
        changed = copy.deepcopy(arrays)
        dev = (changed.forecast_times >= DEV_CUTOFF) & (changed.forecast_times < FIT_CUTOFF)
        changed.features[dev] = 1e9
        changed.targets[dev] = -1e9
        immature = ((changed.forecast_times < DEV_CUTOFF)[:,None,None] &
                    (changed.label_available >= DEV_CUTOFF)[:,None,:])
        changed.targets[immature] = 1e9
        result = matched_baselines(changed)
        self.assertEqual(original,result)
        for state in result['state']['models']['LTC-USD'].values():
            self.assertLess(state['latest_fit_label_endpoint'],DEV_CUTOFF)
        self.assertTrue(all(row['fit_cutoff']==DEV_CUTOFF for row in result['predictions']))

    def test_holdout_poison_cannot_change_baselines_or_masks(self):
        arrays = fixture()
        original = matched_baselines(matched_arrays(arrays))
        future = arrays.forecast_times >= VALIDATION_CUTOFF
        arrays.targets[future] = np.nan
        arrays.features[future] = 1e20
        arrays.trailing_volatility[future] = np.nan
        changed = matched_baselines(matched_arrays(arrays))
        self.assertEqual(original,changed)

    def test_saved_predictions_reproduce_and_mismatch_blocks(self):
        records = matched_baselines(matched_arrays(fixture()))['predictions']
        expected = matched_metrics(records)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root/'baseline-predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
            actual = evaluate_saved(root,root/'review.json')
            self.assertEqual(expected['metrics'],actual['metrics'])
            self.assertIn('baseline-predictions.jsonl',actual['prediction_sha256'])
        with self.assertRaisesRegex(ValueError,'mismatched'):
            matched_metrics(records[:-1])
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            matched_metrics(records+records[:1])

    def test_failed_coverage_persists_audit_and_never_fits(self):
        arrays = fixture(hourly=True)
        arrays.origin_valid[0,0] = False
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)/'run'
            with patch('crypto_predictor.real_features.build_pilot_arrays',return_value=arrays), \
                 patch('crypto_predictor.ltc_pilot.matched_baselines') as fit:
                with self.assertRaisesRegex(ValueError,'coverage gate'):
                    run('unused',root,small=True)
                fit.assert_not_called()
            self.assertFalse(json.loads((root/'audit.json').read_text())['passed'])
            self.assertTrue((root/'failure.json').exists())
            with self.assertRaises(FileExistsError):
                run('unused',root)

    def test_provenance_rejected_before_fitting(self):
        arrays = fixture(hourly=True)
        arrays.metadata['manifest']['venue'] = 'different-exchange'
        with patch('crypto_predictor.real_features.build_pilot_arrays',return_value=arrays):
            with self.assertRaisesRegex(ValueError,'provenance'):
                load_verified('unused')

    def test_single_asset_training_gradients_and_checkpoint(self):
        # Tiny synthetic CPU correctness fit only, no scientific performance claim.
        import torch
        from crypto_predictor.learned_train import prepare_data
        from crypto_predictor.ltc_pilot import _small
        arrays = matched_arrays(fixture())
        with tempfile.TemporaryDirectory() as temporary, \
             patch('crypto_predictor.learned_train.EPOCH_CAP',1):
            rows,manifest = _small(prepare_data(arrays),Path(temporary))
            self.assertTrue(all(v>0 for v in manifest['encoder_first_gradient_norms'].values()))
            self.assertEqual({r['asset'] for r in rows},{'LTC-USD'})
            self.assertEqual({r['mode'] for r in rows},{'raw','calibrated'})
            combined = matched_baselines(arrays)['predictions']+rows
            metrics = matched_metrics(combined)
            self.assertEqual(len(metrics['paired_quantile_loss']),18)
            self.assertFalse(metrics['final_holdout_evaluated'])


if __name__ == '__main__':
    unittest.main()
