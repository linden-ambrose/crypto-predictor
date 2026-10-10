"""Independent open/close timing, causal window and endpoint gates."""
import unittest
import numpy as np
from crypto_predictor.real_features import build_arrays, FEATURE_NAMES
from crypto_predictor.pilot_contracts import HORIZONS


def candles_fixture(n=400):
    opens = 1672531200 + np.arange(n, dtype=np.int64)*3600
    rng = np.random.default_rng(79)
    close = 100*np.exp(np.cumsum(rng.normal(0, .01, (n, 2)), axis=0))
    candles = np.stack([close*.99, close*1.01, close, close, np.full_like(close, 100)], axis=-1)
    return opens, candles


class RealFeatureGates(unittest.TestCase):
    def test_open_to_close_and_assumed_information_availability(self):
        opens, candles = candles_fixture()
        arrays = build_arrays(opens, candles, latency_seconds=60)
        np.testing.assert_array_equal(arrays.timestamps, opens+3600)
        np.testing.assert_array_equal(arrays.forecast_times, opens+3660)
        np.testing.assert_array_equal(arrays.label_endpoints, arrays.timestamps[:, None]+np.array(HORIZONS)*3600)
        np.testing.assert_array_equal(arrays.label_available, arrays.label_endpoints+60)
        self.assertIn('not observed', arrays.metadata['availability_assumption'])
        # Changing only a constant publication assumption moves forecast/label
        # availability, while preserving the actual observed histories/targets.
        longer = build_arrays(opens, candles, latency_seconds=120)
        np.testing.assert_array_equal(arrays.features, longer.features)
        np.testing.assert_array_equal(arrays.targets, longer.targets)
        np.testing.assert_array_equal(longer.forecast_times, arrays.forecast_times+60)

    def test_future_append_and_poison_preserve_every_earlier_feature(self):
        opens, candles = candles_fixture()
        full = build_arrays(opens, candles)
        prefix = build_arrays(opens[:220], candles[:220])
        poisoned = candles.copy()
        poisoned[220:, :, :4] *= 1e9
        poisoned[220:, :, 4] *= 1e6
        changed = build_arrays(opens, poisoned)
        np.testing.assert_array_equal(prefix.features, full.features[:220])
        np.testing.assert_array_equal(prefix.missingness, full.missingness[:220])
        np.testing.assert_array_equal(full.features[:220], changed.features[:220])
        np.testing.assert_array_equal(full.trailing_volatility[:220], changed.trailing_volatility[:220])

    def test_exact_labels_and_missing_endpoint_or_origin(self):
        opens, candles = candles_fixture()
        arrays = build_arrays(opens, candles)
        for hi, h in enumerate(HORIZONS):
            np.testing.assert_allclose(arrays.targets[20, :, hi], np.log(candles[20+h, :, 3]/candles[20, :, 3]), rtol=1e-6)
            self.assertTrue(arrays.label_valid[20, :, hi].all())
            self.assertFalse(arrays.label_valid[-h:, :, hi].any())
        candles[23, 0] = np.nan
        arrays = build_arrays(opens, candles)
        self.assertFalse(arrays.label_valid[20, 0, 0])
        self.assertEqual(arrays.targets[20, 0, 0], 0)
        self.assertFalse(arrays.origin_valid[23, 0])
        self.assertFalse(arrays.label_valid[23, 0].any())
        self.assertTrue(arrays.label_valid[20, 1, 0])

    def test_missingness_and_causal_volatility_exact_arithmetic(self):
        opens, candles = candles_fixture()
        arrays = build_arrays(opens, candles)
        returns = np.log(candles[1:, :, 3]/candles[:-1, :, 3])
        np.testing.assert_allclose(arrays.trailing_volatility[50], returns[26:50].std(axis=0), rtol=1e-10)
        self.assertTrue(np.isnan(arrays.trailing_volatility[:12]).all())
        self.assertTrue(np.isfinite(arrays.trailing_volatility[12]).all())
        candles[:] = np.nan
        arrays = build_arrays(opens, candles)
        self.assertTrue(np.isfinite(arrays.features).all())
        self.assertTrue((arrays.features[arrays.missingness] == 0).all())
        self.assertFalse(arrays.label_valid.any())
        self.assertTrue(np.isnan(arrays.trailing_volatility).all())
        for name in ('first_return', 'mean_log_volume', 'relative_high_low'):
            self.assertTrue(arrays.missingness[..., FEATURE_NAMES.index(name)].all())

    def test_incomplete_candle_and_sparse_grid_rejected(self):
        opens, candles = candles_fixture()
        candles[4, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            build_arrays(opens, candles)
        opens, candles = candles_fixture()
        with self.assertRaises(ValueError):
            build_arrays(np.delete(opens, 4), np.delete(candles, 4, axis=0))


if __name__ == '__main__':
    unittest.main()
