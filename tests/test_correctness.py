"""Independent specification-derived gates; all compute stays on CPU."""
from dataclasses import replace
import io
import unittest
import numpy as np
import torch
from crypto_predictor.contracts import MarketData
from crypto_predictor.data import synthetic_data, build_sample, chronological_split
from crypto_predictor.model import SmallForecaster, interval_loss, fit_horizon_scales

torch.set_num_threads(1)


class DataGates(unittest.TestCase):
    def test_future_append_and_changes_preserve_features_and_prediction(self):
        data = synthetic_data(500)
        prefix = replace(data, timestamps=data.timestamps[:220], prices=data.prices[:220],
                         volumes=data.volumes[:220], availability=data.availability[:220])
        changed_prices, changed_volumes = data.prices.copy(), data.volumes.copy()
        changed_prices[220:] *= 100
        changed_volumes[220:] *= 1000
        changed = replace(data, prices=changed_prices, volumes=changed_volumes)
        samples = [build_sample(d, 219) for d in (prefix, data, changed)]
        model = SmallForecaster(3, 8, 3).eval()
        for sample in samples[1:]:
            np.testing.assert_array_equal(samples[0].features, sample.features)
            np.testing.assert_array_equal(samples[0].missingness, sample.missingness)
            with torch.no_grad():
                for a, b in zip(model(torch.tensor(samples[0].features)[None]),
                                model(torch.tensor(sample.features)[None])):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_delayed_information_is_not_observed(self):
        data = synthetic_data(90, 1)
        availability = data.availability.copy()
        availability[49:51] = data.timestamps[60]
        delayed = replace(data, availability=availability)
        prices, volumes = data.prices.copy(), data.volumes.copy()
        prices[49:51] *= 1000
        volumes[49:51] *= 1000
        before = build_sample(delayed, 50)
        after = build_sample(replace(delayed, prices=prices, volumes=volumes), 50)
        np.testing.assert_array_equal(before.features, after.features)
        self.assertFalse(before.label_validity.any())
        self.assertTrue((before.feature_availability_timestamps <= before.as_of_timestamp).all())

    def test_exact_endpoint_and_masked_missing_labels(self):
        data = synthetic_data(30, 1)
        sample = build_sample(data, 3, horizons=(3, 24))
        np.testing.assert_allclose(sample.target_log_returns[0],
            np.log(data.prices[[6, 27], 0] / data.prices[3, 0]), rtol=1e-6)
        missing = replace(data, prices=data.prices.copy())
        missing.prices[6] = np.nan
        self.assertFalse(build_sample(missing, 3, horizons=(3,)).label_validity.any())
        keep = np.arange(30) != 6
        gap = replace(data, timestamps=data.timestamps[keep], prices=data.prices[keep],
                      volumes=data.volumes[keep], availability=data.availability[keep])
        sample = build_sample(gap, 3, horizons=(3,))
        self.assertFalse(sample.label_validity.any())
        self.assertEqual(sample.target_log_returns.item(), 0)

    def test_ordered_buckets_preserve_event_order_and_missingness(self):
        data = synthetic_data(12, 1)
        returns = np.arange(12) * .01
        data = replace(data, prices=np.exp(np.cumsum(returns))[:, None])
        sample = build_sample(data, 10, horizons=(1,), scales=(3, 6))
        np.testing.assert_allclose(sample.features[0, :, :2], [[.08, .10], [.05, .07]], atol=1e-7)
        empty = replace(data, prices=np.full_like(data.prices, np.nan), volumes=np.full_like(data.volumes, np.nan))
        sample = build_sample(empty, 10)
        self.assertTrue(sample.missingness[..., :6].all())
        self.assertTrue((sample.features[..., :6] == 0).all())

    def test_chronological_partitions_purge_labels_and_keep_assets_together(self):
        data = synthetic_data(500, 3)
        samples = [build_sample(data, i, horizons=(3, 24)) for i in range(1, 475)]
        train_cut, val_cut = map(int, data.timestamps[[200, 350]])
        splits = chronological_split(samples[::-1], train_cut, val_cut)
        self.assertTrue(all(splits.values()))
        seen = set()
        for name, group in splits.items():
            for sample in group:
                self.assertNotIn(sample.as_of_timestamp, seen)
                seen.add(sample.as_of_timestamp)
                self.assertEqual(sample.asset_ids, data.asset_ids)
                if name != 'test':
                    cutoff = train_cut if name == 'train' else val_cut
                    self.assertTrue((sample.label_end_timestamps[sample.label_validity] < cutoff).all())
                    self.assertLess(sample.as_of_timestamp, cutoff)
                    if name == 'validation':
                        self.assertGreaterEqual(sample.as_of_timestamp, train_cut)
                else:
                    self.assertGreaterEqual(sample.as_of_timestamp, val_cut)


class ModelGates(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.model = SmallForecaster(3, 8, 3)
        self.x = torch.randn(2, 3, 3, 8)
        self.y = torch.randn(2, 3, 3) * .01
        self.valid = torch.ones_like(self.y, dtype=torch.bool)

    def test_gradient_frozen_parameters_and_ordering(self):
        frozen = {k: p.clone() for k, p in self.model.named_parameters() if not p.requires_grad}
        optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, self.model.parameters()), lr=.01)
        c, lo, hi = self.model(self.x)
        self.assertTrue((lo <= c).all() and (c <= hi).all())
        loss = interval_loss(c, lo, hi, self.y, self.valid)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for parameter in self.model.encoder.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)
        optimizer.step()
        for k, value in frozen.items():
            torch.testing.assert_close(value, dict(self.model.named_parameters())[k], rtol=0, atol=0)

    def test_asset_permutation_and_context_access(self):
        order = [2, 0, 1]
        original = self.model(self.x)
        permuted = self.model(self.x[:, order])
        for a, b in zip(original, permuted):
            torch.testing.assert_close(a[:, order], b, atol=1e-6, rtol=1e-6)
        x = self.x.clone().requires_grad_(True)
        self.model(x)[0][0, 0, 0].backward()
        self.assertGreater(x.grad[0, 1:].abs().sum().item(), 0)

    def test_checkpoint_prediction_parity(self):
        stream = io.BytesIO()
        torch.save(self.model.state_dict(), stream)
        stream.seek(0)
        loaded = SmallForecaster(3, 8, 3)
        loaded.load_state_dict(torch.load(stream, weights_only=True))
        for a, b in zip(self.model(self.x), loaded(self.x)):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_controlled_tiny_overfit(self):
        x = self.x[:1, :1]
        target = torch.tensor([[[.03, -.02, .01]]])
        valid = torch.ones_like(target, dtype=torch.bool)
        optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, self.model.parameters()), lr=.015)
        initial = interval_loss(*self.model(x), target, valid).item()
        for step in range(350):
            if step == 150:
                for group in optimizer.param_groups:
                    group['lr'] = .003
            optimizer.zero_grad()
            loss = interval_loss(*self.model(x), target, valid)
            loss.backward()
            optimizer.step()
        final = interval_loss(*self.model(x), target, valid).item()
        self.assertLess(final, initial * .05)
        self.assertLess((self.model(x)[0] - target).abs().max().item(), .02)

    def test_interval_width_penalty_and_exact_score(self):
        y = torch.tensor([[[0., 2.]]])
        c = torch.zeros_like(y)
        valid = torch.ones_like(y, dtype=torch.bool)
        score = interval_loss(c, c - 1, c + 1, y, valid, alpha=.2)
        self.assertEqual(score.item(), 8.)  # scores 2 and 14, averaged
        y.zero_()
        narrow = interval_loss(c, c - 1, c + 1, y, valid)
        wide = interval_loss(c, c - 10, c + 10, y, valid)
        self.assertGreater(wide, narrow)
        with self.assertRaises(ValueError):
            interval_loss(c, c + 1, c + 2, y, valid)

    def test_masked_nan_and_training_horizon_scales(self):
        target = torch.tensor([[[.1, float('nan')]], [[.3, .2]]])
        valid = torch.isfinite(target)
        scales = fit_horizon_scales(target, valid)
        torch.testing.assert_close(scales, torch.tensor([(.05)**.5, .2]))
        center = torch.zeros_like(target, requires_grad=True)
        lower, upper = center - .5, center + .5
        loss = interval_loss(center, lower, upper, target, valid, scales)
        loss.backward()
        self.assertTrue(torch.isfinite(center.grad).all())
        self.assertEqual(center.grad[0, 0, 1].item(), 0)
        with self.assertRaises(ValueError):
            interval_loss(center, lower, upper, target, torch.zeros_like(valid))


if __name__ == '__main__':
    unittest.main()
