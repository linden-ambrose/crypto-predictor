"""Independent numerical attention/missingness/identity gates, CPU only."""
import io
import unittest
import torch
from crypto_predictor.learned_model import NumericalAttentionModel, quantile_loss

torch.set_num_threads(1)


class LearnedModelGates(unittest.TestCase):
    def test_pinball_exact_units_masking_and_width_cost(self):
        y = torch.tensor([[[0., 2., float('nan')]]])
        median = torch.zeros_like(y, requires_grad=True)
        valid = torch.isfinite(y)
        lo, hi = median - 1, median + 1
        # Scores per horizon: (0.1+0+0.1)/3 and (0.3+1+0.9)/3.
        loss = quantile_loss(median, lo, hi, y, valid, torch.ones(3))
        self.assertAlmostEqual(loss.item(), .4, places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(median.grad).all())
        self.assertEqual(median.grad[..., 2].item(), 0)
        y = torch.zeros(1, 1, 3)
        median = torch.zeros_like(y)
        valid = torch.ones_like(y, dtype=torch.bool)
        narrow = quantile_loss(median, median-1, median+1, y, valid, torch.ones(3))
        wide = quantile_loss(median, median-10, median+10, y, valid, torch.ones(3))
        self.assertGreater(wide, narrow)

    def setUp(self):
        torch.manual_seed(113)
        self.x = torch.randn(2, 2, 3, 10)
        self.missing = torch.zeros_like(self.x, dtype=torch.bool)

    def model(self, variant):
        return NumericalAttentionModel(variant=variant).eval()

    def test_variant_parameter_counts_and_diagonal_context_exclusion(self):
        independent, joint = self.model('independent'), self.model('joint')
        self.assertEqual(sum(p.numel() for p in independent.parameters()), sum(p.numel() for p in joint.parameters()))
        joint.load_state_dict(independent.state_dict())
        altered = self.x.clone()
        altered[:, 1] += 20
        before, after = independent(self.x, self.missing), independent(altered, self.missing)
        for a, b in zip(before, after):
            torch.testing.assert_close(a[:, 0], b[:, 0], rtol=0, atol=0)
        x = self.x.clone().requires_grad_(True)
        joint(x, self.missing)[0][:, 0].sum().backward()
        self.assertGreater(x.grad[:, 1].abs().sum().item(), 0)

    def test_unavailable_assets_cannot_leak_cross_asset_context(self):
        model = self.model('joint')
        valid = torch.tensor([[True, False], [True, False]])
        poisoned = self.x.clone()
        poisoned[:, 1] = 1e9
        for a, b in zip(model(self.x, self.missing, asset_valid=valid),
                        model(poisoned, self.missing, asset_valid=valid)):
            torch.testing.assert_close(a[:, 0], b[:, 0], rtol=0, atol=0)
        for output in model(self.x, self.missing, asset_valid=torch.zeros(2, 2, dtype=torch.bool)):
            self.assertTrue(torch.isfinite(output).all())
            self.assertTrue((output == 0).all())

    def test_masked_numeric_sentinels_do_not_influence_forecast(self):
        model = self.model('joint')
        self.missing[:, :, 1, 4] = True
        poisoned = self.x.clone()
        poisoned[self.missing] = 1e20
        for a, b in zip(model(self.x, self.missing), model(poisoned, self.missing)):
            torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_asset_identity_moves_with_permutation(self):
        model = self.model('joint')
        permutation = [1, 0]
        before = model(self.x, self.missing, asset_ids=torch.tensor([0, 1]))
        after = model(self.x[:, permutation], self.missing[:, permutation], asset_ids=torch.tensor(permutation))
        for a, b in zip(before, after):
            torch.testing.assert_close(a[:, permutation], b, atol=1e-6, rtol=1e-6)

    def test_loss_gradients_ordering_and_checkpoint_parity(self):
        model = self.model('joint')
        y = torch.randn(2, 2, 3) * .01
        valid = torch.ones_like(y, dtype=torch.bool)
        outputs = model(self.x, self.missing)
        median, lo, hi = outputs
        self.assertTrue((lo <= median).all() and (median <= hi).all())
        loss = quantile_loss(*outputs, y, valid, torch.ones(3))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        encoder = [(name, p) for name, p in model.named_parameters() if 'encoder' in name]
        self.assertTrue(encoder)
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for _, p in encoder))
        self.assertGreater(sum(p.grad.abs().sum().item() for _, p in encoder), 0)
        stream = io.BytesIO()
        torch.save(model.state_dict(), stream)
        stream.seek(0)
        loaded = self.model('joint')
        loaded.load_state_dict(torch.load(stream, weights_only=True))
        for a, b in zip(model(self.x, self.missing), loaded(self.x, self.missing)):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
