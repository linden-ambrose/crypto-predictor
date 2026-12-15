"""CPU correctness gates only; fake backbone proves no predictive performance."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from crypto_predictor.highres_contracts import LAYOUT_HASH
from crypto_predictor.highres_model import (
    ENCODER_PARAMETERS, HighResPhi4Model, HistoryEncoder, _flatten_history,
)
from crypto_predictor.mean_variance import MeanVarianceHead, mean_variance_loss

torch.set_num_threads(1)


class FakeFrozenCausal(nn.Module):
    def __init__(self, hidden=5120):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden, use_cache=True)
        self.scale = nn.Parameter(torch.linspace(.7, 1.3, hidden))

    def forward(self, inputs_embeds, **kwargs):
        self.embeddings = inputs_embeds
        self.kwargs = kwargs
        self.hidden = torch.tanh(inputs_embeds.cumsum(1) * self.scale)
        return SimpleNamespace(last_hidden_state=self.hidden)


class HighResModelTests(unittest.TestCase):
    def test_flattening_and_missing_values(self):
        values = torch.arange(8800.).reshape(1, 880, 10)
        missing = torch.zeros_like(values, dtype=torch.bool)
        missing[0, 0, 3] = True
        values[missing] = float('nan')
        flattened = _flatten_history(values, missing)
        torch.testing.assert_close(flattened[0, :10], torch.tensor([0.,1.,2.,0.,4.,5.,6.,7.,8.,9.]))
        torch.testing.assert_close(flattened[0, 10:20], missing[0, 0].float())
        torch.testing.assert_close(flattened[0, 20:30], values[0, 1])
        self.assertEqual(flattened.shape, (1, 17600))
        with self.assertRaises(ValueError):
            _flatten_history(values, missing.float())

    def test_formula_count_and_rejection_without_large_allocation(self):
        # The approved head checks real scalar finiteness during construction;
        # keep this tiny head on CPU while inspecting the large encoder on meta.
        head = MeanVarianceHead(5120)
        with torch.device('meta'):
            encoder = HistoryEncoder()
            with patch('crypto_predictor.highres_model.MeanVarianceHead', return_value=head):
                default_model = HighResPhi4Model(FakeFrozenCausal())
        self.assertEqual(sum(p.numel() for p in encoder.parameters()), ENCODER_PARAMETERS)
        self.assertEqual(tuple(default_model.asset_embedding.weight.shape), (1, 5120))
        self.assertTrue(default_model.asset_embedding.weight.requires_grad)
        self.assertTrue(default_model.checkpoint_metadata()['asset_identity'])
        self.assertEqual(default_model.checkpoint_metadata()['asset_identity_default_init_std'], .02)
        self.assertIsNot(encoder.inner_norm, encoder.final_norm)
        self.assertEqual(tuple(encoder.residual_in.weight.shape), (1024, 5120))
        with self.assertRaises(ValueError):
            HighResPhi4Model(FakeFrozenCausal(32))

    def test_uncertainty_gradient_isolation(self):
        torch.manual_seed(71)
        head = MeanVarianceHead(8)
        with torch.no_grad():
            head.variance_head.weight.fill_(.02)
        features = torch.randn(2, 8, requires_grad=True)
        mu, rho = head(features)
        target = torch.randn_like(mu)
        losses = mean_variance_loss(mu, rho, target, torch.ones_like(mu, dtype=torch.bool))
        losses['uncertainty'].backward()
        self.assertIsNone(features.grad)
        self.assertIsNone(head.mean_head.weight.grad)
        self.assertGreater(head.variance_head.weight.grad.abs().sum().item(), 0)

    def test_full_size_gradients_freezing_checkpoint_and_adam_resume(self):
        # Reserve >8 GiB for model, gradients, Adam state and deserialization.
        available = next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))
        if available < 8*1024**3:
            self.skipTest(f'full-size CPU gate needs 8GiB available; observed {available}')
        torch.manual_seed(71)
        backbone = FakeFrozenCausal()
        frozen_before = backbone.scale.detach().clone()
        identity = torch.linspace(-.02, .02, 5120)
        model = HighResPhi4Model(backbone, asset_identity=identity).eval()
        torch.testing.assert_close(model.asset_embedding.weight[0], identity, rtol=0, atol=0)
        self.assertEqual(sum(p.numel() for p in model.encoder.parameters()), 100629504)
        self.assertEqual(sum(p.numel()*p.element_size() for p in model.encoder.parameters()), 402518016)
        self.assertEqual(model.checkpoint_metadata()['layout_hash'], LAYOUT_HASH)
        self.assertEqual(model.checkpoint_metadata()['layout']['vector_size'], 17600)
        self.assertFalse(backbone.config.use_cache)
        self.assertFalse(backbone.scale.requires_grad)
        self.assertAlmostEqual(model.encoder.input_projection.weight.std().item(), .001, delta=.00001)
        self.assertAlmostEqual(model.encoder.residual_out.weight.std().item(), .00001, delta=.0000001)
        x = torch.randn(1, 880, 10)
        missing = torch.zeros_like(x, dtype=torch.bool)
        target = torch.tensor([[.2, -.1, .4]])
        valid = torch.ones_like(target, dtype=torch.bool)
        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-4)
        mu, rho = model(x, missing)
        self.assertEqual(tuple(mu.shape), (1, 3))
        self.assertTrue(torch.isfinite(mu).all() and torch.isfinite(rho).all())
        torch.testing.assert_close(backbone.embeddings[:, -1], model.readout_queries.weight, rtol=0, atol=0)
        torch.testing.assert_close(backbone.embeddings[:, 0],
                                   model.encoder(_flatten_history(x, missing)) + model.asset_embedding.weight[0],
                                   rtol=0, atol=0)
        self.assertEqual(backbone.kwargs['attention_mask'].tolist(), [[1, 1]])
        self.assertIs(backbone.kwargs['use_cache'], False)
        for actual, expected in zip((mu,rho), model.head(backbone.hidden[:, -1])):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        # Encoder formula is checked using each actual layer, not an approximation.
        flat = _flatten_history(x, missing)
        e = model.encoder
        u = torch.nn.functional.gelu(e.input_projection(flat))
        expected = e.final_norm(u + e.residual_out(torch.nn.functional.gelu(e.residual_in(e.inner_norm(u)))))
        torch.testing.assert_close(e(flat), expected, rtol=0, atol=0)
        losses = mean_variance_loss(mu, rho, target, valid)
        losses['uncertainty'].backward(retain_graph=True)
        self.assertTrue(all(p.grad is None for p in model.encoder.parameters()))
        self.assertIsNone(model.readout_queries.weight.grad)
        self.assertIsNone(model.asset_embedding.weight.grad)
        self.assertIsNone(model.head.mean_head.weight.grad)
        self.assertGreater(model.head.variance_head.weight.grad.abs().sum().item(), 0)
        optimizer.zero_grad(set_to_none=True)
        losses['total'].backward()
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                self.assertGreater(parameter.grad.abs().sum().item(), 0, name)
        self.assertIsNone(backbone.scale.grad)
        before = model.encoder.input_projection.weight[0, :8].detach().clone()
        optimizer.step()
        self.assertFalse(torch.equal(before, model.encoder.input_projection.weight[0, :8]))
        torch.testing.assert_close(backbone.scale, frozen_before, rtol=0, atol=0)
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            prediction = tuple(t.clone() for t in model(x, missing))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'checkpoint.pt'
            torch.save(dict(model={n:v for n,v in model.state_dict().items() if not n.startswith('backbone.')},
                            optimizer=optimizer.state_dict(), metadata=model.checkpoint_metadata(), step=1), path)
            def next_step():
                optimizer.zero_grad(set_to_none=True)
                mean_variance_loss(*model(x, missing), target, valid)['total'].backward()
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    return tuple(t.clone() for t in model(x, missing))
            continued = next_step()
            sampled = model.encoder.input_projection.weight[0, :8].detach().clone()
            checkpoint = torch.load(path, weights_only=False, map_location='cpu')
            missing_keys, unexpected = model.load_state_dict(checkpoint['model'], strict=False)
            self.assertEqual(missing_keys, ['backbone.scale'])
            self.assertEqual(unexpected, [])
            optimizer.load_state_dict(checkpoint['optimizer'])
            del checkpoint
            with torch.no_grad():
                restored = model(flat)
            for actual, expected in zip(restored, prediction):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            resumed = next_step()
            for actual, expected in zip(resumed, continued):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(model.encoder.input_projection.weight[0, :8], sampled, rtol=0, atol=0)
            self.assertTrue(all(state['step'].item() == 2 for state in optimizer.state.values()))
            torch.testing.assert_close(backbone.scale, frozen_before, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
