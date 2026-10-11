"""Fake causal backbone gates prove wrapper semantics, never actual Phi4 fit."""
from types import SimpleNamespace
import unittest
import torch
from torch import nn
from crypto_predictor.phi4_model import Phi4ForecastModel

torch.set_num_threads(1)


class FakeCausalBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=32, use_cache=True)
        self.mix = nn.Linear(32, 32)
        self.calls = []

    def forward(self, inputs_embeds=None, **kwargs):
        self.calls.append((inputs_embeds, kwargs))
        # Explicit causal prefix context, no vocabulary logits.
        denom = torch.arange(1, inputs_embeds.shape[1]+1, device=inputs_embeds.device)[None, :, None]
        hidden = torch.tanh(self.mix(inputs_embeds.cumsum(dim=1) / denom))
        return SimpleNamespace(last_hidden_state=hidden)


class PhiWrapperGates(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(71)
        self.backbone = FakeCausalBackbone()
        self.model = Phi4ForecastModel(self.backbone)
        self.x = torch.randn(1, 2, 3, 10)
        self.missing = torch.zeros_like(self.x, dtype=torch.bool)

    def test_context_precedes_queries_and_cache_disabled(self):
        outputs = self.model(self.x, self.missing, context_tokens=16)
        embeds, kwargs = self.backbone.calls[-1]
        self.assertEqual(tuple(embeds.shape), (1, 18, 32))
        torch.testing.assert_close(embeds[:, -2:], self.model.readout_queries(torch.tensor([[0, 1]])), atol=0, rtol=0)
        self.assertIs(kwargs.get('use_cache'), False)
        self.assertTrue(all(tuple(x.shape) == (1, 2, 3) for x in outputs))
        # Any explicit padding mask must permit every context key.
        mask = kwargs.get('attention_mask')
        if mask is not None and mask.ndim == 2:
            self.assertTrue(mask[:, :16].bool().all())

    def test_context_budget_cannot_omit_numerical_cells(self):
        with self.assertRaises(ValueError):
            self.model(torch.randn(1, 2, 9, 10), torch.zeros(1, 2, 9, 10, dtype=torch.bool), context_tokens=16)

    def test_frozen_backbone_preserves_encoder_gradients_and_updates(self):
        before = {n: p.detach().clone() for n, p in self.backbone.named_parameters()}
        self.assertTrue(all(not p.requires_grad for p in self.backbone.parameters()))
        trainable = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
        self.assertTrue(trainable)
        self.assertFalse(any(n.startswith('backbone.') for n, _ in trainable))
        optimizer = torch.optim.Adam([p for _, p in trainable], lr=.01)
        outputs = self.model(self.x, self.missing)
        loss = sum(x.square().mean() for x in outputs)
        loss.backward()
        encoders = [(n, p) for n, p in trainable if 'encoder' in n]
        self.assertTrue(encoders)
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for _, p in encoders))
        self.assertGreater(sum(p.grad.abs().sum().item() for _, p in encoders), 0)
        encoder_before = {n: p.detach().clone() for n, p in encoders}
        optimizer.step()
        self.assertTrue(any(not torch.equal(p, encoder_before[n]) for n, p in encoders))
        for n, p in self.backbone.named_parameters():
            torch.testing.assert_close(p, before[n], rtol=0, atol=0)

    def test_queries_access_all_asset_context_and_missing_values_ignored(self):
        x = self.x.clone().requires_grad_(True)
        self.model(x, self.missing)[0][0, 0].sum().backward()
        self.assertGreater(x.grad[0, 0].abs().sum().item(), 0)
        self.assertGreater(x.grad[0, 1].abs().sum().item(), 0)
        missing = self.missing.clone()
        missing[:, :, 0, 0] = True
        poison = self.x.clone()
        poison[missing] = 1e10
        for a, b in zip(self.model(self.x, missing), self.model(poison, missing)):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
