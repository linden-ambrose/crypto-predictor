"""Spec-derived, synthetic CPU checks; these establish no forecasting skill."""
from unittest.mock import patch

import pytest
import torch
from torch import nn

from crypto_predictor.asset_set_model import (
    AssetRegistry, AssetSetConfig, AssetSetPhi4Model, set_mean_variance_loss,
)


def tiny_model(rank=0, seed=41, registry=None):
    from transformers import Phi3Config, Phi3Model
    torch.manual_seed(seed)
    config = Phi3Config(hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                       num_attention_heads=4, num_key_value_heads=2, vocab_size=32,
                       pad_token_id=0, bos_token_id=1, eos_token_id=2,
                       max_position_embeddings=32, original_max_position_embeddings=32,
                       resid_pdrop=0., embd_pdrop=0., attention_dropout=0.)
    config._attn_implementation = 'eager'
    base = Phi3Model(config).float().eval()
    model = AssetSetPhi4Model(base, registry or AssetRegistry(tuple(
        'coinbase_exchange:' + key for key in ('LTC-USD', 'BTC-USD', 'ETH-USD', 'SOL-USD'))),
        AssetSetConfig(input_size=7, hidden_size=16, adapter_rank=rank),
        encoder=nn.Linear(7, 16), test_only=True).eval()
    return model, base


def sample(n=4):
    generator = torch.Generator().manual_seed(109)
    return torch.randn(2, n, 7, generator=generator), torch.arange(n).repeat(2, 1), torch.ones(2, n, dtype=torch.bool)


def assert_outputs_equal(a, b):
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize('rank', [0, 8])
def test_permutation_equivariance_and_identity_follows_asset(rank):
    model, _ = tiny_model(rank)
    features, ids, available = sample()
    expected = model(features, ids, available)
    for permutation in (torch.tensor([3, 1, 0, 2]), torch.tensor([2, 0, 3, 1])):
        observed = model(features[:, permutation], ids[:, permutation], available[:, permutation])
        assert_outputs_equal(observed, tuple(x[:, permutation] for x in expected))
    changed = model(features, ids.flip(1), available)
    assert (changed[0] - expected[0]).abs().max() > 1e-5


@pytest.mark.parametrize('rank', [0, 8])
def test_every_available_asset_can_influence_every_other_asset(rank):
    model, _ = tiny_model(rank)
    features, ids, available = sample()
    baseline = model(features, ids, available)[0]
    # Each directed pair is checked, including later-to-earlier slot influence.
    for source in range(4):
        altered = features.clone()
        altered[:, source, 0] += 3
        changed = model(altered, ids, available)[0]
        for destination in range(4):
            assert (changed[:, destination] - baseline[:, destination]).abs().max() > 1e-7, (source, destination)


@pytest.mark.parametrize('rank', [0, 8])
def test_unavailable_nan_values_padding_allmasked_and_variable_set_size(rank):
    model, _ = tiny_model(rank)
    features, ids, available = sample()
    available[:, 2:] = False
    ids[:, 2:] = -1
    features[:, 2:] = float('nan')
    full = model(features, ids, available)
    short = model(features[:, :2], ids[:, :2], available[:, :2])
    for large, small in zip(full, short):
        assert torch.isfinite(large).all()
        torch.testing.assert_close(large[:, :2], small, rtol=2e-5, atol=2e-6)
        assert torch.equal(large[:, 2:], torch.zeros_like(large[:, 2:]))
    empty = model(torch.full_like(features, float('inf')), torch.full_like(ids, -1), torch.zeros_like(available))
    assert all(torch.equal(t, torch.zeros_like(t)) for t in empty)
    for n in (1, 2, 3, 4):
        assert all(t.shape == (2, n, 3) for t in model(*sample(n)))


def test_registry_rejects_unknown_duplicate_and_active_padding():
    model, _ = tiny_model()
    features, ids, available = sample()
    for bad in (torch.full_like(ids, -1), ids + 20, torch.zeros_like(ids)):
        with pytest.raises((ValueError, IndexError)):
            model(features, bad, available)
    with pytest.raises((ValueError, TypeError)):
        AssetRegistry(('coinbase_exchange:LTC-USD', 'coinbase_exchange:LTC-USD'))
    assert model.registry.index('coinbase_exchange:ETH-USD') == 2


def test_tiny_injection_is_explicit_and_production_dimensions_unchanged():
    model, base = tiny_model()
    assert AssetSetConfig().input_size == 17600
    assert AssetSetConfig().hidden_size == 5120
    with pytest.raises(ValueError):
        AssetSetPhi4Model(base, model.registry, AssetSetConfig(input_size=7, hidden_size=16), encoder=nn.Linear(7, 16))


def test_native_causal_rotary_path_bypassed_without_global_mutation():
    import transformers.models.phi3.modeling_phi3 as native
    model, base = tiny_model()
    forward_before = native.Phi3Model.forward
    rotary_before = native.apply_rotary_pos_emb
    original_is_causal = [layer.self_attn.is_causal for layer in base.layers]
    with patch.object(base, 'forward', side_effect=AssertionError('native model forward used')), \
         patch.object(base, '_update_causal_mask', side_effect=AssertionError('native causal mask used')), \
         patch.object(base.rotary_emb, 'forward', side_effect=AssertionError('native rotary used')), \
         patch.object(native, 'apply_rotary_pos_emb', side_effect=AssertionError('native rotary application used')):
        output = model(*sample())
        assert all(torch.isfinite(t).all() for t in output)
    assert native.Phi3Model.forward is forward_before
    assert native.apply_rotary_pos_emb is rotary_before
    assert [layer.self_attn.is_causal for layer in base.layers] == original_is_causal
    other, other_base = tiny_model(seed=99)
    assert all(layer.self_attn.is_causal for layer in other_base.layers)
    assert other_base(torch.tensor([[1, 2, 3]])).last_hidden_state.shape == (1, 3, 16)


def test_point_gradient_paths_variance_isolation_and_frozen_base():
    model, base = tiny_model(8)
    frozen = {name: p.detach().clone() for name, p in base.named_parameters()}
    features, ids, available = sample()
    mu, rho = model(features, ids, available)
    target = torch.ones_like(mu)
    losses = set_mean_variance_loss(mu, rho, target, torch.ones_like(mu, dtype=torch.bool), available)
    losses['uncertainty'].backward(retain_graph=True)
    assert all(p.grad is None or not p.grad.any() for name, p in model.named_parameters()
               if p.requires_grad and not name.startswith('head.variance_head.'))
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.head.variance_head.parameters())
    model.zero_grad(set_to_none=True)
    losses['point'].backward()
    for component in (model.encoder, model.asset_embedding, model.token_norm, model.head.mean_head):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in component.parameters())
    assert all(p.grad is None or not p.grad.any() for p in model.head.variance_head.parameters())
    adapter_grads = [p.grad for name, p in model.named_parameters() if p.requires_grad and ('lora' in name.lower() or 'adapter' in name.lower())]
    assert adapter_grads and any(g is not None and g.abs().sum() > 0 for g in adapter_grads)
    assert all(not p.requires_grad and p.grad is None and torch.equal(p, frozen[name]) for name, p in base.named_parameters())


def test_loss_intersects_masks_before_arithmetic_and_empty_is_skip():
    mu = torch.tensor([[[1., float('nan'), 3.], [float('nan')]*3]], requires_grad=True)
    rho = torch.tensor([[[0., float('inf'), 0.], [float('nan')]*3]], requires_grad=True)
    target = torch.tensor([[[2., float('nan'), 5.], [float('nan')]*3]])
    valid = torch.tensor([[[True, False, True], [True]*3]])
    available = torch.tensor([[True, False]])
    loss = set_mean_variance_loss(mu, rho, target, valid, available)
    torch.testing.assert_close(loss['point'], torch.tensor(1.25))
    loss['total'].backward()
    assert torch.isfinite(mu.grad).all() and torch.isfinite(rho.grad).all()
    assert not mu.grad[0, 1].any() and not rho.grad[0, 1].any()
    assert set_mean_variance_loss(mu, rho, target, torch.zeros_like(valid), available) is None


def test_timestamp_validation_rejects_unsynchronized_available_asset():
    from crypto_predictor.asset_set_model import validate_set_timestamps
    origin = torch.tensor([3600, 7200])
    row_times = origin[:, None].expand(2, 3).clone()
    available = torch.tensor([[True, True, False], [True, True, True]])
    row_times[0, 2] = -123  # padding timestamps cannot affect an active set
    validate_set_timestamps(origin, row_times, available)
    row_times[1, 0] -= 3600
    with pytest.raises(ValueError):
        validate_set_timestamps(origin, row_times, available)
    with pytest.raises(ValueError):
        validate_set_timestamps(origin + 1, origin[:, None].expand(2, 3) + 1, available)
    row_times = origin[:, None].expand(2, 3).clone()
    with pytest.raises(ValueError):
        validate_set_timestamps(origin, row_times, available,
                                availability_times=row_times + 61)


def test_qk_lora_zero_parity_and_exact_no_v_delta():
    from crypto_predictor.asset_set_attention import QKLoRA
    adapter = QKLoRA(16, 16, 8, rank=8, alpha=8, dropout=0.)
    hidden = torch.randn(2, 4, 16, requires_grad=True)
    q, k = adapter(hidden)
    assert torch.equal(q, torch.zeros_like(q)) and torch.equal(k, torch.zeros_like(k))
    assert {name for name, _ in adapter.named_parameters()} == {'q_A', 'q_B', 'k_A', 'k_B'}
    with torch.no_grad():
        adapter.q_B.fill_(.1); adapter.k_B.fill_(.2)
    q, k = adapter(hidden)
    assert q.abs().sum() > 0 and k.abs().sum() > 0
    fused = torch.randn(2, 4, 32)
    modified = torch.cat((fused[..., :16] + q, fused[..., 16:24] + k, fused[..., 24:]), dim=-1)
    assert torch.equal(modified[..., 24:], fused[..., 24:])
    plain, _ = tiny_model(0)
    adapted, _ = tiny_model(8)
    # Identical nonadapter trainables despite adapter initialization consuming RNG.
    state = plain.state_dict()
    adapted.load_state_dict({**adapted.state_dict(), **state})
    assert_outputs_equal(plain(*sample()), adapted(*sample()))


def test_actual_sdpa_qk_only_delta_full_attention_and_key_mask():
    from crypto_predictor import asset_set_attention as backend
    model, _ = tiny_model(8)
    features, ids, available = sample()
    available[:, -1] = False
    sdpa = backend.F.scaled_dot_product_attention
    calls = []
    def record(q, k, v, **kwargs):
        calls.append((q.detach().clone(), k.detach().clone(), v.detach().clone(), kwargs))
        return sdpa(q, k, v, **kwargs)
    with patch.object(backend.F, 'scaled_dot_product_attention', side_effect=record):
        model(features, ids, available)
    initial = calls[0]
    assert len(calls) == 2
    for _, _, _, kwargs in calls:
        assert kwargs['is_causal'] is False and kwargs['dropout_p'] == 0.
        assert torch.equal(kwargs['attn_mask'][:, 0, 0], available)
    with torch.no_grad():
        model.attention.adapters['0'].q_B.fill_(.1)
        model.attention.adapters['0'].k_B.fill_(.2)
    calls.clear()
    with patch.object(backend.F, 'scaled_dot_product_attention', side_effect=record):
        model(features, ids, available)
    changed = calls[0]
    assert not torch.equal(changed[0], initial[0])
    assert not torch.equal(changed[1], initial[1])
    assert torch.equal(changed[2], initial[2])  # actual first-layer V to SDPA


def test_attention_backend_fails_closed_on_unsupported_fused_layout():
    from crypto_predictor.asset_set_attention import PositionFreePhi4
    _, base = tiny_model()
    base.layers[1].self_attn.qkv_proj = nn.Linear(16, 31, bias=False)
    with pytest.raises(ValueError):
        PositionFreePhi4(base, test_only=True)
