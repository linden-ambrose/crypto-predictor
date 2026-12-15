"""CPU synthetic execution-equivalence checks; no predictive-value claim.

FP32 tolerances (2e-5 relative, 2e-6 absolute) allow reduction-order roundoff;
identical construction, state names, saved tensors and resumed updates are exact.
Three independently initialized layers and nonzero LoRA B matrices ensure that
late-bound checkpoint closures cannot accidentally pass a single-layer test.
"""
from unittest.mock import patch

import pytest
import torch
from torch import nn

import crypto_predictor.asset_set_checkpointed as candidate
from crypto_predictor.asset_set_checkpoint import (
    frozen_base_fingerprint, load_set_checkpoint, save_set_checkpoint,
)
from crypto_predictor.asset_set_model import (
    AssetRegistry, AssetSetConfig, AssetSetPhi4Model, set_mean_variance_loss,
)
from crypto_predictor.asset_set_optim import SetGPUAccumulatedCPUAdamW


def make(rank=8, *, checkpointed=True, enabled=True):
    from transformers import Phi3Config, Phi3Model
    torch.manual_seed(419)
    c = Phi3Config(hidden_size=16, intermediate_size=32, num_hidden_layers=3,
                   num_attention_heads=4, num_key_value_heads=2, vocab_size=32,
                   pad_token_id=0, bos_token_id=1, eos_token_id=2,
                   max_position_embeddings=32, original_max_position_embeddings=32,
                   resid_pdrop=0., embd_pdrop=0., attention_dropout=0.)
    c._attn_implementation = 'eager'
    base = Phi3Model(c).float().eval()
    cls = candidate.CheckpointedAssetSetPhi4Model if checkpointed else AssetSetPhi4Model
    kwargs = {'activation_checkpointing': enabled} if checkpointed else {}
    model = cls(base, AssetRegistry(('x:A', 'x:B', 'x:C', 'x:D')),
                AssetSetConfig(input_size=7, hidden_size=16, adapter_rank=rank),
                encoder=nn.Linear(7, 16), test_only=True, **kwargs).eval()
    # Exercise A gradients as well as B, with different adapters in each layer.
    with torch.no_grad():
        for i, adapter in enumerate(model.attention.adapters.values()):
            adapter.q_B.normal_(std=.01 * (i + 1))
            adapter.k_B.normal_(std=.02 * (i + 1))
    return model


def sample():
    x = torch.randn(2, 4, 7, generator=torch.Generator().manual_seed(71))
    ids = torch.arange(4).repeat(2, 1)
    available = torch.tensor([[True, True, True, False], [True, True, False, False]])
    ids[~available] = -1
    x[~available] = float('nan')
    return x, ids, available


def close(a, b):
    torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)


def loss(model, shift=0., micro=0):
    x, ids, available = sample()
    mu, rho = model(x + shift, ids, available)
    valid = torch.ones_like(mu, dtype=torch.bool)
    valid[:, :, micro:] = False
    valid[:, :, 0] = True
    target = torch.full_like(mu, .3)
    target[~valid] = float('nan')
    return set_mean_variance_loss(mu, rho, target, valid, available)


def update(model, opt, shift=0.):
    opt.zero_grad()
    for micro in (1, 3):
        result = loss(model, shift, micro)
        opt.accumulate_loss(result)
    opt.step()
    opt.zero_grad()


@pytest.mark.parametrize('rank', [0, 8])
def test_initialization_names_rng_predictions_gradients_and_adamw(rank):
    original = make(rank, checkpointed=False)
    rng = torch.get_rng_state().clone()
    model = make(rank)
    assert torch.equal(rng, torch.get_rng_state())
    assert model.state_dict().keys() == original.state_dict().keys()
    for name, value in model.state_dict().items():
        assert torch.equal(value, original.state_dict()[name]), name
    assert model.checkpoint_metadata() == dict(original.checkpoint_metadata(), activation_checkpointing='enabled')
    assert not torch.equal(model.backbone.layers[0].self_attn.qkv_proj.weight,
                           model.backbone.layers[2].self_attn.qkv_proj.weight)
    fingerprint = frozen_base_fingerprint(model)
    for a, b in zip(model(*sample()), original(*sample())):
        close(a, b)
    inputs = []
    for m in (original, model):
        x, ids, mask = sample()
        x.requires_grad_()
        m(x, ids, mask)[0].square().sum().backward()
        inputs.append(x.grad)
    close(*inputs)
    expected = dict(original.named_parameters())
    for name, p in model.named_parameters():
        other = expected[name]
        if name.startswith('head.variance_head.') or not p.requires_grad:
            assert p.grad is None and other.grad is None
        else:
            assert p.grad is not None and other.grad is not None, name
            close(p.grad, other.grad)
    opts = [SetGPUAccumulatedCPUAdamW(m) for m in (original, model)]
    for iteration in range(2):
        for m, opt in zip((original, model), opts):
            update(m, opt, iteration * .2)
        for name, p in model.named_parameters():
            close(p, expected[name])
        left, right = [opt.optimizer.state_dict() for opt in opts]
        assert left['param_groups'] == right['param_groups']
        for key, state in left['state'].items():
            for component, value in state.items():
                close(value, right['state'][key][component])
    assert frozen_base_fingerprint(model) == fingerprint
    assert all(p.grad is None for p in model.backbone.parameters())


@pytest.mark.parametrize('rank', [0, 8])
def test_masks_permutations_full_attention_no_rotary_and_variance_isolation(rank):
    model = make(rank)
    x, ids, mask = sample()
    with patch.object(model.backbone.rotary_emb, 'forward', side_effect=AssertionError('RoPE')):
        expected = model(x, ids, mask)
        permutation = torch.tensor([3, 1, 0, 2])
        actual = model(x[:, permutation], ids[:, permutation], mask[:, permutation])
        for a, b in zip(actual, expected):
            close(a, b[:, permutation])
        changed = x.clone()
        changed[0, 2] += 4
        assert (model(changed, ids, mask)[0][0, 0] - expected[0][0, 0]).abs().max() > 1e-7
    all_masked = model(torch.full_like(x, float('nan')), torch.full_like(ids, -1), torch.zeros_like(mask))
    assert all(torch.equal(v, torch.zeros_like(v)) for v in all_masked)
    assert set_mean_variance_loss(*all_masked, torch.zeros_like(all_masked[0]),
                                 torch.ones_like(all_masked[0], dtype=torch.bool), torch.zeros_like(mask)) is None
    result = loss(model, micro=3)
    result['uncertainty'].backward()
    for name, p in model.named_parameters():
        if name.startswith('head.variance_head.'):
            assert p.grad is not None and torch.isfinite(p.grad).all()
        else:
            assert p.grad is None or torch.count_nonzero(p.grad) == 0, name


@pytest.mark.parametrize('rank', [0, 8])
def test_checkpoint_resume_strict_execution_flag_and_exact_next_update(tmp_path, rank):
    model = make(rank)
    opt = SetGPUAccumulatedCPUAdamW(model)
    update(model, opt)
    path = tmp_path / 'candidate.pt'
    preprocessing = {'fixture': 'synthetic-only'}
    save_set_checkpoint(path, model, opt, preprocessing=preprocessing,
                        target_scales={key: [1., 1., 1.] for key in model.registry.keys},
                        progress={'step': 1, 'sampler': {'cursor': 2}})
    rng = torch.get_rng_state().clone()
    update(model, opt, .1)
    resumed = make(rank)
    resumed_opt = SetGPUAccumulatedCPUAdamW(resumed)
    load_set_checkpoint(path, resumed, resumed_opt, expected_preprocessing=preprocessing)
    assert torch.equal(rng, torch.get_rng_state())
    update(resumed, resumed_opt, .1)
    for name, p in model.state_dict().items():
        assert torch.equal(p, resumed.state_dict()[name]), name
    for other in (make(rank, enabled=False), make(rank, checkpointed=False)):
        with pytest.raises(ValueError, match='provenance'):
            load_set_checkpoint(path, other, SetGPUAccumulatedCPUAdamW(other))
    for flag in (None, 'disabled', True, False, 1, 0, 'true'):
        payload = torch.load(path, weights_only=False)
        if flag is None:
            del payload['metadata']['activation_checkpointing']
        else:
            payload['metadata']['activation_checkpointing'] = flag
        torch.save(payload, tmp_path / 'bad-execution.pt')
        with pytest.raises(ValueError, match='provenance'):
            load_set_checkpoint(tmp_path / 'bad-execution.pt', resumed, resumed_opt)


def test_checkpoint_called_per_layer_with_explicit_contract_only_when_grad_enabled():
    model = make()
    with patch.object(candidate, 'checkpoint', wraps=candidate.checkpoint) as spy:
        loss(model, micro=3)['total'].backward()
        assert spy.call_count == 3
        assert all(call.kwargs == {'use_reentrant': False, 'preserve_rng_state': True}
                   for call in spy.call_args_list)
    for m in (model, make(enabled=False)):
        with patch.object(candidate, 'checkpoint', side_effect=AssertionError('unexpected checkpoint')):
            with torch.no_grad():
                m(*sample())
            if not m.activation_checkpointing:
                loss(m, micro=3)['total'].backward()


def test_flag_requires_boolean():
    reference = make(checkpointed=False)
    with pytest.raises(TypeError, match='boolean'):
        candidate.CheckpointedAssetSetPhi4Model(reference.backbone, reference.registry,
                                               reference.config, activation_checkpointing=1,
                                               encoder=nn.Linear(7, 16), test_only=True)


def test_unequal_valid_cell_accumulation_matches_explicit_weighted_loss():
    accumulated, direct = make(), make()
    opt = SetGPUAccumulatedCPUAdamW(accumulated, mean_clip=1e6, variance_clip=1e6)
    expected = [loss(direct, shift=.1 * i, micro=m) for i, m in enumerate((1, 3))]
    counts = [r['valid_cells'] for r in expected]
    assert counts == [5, 15]
    (sum(r['total'] * r['valid_cells'] for r in expected) / sum(counts)).backward()
    for i, m in enumerate((1, 3)):
        opt.accumulate_loss(loss(accumulated, shift=.1 * i, micro=m))
    opt.finalize_gradients()
    for name, p in accumulated.named_parameters():
        if p.requires_grad:
            close(p.grad, dict(direct.named_parameters())[name].grad)


def test_nonreentrant_adapter_gradients_without_input_gradients_and_backward_rng():
    model = make()
    hidden = torch.randn(1, 4, 16)
    assert not hidden.requires_grad
    mask = torch.ones(1, 4, dtype=torch.bool)
    rng = torch.get_rng_state().clone()
    model.attention(hidden, mask).square().sum().backward()
    assert torch.equal(rng, torch.get_rng_state())
    for adapter in model.attention.adapters.values():
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in adapter.parameters())
