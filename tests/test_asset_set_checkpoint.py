"""Strict synthetic checkpoint/resume checks; no official weights or datasets."""
import random

import numpy as np
import pytest
import torch

from crypto_predictor.asset_set_checkpoint import load_set_checkpoint, save_set_checkpoint
from crypto_predictor.asset_set_model import AssetRegistry, set_mean_variance_loss
from crypto_predictor.asset_set_optim import SetGPUAccumulatedCPUAdamW
from test_asset_set_model import tiny_model, sample, assert_outputs_equal


PREPROCESSING = {'version': 'synthetic-only-v1', 'fit_cutoff': '2024-07-01T00:00:00Z',
                 'per_asset': {'coinbase_exchange:LTC-USD': {'center': 0., 'scale': 1.}}}
SCALES = {'coinbase_exchange:' + key: [0.1, 0.2, 0.3]
          for key in ('LTC-USD', 'BTC-USD', 'ETH-USD', 'SOL-USD')}
PROGRESS = {'epoch': 2, 'step': 7, 'sampler': {'seed': 91, 'cursor': 3, 'permutation': [2, 0, 3, 1]}}


def update(model, optimizer, shift=0.):
    optimizer.zero_grad()
    features, ids, available = sample()
    mu, rho = model(features + shift, ids, available)
    losses = set_mean_variance_loss(mu, rho, torch.ones_like(mu) * .3,
                                   torch.ones_like(mu, dtype=torch.bool), available)
    optimizer.accumulate_loss(losses['total'], mu.numel())
    optimizer.step()
    optimizer.zero_grad()


def save(path, model, optimizer):
    save_set_checkpoint(path, model, optimizer, preprocessing=PREPROCESSING,
                        target_scales=SCALES, progress=PROGRESS)


def test_checkpoint_roundtrip_optimizer_masters_rng_and_exact_next_update(tmp_path):
    model, _ = tiny_model(8)
    optimizer = SetGPUAccumulatedCPUAdamW(model)
    update(model, optimizer)
    expected_outputs = model(*sample())
    path = tmp_path / 'set.pt'
    random.seed(115); np.random.seed(116); torch.manual_seed(117)
    save(path, model, optimizer)
    expected_rng = (random.random(), np.random.random(), torch.rand(4))
    update(model, optimizer, .2)
    expected_next = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    restored, _ = tiny_model(8)
    restored_optimizer = SetGPUAccumulatedCPUAdamW(restored)
    payload = load_set_checkpoint(path, restored, restored_optimizer, expected_preprocessing=PREPROCESSING)
    assert payload is not None
    assert_outputs_equal(restored(*sample()), expected_outputs)
    actual_rng = (random.random(), np.random.random(), torch.rand(4))
    assert actual_rng[:2] == expected_rng[:2]
    torch.testing.assert_close(actual_rng[2], expected_rng[2], rtol=0, atol=0)
    for _, parameter, master in restored_optimizer.pairs:
        torch.testing.assert_close(parameter, master, rtol=0, atol=0)
    update(restored, restored_optimizer, .2)
    for name, parameter in restored.named_parameters():
        if parameter.requires_grad:
            torch.testing.assert_close(parameter, expected_next[name], rtol=0, atol=0)


def test_checkpoint_is_exclusive_and_rejects_preprocessing_registry_and_base_mismatch(tmp_path):
    model, _ = tiny_model()
    optimizer = SetGPUAccumulatedCPUAdamW(model)
    path = tmp_path / 'set.pt'
    save(path, model, optimizer)
    before = path.read_bytes()
    with pytest.raises((FileExistsError, ValueError)):
        save(path, model, optimizer)
    assert path.read_bytes() == before
    with pytest.raises(ValueError):
        load_set_checkpoint(path, model, optimizer, expected_preprocessing={'wrong': True})
    changed_registry = AssetRegistry(tuple(reversed(model.registry.keys)))
    changed, _ = tiny_model(registry=changed_registry)
    with pytest.raises(ValueError):
        load_set_checkpoint(path, changed, SetGPUAccumulatedCPUAdamW(changed))
    changed_base, _ = tiny_model(seed=42)
    with pytest.raises(ValueError):
        load_set_checkpoint(path, changed_base, SetGPUAccumulatedCPUAdamW(changed_base))


def test_partial_accumulation_checkpoint_is_rejected(tmp_path):
    model, _ = tiny_model()
    optimizer = SetGPUAccumulatedCPUAdamW(model)
    features, ids, available = sample()
    mu, rho = model(features, ids, available)
    losses = set_mean_variance_loss(mu, rho, torch.ones_like(mu), torch.ones_like(mu, dtype=torch.bool), available)
    optimizer.accumulate_loss(losses['total'], mu.numel())
    with pytest.raises((ValueError, RuntimeError)):
        save(tmp_path / 'partial.pt', model, optimizer)


def test_optimizer_covers_each_trainable_once_with_approved_rates():
    model, _ = tiny_model(8)
    optimizer = SetGPUAccumulatedCPUAdamW(model)
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    observed = [id(p) for _, p, _ in optimizer.pairs]
    assert len(observed) == len(set(observed)) and set(observed) == expected
    for group in optimizer.param_groups:
        assert group['lr'] == {'encoder': 3e-4, 'mean': 3e-4, 'variance': 1e-4}[group['group_name']]
        assert group['weight_decay'] == 1e-4
        assert group['betas'] == (.9, .999) and group['eps'] == 1e-8 and group['foreach'] is False


@pytest.mark.parametrize('corruption', ['missing_trainable', 'extra_trainable', 'missing_optimizer', 'bad_scales', 'missing_rng', 'bad_config'])
def test_strict_checkpoint_rejects_missing_or_incompatible_components(tmp_path, corruption):
    model, _ = tiny_model(8)
    optimizer = SetGPUAccumulatedCPUAdamW(model)
    path = tmp_path / 'original.pt'
    save(path, model, optimizer)
    payload = torch.load(path, weights_only=False)
    assert set(payload['trainables']) == {name for name, p in model.named_parameters() if p.requires_grad}
    assert not any(name.startswith('backbone.') for name in payload['trainables'])
    assert payload['progress'] == PROGRESS
    assert payload['preprocessing'] == PREPROCESSING and payload['target_scales'] == SCALES
    if corruption == 'missing_trainable':
        payload['trainables'].pop(next(iter(payload['trainables'])))
    elif corruption == 'extra_trainable':
        payload['trainables']['unregistered.weight'] = torch.zeros(1)
    elif corruption == 'missing_optimizer':
        payload.pop('optimizer')
    elif corruption == 'bad_scales':
        payload['target_scales']['coinbase_exchange:LTC-USD'] = [1., -1., 1.]
    elif corruption == 'missing_rng':
        payload.pop('rng')
    elif corruption == 'bad_config':
        payload['metadata']['config']['adapter_rank'] = 0
    damaged = tmp_path / 'damaged.pt'
    torch.save(payload, damaged)
    with pytest.raises((ValueError, KeyError)):
        load_set_checkpoint(damaged, model, optimizer)


def test_accumulation_weights_actual_valid_cells_not_microsteps():
    model, _ = tiny_model(8)
    reference, _ = tiny_model(8)
    optimizer = SetGPUAccumulatedCPUAdamW(model, mean_clip=1e6, variance_clip=1e6)
    features, ids, available = sample()
    weighted = []
    for count, shift in ((1, 0.), (9, .7)):
        valid = torch.zeros(2, 4, 3, dtype=torch.bool)
        valid.reshape(-1)[:count] = True
        mu, rho = model(features + shift, ids, available)
        loss = set_mean_variance_loss(mu, rho, torch.ones_like(mu), valid, available)
        optimizer.accumulate_loss(loss, count)
        ref_mu, ref_rho = reference(features + shift, ids, available)
        ref_loss = set_mean_variance_loss(ref_mu, ref_rho, torch.ones_like(ref_mu), valid, available)
        weighted.append(ref_loss['total'] * count)
    (sum(weighted) / 10).backward()
    optimizer.finalize_gradients()
    expected = dict(reference.named_parameters())
    for name, _, master in optimizer.pairs:
        torch.testing.assert_close(master.grad, expected[name].grad, rtol=2e-5, atol=2e-6)


def test_variance_clipping_cannot_rescale_shared_gradients_and_empty_skip():
    model, _ = tiny_model()
    other, _ = tiny_model()
    first = SetGPUAccumulatedCPUAdamW(model)
    second = SetGPUAccumulatedCPUAdamW(other)
    assert first.accumulate_loss(None) is False
    assert first.pending_microsteps == 0 and not first.state
    for optimizer, variance_scale in ((first, 1.), (second, 1e8)):
        for name, parameter, _ in optimizer.pairs:
            parameter.grad = torch.ones_like(parameter) * (variance_scale if name.startswith('head.variance_head.') else 1.)
        optimizer.accumulate_gradients(valid_cells=1)
        optimizer.finalize_gradients()
    for (name, _, a), (_, _, b) in zip(first.pairs, second.pairs):
        if not name.startswith('head.variance_head.'):
            torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)


@pytest.mark.parametrize('corruption', ['missing_moment', 'moment_shape', 'negative_second_moment', 'bad_python_rng', 'bad_numpy_rng', 'bad_torch_rng'])
def test_malformed_resume_is_rejected_before_trainable_mutation(tmp_path, corruption):
    source, _ = tiny_model(8)
    optimizer = SetGPUAccumulatedCPUAdamW(source)
    update(source, optimizer)
    original = tmp_path / 'source.pt'
    save(original, source, optimizer)
    payload = torch.load(original, weights_only=False)
    if corruption == 'missing_moment':
        payload['optimizer']['native']['state'].pop(next(iter(payload['optimizer']['native']['state'])))
    elif corruption == 'moment_shape':
        next(iter(payload['optimizer']['native']['state'].values()))['exp_avg'] = torch.zeros(1)
    elif corruption == 'negative_second_moment':
        next(iter(payload['optimizer']['native']['state'].values()))['exp_avg_sq'].fill_(-1.)
    elif corruption == 'bad_python_rng':
        payload['rng']['python'] = ('invalid',)
    elif corruption == 'bad_numpy_rng':
        payload['rng']['numpy'] = ('invalid',)
    elif corruption == 'bad_torch_rng':
        payload['rng']['torch'] = torch.tensor([1.])
    damaged = tmp_path / 'damaged.pt'
    torch.save(payload, damaged)
    target, _ = tiny_model(8)
    target_optimizer = SetGPUAccumulatedCPUAdamW(target)
    before = {n: p.detach().clone() for n, p in target.named_parameters()}
    with pytest.raises((ValueError, TypeError, RuntimeError)):
        load_set_checkpoint(damaged, target, target_optimizer)
    for name, parameter in target.named_parameters():
        torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)
