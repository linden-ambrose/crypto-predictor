"""CPU-only audit of the pair trainer arithmetic/state (spec part 2) and tests of the fixed-example
learning-rate diagnostic and its one-shot launcher (spec parts 3-5).

No GPU, CUDA, Phi-4 load, gpu_job launch, router call or .env read: the model is the lightweight CPU
double (pair_preflight.tiny_double); routers, subprocesses, the GPU lock and clocks are fakes; the
key wrapper is executed only with an intercepted open/execv and a fake value. Synthetic stores test
mechanics only; bounded real-store checks read the approved stores read-only. Nothing here is
forecasting evidence; double timings and losses are not evidence.
"""
import copy
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from crypto_predictor import multiasset_contracts as C
from crypto_predictor import multiasset_sets as M
from crypto_predictor import pair_preflight as P
from crypto_predictor import pair_trainer as T
from crypto_predictor import pair_diagnostic as D
from crypto_predictor.highres_contracts import HighResGrid
from crypto_predictor.highres_memory import ADAMW_PRESET
from crypto_predictor.multiasset_store import build_asset_store, load_asset_store

pytest.importorskip('transformers', reason='asset-set model needs Transformers 4.51.3 (.venv-backbone)')
import torch  # noqa: E402
from crypto_predictor.asset_set_model import set_mean_variance_loss  # noqa: E402
from crypto_predictor.asset_set_optim import SetGPUAccumulatedCPUAdamW, set_parameter_groups  # noqa: E402
from crypto_predictor.mean_variance import mean_variance_loss, variance_from_rho  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
KEYS = P.PAIR_REGISTRY
OPERATOR_ID = 'claude-code:11111111-2222-3333-4444-555555555555/agent-a0123456789abcdef'
REVIEWER_ID = 'claude-code:11111111-2222-3333-4444-555555555555/agent-afedcba9876543210'
PRODUCER_ID = 'claude-code:11111111-2222-3333-4444-555555555555/agent-a1111111111111111'
FAKE_VALUE = 'fake-value-never-real-7d1c'


def ts(*args):
    return int(datetime(*args, tzinfo=timezone.utc).timestamp())


def grid(product, seed):
    opens = np.arange(ts(2024, 4, 1), ts(2024, 7, 20), 300, dtype=np.int64)
    rng = np.random.default_rng(seed)
    close = np.exp(4 + seed * .1 + np.cumsum(rng.normal(0, 1e-3, len(opens))))
    close[np.arange(len(opens)) % 1999 == 7] = np.nan
    volume = 100 + np.arange(len(opens)) % 23.
    candles = np.column_stack((close * .999, close * 1.001, close, close, np.where(np.isfinite(close), volume, np.nan)))
    return HighResGrid(opens, candles, 'fixture-v1', dict(
        product_id=product, asset=product, venue=C.VENUE, verified=True,
        first_verified_open=int(opens[0]), provenance={'fixture': 'synthetic-only'}))


@pytest.fixture(scope='module')
def pair(tmp_path_factory):
    root = tmp_path_factory.mktemp('pair')
    stores = {}
    for seed, product in enumerate(P.PAIR, 1):
        build_asset_store(grid(product, seed), root / product, product)
        stores[product] = load_asset_store(root / product, product)
    return stores, M.SynchronizedSets(stores, P.PAIR, registry_keys=KEYS)


@pytest.fixture(scope='module')
def sets(pair):
    torch.set_num_threads(1)
    return pair[1]


def small_config():
    return D.diagnostic_config(effective_batch=8, monitor_origins=4, subset_origins=2, test_only=True)


def inputs_for(sets, origins, context='joint'):
    parts = [P.arm_inputs(sets.batch('fit', origins[i:i + M.MAX_BATCH_ORIGINS]), context, KEYS)
             for i in range(0, len(origins), M.MAX_BATCH_ORIGINS)]
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def forward_loss(model, inputs):
    mu, rho = model(inputs['features'], inputs['asset_ids'], inputs['input_available'])
    return set_mean_variance_loss(mu, rho, inputs['target'], inputs['target_valid'], inputs['input_available'])


def accumulate(model, optimizer, sets, origins):
    for origin in origins:
        optimizer.accumulate_loss(forward_loss(model, inputs_for(sets, [origin])))
    return {n: g.clone() for n, g in optimizer.gradients().items()}


def pooled_gradients(model, sets, origins):
    for p in model.parameters():
        p.grad = None
    forward_loss(model, inputs_for(sets, origins))['total'].backward()
    result = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    for p in model.parameters():
        p.grad = None
    return result


def mixed_origin(sets):
    """A fit origin whose available assets carry both valid and invalid (NaN) target cells."""
    for origin in sets.eligible_origins('fit')[::-1]:
        b = sets.batch('fit', [origin])
        cells = b['input_available'][..., None] & np.ones_like(b['target_valid'])
        if (cells & b['target_valid']).any() and (cells & ~b['target_valid']).any():
            return int(origin)
    raise AssertionError('fixture lacks a mixed-validity origin')


# ================================================================ STEP 1: CPU audit (spec part 2)

def test_audit_point_gradient_cannot_be_suppressed_by_predicted_variance():
    torch.manual_seed(0)
    target = torch.randn(4, 2, 3); valid = torch.rand(4, 2, 3) > .2
    grads = []
    for rho_value in (-20., 0., 20.):
        mu = torch.randn(4, 2, 3, generator=torch.Generator().manual_seed(1)).requires_grad_()
        rho = torch.full((4, 2, 3), rho_value, requires_grad=True)
        loss = mean_variance_loss(mu, rho, target, valid)
        loss['total'].backward()
        grads.append(mu.grad.clone())
        expected = torch.where(valid, (mu.detach() - target) / valid.sum(), torch.zeros_like(target))
        assert torch.allclose(mu.grad, expected, rtol=1e-6, atol=1e-8)       # d point / d mu only
    assert torch.equal(grads[0], grads[1]) and torch.equal(grads[1], grads[2])  # variance-independent


def test_audit_uncertainty_gradients_never_enter_the_mean_or_shared_path(sets):
    model = P.tiny_double(8)
    inputs = inputs_for(sets, sets.epoch_order('fit', seed=7, epoch=0)[:6].tolist())
    def grads(key):
        for p in model.parameters():
            p.grad = None
        forward_loss(model, inputs)[key].backward()
        return {n: (None if p.grad is None else p.grad.clone()) for n, p in model.named_parameters() if p.requires_grad}
    total, point, uncertainty = grads('total'), grads('point'), grads('uncertainty')
    for name in total:
        if name.startswith('head.variance_head.'):
            assert point[name] is None or not point[name].any()                 # point never trains variance
            assert torch.equal(total[name], uncertainty[name])
        else:
            assert uncertainty[name] is None or not uncertainty[name].any()     # detached: no shared/mean path
            assert torch.equal(total[name], point[name])


def test_audit_valid_cell_normalization_over_256_microsteps_equals_pooled_mean(sets):
    origins = sets.epoch_order('fit', seed=7, epoch=0)[:256].tolist()
    model = P.tiny_double(8)
    optimizer = SetGPUAccumulatedCPUAdamW(model, mean_clip=1e30, variance_clip=1e30)   # isolate normalization
    accumulated = accumulate(model, optimizer, sets, origins)
    cells, _ = T.origin_cells(sets, 'fit', origins)
    assert optimizer.valid_cells == int(cells.sum()) and optimizer._counted_microsteps == 256
    assert len(set(cells.sum(axis=(1, 2)).tolist())) > 1            # unequal per-microstep cells (weighting matters)
    pooled = pooled_gradients(model, sets, origins)
    for name, grad in accumulated.items():
        ref = pooled[name]
        if not ref.any():
            assert not grad.any(); continue
        rel = float((grad - ref).norm() / ref.norm())
        assert rel < 1e-4, (name, rel)                                 # no double normalization or summation
    # Discriminates the failure modes: summation (x cells) and double normalization (/ cells) are far off.
    name = 'head.mean_head.weight'
    for wrong in (pooled[name] * optimizer.valid_cells, pooled[name] / optimizer.valid_cells):
        assert float((accumulated[name] - wrong).norm() / wrong.norm()) > .5


def test_audit_clipping_is_once_per_update_per_group_on_the_normalized_gradient(sets):
    origins = sets.epoch_order('fit', seed=7, epoch=0)[:24].tolist()
    model = P.tiny_double(8)
    optimizer = SetGPUAccumulatedCPUAdamW(model)
    assert (optimizer.mean_clip, optimizer.variance_clip) == (1., 1.)
    clipped = accumulate(model, optimizer, sets, origins)
    pooled = pooled_gradients(model, sets, origins)
    variance = [n for n in pooled if n.startswith('head.variance_head.')]
    shared = [n for n in pooled if n not in variance]
    assert set(variance) == {'head.variance_head.weight', 'head.variance_head.bias'}
    assert any(n.startswith('attention.adapters.') for n in shared) and 'head.mean_head.weight' in shared
    for names, key in ((shared, 'mean_shared'), (variance, 'variance')):
        norm = float(torch.sqrt(sum(pooled[n].double().square().sum() for n in names)))
        assert math.isclose(optimizer.last_clip_norms[key], norm, rel_tol=1e-4)   # pre-clip norm of normalized grads
        coefficient = min(1., 1. / (norm + 1e-6))
        assert coefficient < 1. or key == 'variance'                       # the shared clip is active here
        for n in names:
            expected = pooled[n] * coefficient
            assert float((clipped[n] - expected).norm()) <= 1e-4 * float(expected.norm()) + 1e-12, n


def test_audit_nan_targets_contribute_no_loss_or_gradient(sets):
    origin = mixed_origin(sets)
    model = P.tiny_double(8)
    base = inputs_for(sets, [origin])
    invalid = ~base['target_valid']
    assert torch.isnan(base['target'][invalid]).any()
    results = []
    for fill in (None, 1e6, -3.):
        inputs = dict(base)
        if fill is not None:
            inputs['target'] = torch.where(invalid, torch.full_like(base['target'], fill), base['target'])
        for p in model.parameters():
            p.grad = None
        loss = forward_loss(model, inputs)
        loss['total'].backward()
        results.append((float(loss['total']), loss['valid_cells'],
                        {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}))
    assert math.isfinite(results[0][0])
    for other in results[1:]:
        assert other[:2] == results[0][:2]
        assert all(torch.equal(other[2][n], results[0][2][n]) for n in results[0][2])


def _fit_scales(store):
    partitions = np.asarray(store['partitions']); valid = np.asarray(store['validlabels'], dtype=bool)
    targets = np.asarray(store['targets'], dtype=np.float64)
    fit = (partitions == 0) & valid.any(axis=1)
    return np.maximum(np.sqrt(np.sum(np.where(valid[fit], targets[fit], 0) ** 2, axis=0) / valid[fit].sum(axis=0)), 1e-4)


def test_audit_target_standardization_uses_fit_only_scales_per_asset_horizon(pair, sets):
    stores, _ = pair
    for j, product in enumerate(P.PAIR):
        assert np.allclose(sets.target_scales[j], _fit_scales(stores[product]), rtol=1e-12, atol=0)
        tampered = dict(stores[product])
        targets = np.array(stores[product]['targets'], dtype=np.float64)
        later = np.asarray(stores[product]['partitions']) > 0
        targets[later] *= 50.                                            # non-fit labels never enter the scales
        tampered['targets'] = targets
        assert np.array_equal(M._validate_store(product, tampered)[3], sets.target_scales[j])
        targets = np.array(stores[product]['targets'], dtype=np.float64)
        targets[np.asarray(stores[product]['partitions']) == 0] *= 2.      # a fit change is detected
        tampered['targets'] = targets
        with pytest.raises(ValueError, match='fit-only scales'):
            M._validate_store(product, tampered)
    origin = mixed_origin(sets)
    b = sets.batch('fit', [origin])
    valid = b['target_valid']
    assert np.allclose(b['targets'][valid], (b['targets_raw'] / sets.target_scales[None])[valid].astype(np.float32))


def test_audit_variance_floor_and_initial_variance():
    floor = T.OBJECTIVE['variance_floor']
    v = variance_from_rho(torch.tensor([-1e4, -50., 0., 50.]), floor)
    assert (v >= torch.tensor(floor, dtype=torch.float32)).all() and torch.isfinite(v).all()
    assert float(v[0]) == float(torch.tensor(floor, dtype=torch.float32))      # exactly the (float32) floor
    model = P.tiny_double(8)
    assert not model.head.variance_head.weight.any()
    assert variance_from_rho(model.head.variance_head.bias.detach(), floor).allclose(torch.ones(3))


def test_audit_optimizer_groups_membership_and_actual_rates():
    model = P.tiny_double(8)
    groups, names = set_parameter_groups(model)
    trainable = [(n, p) for n, p in model.named_parameters(remove_duplicate=False) if p.requires_grad]
    assert sum(len(v) for v in groups.values()) == len(trainable) == len({id(p) for _, p in trainable})
    assert not any(n.startswith('backbone.') for n, _ in trainable)
    assert all(n.startswith(('encoder.', 'asset_embedding.', 'token_norm.', 'attention.adapters.')) for n in names['encoder'])
    assert any(n.startswith('attention.adapters.') for n in names['encoder'])            # LoRA in the encoder rate group
    assert names['mean'] == ['head.mean_head.weight', 'head.mean_head.bias']
    assert names['variance'] == ['head.variance_head.weight', 'head.variance_head.bias']
    optimizer = SetGPUAccumulatedCPUAdamW(model)
    actual = {g['group_name']: g for g in optimizer.optimizer.param_groups}
    assert {k: g['lr'] for k, g in actual.items()} == {'encoder': .0003, 'mean': .0003, 'variance': .0001}
    assert {k: g['lr'] for k, g in actual.items()} == ADAMW_PRESET['learning_rates']
    for g in actual.values():
        assert (g['weight_decay'], g['betas'], g['eps'], g['foreach'], g['amsgrad'], g['maximize']) == (
            1e-4, (.9, .999), 1e-8, False, False, False)
    # Production adapter count (40 layers; q 5120x5120, k 1280x5120 via rank 8): the documented 5,324,800.
    assert 40 * (8 * 5120 + 5120 * 8 + 8 * 5120 + 1280 * 8) == 5324800


def snapshot_params(model):
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


def test_audit_first_adamw_step_moves_each_parameter_by_about_lr_and_lora_semantics(sets):
    order = sets.epoch_order('fit', seed=7, epoch=0)
    model = P.tiny_double(8); model.train(); model.backbone.eval()
    optimizer = SetGPUAccumulatedCPUAdamW(model)
    old = snapshot_params(model)
    T.train_update(model, optimizer, sets, order[:8], 'joint', registry_keys=KEYS)
    assert T._optimizer_steps(optimizer) == [1]
    lr_of = {n: g['lr'] for g in optimizer.optimizer.param_groups for n in optimizer.group_names[g['group_name']]}
    for name, p, shadow in optimizer.pairs:
        state = optimizer.state[shadow]
        assert int(state['step']) == 1                                   # every parameter stepped once (incl. LoRA A)
        g = state['exp_avg'] / .1                                        # m1 = (1-beta1) g
        lr = lr_of[name]
        expected = -lr * (1e-4 * old[name] + g / (g.abs() + 1e-8))       # decoupled decay + bias-corrected step
        assert torch.allclose(p.detach() - old[name], expected, rtol=1e-3, atol=1e-7), name
        delta = (p.detach() - old[name]).abs()
        if name.endswith(('q_A', 'k_A')):
            assert not g.any()                                           # B = 0 => zero A gradient at step 1
            assert float((delta / old[name].abs().clamp_min(1e-30)).max()) <= 1.2e-7   # decay only (float32 ulp)
        elif name.endswith(('q_B', 'k_B')):
            assert not old[name].any() and float(delta.max()) <= lr * (1 + 1e-6)
            assert bool((delta > 0).all())                               # zero-init B: every element moves,
            # by lr*|g|/(|g|+eps): ~lr when |g| >> eps=1e-8, damped when the clipped |g| is near eps (seen here)
        elif name == 'encoder.weight':
            moved = (delta / lr)[g != 0]
            assert moved.numel() > 1000 and float(torch.median(moved)) == pytest.approx(1., abs=2e-3)   # ~lr, not lr*|g|
            assert float(((delta / lr)[g == 0]).max()) < 1e-3              # zero-gradient inputs (e.g. flags) do not move
    second = snapshot_params(model)
    T.train_update(model, optimizer, sets, order[8:16], 'joint', registry_keys=KEYS)
    name = 'attention.adapters.0.q_A'
    shadow = next(s for n, _, s in optimizer.pairs if n == name)
    m, v = optimizer.state[shadow]['exp_avg'], optimizer.state[shadow]['exp_avg_sq']   # m1 = v1 = 0 for A
    lr = lr_of[name]
    expected = -lr * (1e-4 * second[name] + (m / (1 - .9 ** 2)) / ((v / (1 - .999 ** 2)).sqrt() + 1e-8))
    delta = snapshot_params(model)[name] - second[name]
    assert delta.abs().max() > 0 and torch.allclose(delta, expected, rtol=1e-3, atol=1e-7)
    # first nonzero gradient at step 2: at most (0.1/0.19)/sqrt(0.001/0.001999) = 0.744 lr per element (|g| >> eps)
    assert float((delta.abs() / lr).max()) <= .1 / .19 / math.sqrt(.001 / (1 - .999 ** 2)) + 1e-3


def test_audit_stale_gradients_refused_and_unaffordable_accumulation_never_steps(sets):
    order = sets.epoch_order('fit', seed=7, epoch=0)
    model = P.tiny_double(8); model.train(); model.backbone.eval()
    optimizer = SetGPUAccumulatedCPUAdamW(model)
    before = P._optimizer_fingerprint(optimizer)
    model.encoder.weight.grad = torch.zeros_like(model.encoder.weight)
    with pytest.raises(RuntimeError, match='uncommitted accumulation'):
        T.train_update(model, optimizer, sets, order[:8], 'joint', registry_keys=KEYS)
    model.encoder.weight.grad = None
    clock = iter(range(10 ** 6)).__next__
    state = {}
    with pytest.raises(P.InsufficientBudget):
        T.train_update(model, optimizer, sets, order[:8], 'joint', registry_keys=KEYS, clock=lambda: float(clock()),
                       deadline=20., state=state)
    assert state['optimizer_stepped'] is False and state['gradients_discarded'] is True
    assert P._optimizer_fingerprint(optimizer) == before and not optimizer.state
    assert all(p.grad is None and s.grad is None for _, p, s in optimizer.pairs) and optimizer.valid_cells == 0
    result = T.train_update(model, optimizer, sets, order[:8], 'joint', registry_keys=KEYS)
    assert result['optimizer_steps_after'] == [1] and all(p.grad is None for _, p, _ in optimizer.pairs)


def test_audit_independent_reshape_has_identical_cells_and_loss_scaling(sets):
    origins = sets.epoch_order('fit', seed=7, epoch=0)[:5].tolist()
    joint, independent = inputs_for(sets, origins, 'joint'), inputs_for(sets, origins, 'independent')
    torch.manual_seed(3)
    mu, rho = torch.randn(5, 2, 3), torch.randn(5, 2, 3)
    a = set_mean_variance_loss(mu, rho, joint['target'], joint['target_valid'], joint['input_available'])
    b = set_mean_variance_loss(mu.reshape(10, 1, 3), rho.reshape(10, 1, 3), independent['target'],
                               independent['target_valid'], independent['input_available'])
    assert a['valid_cells'] == b['valid_cells'] and all(torch.equal(a[k], b[k]) for k in ('total', 'point', 'uncertainty'))


def test_audit_attention_inputs_depend_only_on_input_availability(sets, monkeypatch):
    origin = mixed_origin(sets)
    batch = sets.batch('fit', [origin])
    flipped = dict(batch, target_valid=~batch['target_valid'], targets=np.zeros_like(batch['targets']))
    a, b = M.to_model_inputs(batch, registry_keys=KEYS), M.to_model_inputs(flipped, registry_keys=KEYS)
    for key in ('features', 'asset_ids', 'input_available'):
        assert torch.equal(a[key], b[key])                               # labels never reach model inputs
    masks = []
    original = torch.nn.functional.scaled_dot_product_attention
    def spy(*args, **kwargs):
        masks.append(kwargs['attn_mask'].clone()); return original(*args, **kwargs)
    monkeypatch.setattr(torch.nn.functional, 'scaled_dot_product_attention', spy)
    model = P.tiny_double(8)
    available = torch.tensor([[True, False]])
    with torch.no_grad():
        model(a['features'], a['asset_ids'], available)
    assert masks and all(torch.equal(m, available[:, None, None, :]) for m in masks)


def test_audit_prior_reload_record_is_value_equality_not_a_bitwise_check():
    source = (REPO / 'crypto_predictor/pair_trainer.py').read_text()
    assert 'prediction_exactly_equal=all(e == 0 for e in errors)' in source        # max-abs == 0, not torch.equal/bytes
    path = Path('/home/linde/Desktop/crypto-predictor/runs/pair-trainer-v1/actual-verification/manifest.json')
    if not path.is_file():
        pytest.skip('prior verification manifest not present')
    checks = json.loads(path.read_text())['verification']['reload']['checks']
    assert checks['prediction_max_abs'] == [0.0, 0.0] and checks['prediction_exactly_equal'] is True
    assert checks['prediction_tolerance'] == 1e-5 and 'no bitwise' in checks['claim']


# ================================================================ diagnostic contract and plan

def test_rates_a_are_the_actual_trainer_rates_and_b_exactly_one_tenth():
    config = D.diagnostic_config()
    a, b = (br['learning_rates'] for br in config['branches'])
    assert a == ADAMW_PRESET['learning_rates'] == {'encoder': .0003, 'mean': .0003, 'variance': .0001}
    assert b == {k: v * .1 for k, v in a.items()} == {'encoder': 2.9999999999999997e-05, 'mean': 2.9999999999999997e-05,
                                                       'variance': 1e-05}
    assert a['encoder'] / a['variance'] == pytest.approx(b['encoder'] / b['variance'], rel=1e-12)
    assert config['branch_order'] == ['A', 'B'] and config['arm'] == 'd_joint_qk_lora8' and config['adapter_rank'] == 8
    assert config['effective_batch_sets'] == 256 and config['scratch_updates_maximum'] == 4
    with pytest.raises(ValueError, match='effective batch 256'):
        D.diagnostic_config(effective_batch=64)
    with pytest.raises(ValueError, match='two approved'):
        D.rates(.5)
    with pytest.raises(ValueError, match='differs'):
        D.check_config(dict(config, branch_order=['B', 'A']))
    model = P.tiny_double(8)
    for name, scale in D.BRANCHES:
        optimizer = D.DiagnosticSetAdamW(model, rate_scale=scale)
        assert {g['group_name']: g['lr'] for g in optimizer.param_groups} == D.rates(scale)
        assert [n for n, _, _ in optimizer.pairs] == [n for n, _, _ in SetGPUAccumulatedCPUAdamW(model).pairs]
        with pytest.raises(RuntimeError, match='never checkpointed'):
            optimizer.state_dict()
        optimizer.param_groups[0]['lr'] *= 2
        with pytest.raises(ValueError, match='rate'):
            optimizer._validate_native(optimizer.param_groups)


def test_plan_is_frozen_disjoint_and_contains_no_labels(sets):
    config = small_config()
    plan = D.build_plan(sets, config)
    order = sets.epoch_order('fit', seed=7, epoch=0)
    b1, b2 = plan['batches']
    assert b1['origins'] == order[:8].tolist() and b2['origins'] == order[8:16].tolist()
    assert plan['monitor']['origins'] == order[16:20].tolist()
    assert b1['subset']['origins'] == b1['origins'][:2] and b2['subset']['origins'] == b2['origins'][:2]
    training = set(b1['origins']) | set(b2['origins'])
    assert len(training) == 16 and not training & set(plan['monitor']['origins'])
    assert plan['overlap']['monitor_training_origins'] == 0
    assert all(isinstance(t, str) and t.endswith('Z') for t in plan['monitor']['origins_utc'])
    def keys(value):
        if isinstance(value, dict):
            return set(value) | set().union(*(keys(v) for v in value.values()))
        return set().union(*(keys(v) for v in value)) if isinstance(value, list) else set()
    assert not keys(plan) & {'targets', 'targets_raw', 'target', 'point', 'uncertainty', 'loss', 'predictions'}
    assert D.check_plan(sets, plan, config) == P.digest(plan)
    forged = copy.deepcopy(plan); forged['monitor']['origins'][0] = b1['origins'][0]
    with pytest.raises(ValueError, match='differs'):
        D.check_plan(sets, forged, config)
    with pytest.raises(ValueError, match='prior scratch schedule'):
        D.build_plan(sets, config, expected_batch_sha256=('0' * 64, '1' * 64))
    summary = D.validate_batches(sets, plan)
    assert summary['monitor']['valid_cells'] == plan['monitor']['valid_cells']


def real_sets():
    from scripts.pair_preflight import shared_root
    root = shared_root(REPO)
    index = REPO / P.INDEX if (REPO / P.INDEX).is_file() else root / P.INDEX   # a worktree may lack the docs index
    if not index.is_file() or not all((root / P.STORE / p / 'metadata.json').is_file() for p in P.PAIR):
        pytest.skip('approved real stores/index not present')
    return P.open_pair(root / P.STORE, index)[1]


def test_real_plan_reproduces_the_prior_scratch_batches():
    sets = real_sets()
    plan = D.build_plan(sets, expected_batch_sha256=D.EXPECTED_BATCH_SHA256)
    assert [b['origins_sha256'] for b in plan['batches']] == list(D.EXPECTED_BATCH_SHA256)
    assert [(b['start_position'], b['end_position']) for b in plan['batches']] == [(0, 256), (256, 512)]
    assert (plan['monitor']['start_position'], plan['monitor']['count']) == (512, 32)
    assert plan['monitor']['valid_cells'] == 192 and plan['fit_eligible_origins'] == 48173
    assert all(t < C.FIT_END for b in plan['batches'] for t in b['origins']) and max(plan['monitor']['origins']) < C.FIT_END
    verification = T.verification_plan(sets)
    assert [u['origins_sha256'] for u in verification['updates']] == list(D.EXPECTED_BATCH_SHA256)


# ================================================================ measurement and instrumentation

def state_hash(model, optimizer):
    digest = hashlib.sha256(P._optimizer_fingerprint(optimizer).encode())
    for n, p in model.named_parameters():
        digest.update(n.encode()); digest.update(p.detach().contiguous().numpy().tobytes())
        digest.update(b'grad' if p.grad is not None else b'none')
    for n, m in model.named_modules():
        digest.update((n + str(m.training)).encode())
    digest.update(D.rng_sha256().encode())
    digest.update(repr((optimizer.pending_microsteps, optimizer.valid_cells, optimizer.timings['microsteps'])).encode())
    return digest.hexdigest()


def test_same_example_measurement_is_read_only_and_deterministic(sets):
    order = sets.epoch_order('fit', seed=7, epoch=0)
    model = P.tiny_double(8); model.train(); model.backbone.eval()
    optimizer = D.DiagnosticSetAdamW(model, rate_scale=1.)
    T.train_update(model, optimizer, sets, order[:8], 'joint', registry_keys=KEYS)
    model.train(); model.backbone.eval()
    torch.manual_seed(11); np.random.seed(3); random.seed(5)
    before = state_hash(model, optimizer)
    first = D.measure(model, sets, order[16:20].tolist())
    assert state_hash(model, optimizer) == before
    second = D.measure(model, sets, order[16:20].tolist())
    assert state_hash(model, optimizer) == before
    assert {k: v for k, v in first.items() if k != 'seconds'} == {k: v for k, v in second.items() if k != 'seconds'}
    assert first['valid_cells'] == int(T.origin_cells(sets, 'fit', order[16:20])[0].sum())
    assert first['finite'] and first['mode'] == 'eval/no_grad' and first['point'] >= 0
    assert set(first['point_by_asset_horizon']) == set(P.PAIR)


def run_pair_of_updates(sets, optimizer_factory, instrumented):
    order = sets.epoch_order('fit', seed=7, epoch=0)
    torch.manual_seed(123); np.random.seed(5); random.seed(9)
    model = P.tiny_double(8)
    optimizer = optimizer_factory(model)
    results = []
    for u in (1, 2):
        model.train(); model.backbone.eval()
        window = order[(u - 1) * 8:u * 8].tolist()
        if instrumented:
            D.measure(model, sets, window[:2])
            recorder = D.AccumulationRecorder(sets, window)
            with recorder.attach(model):
                result = T.train_update(model, optimizer, sets, window, 'joint', registry_keys=KEYS)
            recorder.summary(result['fit_objective'])
            D.measure(model, sets, window[:2]); D.measure(model, sets, order[16:20].tolist())
        else:
            result = T.train_update(model, optimizer, sets, window, 'joint', registry_keys=KEYS)
        results.append({k: result[k] for k in ('fit_objective', 'clip_norms', 'gradient_group_norm_sums',
                                                'sampled_update_group_max_abs', 'valid_cells')})
    return P._optimizer_fingerprint(optimizer), D.rng_sha256(), results, {n: m.training for n, m in model.named_modules()}


def test_instrumentation_does_not_change_gradients_normalization_rng_or_modes(sets):
    production = run_pair_of_updates(sets, SetGPUAccumulatedCPUAdamW, False)
    instrumented = run_pair_of_updates(sets, lambda m: D.DiagnosticSetAdamW(m, rate_scale=1.), True)
    assert production == instrumented                                   # bitwise trainables/moments, RNG, logs, modes
    plain_b = run_pair_of_updates(sets, lambda m: D.DiagnosticSetAdamW(m, rate_scale=.1, instrument=False), False)
    instrumented_b = run_pair_of_updates(sets, lambda m: D.DiagnosticSetAdamW(m, rate_scale=.1), True)
    assert plain_b == instrumented_b and plain_b[0] != production[0]


def test_lowrank_delta_norm_is_exact():
    g = torch.Generator().manual_seed(4)
    b_new, b_old = torch.randn(40, 8, generator=g), torch.randn(40, 8, generator=g)
    a_new, a_old = torch.randn(8, 30, generator=g), torch.randn(8, 30, generator=g)
    dense = float((b_new.double() @ a_new.double() - b_old.double() @ a_old.double()).norm())
    assert D.lowrank_delta_norm(b_new, a_new, b_old, a_old) == pytest.approx(dense, rel=1e-10)
    assert D.lowrank_delta_norm(b_new, a_new, torch.zeros_like(b_old), a_old) == pytest.approx(
        D.lowrank_norm(b_new, a_new), rel=1e-12)
    assert D.relative_update(.3, 0., .3) == 1. and D.relative_update(0., 0., 0.) is None


# ================================================================ the diagnostic end to end (CPU double)

def run_small(sets, **kwargs):
    config = small_config()
    plan = D.build_plan(sets, config)
    report, snapshots = {}, []
    D.run_diagnostic(sets=sets, plan=plan, config=config, build_model=P.tiny_double, release=lambda: None,
                     report=report, commit=lambda: snapshots.append(copy.deepcopy(report)), **kwargs)
    return plan, report, snapshots


def test_branches_share_initial_state_and_batches_and_differ_only_in_rate(sets):
    plan, report, _ = run_small(sets)
    json.dumps(report, allow_nan=False)
    assert report['status'] == 'passed' and report['comparison']['status'] == 'complete'
    assert report['scratch_updates'] == 4 and report['checkpoints_written'] == 0
    a, b = report['branches']['A'], report['branches']['B']
    assert b['reset_equality']['all_equal'] and b['reset_equality']['param_groups_except_lr_equal']
    assert a['reset']['initial_trainables_sha256'] == b['reset']['initial_trainables_sha256']
    assert a['reset']['rng_sha256_after_construction'] == b['reset']['rng_sha256_after_construction']
    assert b['initial_prediction_equality']['bytes_equal'] and b['initial_prediction_equality']['values_equal']
    assert a['monitor_initial'] == {**b['monitor_initial'], 'seconds': a['monitor_initial']['seconds']}
    lr_a = {g['group']: g['lr'] for g in a['reset']['param_groups']}
    lr_b = {g['group']: g['lr'] for g in b['reset']['param_groups']}
    assert lr_b == {k: v * .1 for k, v in lr_a.items()} and lr_a == ADAMW_PRESET['learning_rates']
    for u in range(2):
        ea, eb = a['updates'][u], b['updates'][u]
        assert ea['origins_sha256'] == eb['origins_sha256'] == plan['batches'][u]['origins_sha256']
        assert ea['trainer']['valid_cells'] == eb['trainer']['valid_cells'] == plan['batches'][u]['valid_cells']
        assert ea['subset_before']['origins_sha256'] == ea['subset_after']['origins_sha256'] == eb['subset_before']['origins_sha256']
        assert ea['trainer']['optimizer_steps_after'] == [u + 1]
        assert abs(ea['accumulation']['consistency_max_abs']) < 1e-5
        for entry in (ea, eb):
            inst = entry['instrumentation']
            assert set(inst['families']) == set(D.FAMILIES) and inst['lora']['effective_delta_w_norm_q'] > 0
            assert set(inst['clip']) == {'mean_shared', 'variance'}
    # Same examples, identical inputs: update-1 subset_before identical in both branches.
    assert a['updates'][0]['subset_before'] == {**b['updates'][0]['subset_before'],
                                                 'seconds': a['updates'][0]['subset_before']['seconds']}
    # First AdamW step ~ lr per element: B's encoder update is 0.1 x A's; zero-initialized B is defined.
    fa, fb = a['updates'][0]['instrumentation']['families'], b['updates'][0]['instrumentation']['families']
    assert fb['encoder']['update_norm'] / fa['encoder']['update_norm'] == pytest.approx(.1, rel=2e-2)
    assert .5 < fa['encoder']['update_max_abs_over_lr'] <= 1. + 1e-4     # bounded by lr (eps damps tiny clipped |g|)
    assert fa['Q_B']['zero_initialized_before'] and fa['Q_B']['relative_update'] == 1.
    assert fa['Q_A']['gradient_norm_post_clip'] == 0.


def test_plan_is_bound_before_any_measurement_and_mismatches_refused(sets):
    plan, report, snapshots = run_small(sets)
    first = next(i for i, s in enumerate(snapshots) if s.get('plan_sha256') == P.digest(plan))
    measured = next(i for i, s in enumerate(snapshots) if any(b.get('monitor_initial') for b in s.get('branches', {}).values()))
    assert first < measured and 'branches' in snapshots[first] and not snapshots[first]['branches']
    other = D.build_plan(sets, D.diagnostic_config(effective_batch=8, monitor_origins=4, subset_origins=3, test_only=True))
    with pytest.raises(ValueError, match='different config'):
        D.run_diagnostic(sets=sets, plan=other, config=small_config(), build_model=P.tiny_double,
                         release=lambda: None, report={}, commit=lambda: None)


class JumpClock:
    def __init__(self):
        self.t = 1000.
    def __call__(self):
        self.t += .001
        return self.t


def test_branch_b_not_admitted_is_labelled_incomplete_and_a_is_preserved(sets):
    clock = JumpClock()
    deadline = clock.t + D.sequence_estimate()['total'] + 1.
    report = {}
    def commit():
        if (report.get('branches', {}).get('A') or {}).get('status') == 'completed' and clock.t < deadline - 5:
            clock.t = deadline - 5.
    config = small_config(); plan = D.build_plan(sets, config)
    D.run_diagnostic(sets=sets, plan=plan, config=config, build_model=P.tiny_double, release=lambda: None,
                     report=report, commit=commit, clock=clock, deadline=deadline)
    assert report['status'] == 'stopped_incomplete' and report['comparison']['status'] == 'incomplete'
    assert report['branches']['A']['completed_updates'] == 2 and report['branches']['B']['status'] == 'not_admitted'
    assert report['comparison']['completed_updates'] == {'A': 2, 'B': 0} and report['scratch_updates'] == 2
    assert 'branch_B:insufficient_budget' in report['stop_reasons']


def test_unaffordable_accumulation_is_discarded_and_labelled_incomplete(sets):
    clock = JumpClock()
    deadline = clock.t + D.sequence_estimate()['total'] + 1.
    report = {}
    def commit():
        updates = (report.get('branches', {}).get('A') or {}).get('updates') or []
        if len(updates) == 2 and updates[1].get('status') == 'accumulating' and clock.t < deadline - 5:
            clock.t = deadline - 5.
    config = small_config(); plan = D.build_plan(sets, config)
    D.run_diagnostic(sets=sets, plan=plan, config=config, build_model=P.tiny_double, release=lambda: None,
                     report=report, commit=commit, clock=clock, deadline=deadline)
    entry = report['branches']['A']['updates'][1]
    assert entry['status'] == 'discarded_insufficient_budget' and entry['optimizer_stepped'] is False
    assert entry['gradients_discarded'] is True and 'B' not in report['branches']
    assert report['comparison']['status'] == 'incomplete' and report['scratch_updates'] == 1


def test_whole_comparison_not_admitted_runs_nothing(sets):
    clock = JumpClock()
    config = small_config(); plan = D.build_plan(sets, config)
    built = []
    report = {}
    D.run_diagnostic(sets=sets, plan=plan, config=config, build_model=lambda r: built.append(r), release=lambda: None,
                     report=report, commit=lambda: None, clock=clock, deadline=clock.t + 10.)
    assert built == [] and report['comparison']['status'] == 'incomplete' and report['scratch_updates'] == 0
    assert 'insufficient_budget_for_branch_A' in report['stop_reasons']
    # Branch A fits but the estimated full comparison does not: A starts, the projection is recorded.
    clock = JumpClock()
    report = {}
    estimate = D.sequence_estimate()
    D.run_diagnostic(sets=sets, plan=plan, config=config, build_model=P.tiny_double, release=lambda: None,
                     report=report, commit=lambda: None, clock=clock,
                     deadline=clock.t + (estimate['parts']['branch'] + estimate['total']) / 2)
    assert report['admission']['admitted'] and report['admission']['complete_comparison_projected'] is False
    assert report['branches']['A']['completed_updates'] == 2


def test_reset_equality_failure_stops_before_branch_b_is_compared(sets, monkeypatch):
    calls = []
    def build(rank):
        calls.append(rank)
        model = P.tiny_double(rank)
        if len(calls) == 2:
            with torch.no_grad():
                model.encoder.weight.view(-1)[0].add_(1.)            # simulated carry-over
        return model
    config = small_config(); plan = D.build_plan(sets, config)
    report = {}
    with pytest.raises(RuntimeError, match='reset equality'):
        D.run_diagnostic(sets=sets, plan=plan, config=config, build_model=build, release=lambda: None,
                         report=report, commit=lambda: None)
    assert report['branches']['B']['status'] == 'failed_reset_equality'
    assert not report['branches']['B']['reset_equality']['fields']['initial_trainables_sha256']
    assert report['branches']['A']['completed_updates'] == 2


# ================================================================ launcher: wrapper, environment, bindings

WRAPPER_HARNESS = r'''
import builtins, hashlib, io, os, sys
path, expected, env_text, record = sys.argv[1:5]
data = open(path, 'rb').read()
assert hashlib.sha256(data).hexdigest() == expected, 'wrapper bytes differ'
real_open = builtins.open
opened = []
def fake_open(name, mode='r', *args, **kwargs):
    opened.append((str(name), mode))
    if str(name) == '/home/linde/Desktop/crypto-predictor/.env' and mode == 'r':
        return io.StringIO(env_text)
    raise PermissionError('wrapper attempted another open: %r %r' % (name, mode))
calls = []
def fake_execv(program, argv):
    calls.append((program, list(argv)))
    with real_open(record, 'w') as stream:
        stream.write(repr(dict(calls=calls, chdir=chdirs, opened=opened,
                               key_set=os.environ.get('FASTINO_API_KEY') == 'fake-value-never-real-7d1c')))
    raise SystemExit(0)
chdirs = []
os.execv = fake_execv
os.chdir = lambda p: chdirs.append(p)
sys.argv = [path, '/venv/python', '/repo/scripts/pair_diagnostic.py', 'launch']
namespace = dict(__name__='__main__', __builtins__=dict(vars(builtins), open=fake_open))
exec(compile(data, path, 'exec'), namespace)
'''


def wrapper_path():
    from scripts.pair_preflight import shared_root
    path = shared_root(REPO) / 'runs/pair-trainer-v1/with_key.py'
    if not path.is_file():
        pytest.skip('reviewed key wrapper not present')
    return path


@pytest.mark.parametrize('env_text,expected', [
    ('OTHER=1\nexport FASTINO_API_KEY="%s"\n' % FAKE_VALUE, True), ('OTHER=1\n', False)])
def test_key_wrapper_prints_only_a_boolean_execs_the_command_and_stores_nothing(tmp_path, env_text, expected):
    path = wrapper_path()
    record = tmp_path / 'record.txt'
    work = tmp_path / 'cwd'; work.mkdir()
    env = {k: v for k, v in os.environ.items() if k != 'FASTINO_API_KEY'}
    result = subprocess.run([sys.executable, '-I', '-c', WRAPPER_HARNESS, str(path), '49a419ac24094df2bd10d794845560048ab960e95860d97b14aed29f314c0f95',
                             env_text, str(record)], capture_output=True, text=True, cwd=work, env=env, timeout=60)
    assert result.returncode == 0, result.stderr
    assert result.stdout == 'provider key propagated to launcher: %s\n' % expected and result.stderr == ''
    assert FAKE_VALUE not in result.stdout + result.stderr
    info = eval(record.read_text())
    assert info['calls'] == [('/venv/python', ['/venv/python', '/repo/scripts/pair_diagnostic.py', 'launch'])]
    assert info['chdir'] == ['/home/linde/Desktop/crypto-predictor'] and info['key_set'] is expected
    assert info['opened'] == [('/home/linde/Desktop/crypto-predictor/.env', 'r')]     # read-only, nothing written
    assert sorted(p.name for p in work.iterdir()) == []


def test_wrapper_byte_binding_rejects_altered_bytes(tmp_path, monkeypatch):
    from scripts import pair_diagnostic as S
    path = wrapper_path()
    root = tmp_path / 'root'
    (root / 'runs/pair-trainer-v1').mkdir(parents=True)
    shutil.copyfile(path, root / S.WRAPPER[0])
    record = S.verify_wrapper(root)
    assert record['sha256'] == S.WRAPPER[1] and 'not retroactively' in record['historical_gap']
    (root / S.WRAPPER[0]).write_bytes(path.read_bytes() + b'\n')
    with pytest.raises(ValueError, match='wrapper bytes differ'):
        S.verify_wrapper(root)
    (root / S.WRAPPER[0]).unlink(); (root / S.WRAPPER[0]).symlink_to(path)
    with pytest.raises(ValueError, match='wrapper bytes differ'):
        S.verify_wrapper(root)


def test_prohibited_name_diagnostic_records_names_and_booleans_never_values():
    from scripts import pair_diagnostic as S
    env = dict(PATH='/bin', FASTINO_API_KEY=FAKE_VALUE, HF_TOKEN=FAKE_VALUE, DB_PASSWORD=FAKE_VALUE, HOME='/h')
    record = S.prohibited_name_diagnostic(env)
    text = json.dumps(record)
    assert FAKE_VALUE not in text
    assert record['prohibited_name_count'] == 3 and record['known_names_present']['FASTINO_API_KEY'] is True
    child = S.TS.child_environment(env)
    clean = S.prohibited_name_diagnostic(child)
    assert clean['any_prohibited_present'] is False and clean['prohibited_name_count'] == 0
    assert FAKE_VALUE not in json.dumps(child)


def test_dry_run_refuses_visible_gpu(monkeypatch, tmp_path):
    from scripts import pair_diagnostic as S
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    with pytest.raises(SystemExit, match='CUDA_VISIBLE_DEVICES'):
        S.dry_run(tmp_path / 'r.json')


# ---------------------------------------------------------------- fake routers, receipts and launch

def main_root():
    from scripts.pair_preflight import shared_root
    return shared_root(REPO)


def evidence_root(tmp_path):
    from scripts import pair_diagnostic as S
    main = main_root()
    data = tmp_path / 'data-root'
    for name in (P.FULL_VERIFY[0], P.HOST_BOUNDARY[0], P.SCOPED_ROUTER_CONFIG[0], S.STOP_RECEIPT,
                 S.TS.PREFLIGHT_MANIFEST[0], S.WRAPPER[0]):
        if not (main / name).is_file():
            pytest.skip('immutable evidence not present: ' + name)
        (data / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(main / name, data / name)
    return data


class Ledger:
    def __init__(self, statuses):
        self.statuses, self.prepared, self.invoked, self.built = statuses, [], [], []


def faithful_router_class(ledger, scoped):
    class FaithfulRouter:
        actual_model = 'claude-opus-5-5'
        def __init__(self, root=None, config=None, state_dir=None, client=None):
            self.label = 'scoped' if config is not None and config == scoped else 'default'
            ledger.built.append((self.label, client))
        def _approved(self, entry):
            return entry['status'] == 'verified' and entry.get('valid', True) and entry.get('approved_under') in (None, self.label)
        def status(self, task_id):
            entry = ledger.statuses[task_id]
            return dict(task_id=task_id, status=entry['status'], independently_approved=self._approved(entry),
                        invocation=copy.deepcopy(entry.get('invocation')))
        def prepare(self, task, live=False):
            if any(not self._approved(ledger.statuses.get(d, dict(status='absent'))) for d in task['dependencies']):
                raise RuntimeError('Subtask dependency incomplete; do not start')
            ledger.prepared.append((task['task_id'], live, self.label))
            return dict(source='glide', approved_route=dict(task_id=task['task_id'], specialist='systems',
                                                            model='claude-opus-5-5', reasoning_effort='high'))
        def record_invocation(self, task_id, agent_id, runtime_path=None):
            ledger.invoked.append((task_id, agent_id))
            ledger.statuses[task_id] = dict(status='invoked', invocation=dict(agent_id=agent_id))
            return dict(agent_id=agent_id, actual_model=self.actual_model, actual_reasoning_effort=None)
    return FaithfulRouter


@pytest.fixture
def script(tmp_path, monkeypatch, pair):
    from scripts import pair_diagnostic as S
    from scripts import pair_preflight as SP
    data = evidence_root(tmp_path)
    run = tmp_path / 'run'; run.mkdir()
    names = dict(RUN=run, OUTPUT=run / 'actual-diagnostic', QA_RECEIPT=run / 'code-qa-receipt.json',
                 AUTHORIZATION=run / 'gpu-authorization.json', DRY_RUN=run / 'dry-run.json',
                 GPU_TASK=run / 'gpu.task.json', OPERATOR=run / 'gpu-operator.json', ROUTE=run / 'gpu.route.json',
                 IDENTITY=run / 'gpu.identity.json', LAUNCH=run / 'gpu-launch.json', PROCESS=run / 'gpu-process.json',
                 EXECUTION=run / 'gpu.execution.json', LOG=run / 'gpu-job.log', CLEANUP=run / 'cleanup-receipt.json',
                 PRECHECK_FAILURE=run / 'child-precheck-failure.json', DATA=data)
    for name, value in names.items():
        monkeypatch.setattr(S, name, value)
    monkeypatch.setattr(SP, 'DATA', data)
    monkeypatch.setattr(S, 'open_sets', lambda root=None: pair)
    # The synthetic stores cannot reproduce the real batches: bind the fixture's own schedule instead.
    small = small_config()
    monkeypatch.setattr(D, 'diagnostic_config', lambda **kw: copy.deepcopy(small))
    monkeypatch.setattr(D, 'EXPECTED_BATCH_SHA256', tuple(b['origins_sha256'] for b in D.build_plan(pair[1], small)['batches']))
    bound = {}
    for task, (_, files) in S.BYTE_BOUND_APPROVALS.items():
        worktree = tmp_path / ('approved-' + task)
        for name in files:
            (worktree / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPO / name, worktree / name)
        bound[task] = (str(worktree), files)
    monkeypatch.setattr(S, 'BYTE_BOUND_APPROVALS', bound)
    import crypto_predictor.task_router as TR
    from crypto_predictor.routing_policy import load_config
    statuses = {t: dict(status='verified', approved_under='scoped', invocation=dict(agent_id=PRODUCER_ID + t[:3]))
                for t in set(bound) | set(S.STATUS_APPROVALS)}
    statuses[S.CODE_TASK_ID]['invocation']['agent_id'] = PRODUCER_ID
    statuses[S.QA_TASK_ID] = dict(status='verified', invocation=dict(agent_id=REVIEWER_ID))
    ledger = Ledger(statuses)
    Router = faithful_router_class(ledger, load_config(data / P.SCOPED_ROUTER_CONFIG[0]))
    monkeypatch.setattr(TR, 'Router', Router)
    monkeypatch.setattr(SP, '_host_router_class', lambda: Router)
    return S, run, data, ledger


def genuine_dry_run(S, sets, data):
    config = D.diagnostic_config()
    plan = D.build_plan(sets, config)
    return dict(status='passed', mode='cpu_dry_run', schema=S.DRY_RUN_SCHEMA, binding_set=S.binding_set(),
                cuda_initialized=False, config=config,
                config_sha256=P.digest(config), sources=T.source_hashes(S.ROOT, D.SOURCES), code_root=str(S.ROOT),
                data_root=str(data), plan=plan, plan_sha256=P.digest(plan), batch_validation=D.validate_batches(sets, plan),
                full_verify=dict(sha256=P.FULL_VERIFY[1]), preflight_evidence=S.TS.validate_preflight_evidence(data),
                stop_receipt=dict(sha256=P.sha256_file(data / S.STOP_RECEIPT)), key_wrapper=S.verify_wrapper(data),
                double=dict(status='passed', comparison='complete', reset_equal=True))


def write_bindings(S, run, data, sets, tmp_path, dry=None):
    report = tmp_path / 'qa.md'; report.write_text('PASS\n')
    (run / 'code-qa-receipt.json').write_text(json.dumps(dict(
        status='PASS', open_conditions=[], task_id=S.CODE_TASK_ID, qa_task_id=S.QA_TASK_ID,
        reviewer_actor=REVIEWER_ID, source_hashes=T.source_hashes(S.ROOT, D.SOURCES), report_path=str(report),
        report_sha256=hashlib.sha256(report.read_bytes()).hexdigest())))
    dry = genuine_dry_run(S, sets, data) if dry is None else dry
    (run / 'dry-run.json').write_text(json.dumps(dry))
    auth = S.expected_authorization(P.sha256_file(run / 'dry-run.json'), dry, P.sha256_file(run / 'code-qa-receipt.json'))
    auth['operator_agent_id'] = OPERATOR_ID
    (run / 'gpu-authorization.json').write_text(json.dumps(auth))
    (run / 'gpu.task.json').write_text(json.dumps(dict(task_id=S.GPU_TASK_ID, owner='systems', gpu=True,
                                                       dependencies=[S.CODE_TASK_ID])))
    (run / 'gpu-operator.json').write_text(json.dumps(dict(agent_id=OPERATOR_ID)))
    return auth


def test_static_bindings_bind_wrapper_plan_rates_and_receipts(script, pair, tmp_path):
    S, run, data, _ = script
    auth = write_bindings(S, run, data, pair[1], tmp_path)
    assert auth['key_wrapper']['sha256'] == S.WRAPPER[1]
    assert auth['learning_rates']['B'] == {k: v * .1 for k, v in auth['learning_rates']['A'].items()}
    dry, bound = S.static_bindings(pair[1])
    assert bound['key_wrapper']['sha256'] == S.WRAPPER[1] and set(bound['sources']) == set(D.SOURCES)
    for key, bad in (('key_wrapper', dict(auth['key_wrapper'], sha256='0' * 64)), ('post_load_seconds', 900.),
                     ('learning_rates', dict(auth['learning_rates'], B=auth['learning_rates']['A'])),
                     ('updates_per_branch', 3), ('checkpoints', True), ('no_retry', False), ('promotion', True),
                     ('batch_origins_sha256', ['0' * 64, '1' * 64])):
        (run / 'gpu-authorization.json').write_text(json.dumps(dict(auth, **{key: bad})))
        with pytest.raises(ValueError, match='authorization differs'):
            S.static_bindings(pair[1])
    (run / 'gpu-authorization.json').write_text(json.dumps(auth))
    (data / S.WRAPPER[0]).write_bytes((data / S.WRAPPER[0]).read_bytes() + b' ')
    with pytest.raises(ValueError, match='wrapper bytes differ'):
        S.static_bindings(pair[1])


def test_forged_or_stale_dry_run_rejected_before_lock(script, pair, tmp_path):
    S, run, data, _ = script
    genuine = genuine_dry_run(S, pair[1], data)
    forged = copy.deepcopy(genuine['plan']); forged['monitor']['origins'][0] = forged['batches'][0]['origins'][0]
    forgeries = {
        'plan differs': dict(genuine, plan=forged, plan_sha256=P.digest(forged)),
        'stale': dict(genuine, sources=dict(genuine['sources'], **{'crypto_predictor/pair_diagnostic.py': '0' * 64})),
        'main checkout': dict(genuine, data_root='/elsewhere'),
        'CPU double': dict(genuine, double=dict(genuine['double'], reset_equal=False)),
        'key-wrapper': dict(genuine, key_wrapper={}),
        'batch validation': dict(genuine, batch_validation={}),
        'v2 run directory': dict(genuine, binding_set=dict(genuine['binding_set'], run_dir=S.V1_RUN_DIR,
                                                           gpu_task_id='pair-diagnostic-gpu-v1')),
        'v2 run directory, task IDs': {k: v for k, v in genuine.items() if k not in ('schema', 'binding_set')},
    }
    for message, dry in forgeries.items():
        write_bindings(S, run, data, pair[1], tmp_path, dry=dry)
        with pytest.raises(ValueError, match=message):
            S.static_bindings(pair[1])


class FakeClock:
    def __init__(self, t=10000.):
        self.t = t
    def __call__(self):
        self.t += .01
        return self.t


class FakeProcess:
    pid = 999999999
    def __init__(self, clock):
        self.clock, self.waits, self.signals, self.returncode = clock, [], [], None
    def wait(self, timeout=None):
        self.waits.append(timeout); self.clock.t += 1.; self.returncode = 0
        return 0
    def send_signal(self, signum):
        self.signals.append(signum)


def install_launch_fakes(S, monkeypatch, clock):
    from scripts import pair_preflight as SP
    monkeypatch.setattr(S, 'clock', clock); monkeypatch.setattr(SP, 'clock', clock)
    monkeypatch.setattr(SP, 'require_project_root', lambda: None)
    monkeypatch.setattr(SP, '_lock_reacquired', lambda: True)
    processes = []
    def popen(command, **kwargs):
        processes.append(FakeProcess(clock)); processes[-1].env = kwargs.get('env'); processes[-1].command = command
        return processes[-1]
    monkeypatch.setattr(subprocess, 'Popen', popen)
    monkeypatch.setattr(subprocess, 'run', lambda command, **kw: subprocess.CompletedProcess(command, 0, stdout='', stderr=''))
    return processes


def test_launch_validates_before_lock_strips_child_secrets_and_never_retries(script, pair, tmp_path, monkeypatch):
    S, run, data, ledger = script
    write_bindings(S, run, data, pair[1], tmp_path)
    for name in ('FASTINO_API_KEY', 'ANTHROPIC_API_KEY', 'GH_TOKEN', 'DB_PASSWORD'):
        monkeypatch.setenv(name, FAKE_VALUE)
    processes = install_launch_fakes(S, monkeypatch, FakeClock())
    assert S.launch() == 0
    process, = processes
    assert not any(m in k.upper() for k in process.env for m in S.PROHIBITED_MARKERS)
    assert process.command[-3:] == [str(S.PYTHON), str(S.ROOT / 'scripts/pair_diagnostic.py'), 'run']
    assert process.command[1:4] == [str(S.ROOT / 'scripts/gpu_job.py'), '--nonblocking', '--']
    text = (run / 'gpu-launch.json').read_text()
    launch = json.loads(text)
    assert FAKE_VALUE not in text and launch['routing_process']['provider_key_present'] is True
    assert launch['prepared_child_environment']['any_prohibited_present'] is False
    assert launch['key_wrapper']['sha256'] == S.WRAPPER[1]
    assert ledger.prepared == [(S.GPU_TASK_ID, True, 'scoped')] and ledger.invoked == [(S.GPU_TASK_ID, OPERATOR_ID)]
    receipt = json.loads((run / 'cleanup-receipt.json').read_text())
    assert receipt['key_wrapper_bytes_unchanged_after_run'] is True and receipt['checkpoint_files'] == []
    for path in run.iterdir():
        if path.is_file():
            assert FAKE_VALUE not in path.read_text()
    with pytest.raises(RuntimeError, match='no automatic retry'):
        S.launch()


def test_launch_refuses_altered_wrapper_or_forged_dry_run_before_route_or_process(script, pair, tmp_path, monkeypatch):
    S, run, data, ledger = script
    genuine = genuine_dry_run(S, pair[1], data)
    forged = dict(genuine['plan'], kind='other')
    write_bindings(S, run, data, pair[1], tmp_path, dry=dict(genuine, plan=forged, plan_sha256=P.digest(forged)))
    processes = install_launch_fakes(S, monkeypatch, FakeClock())
    with pytest.raises(ValueError, match='plan differs'):
        S.launch()
    write_bindings(S, run, data, pair[1], tmp_path)
    (data / S.WRAPPER[0]).write_bytes(b'print(1)\n')
    with pytest.raises(ValueError, match='wrapper bytes differ'):
        S.launch()
    assert processes == [] and ledger.prepared == [] and ledger.invoked == []
    assert not any(p.exists() for p in S.evidence_paths())


def test_child_rechecks_under_lock_and_records_names_only_environment(script, pair, tmp_path, monkeypatch):
    S, run, data, ledger = script
    write_bindings(S, run, data, pair[1], tmp_path)
    install_launch_fakes(S, monkeypatch, FakeClock())
    S.launch()
    import scripts.gpu_probe as gpu_probe
    monkeypatch.delenv('CRYPTO_GPU_LOCK_FD', raising=False)
    with pytest.raises(RuntimeError, match='gpu_job'):
        S.run()
    assert not (run / 'child-precheck-failure.json').exists() and not (run / 'actual-diagnostic').exists()
    monkeypatch.setattr(gpu_probe, 'require_launcher_lock', lambda: 'fake-lock')
    checked = S.child_precheck()
    assert checked['invoked'] == dict(status='invoked', agent_id=OPERATOR_ID)
    monkeypatch.setenv('HF_TOKEN', FAKE_VALUE)
    (run / 'gpu.route.json').write_text('{}')
    with pytest.raises(RuntimeError):
        S.run()
    text = (run / 'child-precheck-failure.json').read_text()
    failure = json.loads(text)
    assert failure['model_loaded'] is False and 'route/identity' in failure['error'] and FAKE_VALUE not in text
    assert failure['child_environment']['known_names_present']['HF_TOKEN'] is True
    assert not (run / 'actual-diagnostic').exists() and not torch.cuda.is_initialized()


# ================================================================ v2: direct weights verifier, v1 evidence refused

def test_v2_constants_are_consistent_and_bind_the_direct_verifier():
    from scripts import pair_diagnostic as S
    assert (S.RUN_DIR, S.CODE_TASK_ID, S.QA_TASK_ID, S.GPU_TASK_ID, S.WORKTREE) == (
        'runs/pair-diagnostic-v2', 'pair-diagnostic-v2-direct-weights-code',
        'pair-diagnostic-v2-direct-weights-code-qa', 'pair-diagnostic-v2-gpu',
        '.worktrees/pair-diagnostic-v2')
    assert S.RUN == S.ROOT / 'runs/pair-diagnostic-v2' and S.V1_RUN == S.ROOT / 'runs/pair-diagnostic-v1'
    assert not set(S.V1_TASK_IDS) & {S.CODE_TASK_ID, S.QA_TASK_ID, S.GPU_TASK_ID}
    for path in S.input_paths() + S.evidence_paths():
        assert S.RUN in path.parents and S.V1_RUN not in path.parents
    assert S.require_v2_layout() is True
    assert S.BYTE_BOUND_APPROVALS[S.CODE_TASK_ID] == (S.WORKTREE, D.DIAGNOSTIC_SOURCES)
    assert not set(S.V1_TASK_IDS) & (set(S.BYTE_BOUND_APPROVALS) | set(S.STATUS_APPROVALS))
    for name in ('crypto_predictor/weights_direct.py', 'tests/test_weights_direct.py'):
        assert name in D.DIAGNOSTIC_SOURCES and name in D.SOURCES
    assert 'crypto_predictor/weights_direct.py' in S.binding_sources()
    assert not any(n.startswith('tests/') for n in S.binding_sources())
    assert len(D.SOURCES) == len(set(D.SOURCES)) and set(T.SOURCES) <= set(D.SOURCES)
    binding = S.binding_set()
    assert binding['run_dir'] == S.RUN_DIR and binding['weights_verifier']['io_mode'] == 'direct_O_DIRECT'
    assert binding['weights_verifier']['buffered_fallback'] is False and binding['v1_refused']['run_dir'] == S.V1_RUN_DIR
    assert json.loads(json.dumps(binding)) == binding                         # survives the dry-run JSON round trip
    auth = S.expected_authorization('0' * 64, dict(plan_sha256='1' * 64), '2' * 64)
    assert auth['schema'] == 'pair_diagnostic_gpu_authorization_v2' and auth['task_id'] == S.GPU_TASK_ID
    assert (auth['code_task_id'], auth['qa_task_id'], auth['run_dir']) == (S.CODE_TASK_ID, S.QA_TASK_ID, S.RUN_DIR)
    assert auth['weights_verifier'] == S.WEIGHTS_VERIFIER
    # Science and caps unchanged from the reviewed v1 launcher.
    assert (auth['post_load_seconds'], auth['overall_seconds'], auth['maximum_total_device_mib'],
            auth['freshness_seconds']) == (600., 1500., 11100, 3.)
    assert auth['batch_origins_sha256'] == list(D.EXPECTED_BATCH_SHA256) == [
        '086a54eac826082c4720c6ecea9808f2f9c8cadd5121c8664657aa781cf3d7d5',
        '800a2d6982c3a2fc0d64200ba45014599d6b5609bb698d94a0668193d8d80021']
    assert D.SCHEMA == 'pair_diagnostic_config_v1' and D.PLAN_SCHEMA == 'pair_diagnostic_plan_v1'   # plan hash unchanged
    source = (REPO / 'scripts/pair_diagnostic.py').read_text()
    assert 'verify_official_weights_direct(DATA / WEIGHTS, DATA / PRIOR_VERIFICATION)' in source
    assert 'from scripts.highres_probe import verify_official_weights' not in source
    assert 'verify_official_weights(' not in source


def test_v1_evidence_paths_are_refused_as_v2_inputs_and_outputs(tmp_path):
    from scripts import pair_diagnostic as S
    names = ('code-qa-receipt.json', 'gpu-authorization.json', 'dry-run.json', 'gpu.task.json', 'gpu-operator.json',
             'gpu-launch.json', 'gpu.route.json', 'actual-diagnostic', 'actual-diagnostic/manifest.json')
    for root in {S.ROOT, main_root()}:
        for name in names:
            with pytest.raises(ValueError, match='v1 evidence'):
                S.require_v2_path(root / S.V1_RUN_DIR / name)
        with pytest.raises(ValueError, match='v1 evidence'):
            S.refuse_v1_path(root / S.V1_QA_REPORT)
    link = tmp_path / 'looks-like-v2.json'
    link.symlink_to(main_root() / S.V1_RUN_DIR / 'code-qa-receipt.json')
    with pytest.raises(ValueError, match='v1 evidence'):
        S.refuse_v1_path(link)                                                # symlinks into v1 are resolved
    with pytest.raises(ValueError, match='must lie under'):
        S.require_v2_path(tmp_path / 'code-qa-receipt.json')
    with pytest.raises(ValueError, match='v1 evidence'):
        S.dry_run(main_root() / S.V1_RUN_DIR / 'dry-run-v2.json') if os.environ.get('CUDA_VISIBLE_DEVICES') == '' \
            else S.refuse_v1_path(main_root() / S.V1_RUN_DIR / 'dry-run-v2.json')
    assert not (main_root() / S.V1_RUN_DIR / 'dry-run-v2.json').exists()


def v1_snapshot():
    from scripts import pair_diagnostic as S
    v1 = main_root() / S.V1_RUN_DIR
    if not v1.is_dir():
        return None
    return sorted((str(p.relative_to(v1)), p.lstat().st_size, p.lstat().st_mtime_ns) for p in v1.rglob('*'))


def test_v1_receipts_dry_run_authorization_and_task_refused(script, pair, tmp_path, monkeypatch):
    S, run, data, ledger = script
    before = v1_snapshot()
    auth = write_bindings(S, run, data, pair[1], tmp_path)
    S.static_bindings(pair[1])                                            # the genuine v2 set passes
    # (1) a v1-located input, even with valid v2 content, is refused before it is read
    v1 = tmp_path / 'v1-run'; v1.mkdir()
    monkeypatch.setattr(S, 'V1_RUN', v1)
    for name in ('QA_RECEIPT', 'DRY_RUN', 'AUTHORIZATION'):
        original = getattr(S, name)
        shutil.copyfile(original, v1 / original.name)
        monkeypatch.setattr(S, name, v1 / original.name)
        with pytest.raises(ValueError, match='v1 evidence'):
            S.static_bindings(pair[1])
        monkeypatch.setattr(S, name, original)
    # (2) v1-shaped contents at v2 paths: receipt task IDs, authorization schema/IDs, dry-run binding set
    receipt = json.loads((run / 'code-qa-receipt.json').read_text())
    for forged in (dict(receipt, task_id='pair-diagnostic-code-v1'), dict(receipt, qa_task_id='pair-diagnostic-code-v1-qa')):
        (run / 'code-qa-receipt.json').write_text(json.dumps(forged))
        with pytest.raises(ValueError, match='independent PASS receipt'):
            S.static_bindings(pair[1])
    (run / 'code-qa-receipt.json').write_text(json.dumps(dict(receipt, report_path=str(main_root() / S.V1_QA_REPORT))))
    with pytest.raises(ValueError, match='v1 evidence'):
        S.static_bindings(pair[1])
    write_bindings(S, run, data, pair[1], tmp_path)
    auth = json.loads((run / 'gpu-authorization.json').read_text())
    v1_auth = {k: v for k, v in auth.items() if k not in ('schema', 'qa_task_id', 'run_dir', 'weights_verifier', 'superseded')}
    for forged in (dict(v1_auth, task_id='pair-diagnostic-gpu-v1', code_task_id='pair-diagnostic-code-v1'), v1_auth,
                   dict(auth, weights_verifier=dict(auth['weights_verifier'], io_mode='buffered'))):
        (run / 'gpu-authorization.json').write_text(json.dumps(forged))
        with pytest.raises(ValueError, match='authorization differs'):
            S.static_bindings(pair[1])
    with pytest.raises(ValueError, match='GPU task contract'):
        S.validate_gpu_task(dict(task_id='pair-diagnostic-gpu-v1', owner='systems', gpu=True,
                                 dependencies=['pair-diagnostic-code-v1']))
    with pytest.raises(ValueError, match='GPU task contract'):
        S.validate_gpu_task(dict(task_id=S.GPU_TASK_ID, owner='systems', gpu=True, dependencies=['pair-diagnostic-code-v1']))
    assert v1_snapshot() == before                                        # v1 evidence untouched


def test_launch_refuses_v1_evidence_paths_before_route_or_process(script, pair, tmp_path, monkeypatch):
    S, run, data, ledger = script
    write_bindings(S, run, data, pair[1], tmp_path)
    processes = install_launch_fakes(S, monkeypatch, FakeClock())
    v1 = tmp_path / 'v1-run'; v1.mkdir()
    monkeypatch.setattr(S, 'V1_RUN', v1)
    for name in ('LAUNCH', 'OUTPUT', 'OPERATOR', 'GPU_TASK'):
        original = getattr(S, name)
        monkeypatch.setattr(S, name, v1 / original.name)
        with pytest.raises(ValueError, match='v1 evidence'):
            S.launch()
        monkeypatch.setattr(S, name, original)
    assert processes == [] and ledger.prepared == [] and ledger.invoked == [] and list(v1.iterdir()) == []
    assert not any(p.exists() for p in S.evidence_paths())


def child_after_launch(S, monkeypatch, run, data, pair, tmp_path):
    write_bindings(S, run, data, pair[1], tmp_path)
    install_launch_fakes(S, monkeypatch, FakeClock())
    S.launch()
    import scripts.gpu_probe as gpu_probe
    monkeypatch.setattr(gpu_probe, 'require_launcher_lock', lambda: 'fake-lock')


def test_child_records_direct_verifier_output_then_admission(script, pair, tmp_path, monkeypatch):
    S, run, data, _ = script
    child_after_launch(S, monkeypatch, run, data, pair, tmp_path)
    import crypto_predictor.weights_direct as W
    calls = []
    def fake(weights, prior):
        calls.append((weights, prior))
        return dict(policy=W.POLICY, io_mode=W.IO_MODE, buffered_fallback=False, file_checks=[dict(name='x', digest_ok=True)])
    monkeypatch.setattr(W, 'verify_official_weights_direct', fake)
    monkeypatch.setattr(S, 'full_estimate', lambda: 1e9)                  # stop before torch/CUDA is imported
    assert S.run() == S.EXIT_STOPPED
    assert calls == [(data / S.WEIGHTS, data / S.PRIOR_VERIFICATION)]
    manifest = json.loads((run / 'actual-diagnostic' / 'manifest.json').read_text())
    assert manifest['weights_verifier'] == S.WEIGHTS_VERIFIER and manifest['weights_verification']['io_mode'] == 'direct_O_DIRECT'
    assert manifest['status'] == 'stopped_not_admitted' and manifest['weights_verification_seconds'] >= 0
    assert not torch.cuda.is_initialized()


def test_child_weight_failure_records_diagnostics_and_never_retries(script, pair, tmp_path, monkeypatch):
    S, run, data, _ = script
    child_after_launch(S, monkeypatch, run, data, pair, tmp_path)
    import crypto_predictor.weights_direct as W
    calls = []
    def failing(weights, prior):
        calls.append(1)
        error = ValueError('Phi4 weights fingerprint mismatch: model-00003-of-00006.safetensors {}')
        error.diagnostics = dict(name='model-00003-of-00006.safetensors', failed=['digest_mismatch'], io_mode=W.IO_MODE)
        raise error
    monkeypatch.setattr(W, 'verify_official_weights_direct', failing)
    with pytest.raises(ValueError, match='fingerprint mismatch'):
        S.run()
    assert calls == [1]
    manifest = json.loads((run / 'actual-diagnostic' / 'manifest.json').read_text())
    assert manifest['status'] == 'failed' and manifest['stop_reasons'] == ['terminal_failure_no_retry']
    assert manifest['weights_verification'] == dict(status='failed', error_type='ValueError', diagnostics=dict(
        name='model-00003-of-00006.safetensors', failed=['digest_mismatch'], io_mode='direct_O_DIRECT'))
    assert 'load_seconds' not in manifest and not torch.cuda.is_initialized()
