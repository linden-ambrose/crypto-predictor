"""CPU-only tests of the v3 update-stability diagnostic (branches B and C) and its one-shot launcher.

No GPU, CUDA, Phi-4 load, gpu_job launch, router call or .env read: the model is the lightweight CPU
double (pair_preflight.tiny_double); routers, subprocesses, the GPU lock and clocks are fakes. Synthetic
stores validate MECHANICS ONLY (rates, multiplier arithmetic, normalization/masking, resets, unchanged
baseline behaviour, reductions, interrupted-update accounting). Bounded real-evidence checks read the
approved stores (fit origins only, evidence mode) and the bound v2 manifest/dry-run read-only and skip when
absent. Nothing here is forecasting evidence; double losses, gradients and timings are not evidence.
"""
import copy
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from crypto_predictor import multiasset_contracts as C
from crypto_predictor import multiasset_sets as M
from crypto_predictor import pair_preflight as P
from crypto_predictor import pair_trainer as T
from crypto_predictor import pair_diagnostic as D
from crypto_predictor import pair_diagnostic_v3 as V3
from crypto_predictor import pair_diagnostic_v3_instrument as I
from crypto_predictor.highres_contracts import HighResGrid
from crypto_predictor.highres_memory import ADAMW_PRESET
from crypto_predictor.multiasset_store import build_asset_store, load_asset_store

pytest.importorskip('transformers', reason='asset-set model needs Transformers 4.51.3 (.venv-backbone)')
import torch  # noqa: E402
from crypto_predictor.asset_set_model import set_mean_variance_loss  # noqa: E402
from crypto_predictor.asset_set_optim import SetGPUAccumulatedCPUAdamW  # noqa: E402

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
    return V3.diagnostic_config(effective_batch=8, monitor_origins=4, subset_origins=2, test_only=True)


def inputs_for(sets, origins, context='joint'):
    parts = [P.arm_inputs(sets.batch('fit', origins[i:i + M.MAX_BATCH_ORIGINS]), context, KEYS)
             for i in range(0, len(origins), M.MAX_BATCH_ORIGINS)]
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def forward_loss(model, inputs):
    mu, rho = model(inputs['features'], inputs['asset_ids'], inputs['input_available'])
    return set_mean_variance_loss(mu, rho, inputs['target'], inputs['target_valid'], inputs['input_available'])


def main_root():
    from scripts.pair_preflight import shared_root
    return shared_root(REPO)


# ================================================================ rates and multiplier arithmetic

def test_rates_are_the_authoritative_preset_chained_by_exact_tenths():
    assert ADAMW_PRESET['learning_rates'] == V3.AUTHORITATIVE_A_RATES == {'encoder': 3e-4, 'mean': 3e-4, 'variance': 1e-4}
    a = ADAMW_PRESET['learning_rates']
    b, c = V3.rates('B'), V3.rates('C')
    assert b == {k: float(v * .1) for k, v in a.items()} == {'encoder': 2.9999999999999997e-05,
                                                              'mean': 2.9999999999999997e-05, 'variance': 1e-05}
    assert c == {k: float(v * .1) for k, v in b.items()} == {'encoder': 3e-06, 'mean': 3e-06,
                                                              'variance': 1.0000000000000002e-06}
    assert b == D.rates(.1)                                               # B is exactly the v2 branch B
    arithmetic = V3.rate_arithmetic()
    assert {g: e['C_minus_A_times_0_01_ulps'] for g, e in arithmetic['groups'].items()} == {
        'encoder': 1.0, 'mean': 1.0, 'variance': 0.0}                     # C = 0.1 x B, not A x 0.01 (1 ulp, disclosed)
    assert all(e['C_equals_B_times_0_1'] for e in arithmetic['groups'].values())
    ratios = arithmetic['group_ratios']
    assert ratios['A'] == ratios['B'] == ratios['C']                       # group ratios preserved exactly
    assert all(e['fp32_decay_factor_is_one'] and e['B_fp32_decay_factor_is_one'] for e in arithmetic['groups'].values())
    for bad in ('A', 'D', 0.01, None):
        with pytest.raises(ValueError, match='only branches B and C'):
            V3.rates(bad)
    config = V3.diagnostic_config()
    assert [br['name'] for br in config['branches']] == config['branch_order'] == ['B', 'C']
    assert [br['learning_rates'] for br in config['branches']] == [b, c]
    assert [br['nominal_scale_of_A'] for br in config['branches']] == [.1, .01]
    assert config['rate_source']['path'] == 'crypto_predictor/highres_memory.py'


def test_config_keeps_every_v2_field_except_the_declared_replacements():
    v2, v3 = D.diagnostic_config(), V3.diagnostic_config()
    replaced = set(v3['v2_inheritance']['replaced_keys'])
    added = {'rate_source', 'authoritative_rates_A', 'decision_criteria_sha256', 'v2_inheritance'}
    assert set(v3) == set(v2) | added
    for key in set(v2) - replaced:
        assert v3[key] == v2[key], key                                     # objective, sampler, clipping, sizes, ...
    assert v3['optimizer']['preset'] == v2['optimizer']['preset'] and v3['optimizer']['clipping'] == v2['optimizer']['clipping']
    assert v3['optimizer']['warmup'] is None and v3['optimizer']['scheduler'] is None
    assert v3['objective'] == T.OBJECTIVE and v3['microbatch_origins'] == 1 and v3['effective_batch_sets'] == 256
    assert v3['scratch_updates_maximum'] == 4 and v3['updates_per_branch'] == 2
    assert v3['decision_criteria_sha256'] == P.digest(V3.DECISION_CRITERIA)
    assert v3['v2_inheritance']['v2_config_sha256'] == V3.V2_REFERENCE['config_sha256'] == P.digest(v2)
    assert V3.check_config(v3) is v3
    for forged in (dict(v3, branch_order=['C', 'B']), dict(v3, decision_criteria_sha256='0' * 64),
                   dict(v3, branches=[dict(br, learning_rates=V3.AUTHORITATIVE_A_RATES) for br in v3['branches']])):
        with pytest.raises(ValueError, match='differs'):
            V3.check_config(forged)
    with pytest.raises(ValueError, match='effective batch 256'):
        V3.diagnostic_config(effective_batch=64)


def test_optimizer_groups_carry_the_branch_rates_and_inherit_everything_else():
    model = P.tiny_double(8)
    production = SetGPUAccumulatedCPUAdamW(model)
    for name in ('B', 'C'):
        optimizer = V3.ChainedRateSetAdamW(model, branch=name)
        assert {g['group_name']: g['lr'] for g in optimizer.param_groups} == V3.rates(name)
        strip = lambda g: {k: v for k, v in g.items() if k not in ('params', 'lr')}
        assert [strip(g) for g in optimizer.param_groups] == [strip(g) for g in production.param_groups]
        assert [n for n, _, _ in optimizer.pairs] == [n for n, _, _ in production.pairs]
        assert optimizer.group_names == production.group_names
        assert (optimizer.mean_clip, optimizer.variance_clip) == (1., 1.)
        with pytest.raises(RuntimeError, match='never checkpointed'):
            optimizer.state_dict()
        with pytest.raises(RuntimeError, match='never resumes'):
            optimizer.load_state_dict({})
        optimizer.param_groups[2]['lr'] *= 10
        with pytest.raises(ValueError, match='rate'):
            optimizer._validate_native(optimizer.param_groups)
    with pytest.raises(ValueError):
        V3.ChainedRateSetAdamW(model, branch='A')


# ================================================================ unchanged baseline behaviour and read-only instrumentation

def fingerprint_run(sets, optimizer_factory, instrumented, measure=None):
    order = sets.epoch_order('fit', seed=7, epoch=0)
    torch.manual_seed(123); np.random.seed(5); random.seed(9)
    model = P.tiny_double(8)
    optimizer = optimizer_factory(model)
    results = []
    for u in (1, 2):
        model.train(); model.backbone.eval()
        window = order[(u - 1) * 8:u * 8].tolist()
        if instrumented:
            measure(model, sets, window[:2])
            recorder = V3.AccumulationRecorder(sets, window) if measure is V3.measure else D.AccumulationRecorder(sets, window)
            with recorder.attach(model):
                result = T.train_update(model, optimizer, sets, window, 'joint', registry_keys=KEYS)
            recorder.summary(result['fit_objective'])
            measure(model, sets, window[:2]); measure(model, sets, order[16:20].tolist())
        else:
            result = T.train_update(model, optimizer, sets, window, 'joint', registry_keys=KEYS)
        results.append({k: result[k] for k in ('fit_objective', 'clip_norms', 'gradient_group_norm_sums',
                                                'sampled_update_group_max_abs', 'valid_cells')})
    return P._optimizer_fingerprint(optimizer), D.rng_sha256(), results, {n: m.training for n, m in model.named_modules()}


def test_v3_branch_b_is_bitwise_the_v2_branch_b_and_instrumentation_is_read_only(sets):
    v2_b = fingerprint_run(sets, lambda m: D.DiagnosticSetAdamW(m, rate_scale=.1), True, D.measure)
    v3_b = fingerprint_run(sets, lambda m: V3.ChainedRateSetAdamW(m, branch='B'), True, V3.measure)
    plain_b = fingerprint_run(sets, lambda m: V3.ChainedRateSetAdamW(m, branch='B', instrument=False), False)
    assert v2_b == v3_b == plain_b                       # trainables, moments, RNG, logs, modes: bitwise
    plain_c = fingerprint_run(sets, lambda m: V3.ChainedRateSetAdamW(m, branch='C', instrument=False), False)
    instrumented_c = fingerprint_run(sets, lambda m: V3.ChainedRateSetAdamW(m, branch='C'), True, V3.measure)
    assert plain_c == instrumented_c and plain_c[0] != plain_b[0]
    assert plain_c[2][0]['clip_norms'] == plain_b[2][0]['clip_norms']     # same init + batch: same update-1 gradient
    assert plain_c[2][0]['fit_objective'] == plain_b[2][0]['fit_objective']
    production = fingerprint_run(sets, SetGPUAccumulatedCPUAdamW, False)
    assert production[2][0]['clip_norms'] == plain_c[2][0]['clip_norms']   # production gradient path unchanged


def test_measurement_is_read_only_deterministic_and_counts_valid_cells(sets):
    order = sets.epoch_order('fit', seed=7, epoch=0)
    model = P.tiny_double(8); model.train(); model.backbone.eval()
    optimizer = V3.ChainedRateSetAdamW(model, branch='C')
    T.train_update(model, optimizer, sets, order[:8].tolist(), 'joint', registry_keys=KEYS)
    model.train(); model.backbone.eval()
    torch.manual_seed(11); np.random.seed(3); random.seed(5)
    before = (P._optimizer_fingerprint(optimizer), D.rng_sha256(), {n: m.training for n, m in model.named_modules()})
    origins = order[16:20].tolist()
    first, predictions, valid = V3.measure(model, sets, origins)
    second, _, _ = V3.measure(model, sets, origins)
    assert (P._optimizer_fingerprint(optimizer), D.rng_sha256(), {n: m.training for n, m in model.named_modules()}) == before
    assert {k: v for k, v in first.items() if k != 'seconds'} == {k: v for k, v in second.items() if k != 'seconds'}
    v2 = D.measure(model, sets, origins)
    assert {k: v for k, v in first.items() if k not in ('seconds', 'v3')} == {k: v for k, v in v2.items() if k != 'seconds'}
    cells = T.origin_cells(sets, 'fit', origins)[0]
    assert first['valid_cells'] == first['v3']['valid_cells'] == int(cells.sum()) == int(valid.sum())
    assert first['mode'] == 'eval/no_grad' and first['v3']['finite']


def mixed_origin(sets):
    for origin in sets.eligible_origins('fit')[::-1]:
        b = sets.batch('fit', [origin])
        cells = b['input_available'][..., None] & np.ones_like(b['target_valid'])
        if (cells & b['target_valid']).any() and (cells & ~b['target_valid']).any():
            return int(origin)
    raise AssertionError('fixture lacks a mixed-validity origin')


def test_valid_cell_normalization_and_masking_are_the_production_ones_at_rate_c(sets):
    order = sets.epoch_order('fit', seed=7, epoch=0)
    origins = order[:7].tolist() + [mixed_origin(sets)]
    model = P.tiny_double(8)
    optimizer = V3.ChainedRateSetAdamW(model, branch='C')
    optimizer.mean_clip = optimizer.variance_clip = 1e9                    # isolate normalization from clipping
    for origin in origins:
        optimizer.accumulate_loss(forward_loss(model, inputs_for(sets, [origin])))
    accumulated = {n: g.clone() for n, g in optimizer.gradients().items()}
    for p in model.parameters():
        p.grad = None
    forward_loss(model, inputs_for(sets, origins))['total'].backward()       # pooled mean over all valid cells
    pooled = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    assert set(accumulated) == set(pooled) and optimizer.valid_cells == int(T.origin_cells(sets, 'fit', origins)[0].sum())
    for name, ref in pooled.items():
        if not ref.any():
            assert not accumulated[name].any(); continue
        assert float((accumulated[name] - ref).norm() / ref.norm()) < 1e-4, name   # no double normalization/summation
    name = 'head.mean_head.weight'
    for wrong in (pooled[name] * optimizer.valid_cells, pooled[name] / optimizer.valid_cells):
        assert float((accumulated[name] - wrong).norm() / wrong.norm()) > .5
    batch = sets.batch('fit', [origins[-1]])
    valid = batch['target_valid'] & batch['input_available'][..., None]
    assert valid.any() and (~valid & batch['input_available'][..., None]).any()
    record, _, mask = V3.measure(model, sets, [origins[-1]])
    assert record['valid_cells'] == int(valid.sum()) and (mask[0] == valid[0]).all()


# ================================================================ diagnostic reductions

def test_rate_group_summary_equals_direct_cpu_reductions(sets):
    order = sets.epoch_order('fit', seed=7, epoch=0)
    model = P.tiny_double(8); model.train(); model.backbone.eval()
    optimizer = V3.ChainedRateSetAdamW(model, branch='B')
    for origin in order[:8].tolist():                                  # pre-train once so LoRA A gradients exist
        optimizer.accumulate_loss(forward_loss(model, inputs_for(sets, [origin])))
    optimizer.step(); optimizer.zero_grad()
    for origin in order[8:16].tolist():
        optimizer.accumulate_loss(forward_loss(model, inputs_for(sets, [origin])))
    cells = optimizer.valid_cells
    groups = {g: [n for n in names] for g, names in optimizer.group_names.items()}
    grads = {n: p.grad.detach().double() / cells for n, p, _ in optimizer.pairs}
    pre = {g: math.sqrt(sum(float(grads[n].pow(2).sum()) for n in names)) for g, names in groups.items()}
    old = {n: s.detach().clone().double() for n, _, s in optimizer.pairs}
    optimizer.gradients()
    post = {g: math.sqrt(sum(float(s.grad.double().pow(2).sum()) for n, _, s in optimizer.pairs if n in names))
            for g, names in groups.items()}
    optimizer.step()
    record = optimizer.last_instrumentation
    summary = record['rate_group_summary']
    for g in groups:
        e = summary['groups'][g]
        assert e['gradient_norm_post_clip'] == pytest.approx(post[g], rel=1e-9)
        assert e['gradient_norm_pre_clip'] == pytest.approx(pre[g], rel=1e-5)
        delta = math.sqrt(sum(float((s.detach().double() - old[n]).pow(2).sum()) for n, _, s in optimizer.pairs if n in groups[g]))
        assert e['update_norm'] == pytest.approx(delta, rel=1e-9) and e['learning_rate'] == V3.rates('B')[g]
        assert e['update_rms_over_lr'] == pytest.approx(delta / math.sqrt(e['elements']) / e['learning_rate'], rel=1e-12)
        assert e['finite']
    assert summary['groups']['encoder']['families'] == sorted(['encoder', 'identity', 'token_norm', 'Q_A', 'Q_B', 'K_A', 'K_B'])
    assert all(c['consistent'] for c in summary['clip_consistency'].values())
    assert summary['clip_consistency']['mean_shared']['clip_call_pre_clip_norm'] == pytest.approx(
        math.hypot(pre['encoder'], pre['mean']), rel=1e-5)
    assert record['finiteness']['all_finite']


def test_prediction_summary_and_change_reductions_respect_the_mask():
    rng = np.random.default_rng(0)
    mu = rng.normal(size=(5, 2, 3)).astype(np.float32); rho = rng.normal(size=(5, 2, 3)).astype(np.float32)
    target = rng.normal(size=(5, 2, 3)).astype(np.float32)
    valid = rng.random((5, 2, 3)) > .3; valid[:, 1, 2] = False; valid[0, 0, 0] = True
    mu_bad, target_bad = mu.copy(), target.copy()
    mu_bad[~valid] = np.nan; target_bad[~valid] = np.inf                  # invalid cells never enter arithmetic
    a = I.prediction_summary(np.where(valid, mu, 0.), rho, np.where(valid, target, 0.), valid, P.PAIR, 1e-4)
    assert I.prediction_summary(mu_bad, rho, target_bad, valid, P.PAIR, 1e-4) == a   # invalid values never read
    sel = valid[:, 0, 1]
    x = mu[:, 0, 1][sel].astype(np.float64)
    assert a['predicted_mean_std_by_asset_horizon'][P.PAIR[0]][1] == pytest.approx(float(x.std()), rel=1e-12)
    assert a['predicted_mean_max_by_asset_horizon'][P.PAIR[0]][1] == pytest.approx(float(x.max()), rel=1e-12)
    assert a['predicted_mean_std_by_asset_horizon'][P.PAIR[1]][2] is None and a['valid_cells'] == int(valid.sum())
    variance = np.log1p(np.exp(rho.astype(np.float64))) + 1e-4
    assert a['predicted_variance_pooled']['max'] == pytest.approx(float(variance[valid].max()), rel=1e-6)
    same = I.prediction_change((mu, rho), (mu.copy(), rho.copy()), valid, P.PAIR, 1e-4)
    assert same['identical'] and same['mean_change_rms'] == 0 and same['finite']
    shifted = mu + np.where(valid, .5, 99.).astype(np.float32)             # invalid-cell changes are ignored
    change = I.prediction_change((mu, rho), (shifted, rho), valid, P.PAIR, 1e-4)
    assert change['mean_change_rms'] == pytest.approx(.5, rel=1e-6) and change['mean_change_max_abs'] == pytest.approx(.5, rel=1e-6)
    assert change['variance_change_max_abs'] == 0 and not change['identical']
    with pytest.raises(ValueError, match='same origins'):
        I.prediction_change((mu, rho), (mu[:4], rho[:4]), valid, P.PAIR, 1e-4)


# ================================================================ plan: exactly the v2 inputs

def test_plan_is_the_v2_plan_rebound_to_the_v3_config(sets):
    config = small_config()
    plan = V3.build_plan(sets, config)
    v2_config = D.diagnostic_config(effective_batch=8, monitor_origins=4, subset_origins=2, test_only=True)
    base = D.build_plan(sets, v2_config)
    for key in ('batches', 'monitor', 'overlap', 'eligibility', 'fit_order_sha256', 'fit_eligible_origins', 'rule'):
        assert plan[key] == base[key], key
    assert plan['v2_plan']['sha256'] == P.digest(base) and plan['schema'] == V3.PLAN_SCHEMA
    assert plan['config_sha256'] == P.digest(config) and plan['branch_order'] == ['B', 'C']
    assert plan['learning_rates'] == {'B': V3.rates('B'), 'C': V3.rates('C')}
    assert V3.check_plan(sets, plan, config) == P.digest(plan)
    with pytest.raises(ValueError, match='recorded v2 plan'):
        V3.build_plan(sets, config, expected_v2_plan_sha256='0' * 64)
    forged = copy.deepcopy(plan); forged['batches'][1]['origins'][0] = forged['monitor']['origins'][0]
    with pytest.raises(ValueError, match='differs'):
        V3.check_plan(sets, forged, config)
    def keys(value):
        if isinstance(value, dict):
            return set(value) | set().union(*(keys(v) for v in value.values()))
        return set().union(*(keys(v) for v in value)) if isinstance(value, list) else set()
    assert not keys(plan) & {'targets', 'target', 'point', 'uncertainty', 'loss', 'predictions'}


def real_sets():
    root = main_root()
    index = REPO / P.INDEX if (REPO / P.INDEX).is_file() else root / P.INDEX
    if not index.is_file() or not all((root / P.STORE / p / 'metadata.json').is_file() for p in P.PAIR):
        pytest.skip('approved real stores/index not present')
    return P.open_pair(root / P.STORE, index)[1]


def test_real_plan_reproduces_the_recorded_v2_inputs_exactly():
    sets = real_sets()
    plan = V3.build_plan(sets, expected_batch_sha256=V3.EXPECTED_BATCH_SHA256,
                         expected_v2_plan_sha256=V3.V2_REFERENCE['plan_sha256'])
    assert [b['origins_sha256'] for b in plan['batches']] == list(V3.EXPECTED_BATCH_SHA256)
    assert plan['v2_plan']['sha256'] == 'b99a86fa3a4ef6fdc44ed81b00dff20c7dd54a1341cbaf66c20bbc803a690521'
    assert [b['valid_cells'] for b in plan['batches']] == [1532, 1526] and plan['monitor']['valid_cells'] == 192
    assert all(t < C.FIT_END for b in plan['batches'] for t in b['origins']) and max(plan['monitor']['origins']) < C.FIT_END


def test_v2_reference_constants_equal_the_bound_v2_evidence(tmp_path):
    from scripts import pair_diagnostic_v3 as S
    root = main_root()
    if not (root / V3.V2_REFERENCE['manifest']).is_file():
        pytest.skip('v2 evidence not present')
    record = S.verify_v2_reference(root)
    assert record['values_equal'] and record['manifest']['sha256'] == V3.V2_REFERENCE['manifest_sha256']
    manifest = json.loads((root / V3.V2_REFERENCE['manifest']).read_text())
    assert manifest['branches']['A']['learning_rates'] == V3.AUTHORITATIVE_A_RATES          # authoritative A recorded
    assert {g['group']: g['lr'] for g in manifest['branches']['A']['reset']['param_groups']} == V3.AUTHORITATIVE_A_RATES
    assert {g['group']: g['lr'] for g in manifest['branches']['B']['reset']['param_groups']} == V3.rates('B')
    copy_root = tmp_path / 'copy'
    for key in ('manifest', 'dry_run'):
        (copy_root / V3.V2_REFERENCE[key]).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / V3.V2_REFERENCE[key], copy_root / V3.V2_REFERENCE[key])
    assert S.verify_v2_reference(copy_root)['values_equal']
    (copy_root / V3.V2_REFERENCE['manifest']).write_bytes((root / V3.V2_REFERENCE['manifest']).read_bytes() + b' ')
    with pytest.raises(ValueError, match='recorded sha256'):
        S.verify_v2_reference(copy_root)


# ================================================================ the diagnostic end to end (CPU double)

def run_small(sets, **kwargs):
    config = small_config()
    plan = V3.build_plan(sets, config)
    report, snapshots = {}, []
    V3.run_diagnostic(sets=sets, plan=plan, config=config, build_model=P.tiny_double, release=lambda: None,
                      report=report, commit=lambda: snapshots.append(copy.deepcopy(report)), **kwargs)
    return plan, report, snapshots


def test_branches_b_then_c_share_init_and_batches_and_differ_only_in_rate(sets):
    plan, report, snapshots = run_small(sets)
    json.dumps(report, allow_nan=False)
    assert report['status'] == 'passed' and report['comparison']['status'] == 'complete'
    assert report['scratch_updates'] == report['scratch_updates_attempted'] == 4 and report['checkpoints_written'] == 0
    assert list(report['branches']) == ['B', 'C']
    b, c = report['branches']['B'], report['branches']['C']
    assert c['reset_equality']['all_equal'] and c['reset_equality']['param_groups_except_lr_equal']
    assert b['reset']['initial_trainables_sha256'] == c['reset']['initial_trainables_sha256']
    assert b['reset']['rng_sha256_before_construction'] == c['reset']['rng_sha256_before_construction']
    assert c['initial_prediction_equality']['bytes_equal']
    assert {g['group']: g['lr'] for g in c['reset']['param_groups']} == V3.rates('C')
    assert {g['group']: g['lr'] for g in b['reset']['param_groups']} == V3.rates('B')
    for u in range(2):
        eb, ec = b['updates'][u], c['updates'][u]
        assert eb['origins_sha256'] == ec['origins_sha256'] == plan['batches'][u]['origins_sha256']
        assert eb['trainer']['valid_cells'] == ec['trainer']['valid_cells'] == plan['batches'][u]['valid_cells']
        assert eb['counted'] and ec['counted'] and eb['trainer']['optimizer_steps_after'] == [u + 1]
        for entry in (eb, ec):
            assert set(entry['instrumentation']['families']) == set(V3.FAMILIES)
            assert set(entry['prediction_change']) == {'subset', 'monitor_from_previous', 'monitor_from_initial'}
            same = entry['same_example']
            assert same['mode'].startswith('eval') and same['accumulation']['mode'].startswith('TRAINING')
            assert same['subset']['point_ratio'] == entry['subset_after']['point'] / entry['subset_before']['point']
            assert entry['accumulation']['mode'].startswith('training')
            assert 'predicted_mean_std_by_asset_horizon' in entry['monitor_after']['v3']
    # update 1: identical inputs -> identical gradients/clip norms; C's first AdamW step is 0.1 x B's
    assert b['updates'][0]['trainer']['clip_norms'] == c['updates'][0]['trainer']['clip_norms']
    fb = b['updates'][0]['instrumentation']['rate_group_summary']['groups']
    fc = c['updates'][0]['instrumentation']['rate_group_summary']['groups']
    for g in ('encoder', 'mean', 'variance'):
        assert fc[g]['gradient_norm_pre_clip'] == fb[g]['gradient_norm_pre_clip']
        assert fc[g]['update_norm'] / fb[g]['update_norm'] == pytest.approx(.1, rel=2e-2)
    m2 = c['updates'][1]['same_example']['monitor']
    assert m2['point_previous'] == c['updates'][0]['monitor_after']['point'] and m2['point_initial'] == c['monitor_initial']['point']
    decision = report['decision']
    assert decision['outcome'] in V3.OUTCOME_NAMES and decision['reproduction']['status'] == 'not_applicable'
    assert decision['failed_gates'] == [] and decision['gates']['frozen_final'] is None
    assert decision['criteria_sha256'] == P.digest(V3.DECISION_CRITERIA) == report['decision_criteria_sha256']
    first = next(i for i, s in enumerate(snapshots) if s.get('plan_sha256') == P.digest(plan))
    measured = next(i for i, s in enumerate(snapshots) if any(x.get('monitor_initial') for x in s.get('branches', {}).values()))
    assert first < measured                                              # plan bound before any measurement


def test_rng_disturbance_after_branch_b_does_not_reach_branch_c(sets):
    calls = []
    def build(rank):
        model = P.tiny_double(rank); calls.append(rank)
        torch.rand(1000); np.random.rand(10); random.random()             # consumed after construction in each branch
        return model
    config = small_config(); plan = V3.build_plan(sets, config)
    report = {}
    V3.run_diagnostic(sets=sets, plan=plan, config=config, build_model=build, release=lambda: None,
                      report=report, commit=lambda: None)
    assert report['branches']['C']['reset_equality']['all_equal'] and len(calls) == 2


def test_reset_equality_failure_stops_before_branch_c_is_compared(sets):
    calls = []
    def build(rank):
        calls.append(rank)
        model = P.tiny_double(rank)
        if len(calls) == 2:
            with torch.no_grad():
                model.encoder.weight.view(-1)[0].add_(1.)                 # simulated carry-over
        return model
    config = small_config(); plan = V3.build_plan(sets, config)
    report = {}
    with pytest.raises(RuntimeError, match='reset equality'):
        V3.run_diagnostic(sets=sets, plan=plan, config=config, build_model=build, release=lambda: None,
                          report=report, commit=lambda: None)
    assert report['branches']['C']['status'] == 'failed_reset_equality'
    assert not report['branches']['C']['reset_equality']['fields']['initial_trainables_sha256']
    assert report['branches']['B']['completed_updates'] == 2


class JumpClock:
    def __init__(self):
        self.t = 1000.
    def __call__(self):
        self.t += .001
        return self.t


def test_unaffordable_accumulation_is_discarded_not_counted_and_labelled_incomplete(sets):
    clock = JumpClock()
    deadline = clock.t + D.sequence_estimate()['total'] + 1.
    report = {}
    def commit():
        updates = (report.get('branches', {}).get('B') or {}).get('updates') or []
        if len(updates) == 2 and updates[1].get('status') == 'accumulating' and clock.t < deadline - 5:
            clock.t = deadline - 5.
    config = small_config(); plan = V3.build_plan(sets, config)
    V3.run_diagnostic(sets=sets, plan=plan, config=config, build_model=P.tiny_double, release=lambda: None,
                      report=report, commit=commit, clock=clock, deadline=deadline)
    entry = report['branches']['B']['updates'][1]
    assert entry['status'] == 'discarded_insufficient_budget' and entry['optimizer_stepped'] is False
    assert entry['gradients_discarded'] is True and entry['counted'] is False and 'C' not in report['branches']
    assert report['scratch_updates'] == 1 and report['scratch_updates_attempted'] == 2
    assert report['comparison']['status'] == 'incomplete' and report['decision']['outcome'] == 'incomplete'


def test_branch_c_not_admitted_keeps_b_and_is_incomplete(sets):
    clock = JumpClock()
    deadline = clock.t + D.sequence_estimate()['total'] + 1.
    report = {}
    def commit():
        if (report.get('branches', {}).get('B') or {}).get('status') == 'completed' and clock.t < deadline - 5:
            clock.t = deadline - 5.
    config = small_config(); plan = V3.build_plan(sets, config)
    V3.run_diagnostic(sets=sets, plan=plan, config=config, build_model=P.tiny_double, release=lambda: None,
                      report=report, commit=commit, clock=clock, deadline=deadline)
    assert report['branches']['B']['completed_updates'] == 2 and report['branches']['C']['status'] == 'not_admitted'
    assert report['comparison']['completed_updates'] == {'B': 2, 'C': 0} and report['decision']['outcome'] == 'incomplete'
    assert 'branch_C:insufficient_budget' in report['stop_reasons']
    clock = JumpClock(); built = []; report = {}
    V3.run_diagnostic(sets=sets, plan=plan, config=config, build_model=lambda r: built.append(r), release=lambda: None,
                      report=report, commit=lambda: None, clock=clock, deadline=clock.t + 10.)
    assert built == [] and report['scratch_updates'] == 0 and 'insufficient_budget_for_branch_B' in report['stop_reasons']


def test_interrupted_updates_are_never_counted_and_a_post_step_failure_is_marked(sets):
    config = small_config(); plan = V3.build_plan(sets, config)
    # (a) failure during accumulation: discarded, never stepped, not counted
    calls = dict(n=0)
    def check():
        calls['n'] += 1
        if calls['n'] == 40:
            raise KeyboardInterrupt('simulated interruption')
    report = {}
    with pytest.raises(KeyboardInterrupt):
        V3.run_diagnostic(sets=sets, plan=plan, config=config, build_model=P.tiny_double, release=lambda: None,
                          report=report, commit=lambda: None, check=check)
    entry = report['branches']['B']['updates'][-1]
    assert entry['status'] == 'failed' and entry['optimizer_stepped'] is False and entry['counted'] is False
    assert entry['gradients_discarded'] is True and entry['parameters_possibly_changed'] is False
    assert report['scratch_updates'] == len(report['branches']['B']['updates']) - 1
    # (b) failure inside optimizer.step after the masters moved: marked, not counted, parameters possibly changed
    class FailingAfterStep(V3.ChainedRateSetAdamW):
        def step(self):
            super().step()
            raise RuntimeError('simulated failure after step')
    report = {}
    with pytest.raises(RuntimeError, match='after step'):
        V3.run_diagnostic(sets=sets, plan=plan, config=config, build_model=P.tiny_double, release=lambda: None,
                          report=report, commit=lambda: None,
                          build_optimizer=lambda m, name: FailingAfterStep(m, branch=name))
    entry = report['branches']['B']['updates'][0]
    assert entry['status'] == 'failed' and entry['optimizer_stepped'] is True and entry['parameters_possibly_changed']
    assert entry['counted'] is False and report['scratch_updates'] == 0 and report['scratch_updates_attempted'] == 1
    assert 'decision' not in report                                     # the launcher records 'invalid' on failure


def test_plan_bound_to_another_config_is_refused(sets):
    other = V3.build_plan(sets, V3.diagnostic_config(effective_batch=8, monitor_origins=4, subset_origins=3, test_only=True))
    with pytest.raises(ValueError, match='different config'):
        V3.run_diagnostic(sets=sets, plan=other, config=small_config(), build_model=P.tiny_double,
                          release=lambda: None, report={}, commit=lambda: None)
    v2_plan = D.build_plan(sets, D.diagnostic_config(effective_batch=8, monitor_origins=4, subset_origins=2, test_only=True))
    with pytest.raises(ValueError, match='different config'):
        V3.run_diagnostic(sets=sets, plan=v2_plan, config=small_config(), build_model=P.tiny_double,
                          release=lambda: None, report={}, commit=lambda: None)


# ================================================================ decision rule (pure function, synthetic records)

def fake_measure(point, sha='0' * 64, uncertainty=None):
    return dict(point=point, uncertainty=point if uncertainty is None else uncertainty, predictions_sha256=sha,
                origins_sha256='o', valid_cells=192, finite=True, v3=dict(finite=True))


def fake_branch(s1, m1, s2=1., m2=1., *, sha='0' * 64):
    branch = dict(monitor_initial=fake_measure(1., sha), updates=[], completed_updates=2,
                  reset_equality=dict(all_equal=True), initial_prediction_equality=dict(bytes_equal=True))
    monitor = 1.
    for u, (s, m) in enumerate(((s1, m1), (s2, m2)), 1):
        entry = dict(update=u, status='completed', subset_before=fake_measure(1., sha), subset_after=fake_measure(s),
                     monitor_after=fake_measure(m), accumulation=dict(point=1., uncertainty=1., valid_cells=1532, finite=True,
                                                                      v3=dict(finite=True)),
                     trainer=dict(fit_objective=dict(point=1.), clip_norms=dict(mean_shared=2., variance=1.)),
                     instrumentation=dict(finiteness=dict(all_finite=True), rate_group_summary=dict(
                         groups=dict(encoder=dict(finite=True)), clip_consistency=dict(x=dict(consistent=True)))),
                     prediction_change=dict(subset=dict(finite=True)))
        entry['same_example'] = V3.same_example_record(entry, branch['monitor_initial'], dict(point=monitor, uncertainty=monitor))
        monitor = m
        branch['updates'].append(entry)
    return branch


def fake_report(b, c, **extra):
    return dict(dict(branches=dict(B=b, C=c), comparison=dict(status='complete'), scratch_updates=4, checkpoints_written=0,
                     frozen_between_branches=dict(unchanged=True), frozen_base=dict(unchanged=True)), **extra)


@pytest.mark.parametrize('s1_b,s1_c,expected', [
    (5.7, 1.2, 'smaller_update_supported'),         # r = 0.2/4.7
    (5.7, 0.8, 'smaller_update_supported'),         # C improves on its own training subset (r < 0)
    (5.7, 2.5, 'overshoot_supported_reduction_partial'),   # r = 1.5/4.7 <= 0.5, still severe
    (5.7, 4.9, 'not_explained_by_step_size'),       # r = 3.9/4.7 >= 0.8
    (5.7, 3.5, 'inconclusive_intermediate_reduction'),     # r = 2.5/4.7
    (1.9, 1.0, 'inconclusive_b_not_severe'),
    (3.0, 2.0, 'overshoot_supported_reduction_partial'),   # boundary: r = 0.5 and S1_C = 2 (severe)
    (3.0, 2.6, 'not_explained_by_step_size')])      # boundary: r = 0.8
def test_primary_rule_outcomes_and_boundaries(s1_b, s1_c, expected):
    decision = V3.evaluate(fake_report(fake_branch(s1_b, 5.), fake_branch(s1_c, 1.1)))
    assert decision['outcome'] == expected and decision['failed_gates'] == []
    assert decision['primary']['E_B'] == pytest.approx(s1_b - 1.)
    assert decision['monitor']['note'].startswith('fit-monitor')


def test_gates_reproduction_and_secondary_labels():
    good = fake_report(fake_branch(5.7, 5.3, .15, 1.38), fake_branch(1.2, 1.1, .9, .9))
    decision = V3.evaluate(good)
    assert decision['outcome'] == 'smaller_update_supported'
    assert decision['metrics']['C']['S2_category'] == 'improved' and decision['metrics']['B']['M2_category'] == 'neutral'
    assert decision['monitor']['label'] == 'smaller_update_supported' and decision['monitor']['concordant_with_primary']
    for mutate, gate in ((lambda r: r['branches']['C']['reset_equality'].update(all_equal=False), 'reset_equality'),
                         (lambda r: r['branches']['C']['updates'][0]['trainer'].update(clip_norms=dict(mean_shared=3., variance=1.)),
                          'update1_inputs_identical'),
                         (lambda r: r['frozen_base'].update(unchanged=False), 'frozen_final'),
                         (lambda r: r.pop('frozen_base'), 'frozen_final'),
                         (lambda r: r.update(scratch_updates=5), 'scratch_updates'),
                         (lambda r: r['branches']['B']['updates'][1]['monitor_after'].update(finite=False), 'all_finite')):
        report = copy.deepcopy(good); mutate(report)
        decision = V3.evaluate(report)
        assert decision['outcome'] == 'invalid' and gate in decision['failed_gates']
    report = copy.deepcopy(good); report.pop('frozen_base'); report.pop('frozen_between_branches')
    assert V3.evaluate(report, require_frozen_final=False)['failed_gates'] == []          # CPU double / in-run stage
    report = copy.deepcopy(good); report['comparison']['status'] = 'incomplete'
    assert V3.evaluate(report)['outcome'] == 'incomplete'
    # reproduction: an exact copy of the recorded v2 B is bitwise; a differing hash only is numerical; a value is differs
    reference = V3.V2_REFERENCE
    b = copy.deepcopy(good['branches']['B'])
    b['monitor_initial'] = dict(b['monitor_initial'], **reference['monitor_initial'])
    for entry, expected in zip(b['updates'], reference['updates']):
        for key in ('subset_before', 'subset_after', 'monitor_after'):
            entry[key] = dict(entry[key], **expected[key])
        entry['trainer'] = dict(clip_norms=dict(expected['clip_norms']), fit_objective=dict(expected['fit_objective']))
    assert V3.reproduction_check(b, reference)['status'] == 'bitwise'
    near = copy.deepcopy(b); near['updates'][0]['subset_after']['predictions_sha256'] = 'f' * 64
    near['updates'][0]['subset_after']['point'] *= 1 + 1e-6
    assert V3.reproduction_check(near, reference)['status'] == 'numerical'
    far = copy.deepcopy(b); far['updates'][1]['trainer']['clip_norms']['variance'] *= 1.01
    check = V3.reproduction_check(far, reference)
    assert check['status'] == 'differs' and check['differing'] == ['update_2.clip.variance']
    report = copy.deepcopy(good); report['branches']['B'] = far
    report['branches']['C']['updates'][0]['subset_before']['predictions_sha256'] = far['updates'][0]['subset_before']['predictions_sha256']
    report['branches']['C']['updates'][0]['trainer'] = copy.deepcopy(far['updates'][0]['trainer'])
    assert V3.evaluate(report, v2_reference=reference)['outcome'] == 'inconclusive_b_not_reproduced'


def test_decision_criteria_are_fixed_constants_bound_by_digest():
    criteria = V3.DECISION_CRITERIA
    assert criteria['primary']['severe_ratio'] == 2.0 and criteria['primary']['improvement_ratio'] == .95
    assert (criteria['primary']['clear_reduction'], criteria['primary']['no_reduction']) == (.5, .8)
    assert 'NOT externally preregistered' in criteria['status']
    assert set(V3.OUTCOME_NAMES) >= {'incomplete', 'invalid', 'inconclusive_b_not_reproduced',
                                     'inconclusive_intermediate_reduction', 'smaller_update_supported'}
    assert json.loads(json.dumps(criteria)) == criteria                  # JSON-stable (no tuples)
    assert P.digest(criteria) == V3.diagnostic_config()['decision_criteria_sha256']
    assert V3.LIMITS['postload_seconds'] == 600. and V3.LIMITS['overall_seconds'] == 1500.
    assert V3.LIMITS['maximum_total_device_mib'] == 11100 and V3.LIMITS['freshness_seconds'] == 3.
    assert V3.INTEGRITY['integrity_checks_changed'] is False and 'NOT attested' in V3.INTEGRITY['not_attested']


# ================================================================ launcher: constants, guards, frozen plan, bindings

def test_v3_constants_are_consistent_and_leave_the_caps_and_verifier_unchanged():
    from scripts import pair_diagnostic_v3 as S
    from scripts import pair_diagnostic as V2
    assert (S.RUN_DIR, S.CODE_TASK_ID, S.QA_TASK_ID, S.GPU_TASK_ID, S.WORKTREE) == (
        'runs/pair-diagnostic-v3', 'pair-diagnostic-v3-code-r4', 'pair-diagnostic-v3-code-r4-qa', 'pair-diagnostic-v3-gpu',
        '.worktrees/pair-diagnostic-v3')
    assert not set(S.PRIOR_TASK_IDS) & {S.CODE_TASK_ID, S.QA_TASK_ID, S.GPU_TASK_ID}
    superseded = {'pair-diagnostic-v3-code', 'pair-diagnostic-v3-code-qa', 'pair-diagnostic-v3-code-r2',
                  'pair-diagnostic-v3-code-r2-qa', 'pair-diagnostic-v3-code-r3', 'pair-diagnostic-v3-code-r3-qa'}
    assert superseded <= set(S.PRIOR_TASK_IDS) and set(V2.V1_TASK_IDS) <= set(S.PRIOR_TASK_IDS)
    assert set(S.SUPERSEDED_V3_TASK_IDS) == superseded
    assert not superseded & (set(S.BYTE_BOUND_APPROVALS) | set(S.STATUS_APPROVALS))   # no stale v3 approval used
    # the v2 code task stays a required approval only for the reused, unchanged v2 bytes it binds
    assert set(S.PRIOR_TASK_IDS) & set(S.BYTE_BOUND_APPROVALS) == {V2.CODE_TASK_ID}
    assert S.binding_set()['prior_refused']['task_ids'] == list(S.PRIOR_TASK_IDS)
    for path in S.input_paths() + S.evidence_paths():
        assert S.RUN in path.parents
    assert S.require_v3_layout() is True
    assert S.BYTE_BOUND_APPROVALS[S.CODE_TASK_ID] == (S.WORKTREE, tuple(V3.DIAGNOSTIC_SOURCES[:4]))
    assert {k: v for k, v in S.BYTE_BOUND_APPROVALS.items() if k != S.CODE_TASK_ID} == V2.BYTE_BOUND_APPROVALS
    assert S.WEIGHTS_VERIFIER == V2.WEIGHTS_VERIFIER and S.WEIGHTS_VERIFIER['buffered_fallback'] is False
    assert S.WRAPPER == V2.WRAPPER and S.LOAD_ESTIMATE_SECONDS == V2.LOAD_ESTIMATE_SECONDS
    assert S.full_estimate() == V2.full_estimate()                        # unchanged admission inputs
    assert len(V3.SOURCES) == len(set(V3.SOURCES)) == len(D.SOURCES) + 5 and set(D.SOURCES) <= set(V3.SOURCES)
    assert V3.PLAN_DOCUMENT in V3.SOURCES and V3.PLAN_DOCUMENT in S.binding_sources()
    assert not any(n.startswith('tests/') for n in S.binding_sources())
    binding = S.binding_set()
    assert json.loads(json.dumps(binding)) == binding and binding['limits'] == V3.LIMITS
    auth = S.expected_authorization('0' * 64, dict(plan_sha256='1' * 64), '2' * 64, dict(sha256='3' * 64, content_sha256='4' * 64))
    v2_auth = V2.expected_authorization('0' * 64, dict(plan_sha256='1' * 64), '2' * 64)
    for key in ('post_load_seconds', 'overall_seconds', 'maximum_total_device_mib', 'freshness_seconds', 'spare_mib',
                'reserves', 'key_wrapper', 'weights_verifier', 'updates_per_branch', 'scratch_updates_maximum',
                'microbatch_origins', 'effective_batch', 'monitor_origins', 'subset_origins', 'batch_origins_sha256',
                'preflight_evidence_sha256', 'host_boundary_sha256', 'scoped_router_config_sha256', 'no_retry', 'launches',
                'checkpoints', 'promotion', 'pilot_updates', 'development_scoring', 'arm'):
        assert auth[key] == v2_auth[key], key
    assert auth['learning_rates'] == {'B': V3.rates('B'), 'C': V3.rates('C')} and auth['branch_order'] == ['B', 'C']
    assert auth['frozen_plan_sha256'] == '3' * 64 and auth['decision_criteria_sha256'] == P.digest(V3.DECISION_CRITERIA)
    source = (REPO / 'scripts/pair_diagnostic_v3.py').read_text()
    assert 'verify_official_weights_direct(DATA / WEIGHTS, DATA / PRIOR_VERIFICATION)' in source
    assert 'verify_official_weights(' not in source


def test_v1_and_v2_evidence_paths_are_refused_as_v3_inputs_and_outputs(tmp_path):
    from scripts import pair_diagnostic_v3 as S
    for root in {S.ROOT, main_root()}:
        for run_dir in S.PRIOR_RUN_DIRS:
            for name in ('code-qa-receipt.json', 'dry-run.json', 'actual-diagnostic', 'actual-diagnostic/manifest.json'):
                with pytest.raises(ValueError, match='never a v3'):
                    S.require_v3_path(root / run_dir / name)
        for report in S.PRIOR_QA_REPORTS:
            with pytest.raises(ValueError, match='never a v3'):
                S.refuse_prior_path(root / report)
    link = tmp_path / 'looks-like-v3.json'
    link.symlink_to(main_root() / 'runs/pair-diagnostic-v2/code-qa-receipt.json')
    with pytest.raises(ValueError, match='never a v3'):
        S.refuse_prior_path(link)
    with pytest.raises(ValueError, match='must lie under'):
        S.require_v3_path(tmp_path / 'code-qa-receipt.json')


def test_dry_run_refuses_visible_gpu(monkeypatch, tmp_path):
    from scripts import pair_diagnostic_v3 as S
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    with pytest.raises(SystemExit, match='CUDA_VISIBLE_DEVICES'):
        S.dry_run(tmp_path / 'r.json', tmp_path / 'f.json')
    assert not (tmp_path / 'f.json').exists() and not (tmp_path / 'r.json').exists()


# ---------------------------------------------------------------- fake routers, receipts and launch

def evidence_root(tmp_path):
    from scripts import pair_diagnostic_v3 as S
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


FAKE_V2_REFERENCE = dict(manifest=dict(path='fake', sha256='f' * 64), values_equal=True, branch='B')


@pytest.fixture
def script(tmp_path, monkeypatch, pair):
    from scripts import pair_diagnostic_v3 as S
    from scripts import pair_preflight as SP
    data = evidence_root(tmp_path)
    run = tmp_path / 'run'; run.mkdir()
    names = dict(RUN=run, OUTPUT=run / 'actual-diagnostic', QA_RECEIPT=run / 'code-qa-receipt.json',
                 AUTHORIZATION=run / 'gpu-authorization.json', FROZEN_PLAN=run / 'frozen-plan.json',
                 DRY_RUN=run / 'dry-run.json', GPU_TASK=run / 'gpu.task.json', OPERATOR=run / 'gpu-operator.json',
                 ROUTE=run / 'gpu.route.json', IDENTITY=run / 'gpu.identity.json', LAUNCH=run / 'gpu-launch.json',
                 PROCESS=run / 'gpu-process.json', EXECUTION=run / 'gpu.execution.json', LOG=run / 'gpu-job.log',
                 CLEANUP=run / 'cleanup-receipt.json', PRECHECK_FAILURE=run / 'child-precheck-failure.json', DATA=data)
    for name, value in names.items():
        monkeypatch.setattr(S, name, value)
    monkeypatch.setattr(SP, 'DATA', data)
    monkeypatch.setattr(S, 'open_sets', lambda root=None: pair)
    monkeypatch.setattr(S, 'verify_v2_reference', lambda root=None: dict(FAKE_V2_REFERENCE))
    # The synthetic stores cannot reproduce the real batches: bind the fixture's own schedule instead.
    small = small_config()
    monkeypatch.setattr(V3, 'diagnostic_config', lambda **kw: copy.deepcopy(small))
    fixture_v2 = D.build_plan(pair[1], D.diagnostic_config(effective_batch=8, monitor_origins=4, subset_origins=2,
                                                           test_only=True))
    monkeypatch.setattr(V3, 'EXPECTED_BATCH_SHA256', tuple(b['origins_sha256'] for b in fixture_v2['batches']))
    monkeypatch.setattr(V3, 'V2_REFERENCE', dict(V3.V2_REFERENCE, plan_sha256=P.digest(fixture_v2)))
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


def write_frozen(S, sets, path=None):
    content, plan = S.expected_frozen_plan(sets)
    record = dict(schema=S.FROZEN_FILE_SCHEMA, content=content, content_sha256=P.digest(content),
                  frozen_at='2026-10-29T00:00:00Z', cuda_initialized=False)
    (path or S.FROZEN_PLAN).write_text(json.dumps(record))
    return record, plan


def genuine_dry_run(S, sets, data, frozen_record):
    config = V3.diagnostic_config()
    plan = V3.build_plan(sets, config, expected_batch_sha256=V3.EXPECTED_BATCH_SHA256,
                         expected_v2_plan_sha256=V3.V2_REFERENCE['plan_sha256'])
    return dict(status='passed', mode='cpu_dry_run', schema=S.DRY_RUN_SCHEMA, binding_set=S.binding_set(),
                cuda_initialized=False, config=config, config_sha256=P.digest(config),
                sources=T.source_hashes(S.ROOT, V3.SOURCES), code_root=str(S.ROOT), data_root=str(data),
                frozen_plan=dict(sha256=P.sha256_file(S.FROZEN_PLAN), content_sha256=frozen_record['content_sha256']),
                plan=plan, plan_sha256=P.digest(plan), batch_validation=V3.validate_batches(sets, plan),
                full_verify=dict(sha256=P.FULL_VERIFY[1]), preflight_evidence=S.TS.validate_preflight_evidence(data),
                stop_receipt=dict(sha256=P.sha256_file(data / S.STOP_RECEIPT)), key_wrapper=S.verify_wrapper(data),
                double=dict(status='passed', comparison='complete', reset_equal=True))


def write_bindings(S, run, data, sets, tmp_path, dry=None, frozen=True):
    report = tmp_path / 'qa.md'; report.write_text('PASS\n')
    (run / 'code-qa-receipt.json').write_text(json.dumps(dict(
        status='PASS', open_conditions=[], task_id=S.CODE_TASK_ID, qa_task_id=S.QA_TASK_ID,
        reviewer_actor=REVIEWER_ID, source_hashes=T.source_hashes(S.ROOT, V3.SOURCES), report_path=str(report),
        report_sha256=hashlib.sha256(report.read_bytes()).hexdigest())))
    record, _ = write_frozen(S, sets) if frozen else (json.loads(S.FROZEN_PLAN.read_text()), None)
    dry = genuine_dry_run(S, sets, data, record) if dry is None else dry
    (run / 'dry-run.json').write_text(json.dumps(dry))
    frozen_ref = dict(sha256=P.sha256_file(S.FROZEN_PLAN), content_sha256=record['content_sha256'])
    auth = S.expected_authorization(P.sha256_file(run / 'dry-run.json'), dry, P.sha256_file(run / 'code-qa-receipt.json'),
                                    frozen_ref)
    auth['operator_agent_id'] = OPERATOR_ID
    (run / 'gpu-authorization.json').write_text(json.dumps(auth))
    (run / 'gpu.task.json').write_text(json.dumps(dict(task_id=S.GPU_TASK_ID, owner='systems', gpu=True,
                                                       dependencies=[S.CODE_TASK_ID])))
    (run / 'gpu-operator.json').write_text(json.dumps(dict(agent_id=OPERATOR_ID)))
    return auth


def test_frozen_plan_binds_criteria_rates_sources_and_the_plan_document(script, pair):
    S, run, data, _ = script
    content, plan = S.expected_frozen_plan(pair[1])
    json.dumps(content, allow_nan=False)
    assert content['decision_criteria'] == V3.DECISION_CRITERIA and content['schema'] == V3.FROZEN_SCHEMA
    assert content['learning_rates'] == dict(A=V3.AUTHORITATIVE_A_RATES, B=V3.rates('B'), C=V3.rates('C'))
    assert content['sources'] == T.source_hashes(S.ROOT, V3.SOURCES)
    assert content['plan_document'] == dict(path=V3.PLAN_DOCUMENT, sha256=P.sha256_file(S.ROOT / V3.PLAN_DOCUMENT))
    assert content['plan_sha256'] == P.digest(plan) and content['config_sha256'] == P.digest(V3.diagnostic_config())
    assert content['limits'] == V3.LIMITS and 'NOT externally preregistered' in content['preregistration']
    record, _ = write_frozen(S, pair[1])
    frozen, _ = S.verify_frozen_plan(pair[1])
    assert frozen['content_sha256'] == record['content_sha256'] == P.digest(content)
    # any differing binding refuses: criteria, rates, a source byte, the stored digest
    for key, value in (('decision_criteria', dict(V3.DECISION_CRITERIA, primary=dict(V3.DECISION_CRITERIA['primary'],
                                                                                         severe_ratio=3.0))),
                       ('learning_rates', dict(content['learning_rates'], C=V3.rates('B'))),
                       ('sources', dict(content['sources'], **{'crypto_predictor/pair_diagnostic_v3.py': '0' * 64}))):
        forged = dict(content, **{key: value})
        S.FROZEN_PLAN.write_text(json.dumps(dict(record, content=forged, content_sha256=P.digest(forged))))
        with pytest.raises(ValueError, match='frozen plan differs.*' + key):
            S.verify_frozen_plan(pair[1])
    S.FROZEN_PLAN.write_text(json.dumps(dict(record, content_sha256='0' * 64)))
    with pytest.raises(ValueError, match='malformed'):
        S.verify_frozen_plan(pair[1])


def test_freeze_is_exclusive_and_only_reuses_an_identical_frozen_plan(script, pair, tmp_path):
    S, run, data, _ = script
    content, _ = S.expected_frozen_plan(pair[1])
    path = tmp_path / 'frozen.json'
    record, reused = S.freeze(path, content, code_root=S.ROOT, data_root=data)
    first = path.read_bytes()
    assert not reused and record['content_sha256'] == P.digest(content) and record['cuda_initialized'] is False
    again, reused = S.freeze(path, json.loads(json.dumps(content)), code_root=S.ROOT, data_root=data)
    assert reused and again['frozen_at'] == record['frozen_at'] and path.read_bytes() == first
    changed = dict(content, stop_rules=content['stop_rules'][:-1])
    with pytest.raises(FileExistsError, match='different frozen plan'):
        S.freeze(path, changed, code_root=S.ROOT, data_root=data)
    assert path.read_bytes() == first                                    # never overwritten
    with pytest.raises(ValueError, match='never a v3'):
        S._output_path(main_root() / 'runs/pair-diagnostic-v2/frozen-plan.json', tmp_path / 'out', may_exist=True)
    with pytest.raises(FileExistsError, match='never overwritten'):
        S._output_path(path, tmp_path / 'out')


def test_static_bindings_bind_frozen_plan_rates_and_receipts(script, pair, tmp_path, monkeypatch):
    S, run, data, _ = script
    auth = write_bindings(S, run, data, pair[1], tmp_path)
    dry, bound = S.static_bindings(pair[1])
    assert bound['frozen_plan']['sha256'] == P.sha256_file(S.FROZEN_PLAN) and set(bound['sources']) == set(V3.SOURCES)
    for key, bad in (('frozen_plan_sha256', '0' * 64), ('decision_criteria_sha256', '0' * 64), ('post_load_seconds', 900.),
                     ('learning_rates', dict(auth['learning_rates'], C=auth['learning_rates']['B'])),
                     ('updates_per_branch', 3), ('no_retry', False), ('maximum_total_device_mib', 12000)):
        (run / 'gpu-authorization.json').write_text(json.dumps(dict(auth, **{key: bad})))
        with pytest.raises(ValueError, match='authorization differs'):
            S.static_bindings(pair[1])
    write_bindings(S, run, data, pair[1], tmp_path)
    # a source edit after the freeze (here: the plan document seen through the hash function) refuses the launch
    real = T.source_hashes
    monkeypatch.setattr(T, 'source_hashes', lambda root, names=T.SOURCES: dict(real(root, names), **(
        {V3.PLAN_DOCUMENT: '0' * 64} if V3.PLAN_DOCUMENT in names else {})))
    with pytest.raises(ValueError, match='reviewed source changed|frozen plan differs'):
        S.static_bindings(pair[1])


def test_forged_or_stale_dry_run_rejected_before_lock(script, pair, tmp_path):
    S, run, data, _ = script
    write_bindings(S, run, data, pair[1], tmp_path)
    record = json.loads(S.FROZEN_PLAN.read_text())
    genuine = genuine_dry_run(S, pair[1], data, record)
    forged = copy.deepcopy(genuine['plan']); forged['monitor']['origins'][0] = forged['batches'][0]['origins'][0]
    forgeries = {
        'recomputed plan differs': dict(genuine, plan=forged, plan_sha256=P.digest(forged)),
        'stale': dict(genuine, sources=dict(genuine['sources'], **{'crypto_predictor/pair_diagnostic_v3.py': '0' * 64})),
        'main checkout': dict(genuine, data_root='/elsewhere'),
        'frozen-plan binding': dict(genuine, frozen_plan=dict(genuine['frozen_plan'], sha256='0' * 64)),
        'CPU double': dict(genuine, double=dict(genuine['double'], reset_equal=False)),
        'key-wrapper': dict(genuine, key_wrapper={}),
        'v3 run directory': dict(genuine, binding_set=dict(genuine['binding_set'], run_dir='runs/pair-diagnostic-v2')),
    }
    for message, dry in forgeries.items():
        write_bindings(S, run, data, pair[1], tmp_path, dry=dry, frozen=False)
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
    assert process.command == [str(S.PYTHON), str(S.ROOT / 'scripts/gpu_job.py'), '--nonblocking', '--',
                               str(S.PYTHON), str(S.ROOT / 'scripts/pair_diagnostic_v3.py'), 'run']
    text = (run / 'gpu-launch.json').read_text()
    launch = json.loads(text)
    assert FAKE_VALUE not in text and launch['bindings']['frozen_plan']['sha256'] == P.sha256_file(S.FROZEN_PLAN)
    assert ledger.prepared == [(S.GPU_TASK_ID, True, 'scoped')] and ledger.invoked == [(S.GPU_TASK_ID, OPERATOR_ID)]
    receipt = json.loads((run / 'cleanup-receipt.json').read_text())
    assert receipt['checkpoint_files'] == [] and receipt['key_wrapper_bytes_unchanged_after_run'] is True
    with pytest.raises(RuntimeError, match='no automatic retry'):
        S.launch()


def test_launch_refuses_a_forged_frozen_plan_before_route_or_process(script, pair, tmp_path, monkeypatch):
    S, run, data, ledger = script
    write_bindings(S, run, data, pair[1], tmp_path)
    record = json.loads(S.FROZEN_PLAN.read_text())
    content = dict(record['content'], decision_criteria=dict(record['content']['decision_criteria'], version='edited'))
    S.FROZEN_PLAN.write_text(json.dumps(dict(record, content=content, content_sha256=P.digest(content))))
    processes = install_launch_fakes(S, monkeypatch, FakeClock())
    with pytest.raises(ValueError, match='frozen plan differs'):
        S.launch()
    S.FROZEN_PLAN.unlink()
    with pytest.raises(ValueError, match='regular frozen plan'):
        S.launch()
    assert processes == [] and ledger.prepared == [] and ledger.invoked == []
    assert not any(p.exists() for p in S.evidence_paths())


def test_child_rechecks_under_lock_then_records_verifier_and_admission(script, pair, tmp_path, monkeypatch):
    S, run, data, _ = script
    write_bindings(S, run, data, pair[1], tmp_path)
    install_launch_fakes(S, monkeypatch, FakeClock())
    S.launch()
    import scripts.gpu_probe as gpu_probe
    monkeypatch.delenv('CRYPTO_GPU_LOCK_FD', raising=False)
    with pytest.raises(RuntimeError, match='gpu_job'):
        S.run()
    assert not (run / 'child-precheck-failure.json').exists() and not (run / 'actual-diagnostic').exists()
    monkeypatch.setattr(gpu_probe, 'require_launcher_lock', lambda: 'fake-lock')
    import crypto_predictor.weights_direct as W
    calls = []
    def fake(weights, prior):
        calls.append((weights, prior))
        return dict(policy=W.POLICY, io_mode=W.IO_MODE, buffered_fallback=False, file_checks=[dict(name='x', digest_ok=True)])
    monkeypatch.setattr(W, 'verify_official_weights_direct', fake)
    monkeypatch.setattr(S, 'full_estimate', lambda: 1e9)                  # stop before torch/CUDA work
    assert S.run() == S.EXIT_STOPPED
    assert calls == [(data / S.WEIGHTS, data / S.PRIOR_VERIFICATION)]
    manifest = json.loads((run / 'actual-diagnostic' / 'manifest.json').read_text())
    assert manifest['status'] == 'stopped_not_admitted' and manifest['decision']['outcome'] == 'incomplete'
    assert 'NOT attested' in manifest['weights_verification_scope'] and manifest['integrity']['integrity_checks_changed'] is False
    assert not torch.cuda.is_initialized()


# ================================================================ QA r2: outcome mapping (R1), disclosure (R2), M2, M3, M7

def test_session_failures_map_to_invalid_and_only_budget_stops_to_incomplete():
    good = fake_report(fake_branch(5.7, 5.3), fake_branch(1.2, 1.1))
    final = V3.evaluate(good)
    assert final['outcome'] == 'smaller_update_supported' and final['stage'].startswith('final')
    for status in ('failed', 'running', None):
        report = dict(copy.deepcopy(good), status=status, decision=copy.deepcopy(final))
        decision = V3.finalize_decision(report)
        assert decision['outcome'] == 'invalid' and decision['superseded_outcome'] == 'smaller_update_supported'
        assert V3.outcome_of_record(report) == 'invalid'
    report = dict(status='failed', decision=V3.no_conclusion('invalid', 'terminal_failure:ValueError'))
    assert V3.finalize_decision(report)['failed_gates'] == ['terminal_failure:ValueError']   # reason kept
    report = dict(status='failed', decision=V3.no_conclusion('incomplete', 'x'))             # never incomplete if failed
    assert V3.finalize_decision(report)['outcome'] == 'invalid'
    passed = dict(copy.deepcopy(good), status='passed', decision=copy.deepcopy(final))
    assert V3.finalize_decision(passed) == final and V3.outcome_of_record(passed) == 'smaller_update_supported'
    in_run = dict(status='passed', decision=V3.evaluate(good, require_frozen_final=False))
    assert V3.finalize_decision(dict(in_run))['outcome'] == 'invalid'                     # no final-stage decision
    assert V3.outcome_of_record(in_run) == 'invalid' and V3.outcome_of_record(dict(status='passed')) == 'invalid'
    stopped = dict(status='stopped_not_admitted', decision=V3.no_conclusion('incomplete', 'budget'))
    assert V3.finalize_decision(stopped)['outcome'] == 'incomplete' and V3.outcome_of_record(stopped) == 'incomplete'
    with pytest.raises(ValueError):
        V3.no_conclusion('smaller_update_supported', 'x')
    texts = dict(V3.DECISION_CRITERIA['outcomes'])
    assert texts['incomplete'].startswith('admission/budget stop ONLY') and 'terminal failure' in texts['invalid']
    assert 'cleanup failure' in texts['invalid'] and 'final-stage decision' in texts['invalid']
    assert 'invalid' in V3.DECISION_CRITERIA['reading_rule']


def test_first_step_disclosure_is_in_the_frozen_claims_and_thresholds_are_unchanged():
    claims = V3.DECISION_CRITERIA['claims']
    for phrase in ('approximately lr*g/(|g|+eps)', 'only APPROXIMATELY 0.1 x', 'need not be exactly proportional',
                   'measured and reported per rate group', 'not guaranteed', 'nothing guarantees it',
                   'experiment-specific heuristics, not universal guarantees', 'r >= 0.8', 'update-2',
                   'never reported alone'):
        assert phrase in claims, phrase
    for removed in ('for any locally smooth loss', 'is the expected result', 'along the identical direction',
                    'one-dimensional'):                                   # r2 overclaims (v3.1 correction)
        assert removed not in claims, removed
    p = V3.DECISION_CRITERIA['primary']
    assert (p['severe_ratio'], p['improvement_ratio'], p['clear_reduction'], p['no_reduction']) == (2.0, .95, .5, .8)
    assert 'heuristics' in p['thresholds_status'] and 'not universal guarantees' in p['thresholds_status']
    assert V3.DECISION_CRITERIA['reproduction']['tolerance'] == 1e-4 and V3.CLIP_IDENTITY_TOLERANCE == 1e-6
    assert V3.DECISION_CRITERIA['version'] == 'pair_diagnostic_v3.1_criteria'
    assert V3.diagnostic_config()['interpretation'] == claims
    plan = (REPO / V3.PLAN_DOCUMENT).read_text()
    assert plan.startswith('# Pair diagnostic v3: bounded update-stability experiment (branches B and C), plan v3.2')
    assert '8a8dd61580f5518a9bf85b087ac8c1ad492679c9298198c393e38f4c3112ff6b' in plan and '## 14. Version history' in plan
    current = plan.split('## 14. Version history')[0]
    assert 'locally smooth' not in current and 'need not be exactly proportional' in current


def test_ratio_definition_edge_cases_are_stated_and_applied():
    p = V3.DECISION_CRITERIA['primary']
    assert 'positions 0-31' in p['metric'] and 'S1 = L_after / L_before' in p['metric']
    assert '(S1_C - 1) / (S1_B - 1)' in p['reduction']
    for phrase in ('L_before = 0 -> invalid', 'ONLY when S1_B >= 2', 'E_B >= 1', 'r < 0, which counts as r <= 0.5',
                   'positions 512-543'):
        assert phrase in p['edge_cases'], phrase
    d = V3.evaluate(fake_report(fake_branch(2.0, 5.), fake_branch(.5, 1.)))   # S1_B exactly 2 -> E_B = 1; E_C < 0
    assert d['primary']['E_B'] == 1. and d['primary']['r'] == -.5 and d['outcome'] == 'smaller_update_supported'
    d = V3.evaluate(fake_report(fake_branch(1.999, 5.), fake_branch(5., 1.)))
    assert d['primary']['r'] is None and d['outcome'] == 'inconclusive_b_not_severe'


def test_absolute_losses_and_deltas_are_reported_for_both_branches(sets):
    _, report, _ = run_small(sets)
    absolute = report['decision']['absolute_losses']
    assert set(absolute) == {'B', 'C', 'C_minus_B', 'note'}
    for name in ('B', 'C'):
        branch, record = report['branches'][name], absolute[name]
        assert record['monitor_initial']['point'] == branch['monitor_initial']['point']
        assert record['monitor_initial']['uncertainty'] == branch['monitor_initial']['uncertainty']
        assert [u['update'] for u in record['updates']] == [1, 2]
        previous = branch['monitor_initial']
        for u, entry in zip(record['updates'], branch['updates']):
            sub, mon = u['subset'], u['monitor']
            assert (sub['point_before'], sub['point_after']) == (entry['subset_before']['point'], entry['subset_after']['point'])
            assert sub['point_delta'] == entry['subset_after']['point'] - entry['subset_before']['point']
            assert sub['uncertainty_delta'] == entry['subset_after']['uncertainty'] - entry['subset_before']['uncertainty']
            assert mon['point_previous'] == previous['point'] and mon['point_after'] == entry['monitor_after']['point']
            assert mon['point_delta_from_previous'] == entry['monitor_after']['point'] - previous['point']
            assert mon['point_delta_from_initial'] == entry['monitor_after']['point'] - branch['monitor_initial']['point']
            assert mon['uncertainty_delta_from_initial'] == (entry['monitor_after']['uncertainty']
                                                             - branch['monitor_initial']['uncertainty'])
            assert sub['valid_cells'] == entry['subset_before']['valid_cells'] and mon['valid_cells'] > 0
            assert u['accumulation_training_mode']['mode'].startswith('TRAINING')
            previous = entry['monitor_after']
    for diff, ub, uc in zip(absolute['C_minus_B'], absolute['B']['updates'], absolute['C']['updates']):
        assert diff['subset_point_after'] == uc['subset']['point_after'] - ub['subset']['point_after']
        assert diff['monitor_point_after'] == uc['monitor']['point_after'] - ub['monitor']['point_after']
    ratio = report['decision']['first_update_ratio']
    assert set(ratio['update_norm_ratio']) == {'encoder', 'mean', 'variance'}
    assert all(abs(r - .1) < .1 * .05 for r in ratio['update_norm_ratio'].values())    # approximate, measured
    assert 'need not be exactly proportional' in ratio['note']
    json.dumps(report['decision'], allow_nan=False)


def test_in_run_decision_is_kept_beside_the_final_one(sets):
    _, report, _ = run_small(sets)
    assert report['decision_in_run']['stage'].startswith('in-run') and report['decision'] == report['decision_in_run']
    final = V3.evaluate(dict(report, frozen_between_branches=dict(unchanged=True), frozen_base=dict(unchanged=True)))
    assert final['stage'].startswith('final') and final['outcome'] == report['decision_in_run']['outcome']


def test_undefined_primary_ratio_is_invalid():
    b = fake_branch(5.7, 5.3)
    c = fake_branch(1.2, 1.1)
    for branch in (b, c):                                               # zero before-loss -> ratio undefined
        entry = branch['updates'][0]
        entry['subset_before']['point'] = 0.
        entry['same_example'] = V3.same_example_record(entry, branch['monitor_initial'], branch['monitor_initial'])
    decision = V3.evaluate(fake_report(b, c))
    assert decision['outcome'] == 'invalid' and 'primary_ratio_defined' in decision['failed_gates']


def test_summary_failure_after_the_step_leaves_the_update_marked_counted(sets, monkeypatch):
    def failing(self, fit_objective):
        raise FloatingPointError('simulated summary failure')
    monkeypatch.setattr(V3.AccumulationRecorder, 'summary', failing)
    config = small_config(); plan = V3.build_plan(sets, config)
    report = {}
    with pytest.raises(FloatingPointError):
        V3.run_diagnostic(sets=sets, plan=plan, config=config, build_model=P.tiny_double, release=lambda: None,
                          report=report, commit=lambda: None)
    entry = report['branches']['B']['updates'][0]
    assert entry['status'] == 'committed_in_memory' and entry['counted'] is True and report['scratch_updates'] == 1


def test_child_terminal_and_non_exception_exits_record_invalid(script, pair, tmp_path, monkeypatch):
    S, run, data, _ = script
    write_bindings(S, run, data, pair[1], tmp_path)
    install_launch_fakes(S, monkeypatch, FakeClock())
    S.launch()
    import scripts.gpu_probe as gpu_probe
    import crypto_predictor.weights_direct as W
    monkeypatch.setattr(gpu_probe, 'require_launcher_lock', lambda: 'fake-lock')
    def failing(weights, prior):
        error = ValueError('Phi4 weights fingerprint mismatch')
        error.diagnostics = dict(failed=['digest_mismatch'])
        raise error
    monkeypatch.setattr(W, 'verify_official_weights_direct', failing)
    with pytest.raises(ValueError, match='fingerprint mismatch'):
        S.run()                                                          # failure before any update: invalid
    manifest = json.loads((run / 'actual-diagnostic' / 'manifest.json').read_text())
    assert manifest['status'] == 'failed' and manifest['decision']['outcome'] == 'invalid'
    assert V3.outcome_of_record(manifest) == 'invalid' and not torch.cuda.is_initialized()
    shutil.rmtree(run / 'actual-diagnostic')                             # fixture-only reset of the fake run
    def interrupted(weights, prior):
        raise KeyboardInterrupt('simulated non-Exception exit')
    monkeypatch.setattr(W, 'verify_official_weights_direct', interrupted)
    with pytest.raises(KeyboardInterrupt):
        S.run()
    manifest = json.loads((run / 'actual-diagnostic' / 'manifest.json').read_text())
    assert manifest['status'] == 'running' and manifest['decision']['outcome'] == 'invalid'
    assert manifest['decision']['failed_gates'] == ['final_status_running'] and V3.outcome_of_record(manifest) == 'invalid'


# ================================================================ r4: final task IDs, superseded v3 IDs refused, N1

def test_superseded_v3_task_ids_are_refused_in_receipt_and_gpu_task(script, pair, tmp_path):
    S, run, data, _ = script
    write_bindings(S, run, data, pair[1], tmp_path)
    S.static_bindings(pair[1])                                            # the r4 IDs pass
    receipt = json.loads((run / 'code-qa-receipt.json').read_text())
    for code, qa in (('pair-diagnostic-v3-code', 'pair-diagnostic-v3-code-qa'),
                     ('pair-diagnostic-v3-code-r2', 'pair-diagnostic-v3-code-r2-qa'),
                     ('pair-diagnostic-v3-code-r3', 'pair-diagnostic-v3-code-r3-qa')):
        for forged in (dict(receipt, task_id=code), dict(receipt, qa_task_id=qa)):
            (run / 'code-qa-receipt.json').write_text(json.dumps(forged))
            with pytest.raises(ValueError, match='independent PASS receipt'):
                S.static_bindings(pair[1])
        with pytest.raises(ValueError, match='GPU task contract'):
            S.validate_gpu_task(dict(task_id=S.GPU_TASK_ID, owner='systems', gpu=True, dependencies=[code]))
    assert S.validate_gpu_task(dict(task_id=S.GPU_TASK_ID, owner='systems', gpu=True,
                                    dependencies=[S.CODE_TASK_ID]))['dependencies'] == ['pair-diagnostic-v3-code-r4']


def test_outcome_of_record_without_a_manifest_is_invalid():
    for value in (None, [], 'passed', 0):
        assert V3.outcome_of_record(value) == 'invalid'
    assert V3.outcome_of_record({}) == 'invalid'
