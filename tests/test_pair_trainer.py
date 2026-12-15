"""CPU-only checks of the resumable BTC/ETH pair trainer and its one-shot verification harness.

No GPU, CUDA, Phi-4 load, gpu_job launch or router call: the model is the lightweight CPU
double (pair_preflight.tiny_double), routers, subprocesses, the GPU lock and clocks are
fakes. Synthetic stores test mechanics only; bounded real-store checks read the approved
stores read-only. Equivalence on the CPU double is observed bitwise (tolerance 0); GPU
evidence is tolerance-labelled only. Nothing here is forecasting evidence and double
timings are not throughput evidence.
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
from crypto_predictor.highres_contracts import HighResGrid
from crypto_predictor.multiasset_store import build_asset_store, load_asset_store

pytest.importorskip('transformers', reason='asset-set model needs Transformers 4.51.3 (.venv-backbone)')
import torch  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OPERATOR_ID = 'claude-code:11111111-2222-3333-4444-555555555555/agent-a0123456789abcdef'
REVIEWER_ID = 'claude-code:11111111-2222-3333-4444-555555555555/agent-afedcba9876543210'
PRODUCER_ID = 'claude-code:11111111-2222-3333-4444-555555555555/agent-a1111111111111111'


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
    return stores, M.SynchronizedSets(stores, P.PAIR, registry_keys=P.PAIR_REGISTRY)


@pytest.fixture(scope='module')
def sets(pair):
    torch.set_num_threads(1)
    return pair[1]


@pytest.fixture(scope='module')
def sources():
    return T.source_hashes(REPO, T.BINDING_SOURCES)


def optimizer_for(model):
    from crypto_predictor.asset_set_optim import SetGPUAccumulatedCPUAdamW
    return SetGPUAccumulatedCPUAdamW(model)


def test_config(arm, updates=3, dev=(), every=1, eb=4):
    return T.trainer_config(arm, kind='cpu_test', label='CPU double test', updates=updates, development_updates=dev,
                            checkpoint_every=every, effective_batch=eb, test_only=True)


test_config.__test__ = False


class Arm:
    """One arm: fresh seed-7 model, fresh optimizer, bindings and (optionally) fresh progress."""
    def __init__(self, sets, sources, arm, output, config, window='w1', fresh=True):
        self.config, self.sets, self.sources = config, sets, sources
        self.model = P.tiny_double(T.ARMS[arm][1])
        self.optimizer = optimizer_for(self.model)
        self.binding = T.bindings(sets, config, self.model, sources=sources)
        self.output = T.open_window(output)
        self.progress = (T.initial_progress(config, self.binding, sets, window=T.window_record(window, output=self.output))
                         if fresh else None)

    def run(self, limit, **kwargs):
        return T.run_window(model=self.model, optimizer=self.optimizer, sets=self.sets, config=self.config,
                            binding=self.binding, progress=self.progress, output=self.output,
                            additional_update_limit=limit, **kwargs)

    def resume(self, pointer, **kwargs):
        self.progress, pointer = T.load_resume(pointer, self.model, self.optimizer, sets=self.sets, config=self.config,
                                               binding=self.binding, **kwargs)
        return pointer


def fingerprint(arm):
    return P._optimizer_fingerprint(arm.optimizer)


def trainables(model):
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


def strip(events):
    return [{k: v for k, v in e.items() if k not in ('timings', 'window_id')} for e in events]


def seed_globals():
    torch.manual_seed(123); np.random.seed(5); random.seed(9)


def rng_draws():
    return torch.rand(3).tolist(), np.random.rand(3).tolist(), [random.random() for _ in range(3)]


# ---------------------------------------------------------------- configuration, cells, plan

def test_pilot_and_verification_configs_are_fixed():
    from crypto_predictor.highres_memory import ADAMW_PRESET
    for arm in T.ARMS:
        config = T.pilot_config(arm)
        assert T.check_config(config) is config
        assert (config['effective_batch_sets'], config['microbatch_origins'], config['updates']) == (256, 1, 100)
        assert config['development_updates'] == list(range(0, 101, 10)) and config['test_only'] is False
        assert config['optimizer']['preset'] == ADAMW_PRESET and config['optimizer']['scheduler'] is None
        assert (config['context'], config['adapter_rank']) == T.ARMS[arm]
    verify = T.verification_config()
    assert (verify['arm'], verify['updates'], verify['development_updates'], verify['effective_batch_sets']) == (
        'd_joint_qk_lora8', 2, [], 256)
    with pytest.raises(ValueError, match='effective batch 256'):
        T.trainer_config('c_joint_frozen', kind='x', label='x', updates=1, development_updates=(), checkpoint_every=1,
                         effective_batch=32)
    with pytest.raises(ValueError, match='zero-return'):
        T.pilot_config(T.COMPARATOR)
    for bad in (dict(updates=0), dict(development_updates=(3, 1)), dict(development_updates=(5,)), dict(checkpoint_every=0)):
        args = dict(dict(kind='x', label='x', updates=2, development_updates=(), checkpoint_every=1), **bad)
        with pytest.raises(ValueError):
            T.trainer_config('c_joint_frozen', **args)
    tampered = dict(T.pilot_config('c_joint_frozen'), effective_batch_sets=128)
    with pytest.raises(ValueError, match='differs|256'):
        T.check_config(tampered)
    assert 'independent' in T.INDEPENDENT and 'ONE shared model' in T.INDEPENDENT
    assert set(T.source_hashes(REPO)) == set(T.SOURCES) and not any(s.startswith('tests/') for s in T.BINDING_SOURCES)
    assert set(T.TRAINER_SOURCES) <= set(T.SOURCES) and not any(s.startswith('docs/') for s in T.SOURCES)


def test_origin_cells_equal_batch_derived_counts(sets):
    for split in ('fit', 'dev'):
        origins = sets.eligible_origins(split)[::37]
        cells, available = T.origin_cells(sets, split, origins)
        for i, origin in enumerate(origins):
            b = sets.batch(split, [origin])
            assert np.array_equal(cells[i], (b['target_valid'] & b['input_available'][..., None])[0])
            assert np.array_equal(available[i], b['input_available'][0])
    with pytest.raises(ValueError):
        T.origin_cells(sets, 'fit', [int(sets.eligible_origins('dev')[0])])
    with pytest.raises(ValueError):
        T.origin_cells(sets, 'holdout', [0])


def test_verification_plan_is_deterministic_and_bound(sets):
    plan = T.verification_plan(sets)
    assert P.digest(T.verification_plan(sets)) == P.digest(plan)
    order = sets.epoch_order('fit', seed=7, epoch=0)
    u1, u2 = plan['updates']
    assert u1['origin_list'] == order[:256].tolist() and u2['origin_list'] == order[256:512].tolist()
    assert not set(u1['origin_list']) & set(u2['origin_list']) and len(set(u1['origin_list'])) == 256
    assert (u1['start_position'], u1['end_position'], u2['start_position'], u2['end_position']) == (0, 256, 256, 512)
    assert plan['check_input']['origin'] == int(order[-1]) and plan['check_input']['origin'] not in u1['origin_list'] + u2['origin_list']
    timing = plan['development_timing']
    assert timing['origins'] == sets.eligible_origins('dev')[:256].tolist() and timing['warmup_origins'] == 16
    assert timing['scores_recorded'] is False and timing['optimizer_updates_for_other_arms'] == 0
    assert timing['configuration_order'] == ['d_joint_qk_lora8', 'c_joint_frozen', 'b_independent_n1']
    assert plan['config_sha256'] == P.digest(T.verification_config())
    assert set(plan['updates'][0]) >= {'valid_cells', 'valid_cells_by_asset_horizon'}   # counts only, no label values
    assert 'calibration' in plan['splits_untouched'] and 'validation' in plan['splits_untouched']
    summary = T.validate_verification_batches(sets, plan)
    assert summary['fit']['joint']['valid_cells'] == summary['fit']['independent']['valid_cells']
    assert summary['fit']['independent']['model_sequences'] == 2 * summary['fit']['joint']['model_sequences']
    with pytest.raises(ValueError, match='registry differs'):
        T.validate_verification_batches(sets, plan, registry_keys=P.PAIR_REGISTRY[::-1])


def test_sequence_estimate_fits_the_reviewed_post_load_budget():
    estimate = T.sequence_estimate()
    assert set(estimate['parts']) >= {'update_1', 'checkpoint_1', 'destroy', 'strict_reload', 'update_2', 'checkpoint_2'}
    # 600 s post-load minus the post-load fingerprint (6.6 s measured) and the 60 s finalization reserve.
    assert estimate['total'] < P.POSTLOAD_SECONDS - 6.6 - P.FINALIZATION_RESERVE
    assert '10.2' not in json.dumps(estimate)


# ---------------------------------------------------------------- continuous vs interrupted/resumed

def test_continuous_and_interrupted_resumed_runs_agree(sets, sources, tmp_path):
    config = test_config('d_joint_qk_lora8', updates=3, dev=(0, 2))
    seed_globals()
    continuous = Arm(sets, sources, 'd_joint_qk_lora8', tmp_path / 'continuous', config)
    report = continuous.run(5)
    assert report['stop_reason'] == 'schedule_complete' and continuous.progress['updates'] == 3
    draws_continuous = rng_draws()

    seed_globals()
    first = Arm(sets, sources, 'd_joint_qk_lora8', tmp_path / 'r1', config)
    assert first.run(1)['stop_reason'] == 'additional_update_limit_reached'
    saved_fp, saved_progress = fingerprint(first), P.digest(first.progress)
    del first
    torch.manual_seed(999); np.random.seed(1); random.seed(2)          # perturb: reload must restore
    second = Arm(sets, sources, 'd_joint_qk_lora8', tmp_path / 'r2', config, window='w2', fresh=False)
    second.resume(tmp_path / 'r1' / 'latest.json')
    assert fingerprint(second) == saved_fp and P.digest(second.progress) == saved_progress
    T.begin_window(second.progress, T.window_record('w2', output=second.output), parent_output=tmp_path / 'r1')
    assert [w['window_id'] for w in second.progress['lineage']] == ['w1', 'w2']
    assert second.run(5)['stop_reason'] == 'schedule_complete'
    draws_resumed = rng_draws()

    # CPU double: bitwise equal (tolerance 0 observed); GPU evidence only ever claims a tolerance.
    assert fingerprint(second) == fingerprint(continuous)
    a, b = trainables(continuous.model), trainables(second.model)
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert strip(second.progress['update_events']) == strip(continuous.progress['update_events'])
    assert strip(second.progress['dev_events']) == strip(continuous.progress['dev_events'])
    assert second.progress['counters'] == continuous.progress['counters']
    assert second.progress['sampler'] == continuous.progress['sampler']
    assert {k: v for k, v in second.progress['best'].items() if k != 'window_id'} == \
           {k: v for k, v in continuous.progress['best'].items() if k != 'window_id'}
    assert draws_resumed == draws_continuous
    order = sets.epoch_order('fit', seed=7, epoch=0)
    assert [e['origins_sha256'] for e in second.progress['update_events']] == \
           [P._array_sha(order[i * 4:(i + 1) * 4]) for i in range(3)]


def test_optimizer_sampler_rng_and_counters_restored_exactly(sets, sources, tmp_path):
    config = test_config('c_joint_frozen', updates=2)
    arm = Arm(sets, sources, 'c_joint_frozen', tmp_path / 'a', config)
    arm.run(1)
    torch.manual_seed(31); np.random.seed(32); random.seed(33)
    expected = (torch.get_rng_state().clone(), np.random.get_state(), random.getstate())
    second = tmp_path / 'a2'
    second.mkdir()
    T.commit_checkpoint(second, arm.model, arm.optimizer, arm.progress, ('latest',))   # same update, captures RNG
    saved_fp, saved = fingerprint(arm), copy.deepcopy(arm.progress)
    steps = T._optimizer_steps(arm.optimizer)
    assert steps == [1]
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    fresh = Arm(sets, sources, 'c_joint_frozen', tmp_path / 'b', config, fresh=False)
    assert fingerprint(fresh) != saved_fp and not fresh.optimizer.state
    fresh.resume(second / 'latest.json')
    assert fingerprint(fresh) == saved_fp and T._optimizer_steps(fresh.optimizer) == [1]
    assert fresh.progress == saved and fresh.progress['sampler']['position'] == 4
    assert torch.equal(torch.get_rng_state(), expected[0])
    assert np.random.get_state()[1].tolist() == expected[1][1].tolist() and random.getstate() == expected[2]
    assert all(torch.equal(p.detach(), s.detach()) for _, p, s in fresh.optimizer.pairs)      # masters = model
    assert fresh.progress['counters']['set_presentations'] == 4 and fresh.progress['counters']['model_sequences'] == 4


# ---------------------------------------------------------------- best / latest

def scripted_evaluation(monkeypatch, binding, scores):
    calls = []
    def evaluate(model, sets, origins, context, **kwargs):
        calls.append(len(origins))
        cells, _ = T.origin_cells(sets, 'dev', origins)
        return dict(origins=len(origins), valid_cells=int(cells.sum()), valid_cells_by_asset_horizon=T._cells_record(sets, cells),
                    point=float(scores[len(calls) - 1]), point_by_asset_horizon={}, uncertainty_diagnostics={},
                    timings=dict(total_seconds=.01))
    monkeypatch.setattr(T, 'evaluate_development', evaluate)
    return calls


def test_best_and_latest_are_distinct_including_across_windows(sets, sources, tmp_path, monkeypatch):
    config = test_config('c_joint_frozen', updates=4, dev=(0, 1, 2, 3, 4))
    arm = Arm(sets, sources, 'c_joint_frozen', tmp_path / 'w1', config)
    calls = scripted_evaluation(monkeypatch, arm.binding, [1.0, .8, .9, .8, .7])
    arm.run(2)                                   # dev 0, update 1, dev 1, update 2, dev 2
    assert len(calls) == 3
    best = json.loads((arm.output / 'best.json').read_text())
    latest = json.loads((arm.output / 'latest.json').read_text())
    assert (best['role'], best['updates'], best['best']['score']) == ('best', 1, .8)
    assert (latest['role'], latest['updates'], latest['pending_dev']) == ('latest', 2, False)
    assert best['path'] != latest['path'] and best['sha256'] != latest['sha256']
    assert [e['improved'] for e in arm.progress['dev_events']] == [True, True, False]
    with pytest.raises(T.ResumeMismatch, match='only a latest pointer'):
        Arm(sets, sources, 'c_joint_frozen', tmp_path / 'x', config, fresh=False).resume(arm.output / 'best.json')
    # New window: best pointer carried unchanged; a tie (.8 at update 3) is not an improvement (earliest wins).
    nxt = Arm(sets, sources, 'c_joint_frozen', tmp_path / 'w2', config, window='w2', fresh=False)
    nxt.resume(arm.output / 'latest.json')
    T.begin_window(nxt.progress, T.window_record('w2', output=nxt.output), parent_output=arm.output)
    carried = json.loads((nxt.output / 'best.json').read_text())
    assert carried['sha256'] == best['sha256'] and carried['path'] == best['path']
    nxt.run(1)                                   # update 3, dev 3 (tie)
    assert json.loads((nxt.output / 'best.json').read_text())['sha256'] == best['sha256']
    nxt.run(1)                                   # update 4, dev 4 (improves)
    improved = json.loads((nxt.output / 'best.json').read_text())
    assert improved['updates'] == 4 and improved['best']['window_id'] == 'w2'
    assert json.loads((arm.output / 'best.json').read_text()) == best      # prior window untouched
    assert nxt.progress['best']['update'] == 4 and T._selection(nxt.progress['dev_events'])['update'] == 4


def test_pending_development_survives_a_budget_stop(sets, sources, tmp_path, monkeypatch):
    config = test_config('c_joint_frozen', updates=2, dev=(1,))
    arm = Arm(sets, sources, 'c_joint_frozen', tmp_path / 'w1', config)
    scripted_evaluation(monkeypatch, arm.binding, [.5])
    estimates = dict(T.estimates_for('c_joint_frozen'), development_origin_seconds=1e7)
    report = arm.run(1, estimates=estimates, deadline=1e9, clock=lambda: 0.)
    assert report['stop_reason'] == 'insufficient_budget_for_development'
    latest = json.loads((arm.output / 'latest.json').read_text())
    assert latest['updates'] == 1 and latest['pending_dev'] is True          # committed with the boundary pending
    arm2 = Arm(sets, sources, 'c_joint_frozen', tmp_path / 'w2', config, window='w2', fresh=False)
    arm2.resume(arm.output / 'latest.json')
    T.begin_window(arm2.progress, T.window_record('w2', output=arm2.output), parent_output=arm.output)
    report = arm2.run(1, estimates=estimates, deadline=1e9, clock=lambda: 0.)
    assert report['stop_reason'] == 'insufficient_budget_for_development' and arm2.progress['dev_events'] == []
    assert not (arm2.output / 'latest.json').exists()                         # nothing new to commit
    report = arm2.run(1)                                                      # dev replays before further fitting
    assert [e['update'] for e in arm2.progress['dev_events']] == [1] and arm2.progress['updates'] == 2


# ---------------------------------------------------------------- partial final update, masks

def test_partial_final_update_is_normalized_by_its_actual_cells(sets, sources, tmp_path):
    order = sets.epoch_order('fit', seed=7, epoch=0)
    total = len(order)
    eb = 256
    updates = T.max_updates(total, eb)
    assert total % eb and updates == 3
    config = test_config('c_joint_frozen', updates=updates, eb=eb)
    with pytest.raises(ValueError, match='one without-replacement epoch'):
        T.initial_progress(test_config('c_joint_frozen', updates=updates + 1, eb=eb), T.bindings(
            sets, test_config('c_joint_frozen', updates=updates + 1, eb=eb), P.tiny_double(0), sources=sources),
            sets, window=T.window_record('w', output=tmp_path))
    arm = Arm(sets, sources, 'c_joint_frozen', tmp_path / 'w1', config)
    report = arm.run(10)
    assert report['stop_reason'] == 'schedule_complete'
    last = arm.progress['update_events'][-1]
    cells, _ = T.origin_cells(sets, 'fit', order[2 * eb:])
    assert last['partial'] is True and last['origins'] == total - 2 * eb
    assert last['valid_cells'] == last['normalization_valid_cells'] == int(cells.sum())
    assert arm.progress['sampler']['position'] == total and arm.progress['counters']['set_presentations'] == total
    assert sum(e['origins'] for e in arm.progress['update_events']) == total
    again = arm.run(1)
    assert again['stop_reason'] == 'schedule_complete' and again['updates_completed'] == 0


def test_nan_and_missing_labels_never_reach_loss_or_gradients(sets):
    from crypto_predictor.asset_set_model import set_mean_variance_loss
    origins = [int(t) for t in sets.eligible_origins('fit') if not T.origin_cells(sets, 'fit', [t])[0].all()][:3]
    assert origins, 'fixture must contain partially labelled fit origins'
    grads = []
    for poison in (None, 1e6):
        model = P.tiny_double(8)
        optimizer = optimizer_for(model)
        optimizer.zero_grad()
        for origin in origins:
            inputs = P.arm_inputs(sets.batch('fit', [origin]), 'joint', P.PAIR_REGISTRY)
            assert torch.isnan(inputs['target'][~inputs['target_valid']]).all()
            target = inputs['target'] if poison is None else torch.where(inputs['target_valid'], inputs['target'],
                                                                          torch.full_like(inputs['target'], poison))
            mu, rho = model(inputs['features'], inputs['asset_ids'], inputs['input_available'])
            loss = set_mean_variance_loss(mu, rho, target, inputs['target_valid'], inputs['input_available'])
            assert torch.isfinite(loss['total']) and loss['valid_cells'] == int(inputs['target_valid'].sum())
            optimizer.accumulate_loss(loss)
        grads.append({n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad})
    for name in grads[0]:
        assert torch.isfinite(grads[0][name]).all() and torch.equal(grads[0][name], grads[1][name])
    result = T.evaluate_development(P.tiny_double(0), sets, sets.eligible_origins('dev')[-8:], 'joint')
    assert math.isfinite(result['point']) and result['valid_cells'] == int(
        T.origin_cells(sets, 'dev', sets.eligible_origins('dev')[-8:])[0].sum())


# ---------------------------------------------------------------- atomic commits and interruption

def test_atomic_checkpoint_failure_preserves_the_committed_state(sets, sources, tmp_path, monkeypatch):
    config = test_config('c_joint_frozen', updates=3)
    arm = Arm(sets, sources, 'c_joint_frozen', tmp_path / 'w1', config)
    arm.run(1)
    committed = (arm.output / 'latest.json').read_bytes()

    class Killed(BaseException):
        pass
    real_link = os.link
    def killed_link(source, destination, *args, **kwargs):
        if Path(destination).name.startswith('ckpt-'):
            raise Killed('killed between temporary write and publication')
        return real_link(source, destination, *args, **kwargs)
    monkeypatch.setattr(os, 'link', killed_link)
    with pytest.raises(Killed):
        arm.run(1)
    monkeypatch.setattr(os, 'link', real_link)
    names = sorted(p.name for p in arm.output.iterdir())
    assert names == ['ckpt-u0001-e0.pt', 'latest.json']                         # no file published, temp removed
    assert (arm.output / 'latest.json').read_bytes() == committed
    # A hard kill could leave a partial temporary file: it is never read.
    (arm.output / '.ckpt-u0002-e0.pt.partial').write_bytes(b'truncated')
    # A failed pointer publication leaves the previous pointer authoritative.
    arm2 = Arm(sets, sources, 'c_joint_frozen', tmp_path / 'w2', config, window='w2', fresh=False)
    arm2.resume(arm.output / 'latest.json')
    assert arm2.progress['updates'] == 1
    T.begin_window(arm2.progress, T.window_record('w2', output=arm2.output), parent_output=arm.output)
    real_replace = os.replace
    def failing_replace(source, destination):
        if Path(destination).name == 'latest.json':
            raise OSError('simulated crash before pointer replacement')
        return real_replace(source, destination)
    monkeypatch.setattr(os, 'replace', failing_replace)
    with pytest.raises(OSError, match='pointer replacement'):
        arm2.run(1)
    monkeypatch.setattr(os, 'replace', real_replace)
    assert (arm2.output / 'ckpt-u0002-e0.pt').is_file() and not (arm2.output / 'latest.json').exists()
    arm3 = Arm(sets, sources, 'c_joint_frozen', tmp_path / 'w3', config, window='w3', fresh=False)
    arm3.resume(arm.output / 'latest.json')                                   # still the update-1 commit
    assert arm3.progress['updates'] == 1


def test_uncommitted_update_is_redone_never_double_counted_or_skipped(sets, sources, tmp_path, monkeypatch):
    config = test_config('c_joint_frozen', updates=4, every=2)
    reference = Arm(sets, sources, 'c_joint_frozen', tmp_path / 'ref', config)
    reference.run(4)
    arm = Arm(sets, sources, 'c_joint_frozen', tmp_path / 'w1', config)
    real_commit = T.commit_checkpoint
    def crash_at_three(output, model, optimizer, progress, roles, **kwargs):
        if progress['updates'] == 3:
            raise RuntimeError('crash after update 3 stepped, before its commit')
        return real_commit(output, model, optimizer, progress, roles, **kwargs)
    monkeypatch.setattr(T, 'commit_checkpoint', crash_at_three)
    with pytest.raises(RuntimeError, match='before its commit'):
        arm.run(3)
    monkeypatch.setattr(T, 'commit_checkpoint', real_commit)
    assert json.loads((arm.output / 'latest.json').read_text())['updates'] == 2
    resumed = Arm(sets, sources, 'c_joint_frozen', tmp_path / 'w2', config, window='w2', fresh=False)
    resumed.resume(arm.output / 'latest.json')
    T.begin_window(resumed.progress, T.window_record('w2', output=resumed.output), parent_output=arm.output)
    resumed.run(4)
    assert resumed.progress['updates'] == 4
    assert strip(resumed.progress['update_events']) == strip(reference.progress['update_events'])
    assert resumed.progress['counters'] == reference.progress['counters']
    assert fingerprint(resumed) == fingerprint(reference)
    order = sets.epoch_order('fit', seed=7, epoch=0)
    seen = [e['origins_sha256'] for e in resumed.progress['update_events']]
    assert seen == [P._array_sha(order[i * 4:(i + 1) * 4]) for i in range(4)] and len(set(seen)) == 4


class Clock:
    def __init__(self, t=1000., step=1.):
        self.t, self.step = t, step
    def __call__(self):
        self.t += self.step
        return self.t


def test_deadline_stops_refuse_or_discard_unfinishable_work(sets, sources, tmp_path):
    config = test_config('c_joint_frozen', updates=3, eb=8)
    arm = Arm(sets, sources, 'c_joint_frozen', tmp_path / 'w1', config)
    initial = fingerprint(arm)
    params = trainables(arm.model)
    big = dict(T.estimates_for('c_joint_frozen'), update_seconds=1e9)
    report = arm.run(1, estimates=big, deadline=1e6)
    assert report['stop_reason'] == 'insufficient_budget_for_next_update' and report['updates_completed'] == 0
    assert not any(arm.output.iterdir()) and fingerprint(arm) == initial
    small = dict(update_seconds=1., checkpoint_seconds=1., development_origin_seconds=1.)
    clock = Clock()
    report = arm.run(1, estimates=small, clock=clock, deadline=clock.t + 15.)
    assert report['stop_reason'] == 'insufficient_budget_during_accumulation'
    assert report['accumulation']['accumulated_microsteps'] == 4 and report['accumulation']['optimizer_stepped'] is False
    assert report['accumulation_estimate']['optimizer_stepped'] is False
    assert fingerprint(arm) == initial and not arm.optimizer.state and arm.optimizer.valid_cells == 0
    assert all(p.grad is None for _, p, _ in arm.optimizer.pairs)
    assert all(torch.equal(params[n], p) for n, p in trainables(arm.model).items())
    assert arm.progress['updates'] == 0 and arm.progress['sampler']['position'] == 0
    assert not any(arm.output.iterdir())
    calls = dict(n=0)
    def guard():
        calls['n'] += 1
        if calls['n'] == 12:
            raise TimeoutError('post-load or overall budget exhausted')
    with pytest.raises(TimeoutError):
        arm.run(1, check=guard)
    assert fingerprint(arm) == initial and arm.optimizer.valid_cells == 0 and arm.progress['updates'] == 0
    assert all(p.grad is None for _, p, _ in arm.optimizer.pairs)
    with pytest.raises(RuntimeError, match='used after a failure'):
        arm.run(1)                                                            # never reused after an exception
    fresh = Arm(sets, sources, 'c_joint_frozen', tmp_path / 'w2', config)
    fresh.run(1)
    assert fresh.progress['updates'] == 1 and fresh.progress['update_events'][0]['start_position'] == 0


# ---------------------------------------------------------------- failures inside optimizer.step, step counts

def test_interruption_inside_optimizer_step_is_never_committed_or_reused(sets, sources, tmp_path):
    config = test_config('c_joint_frozen', updates=3)
    arm = Arm(sets, sources, 'c_joint_frozen', tmp_path / 'w1', config)
    arm.run(1)
    committed = (arm.output / 'latest.json').read_bytes()
    real_step = arm.optimizer.step
    def interrupted_step():
        real_step()                         # native AdamW stepped, then the guard fires during the weight copy
        raise TimeoutError('post-load or overall budget exhausted')
    arm.optimizer.step = interrupted_step
    state = {}
    with pytest.raises(TimeoutError):
        T.train_update(arm.model, arm.optimizer, sets, T.update_slice(T.fit_order(sets, config), 4, 2), 'joint',
                       state=state)
    assert state['optimizer_stepped'] is True and T._optimizer_steps(arm.optimizer) == [2]
    with pytest.raises(RuntimeError, match='used after a failure'):
        arm.run(1)
    with pytest.raises(RuntimeError, match='used after a failure'):
        T.commit_checkpoint(arm.output, arm.model, arm.optimizer, arm.progress, ('latest',))
    assert (arm.output / 'latest.json').read_bytes() == committed
    # The same interruption inside a window: the window marks its objects failed.
    other = Arm(sets, sources, 'c_joint_frozen', tmp_path / 'w2', config)
    real_other = other.optimizer.step
    def interrupted_other():
        real_other(); raise TimeoutError('guard')
    other.optimizer.step = interrupted_other
    with pytest.raises(TimeoutError):
        other.run(1)
    assert not (other.output / 'latest.json').exists()
    with pytest.raises(RuntimeError, match='used after a failure'):
        other.run(1)
    resumed = Arm(sets, sources, 'c_joint_frozen', tmp_path / 'w3', config, window='w3', fresh=False)
    resumed.resume(arm.output / 'latest.json')                    # committed update 1, steps [1]
    assert resumed.progress['updates'] == 1 and T._optimizer_steps(resumed.optimizer) == [1]


def forge_commit(tmp_path, name, model, optimizer, progress):
    """A checkpoint with a self-consistent pointer (bytes and progress digest) but arbitrary contents."""
    from crypto_predictor.asset_set_checkpoint import save_set_checkpoint
    root = tmp_path / name
    root.mkdir()
    binding = progress['bindings']
    save_set_checkpoint(root / 'ckpt.pt', model, optimizer, preprocessing=binding['normalization']['preprocessing'],
                        target_scales=binding['normalization']['target_scales'], progress=progress)
    record = dict(schema=T.POINTER_SCHEMA, role='latest', path=str(root / 'ckpt.pt'), name='ckpt.pt',
                  sha256=P.sha256_file(root / 'ckpt.pt'), progress_sha256=P.digest(progress), bindings=binding,
                  config_sha256=progress['config_sha256'], arm=progress['arm'])
    (root / 'latest.json').write_text(json.dumps(record))
    return root / 'latest.json'


def test_resume_rejects_step_count_and_progress_inconsistent_checkpoints(sets, sources, tmp_path):
    config = test_config('c_joint_frozen', updates=3)
    arm = Arm(sets, sources, 'c_joint_frozen', tmp_path / 'w1', config)
    arm.run(1)
    one = copy.deepcopy(arm.progress)
    nxt = Arm(sets, sources, 'c_joint_frozen', tmp_path / 'w2', config, window='w2', fresh=False)
    nxt.resume(arm.output / 'latest.json')
    T.begin_window(nxt.progress, T.window_record('w2', output=nxt.output), parent_output=arm.output)
    nxt.run(1)                                                       # optimizer now at step 2
    pointer = forge_commit(tmp_path, 'steps', nxt.model, nxt.optimizer, one)   # progress says 1 update
    target = Arm(sets, sources, 'c_joint_frozen', tmp_path / 'x', config, fresh=False)
    with pytest.raises(T.ResumeMismatch, match='step count'):
        target.resume(pointer)
    with pytest.raises(T.ResumeMismatch, match='step count'):
        T.commit_checkpoint(tmp_path / 'x', nxt.model, nxt.optimizer, one, ('latest',))
    tampered = copy.deepcopy(arm.progress)
    tampered['counters']['valid_cells'] += 1
    pointer = forge_commit(tmp_path, 'progress', arm.model, arm.optimizer, tampered)
    with pytest.raises(T.ResumeMismatch, match='counters'):
        Arm(sets, sources, 'c_joint_frozen', tmp_path / 'y', config, fresh=False).resume(pointer)


# ---------------------------------------------------------------- pointer crash recovery and parent binding

def test_crash_between_latest_and_best_pointer_writes_is_recovered(sets, sources, tmp_path, monkeypatch):
    config = test_config('c_joint_frozen', updates=3, dev=(0, 1, 2))
    arm = Arm(sets, sources, 'c_joint_frozen', tmp_path / 'w1', config)
    scripted_evaluation(monkeypatch, arm.binding, [1.0, .5, .4, .3])
    arm.run(1)                                                       # dev0 (best), update 1, dev1 (best)
    real = T._durable_json
    def crash_on_best(path, value):
        if Path(path).name == 'best.json':
            raise OSError('crash between pointer publications')
        return real(path, value)
    monkeypatch.setattr(T, '_durable_json', crash_on_best)
    with pytest.raises(OSError, match='between pointer'):
        arm.run(1)                                                   # update 2, dev2 improves: latest written, best not
    monkeypatch.setattr(T, '_durable_json', real)
    latest = json.loads((arm.output / 'latest.json').read_text())
    stale = json.loads((arm.output / 'best.json').read_text())
    assert latest['updates'] == 2 and latest['best']['update'] == 2 and stale['updates'] == 1
    nxt = Arm(sets, sources, 'c_joint_frozen', tmp_path / 'w2', config, window='w2', fresh=False)
    nxt.resume(arm.output / 'latest.json')
    T.begin_window(nxt.progress, T.window_record('w2', output=nxt.output), parent_output=arm.output)
    carried = json.loads((nxt.output / 'best.json').read_text())
    assert carried['sha256'] == latest['sha256'] and carried['role'] == 'best' and 'rebuilt' in carried['recovered']
    # First-ever improvement interrupted the same way: no best.json at all, still recovered.
    fresh = Arm(sets, sources, 'c_joint_frozen', tmp_path / 'f1', config)
    scripted_evaluation(monkeypatch, fresh.binding, [1.0])
    monkeypatch.setattr(T, '_durable_json', crash_on_best)
    with pytest.raises(OSError):
        fresh.run(1)
    monkeypatch.setattr(T, '_durable_json', real)
    assert not (fresh.output / 'best.json').exists()
    again = Arm(sets, sources, 'c_joint_frozen', tmp_path / 'f2', config, window='w2', fresh=False)
    again.resume(fresh.output / 'latest.json')
    T.begin_window(again.progress, T.window_record('w2', output=again.output), parent_output=fresh.output)
    assert json.loads((again.output / 'best.json').read_text())['updates'] == 0


def test_begin_window_rejects_wrong_parent_and_inconsistent_best(sets, sources, tmp_path, monkeypatch):
    config = test_config('c_joint_frozen', updates=3, dev=(0, 1))
    arm = Arm(sets, sources, 'c_joint_frozen', tmp_path / 'w1', config)
    scripted_evaluation(monkeypatch, arm.binding, [1.0, 2.0])
    arm.run(1)                                                       # best at update 0, latest at update 1
    other = Arm(sets, sources, 'c_joint_frozen', tmp_path / 'other', test_config('c_joint_frozen', updates=3))
    other.run(1)
    def resumed(name):
        value = Arm(sets, sources, 'c_joint_frozen', tmp_path / name, config, window='w2', fresh=False)
        value.resume(arm.output / 'latest.json')
        return value
    nxt = resumed('a')
    with pytest.raises(T.ResumeMismatch, match='wrong parent'):
        T.begin_window(nxt.progress, T.window_record('w2', output=nxt.output), parent_output=other.output)
    best = arm.output / 'best.json'
    record = json.loads(best.read_text())
    best.write_text(json.dumps(dict(record, updates=1)))
    with pytest.raises(T.ResumeMismatch, match='best pointer differs'):
        T.begin_window(nxt.progress, T.window_record('w2', output=nxt.output), parent_output=arm.output)
    best.unlink()                                                    # best is not latest's own file: no recovery
    with pytest.raises(T.ResumeMismatch, match='best pointer differs'):
        T.begin_window(nxt.progress, T.window_record('w2', output=nxt.output), parent_output=arm.output)
    best.write_text(json.dumps(record))
    T.begin_window(nxt.progress, T.window_record('w2', output=nxt.output), parent_output=arm.output)
    assert json.loads((nxt.output / 'best.json').read_text())['sha256'] == record['sha256']


# ---------------------------------------------------------------- provenance / binding mismatches

def test_resume_binding_mismatches_fail_clearly_before_any_mutation(sets, sources, tmp_path):
    config = test_config('c_joint_frozen', updates=2)
    arm = Arm(sets, sources, 'c_joint_frozen', tmp_path / 'w1', config)
    arm.run(1)
    pointer = arm.output / 'latest.json'
    target = Arm(sets, sources, 'c_joint_frozen', tmp_path / 'x', config, fresh=False)
    before = fingerprint(target)
    changes = {
        'assets': lambda b: b['assets'].update(registry=b['assets']['registry'][::-1]),
        'architecture': lambda b: b['architecture'].update(adapter_rank=8),
        'objective': lambda b: b['objective']['objective'].update(uncertainty_weight=2.),
        'normalization': lambda b: b['normalization']['preprocessing']['assets']['BTC-USD'].update(preprocessing_hash='0' * 64),
        'index': lambda b: b['index'].update(approved_index_sha256='0' * 64),
        'backbone': lambda b: b['backbone'].update(observed_revision='other-revision'),
        'schedule': lambda b: b['schedule'].update(fit_order_sha256='0' * 64),
        'config': lambda b: b['config'].update(config_sha256='0' * 64),
        'sources': lambda b: b['sources'].update({'crypto_predictor/pair_trainer.py': '0' * 64}),
    }
    assert set(changes) == set(T.BINDING_KEYS)
    for key, change in changes.items():
        expected = copy.deepcopy(target.binding); change(expected)
        with pytest.raises(T.ResumeMismatch, match='resume binding differs: ' + key):
            T.load_resume(pointer, target.model, target.optimizer, sets=sets, config=config, binding=expected)
        assert fingerprint(target) == before and not target.optimizer.state
    # Same parameter shapes, different arm: a frozen-joint checkpoint never initializes the independent arm.
    b_config = test_config('b_independent_n1', updates=2)
    other = Arm(sets, sources, 'b_independent_n1', tmp_path / 'b', b_config, fresh=False)
    with pytest.raises(T.ResumeMismatch, match='architecture'):
        other.resume(pointer)
    with pytest.raises(T.ResumeMismatch, match='never silently restarted'):
        target.resume(tmp_path / 'missing' / 'latest.json')
    data = bytearray((arm.output / 'ckpt-u0001-e0.pt').read_bytes())
    tampered = tmp_path / 'tampered'
    tampered.mkdir()
    shutil.copyfile(pointer, tampered / 'latest.json')
    record = json.loads(pointer.read_text())
    (tampered / 'ckpt.pt').write_bytes(bytes(data[:-1]) + bytes([data[-1] ^ 1]))
    (tampered / 'latest.json').write_text(json.dumps(dict(record, path=str(tampered / 'ckpt.pt'))))
    with pytest.raises(T.ResumeMismatch, match='bytes differ'):
        target.resume(tampered / 'latest.json')
    target.resume(pointer)                                                    # the genuine commit resumes
    assert target.progress['updates'] == 1


def test_progress_tampering_is_detected(sets, sources, tmp_path, monkeypatch):
    config = test_config('c_joint_frozen', updates=3, dev=(0, 1))
    arm = Arm(sets, sources, 'c_joint_frozen', tmp_path / 'w1', config)
    scripted_evaluation(monkeypatch, arm.binding, [1., 2.])
    arm.run(2)
    good = arm.progress
    T.validate_progress(good, config, arm.binding, sets)
    def bad(change):
        value = copy.deepcopy(good); change(value); return value
    tampers = [
        lambda p: p['sampler'].update(position=p['sampler']['position'] + 1),
        lambda p: p['counters'].update(valid_cells=p['counters']['valid_cells'] + 1),
        lambda p: p['counters'].update(model_sequences=p['counters']['model_sequences'] * 2),
        lambda p: p['update_events'][0].update(origins_sha256='0' * 64),
        lambda p: p['update_events'][1].update(valid_cells=1),
        lambda p: p['update_events'].pop(),
        lambda p: p.update(updates=p['updates'] + 1),
        lambda p: p['dev_events'][1].update(improved=True),
        lambda p: p.update(best=dict(p['best'], update=1)),
        lambda p: p.update(pending_dev=True),
        lambda p: p['dev_events'].pop(),
        lambda p: p['lineage'].append(copy.deepcopy(p['lineage'][0])),
        lambda p: p.update(bindings_sha256='0' * 64),
        lambda p: p.update(schema='other'),
    ]
    for change in tampers:
        with pytest.raises(T.ResumeMismatch):
            T.validate_progress(bad(change), config, arm.binding, sets)


# ---------------------------------------------------------------- arm isolation and guards

def test_independent_arms_never_inherit_weights_optimizer_or_sampler(sets, sources, tmp_path):
    fresh = {arm: Arm(sets, sources, arm, tmp_path / arm, test_config(arm, updates=1)) for arm in sorted(T.ARMS)}
    shared = {arm: P._optimizer_fingerprint(a.optimizer, shared_only=True) for arm, a in fresh.items()}
    assert len(set(shared.values())) == 1                                     # same seed-7 shared trainables
    assert fingerprint(fresh['b_independent_n1']) == fingerprint(fresh['c_joint_frozen'])
    initial_c = fingerprint(fresh['c_joint_frozen'])
    for arm in sorted(T.ARMS):
        fresh[arm].run(1)
    later = Arm(sets, sources, 'b_independent_n1', tmp_path / 'later', test_config('b_independent_n1', updates=1))
    assert fingerprint(later) == initial_c and not later.optimizer.state     # no carryover from trained arms
    assert later.progress['sampler']['position'] == 0 and later.progress['updates'] == 0
    b, c, d = (fresh[a].progress['counters'] for a in ('b_independent_n1', 'c_joint_frozen', 'd_joint_qk_lora8'))
    assert b['set_presentations'] == c['set_presentations'] == d['set_presentations'] == 4
    assert b['model_sequences'] == 2 * c['model_sequences'] and c['model_sequences'] == d['model_sequences']
    assert b['asset_presentations'] == c['asset_presentations'] and b['valid_cells'] == c['valid_cells'] == d['valid_cells']
    assert fresh['b_independent_n1'].progress['bindings']['architecture']['context'] == 'independent'
    assert fingerprint(fresh['b_independent_n1']) != fingerprint(fresh['c_joint_frozen'])    # context changes training


def test_duplicate_origin_and_registry_guards_remain(sets, sources, tmp_path):
    arm = Arm(sets, sources, 'c_joint_frozen', tmp_path / 'w1', test_config('c_joint_frozen'))
    origin = int(sets.eligible_origins('fit')[0])
    with pytest.raises(ValueError, match='duplicate'):
        T.train_update(arm.model, arm.optimizer, sets, [origin, origin], 'joint')
    with pytest.raises(ValueError, match='duplicate'):
        T.evaluate_development(arm.model, sets, [int(sets.eligible_origins('dev')[0])] * 2, 'joint')
    with pytest.raises(ValueError, match='duplicate'):
        sets.batch('fit', [origin, origin])
    reversed_model = P.tiny_double(0, registry_keys=P.PAIR_REGISTRY[::-1])
    with pytest.raises(ValueError, match='registry'):
        T.bindings(sets, test_config('c_joint_frozen'), reversed_model, sources=sources)
    with pytest.raises(ValueError, match='registry differs'):
        T.train_update(reversed_model, optimizer_for(reversed_model), sets, [origin], 'joint',
                       registry_keys=P.PAIR_REGISTRY[::-1])
    canonical = M.SynchronizedSets(sets.stores, P.PAIR)
    with pytest.raises(ValueError, match='pair registry'):
        T.bindings(canonical, test_config('c_joint_frozen'), arm.model, sources=sources)
    with pytest.raises(ValueError, match='pair registry'):
        T.verification_plan(canonical)
    assert not arm.optimizer.state and arm.optimizer.valid_cells == 0


# ---------------------------------------------------------------- development evaluation

def test_evaluation_leaves_training_state_unchanged_and_restores_modes(sets, sources, tmp_path):
    arm = Arm(sets, sources, 'd_joint_qk_lora8', tmp_path / 'w1', test_config('d_joint_qk_lora8'))
    arm.run(1)
    arm.model.train(); arm.model.backbone.eval(); arm.model.head.eval()
    modes = {n: m.training for n, m in arm.model.named_modules()}
    params, opt, progress = trainables(arm.model), fingerprint(arm), P.digest(arm.progress)
    torch.manual_seed(77); np.random.seed(78)
    rng = (torch.get_rng_state().clone(), np.random.get_state()[1].copy())
    origins = sets.eligible_origins('dev')[:32]
    draws = []
    hook = arm.model.head.register_forward_hook(lambda m, i, o: draws.append(torch.rand(1)))   # consumes RNG
    result = T.evaluate_development(arm.model, sets, origins, 'joint', warmup=4)
    hook.remove()
    assert len(draws) == len(origins)
    assert {n: m.training for n, m in arm.model.named_modules()} == modes
    assert all(torch.equal(params[n], p) for n, p in trainables(arm.model).items())
    assert fingerprint(arm) == opt and P.digest(arm.progress) == progress
    assert all(p.grad is None for p in arm.model.parameters())
    assert torch.equal(torch.get_rng_state(), rng[0]) and np.array_equal(np.random.get_state()[1], rng[1])
    cells, _ = T.origin_cells(sets, 'dev', origins)
    assert result['valid_cells'] == int(cells.sum()) and result['valid_cells_by_asset_horizon'] == T._cells_record(sets, cells)
    assert result['uncertainty_diagnostics']['applicable'] is True and 'point' in result['selection_metric']
    assert result['timings']['warmup_origins'] == 4 and result['timings']['streaming_reduction_seconds'] >= 0
    zero = T.zero_return_development(sets, origins)
    assert zero['valid_cells'] == result['valid_cells'] and zero['origins_sha256'] == result['origins_sha256']
    squares = count = 0.
    for origin in origins:
        b = sets.batch('dev', [origin]); valid = b['target_valid'] & b['input_available'][..., None]
        squares += float(np.square(b['targets'][valid].astype(np.float64)).sum()); count += int(valid.sum())
    assert zero['point'] == pytest.approx(.5 * squares / count, rel=1e-6)
    assert zero['uncertainty_diagnostics']['applicable'] is False
    independent = T.evaluate_development(arm.model, sets, origins, 'independent')
    assert independent['valid_cells'] == result['valid_cells']
    timing = T.evaluate_development(arm.model, sets, origins, 'joint', warmup=4, discard_scores=True)
    assert 'point' not in timing and 'discarded' in timing['scores']
    with pytest.raises(P.InsufficientBudget):
        T.evaluate_development(arm.model, sets, origins, 'joint', warmup=2, clock=Clock(), deadline=1030.)
    assert {n: m.training for n, m in arm.model.named_modules()} == modes and fingerprint(arm) == opt


# ---------------------------------------------------------------- verification sequence (spec part 6)

def test_verification_sequence_end_to_end_on_double(sets, sources, tmp_path):
    plan = T.verification_plan(sets)
    report, commits, released = {}, [], []
    out = T.open_window(tmp_path / 'verification')
    T.run_verification(sets=sets, plan=plan, build_model=P.tiny_double, build_optimizer=optimizer_for,
                       release=lambda: released.append(1), output=out, report=report, commit=lambda: commits.append(1),
                       sources=sources, allocated=lambda: None)
    assert not torch.cuda.is_initialized()
    v = report['verification']
    assert report['status'] == 'passed' and v['status'] == 'completed' and v['scratch_updates'] == 2
    assert v['pilot_progress'] is False and v['promoted'] is False
    checks = v['reload']['checks']
    assert checks['progress_restored'] and checks['optimizer_state_restored'] and checks['cpu_masters_equal_model']
    assert checks['torch_rng_restored'] and checks['optimizer_steps'] == [1] and checks['prediction_within_tolerance']
    assert checks['numpy_rng_restored'] is True and checks['python_rng_restored'] is True
    assert checks['cuda_rng_restored'] is None                                 # CUDA never initialized on CPU
    assert checks['sampler_after_reload']['position'] == 256 and 'no bitwise' in checks['claim']
    assert v['destroy']['model_optimizer_parameter_master_released'] is True
    u2 = v['update_2_checks']
    assert u2['consumed_next_scheduled_origins'] and (u2['start_position'], u2['end_position']) == (256, 512)
    assert u2['optimizer_steps_after'] == [2] and u2['presentations']['set_presentations'] == 512
    latest = json.loads((out / 'latest.json').read_text())
    assert latest['updates'] == 2 and latest['promotion'] is False and latest['pilot_progress'] is False
    assert sorted(p.name for p in out.glob('ckpt-*.pt')) == ['ckpt-u0001-e0.pt', 'ckpt-u0002-e0.pt']
    assert report['development_timing_measured'] == list(T.DEV_TIMING_ORDER)
    for entry in report['development_timing']:
        assert entry['status'] == 'completed' and entry['optimizer_updates'] == 0 and entry['scores_recorded'] is False
        assert 'point' not in entry['result'] and entry['result']['valid_cells'] == plan['development_timing']['valid_cells']
        assert entry['result']['origins_sha256'] == plan['development_timing']['origins_sha256']
    json.dumps(report, allow_nan=False)


def test_verification_refuses_work_that_cannot_finish(sets, sources, tmp_path):
    plan = T.verification_plan(sets)
    out = T.open_window(tmp_path / 'short')
    report = {}
    clock = Clock(step=.01)
    T.run_verification(sets=sets, plan=plan, build_model=P.tiny_double, build_optimizer=optimizer_for,
                       release=lambda: None, output=out, report=report, commit=lambda: None, sources=sources,
                       clock=clock, deadline=clock.t + T.sequence_estimate()['total'] - 1.)
    assert report['status'] == 'stopped_not_admitted' and not any(out.iterdir())
    with pytest.raises(ValueError, match='different config'):
        T.run_verification(sets=sets, plan=dict(plan, config_sha256='0' * 64), build_model=P.tiny_double,
                           build_optimizer=optimizer_for, release=lambda: None, output=out, report={},
                           commit=lambda: None, sources=sources)


@pytest.mark.parametrize('module,attribute,flag', [(np.random, 'set_state', 'numpy_rng_restored'),
                                                     (random, 'setstate', 'python_rng_restored')])
def test_verification_reports_unrestored_numpy_or_python_rng(sets, sources, tmp_path, monkeypatch, module, attribute, flag):
    def perturbing_build(rank):
        model = P.tiny_double(rank)
        np.random.seed(int(np.random.randint(1 << 30)) + 1); random.seed(random.random())
        return model
    monkeypatch.setattr(module, attribute, lambda *args: None)          # checkpoint RNG restore disabled
    with pytest.raises(RuntimeError, match='"%s": false' % flag):
        T.run_verification(sets=sets, plan=T.verification_plan(sets), build_model=perturbing_build,
                           build_optimizer=optimizer_for, release=lambda: None,
                           output=T.open_window(tmp_path / 'rng'), report={}, commit=lambda: None, sources=sources)


def test_verification_detects_an_incomplete_destroy(sets, sources, tmp_path):
    leaked = []
    def leaky_optimizer(model):
        leaked.append(model)
        return optimizer_for(model)
    with pytest.raises(RuntimeError, match='destroy incomplete'):
        T.run_verification(sets=sets, plan=T.verification_plan(sets), build_model=P.tiny_double,
                           build_optimizer=leaky_optimizer, release=lambda: None,
                           output=T.open_window(tmp_path / 'leak'), report={}, commit=lambda: None, sources=sources)


def test_window_transition_is_single_use_and_append_only(sets, sources, tmp_path):
    config = test_config('c_joint_frozen', updates=2)
    arm = Arm(sets, sources, 'c_joint_frozen', tmp_path / 'w1', config)
    arm.run(1)
    with pytest.raises(FileExistsError):
        T.open_window(arm.output)
    before = {p.name: P.sha256_file(p) for p in arm.output.iterdir()}
    nxt = Arm(sets, sources, 'c_joint_frozen', tmp_path / 'w2', config, window='w2', fresh=False)
    nxt.resume(arm.output / 'latest.json')
    with pytest.raises(ValueError, match='already used'):
        T.begin_window(copy.deepcopy(nxt.progress), T.window_record('w1', output=nxt.output), parent_output=arm.output)
    T.begin_window(nxt.progress, T.window_record('w2', output=nxt.output, authorization=dict(sha256='a' * 64)),
                   parent_output=arm.output)
    nxt.run(1)
    assert {p.name: P.sha256_file(p) for p in arm.output.iterdir()} == before    # parent window never rewritten
    lineage = nxt.progress['lineage']
    assert lineage[1]['parent']['latest'] == before['latest.json'] and lineage[1]['authorization'] == dict(sha256='a' * 64)
    assert nxt.progress['update_events'][1]['window_id'] == 'w2' and nxt.progress['update_events'][0]['window_id'] == 'w1'


# ---------------------------------------------------------------- harness: receipts, routers, launch (no GPU)

def main_root():
    from scripts.pair_preflight import shared_root
    return shared_root(REPO)


def evidence_root(tmp_path):
    from scripts import pair_trainer as S
    main = main_root()
    data = tmp_path / 'data-root'
    for name in (P.FULL_VERIFY[0], P.HOST_BOUNDARY[0], P.SCOPED_ROUTER_CONFIG[0], S.STOP_RECEIPT, S.PREFLIGHT_MANIFEST[0]):
        if not (main / name).is_file():
            pytest.skip('immutable evidence not present: ' + name)
        (data / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(main / name, data / name)
    return data


class Ledger:
    def __init__(self, statuses):
        self.statuses, self.prepared, self.invoked, self.built = statuses, [], [], []


def faithful_router_class(ledger, scoped):
    """Config-faithful stand-in for Router/ApprovedHostRouter (as in tests/test_pair_preflight.py)."""
    class FaithfulRouter:
        actual_model = 'claude-opus-5-5'
        def __init__(self, root=None, config=None, state_dir=None, client=None):
            self.label = 'scoped' if config is not None and config == scoped else 'default'
            ledger.built.append((self.label, client))
        def _approved(self, entry):
            under = entry.get('approved_under')
            return entry['status'] == 'verified' and entry.get('valid', True) and under in (None, self.label)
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
    from scripts import pair_trainer as S
    from scripts import pair_preflight as SP
    data = evidence_root(tmp_path)
    run = tmp_path / 'run'
    run.mkdir()
    names = dict(RUN=run, OUTPUT=run / 'actual-verification', QA_RECEIPT=run / 'code-qa-receipt.json',
                 AUTHORIZATION=run / 'gpu-authorization.json', DRY_RUN=run / 'dry-run.json',
                 GPU_TASK=run / 'gpu.task.json', OPERATOR=run / 'gpu-operator.json', ROUTE=run / 'gpu.route.json',
                 IDENTITY=run / 'gpu.identity.json', LAUNCH=run / 'gpu-launch.json', PROCESS=run / 'gpu-process.json',
                 EXECUTION=run / 'gpu.execution.json', LOG=run / 'gpu-job.log', CLEANUP=run / 'cleanup-receipt.json',
                 PRECHECK_FAILURE=run / 'child-precheck-failure.json', DATA=data)
    for name, value in names.items():
        monkeypatch.setattr(S, name, value)
    monkeypatch.setattr(SP, 'DATA', data)
    monkeypatch.setattr(S, 'open_sets', lambda root=None: pair)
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
    plan = T.verification_plan(sets)
    config = T.verification_config()
    return dict(status='passed', mode='cpu_dry_run', cuda_initialized=False, config=config,
                config_sha256=P.digest(config), sources=T.source_hashes(S.ROOT), code_root=str(S.ROOT),
                data_root=str(data), plan=plan, plan_sha256=P.digest(plan),
                batch_validation=T.validate_verification_batches(sets, plan),
                full_verify=dict(sha256=P.FULL_VERIFY[1]), preflight_evidence=S.validate_preflight_evidence(data),
                stop_receipt=dict(sha256=P.sha256_file(data / S.STOP_RECEIPT)),
                double=dict(status='passed', arms=sorted(T.ARMS), development_timing_measured=list(T.DEV_TIMING_ORDER)))


def write_bindings(S, run, data, sets, tmp_path, dry=None):
    report = tmp_path / 'qa.md'; report.write_text('PASS\n')
    (run / 'code-qa-receipt.json').write_text(json.dumps(dict(
        status='PASS', open_conditions=[], task_id=S.CODE_TASK_ID, qa_task_id=S.QA_TASK_ID,
        reviewer_actor=REVIEWER_ID, source_hashes=T.source_hashes(S.ROOT), report_path=str(report),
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


def test_static_bindings_require_exact_receipts(script, pair, tmp_path):
    S, run, data, _ = script
    auth = write_bindings(S, run, data, pair[1], tmp_path)
    dry, bound = S.static_bindings(pair[1])
    assert bound['config_sha256'] == P.digest(T.verification_config()) and set(bound['sources']) == set(T.SOURCES)
    assert bound['preflight_evidence']['sampled_peak_conservative_bytes'] + P.SPARE_MIB * P.MIB <= P.MAXIMUM_TOTAL_DEVICE_MIB * P.MIB
    for key, bad in (('post_load_seconds', 900.), ('maximum_total_device_mib', 12000), ('scratch_updates', 3),
                     ('no_retry', False), ('dry_run_sha256', '0' * 64), ('promotion', True), ('effective_batch', 32),
                     ('development_scoring', True), ('arm', 'c_joint_frozen'), ('scoped_router_config_sha256', '0' * 64)):
        (run / 'gpu-authorization.json').write_text(json.dumps(dict(auth, **{key: bad})))
        with pytest.raises(ValueError, match='authorization differs'):
            S.static_bindings(pair[1])
    (run / 'gpu-authorization.json').write_text(json.dumps(auth))
    receipt = json.loads((run / 'code-qa-receipt.json').read_text())
    for key, bad in (('status', 'PASS_WITH_CONDITIONS'), ('open_conditions', ['c1']), ('task_id', 'other'),
                     ('qa_task_id', 'other')):
        (run / 'code-qa-receipt.json').write_text(json.dumps(dict(receipt, **{key: bad})))
        with pytest.raises(ValueError, match='independent PASS'):
            S.static_bindings(pair[1])
    receipt['source_hashes']['crypto_predictor/pair_trainer.py'] = '0' * 64
    (run / 'code-qa-receipt.json').write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match='source changed'):
        S.static_bindings(pair[1])


def test_forged_or_stale_dry_run_rejected_before_lock(script, pair, tmp_path):
    S, run, data, _ = script
    genuine = genuine_dry_run(S, pair[1], data)
    forged = dict(genuine['plan'], check_input=dict(genuine['plan']['check_input'], origin=genuine['plan']['updates'][0]['first_origin']))
    forgeries = {
        'plan differs': dict(genuine, plan=forged, plan_sha256=P.digest(forged)),
        'stale': dict(genuine, sources=dict(genuine['sources'], **{'crypto_predictor/pair_trainer.py': '0' * 64})),
        'main checkout': dict(genuine, data_root='/elsewhere'),
        'CPU double': dict(genuine, double=dict(genuine['double'], development_timing_measured=['d_joint_qk_lora8'])),
        'current config': dict(genuine, config=dict(genuine['config'], updates=3)),
        'preflight evidence': dict(genuine, preflight_evidence={}),
        'batch validation': dict(genuine, batch_validation={}),
    }
    for message, dry in forgeries.items():
        write_bindings(S, run, data, pair[1], tmp_path, dry=dry)
        with pytest.raises(ValueError, match=message):
            S.static_bindings(pair[1])


def test_real_approved_worktree_mapping_binds_code_only():
    """C1 regression: the REAL approved-worktree mapping, not copies of the current repo."""
    from scripts import pair_trainer as S
    main = main_root()
    mapping = S.BYTE_BOUND_APPROVALS
    assert set(mapping) == set(P.BYTE_BOUND_APPROVALS) | {S.CODE_TASK_ID}
    assert mapping[S.CODE_TASK_ID] == ('.worktrees/pair-trainer', T.TRAINER_SOURCES)
    for task, (worktree, files) in P.BYTE_BOUND_APPROVALS.items():
        assert mapping[task] == (worktree, tuple(f for f in files if not f.startswith('docs/')))
        assert all(f in mapping[task][1] for f in files if not f.startswith('docs/'))     # no code file dropped
    assert not any(f.startswith('docs/') for _, files in mapping.values() for f in files)
    if not all((main / w).is_dir() for w, _ in mapping.values()):
        pytest.skip('approved producer worktrees not present')
    # Approved snapshot bytes == the code that will be integrated (this worktree; root for the others).
    checked = S.verify_byte_bindings(approved_root=main, current_root=REPO)
    assert 'crypto_predictor/pair_preflight.py' in checked and 'crypto_predictor/pair_trainer.py' in checked
    preflight = {t: m for t, m in mapping.items() if t != S.CODE_TASK_ID}
    assert S.verify_byte_bindings(approved_root=main, current_root=main, mapping=preflight)
    with pytest.raises(RuntimeError, match='code files only'):
        S.verify_byte_bindings(approved_root=main, current_root=main, mapping=P.BYTE_BOUND_APPROVALS)
    proposal = 'docs/ASSET_SET_PAIR_PILOT_PROPOSAL.md'
    worktree = P.BYTE_BOUND_APPROVALS[P.REVISION_TASK_ID][0]
    if (main / worktree / proposal).read_bytes() != (main / proposal).read_bytes():
        # The revised root proposal would have blocked the old binding; it no longer matters.
        assert proposal not in mapping[P.REVISION_TASK_ID][1]


def test_child_environment_drops_secret_variables():
    from scripts import pair_trainer as S
    env = S.child_environment(dict(PATH='/bin', CUDA_VISIBLE_DEVICES='0', CRYPTO_GPU_LOCK_FD='5', HOME='/h',
                                   FASTINO_API_KEY='x', OPENAI_API_KEY='x', HF_TOKEN='x', AWS_SECRET_ACCESS_KEY='x',
                                   PGPASSWORD='x', GOOGLE_APPLICATION_CREDENTIALS='x'))
    assert env == dict(PATH='/bin', CUDA_VISIBLE_DEVICES='0', CRYPTO_GPU_LOCK_FD='5', HOME='/h',
                       OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')


def test_preflight_memory_evidence_is_digest_bound(tmp_path):
    from scripts import pair_trainer as S
    data = evidence_root(tmp_path)
    record = S.validate_preflight_evidence(data)
    assert record['arm'] == 'd_joint_qk_lora8' and record['sampled_peak_conservative_bytes'] == 10231 * P.MIB
    path = data / S.PREFLIGHT_MANIFEST[0]
    path.write_text(path.read_text() + ' ')
    with pytest.raises(ValueError, match='manifest differs'):
        S.validate_preflight_evidence(data)


def test_router_binding_rejections(script, pair, tmp_path):
    S, run, data, ledger = script
    from scripts import pair_preflight as SP
    router = SP.status_router()
    assert router.label == 'scoped'
    record = S.verify_approvals(router, REVIEWER_ID)
    assert {S.CODE_TASK_ID, S.QA_TASK_ID, P.REVISION_TASK_ID, 'multiasset-pair-preflight-code-v1'} <= set(record)
    with pytest.raises(RuntimeError, match='reviewer differs'):
        S.verify_approvals(router, OPERATOR_ID)
    for task in sorted(set(S.BYTE_BOUND_APPROVALS) | set(S.STATUS_APPROVALS)):
        ledger.statuses[task]['valid'] = False
        with pytest.raises(RuntimeError, match='formal approval'):
            S.verify_approvals(router, REVIEWER_ID)
        ledger.statuses[task]['valid'] = True
    import crypto_predictor.task_router as TR
    with pytest.raises(RuntimeError, match='formal approval'):
        S.verify_approvals(TR.Router(root=S.ROOT), REVIEWER_ID)                # default config never judges
    ledger.statuses[S.QA_TASK_ID]['invocation']['agent_id'] = PRODUCER_ID
    with pytest.raises(RuntimeError, match='distinct'):
        S.verify_approvals(router, PRODUCER_ID)
    ledger.statuses[S.QA_TASK_ID]['invocation']['agent_id'] = REVIEWER_ID
    worktree, files = S.BYTE_BOUND_APPROVALS[S.CODE_TASK_ID]
    (Path(worktree) / files[0]).write_text('# approved bytes differ\n')
    with pytest.raises(RuntimeError, match='router-approved worktree bytes'):
        S.verify_approvals(router, REVIEWER_ID)
    with pytest.raises(ValueError, match='GPU task contract'):
        S.validate_gpu_task(dict(task_id=S.GPU_TASK_ID, owner='systems', gpu=True, dependencies=[]))


class FakeClock:
    def __init__(self, t=10000.):
        self.t = t
    def __call__(self):
        self.t += .01
        return self.t


class FakeProcess:
    pid = 999999999
    def __init__(self, clock, overrun):
        self.clock, self.overrun, self.waits, self.signals, self.returncode = clock, overrun, [], [], None
    def wait(self, timeout=None):
        self.waits.append(timeout)
        if self.overrun and len(self.waits) == 1:
            self.clock.t += timeout
            raise subprocess.TimeoutExpired('gpu_job', timeout)
        self.clock.t += 1.; self.returncode = 143 if self.signals else 0
        return self.returncode
    def send_signal(self, signum):
        self.signals.append(signum)


def install_launch_fakes(S, monkeypatch, clock, overrun):
    from scripts import pair_preflight as SP
    monkeypatch.setattr(S, 'clock', clock)
    monkeypatch.setattr(SP, 'clock', clock)
    monkeypatch.setattr(SP, 'require_project_root', lambda: None)
    monkeypatch.setattr(SP, '_lock_reacquired', lambda: True)
    processes, queries = [], []
    def popen(command, **kwargs):
        processes.append(FakeProcess(clock, overrun)); processes[-1].env = kwargs.get('env'); return processes[-1]
    def run_query(command, capture_output, text, timeout):
        queries.append(timeout); clock.t += timeout / 2
        return subprocess.CompletedProcess(command, 0, stdout='', stderr='')
    monkeypatch.setattr(subprocess, 'Popen', popen)
    monkeypatch.setattr(subprocess, 'run', run_query)
    return processes, queries


def test_launch_rejects_forged_dry_run_before_route_lock_or_process(script, pair, tmp_path, monkeypatch):
    S, run, data, ledger = script
    genuine = genuine_dry_run(S, pair[1], data)
    forged = dict(genuine['plan'], kind='other')
    write_bindings(S, run, data, pair[1], tmp_path, dry=dict(genuine, plan=forged, plan_sha256=P.digest(forged)))
    processes, _ = install_launch_fakes(S, monkeypatch, FakeClock(), overrun=False)
    with pytest.raises(ValueError, match='plan differs'):
        S.launch()
    assert processes == [] and ledger.prepared == [] and ledger.invoked == []
    assert not any(p.exists() for p in S.evidence_paths())


def test_launch_terminates_inside_the_overall_cap_and_never_retries(script, pair, tmp_path, monkeypatch):
    S, run, data, ledger = script
    write_bindings(S, run, data, pair[1], tmp_path)
    for name in ('FASTINO_API_KEY', 'ANTHROPIC_API_KEY', 'GH_TOKEN', 'SOME_SECRET', 'DB_PASSWORD'):
        monkeypatch.setenv(name, 'not-a-real-value')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    clock = FakeClock()
    processes, queries = install_launch_fakes(S, monkeypatch, clock, overrun=True)
    assert S.launch() == 143
    process, = processes
    assert not any(m in k.upper() for k in process.env for m in ('KEY', 'TOKEN', 'SECRET', 'PASSWORD'))
    assert process.env['PATH'] == os.environ['PATH'] and process.env['CUDA_VISIBLE_DEVICES'] == '0'
    assert process.env['OMP_NUM_THREADS'] == '1'
    launch = json.loads((run / 'gpu-launch.json').read_text())
    assert 'not-a-real-value' not in (run / 'gpu-launch.json').read_text()
    schedule = P.validate_schedule(launch['schedule'])
    assert ledger.prepared == [(S.GPU_TASK_ID, True, 'scoped')] and ledger.invoked == [(S.GPU_TASK_ID, OPERATOR_ID)]
    assert set(ledger.built) == {('scoped', None), ('scoped', 'claude_code')}
    assert launch['command'][-3:] == [str(S.PYTHON), str(S.ROOT / 'scripts/pair_trainer.py'), 'run']
    assert launch['command'][1:4] == [str(S.ROOT / 'scripts/gpu_job.py'), '--nonblocking', '--']
    assert process.waits[0] <= schedule['terminate_at_monotonic'] - schedule['opened_monotonic']
    assert process.waits[1] == P.HOST_SHUTDOWN_RESERVE and process.signals
    receipt = json.loads((run / 'cleanup-receipt.json').read_text())
    assert receipt['within_overall_cap'] is True and all(q <= P.NVIDIA_SMI_TIMEOUT for q in queries)
    with pytest.raises(RuntimeError, match='no automatic retry'):
        S.launch()


def test_child_rechecks_under_lock_and_records_atomic_failure(script, pair, tmp_path, monkeypatch):
    S, run, data, ledger = script
    write_bindings(S, run, data, pair[1], tmp_path)
    clock = FakeClock()
    install_launch_fakes(S, monkeypatch, clock, overrun=False)
    S.launch()
    import scripts.gpu_probe as gpu_probe
    monkeypatch.delenv('CRYPTO_GPU_LOCK_FD', raising=False)
    with pytest.raises(RuntimeError, match='gpu_job'):
        S.run()
    assert not (run / 'child-precheck-failure.json').exists() and not (run / 'actual-verification').exists()
    monkeypatch.setattr(gpu_probe, 'require_launcher_lock', lambda: 'fake-lock')
    checked = S.child_precheck()
    assert checked['invoked'] == dict(status='invoked', agent_id=OPERATOR_ID)
    auth = json.loads((run / 'gpu-authorization.json').read_text())
    (run / 'gpu-authorization.json').write_text(json.dumps(auth, indent=1))
    with pytest.raises(RuntimeError, match='bindings changed'):
        S.child_precheck()
    (run / 'gpu-authorization.json').write_text(json.dumps(auth))
    ledger.statuses[S.GPU_TASK_ID] = dict(status='prepared', invocation=None)
    with pytest.raises(RuntimeError, match='recorded invocation'):
        S.child_precheck()
    ledger.statuses[S.GPU_TASK_ID] = dict(status='invoked', invocation=dict(agent_id=OPERATOR_ID))
    (run / 'gpu.route.json').write_text('{}')
    with pytest.raises(RuntimeError):
        S.run()
    failure = json.loads((run / 'child-precheck-failure.json').read_text())
    assert failure['status'] == 'failed' and failure['model_loaded'] is False and 'route/identity' in failure['error']
    assert not (run / 'actual-verification').exists() and not torch.cuda.is_initialized()


def test_dry_run_refuses_visible_gpu(monkeypatch, tmp_path):
    from scripts import pair_trainer as S
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    with pytest.raises(SystemExit, match='CUDA_VISIBLE_DEVICES'):
        S.dry_run(tmp_path / 'r.json')
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES')
    with pytest.raises(SystemExit, match='CUDA_VISIBLE_DEVICES'):
        S.dry_run(tmp_path / 'r.json')


# ---------------------------------------------------------------- real stores (read-only)

def real_sets():
    root = main_root()
    if not (REPO / P.INDEX).is_file() or not all((root / P.STORE / p / 'metadata.json').is_file() for p in P.PAIR):
        pytest.skip('approved real stores/index not present')
    return P.open_pair(root / P.STORE, REPO / P.INDEX)[1]


def test_real_verification_plan_counts():
    sets = real_sets()
    plan = T.verification_plan(sets)
    assert plan['fit_eligible_origins'] == 48173
    assert all(not u['partial'] and u['origins'] == 256 for u in plan['updates'])
    assert all(t < C.FIT_END for u in plan['updates'] for t in u['origin_list'])
    assert plan['check_input']['origin'] < C.FIT_END
    assert len(plan['development_timing']['origins']) == 256
    summary = T.validate_verification_batches(sets, plan)
    assert summary['dev']['joint']['valid_cells'] == plan['development_timing']['valid_cells']
    config = T.pilot_config('d_joint_qk_lora8')
    assert T.max_updates(48173, 256) == 189 and config['updates'] * 256 == 25600
