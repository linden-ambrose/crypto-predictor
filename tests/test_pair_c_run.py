"""CPU-only tests of the fresh-start C-rate pair run (crypto_predictor/pair_c_run.py, scripts/pair_c_run.py).

No GPU, CUDA, Phi-4 load, gpu_job launch, router call or .env read: the model is the lightweight CPU double
(pair_preflight.tiny_double); routers, subprocesses, the GPU lock and the weight verifier are fakes. Synthetic
stores validate MECHANICS ONLY (rates, optimizer save/reload and refusals, schedule, admission and deadline
refusals, SIGTERM and interrupted-save paths, stop rules, comparator identity, watchdog budget). Bounded
real-evidence checks read the approved stores and the bound v3 / re-verification records read-only and skip
when absent. Nothing here is forecasting evidence; double losses, gradients and timings are not evidence.
"""
import copy
import hashlib
import json
import math
import os
import shutil
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from crypto_predictor import multiasset_contracts as MC
from crypto_predictor import multiasset_sets as M
from crypto_predictor import pair_preflight as P
from crypto_predictor import pair_trainer as T
from crypto_predictor import pair_diagnostic_v3 as V3
from crypto_predictor import pair_c_run as C
from crypto_predictor.highres_contracts import HighResGrid
from crypto_predictor.highres_memory import ADAMW_PRESET
from crypto_predictor.multiasset_store import build_asset_store, load_asset_store

pytest.importorskip('transformers', reason='asset-set model needs Transformers 4.51.3 (.venv-backbone)')
import torch  # noqa: E402
from crypto_predictor.asset_set_optim import SetGPUAccumulatedCPUAdamW  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
KEYS = P.PAIR_REGISTRY
OPERATOR_ID = 'claude-code:11111111-2222-3333-4444-555555555555/agent-a0123456789abcdef'
REVIEWER_ID = 'claude-code:11111111-2222-3333-4444-555555555555/agent-afedcba9876543210'
PRODUCER_ID = 'claude-code:11111111-2222-3333-4444-555555555555/agent-a1111111111111111'
FAKE_VALUE = 'fake-value-never-real-3c9e'
SMALL = 8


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
        product_id=product, asset=product, venue=MC.VENUE, verified=True,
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
    return C.run_config(effective_batch=SMALL, test_only=True)


def small_frozen(sets, config=None):
    config = small_config() if config is None else config
    schedule = C.build_schedule(sets, config)
    zero = C.zero_return_record(sets)
    content = C.frozen_plan(config=config, schedule_record=schedule, zero_return=zero, sources={'x': '0' * 64},
                            plan_document=dict(path=C.PLAN_DOCUMENT, sha256='0' * 64),
                            corrections_document=dict(path=C.CORRECTIONS_DOCUMENT, sha256='0' * 64),
                            binding_set={}, v3_baselines_record={})
    return dict(content, config=config, content_sha256=P.digest(content))


def run(sets, tmp_path, name='run', **kwargs):
    output = T.open_window(tmp_path / name)
    report = {}
    frozen = kwargs.pop('frozen', None) or small_frozen(sets)
    holder = {}
    def build_optimizer(model):
        holder['optimizer'] = C.CRateCheckpointAdamW(model)
        return holder['optimizer']
    C.run_experiment(sets=sets, frozen=frozen, build_model=kwargs.pop('build_model', P.tiny_double),
                     build_optimizer=kwargs.pop('build_optimizer', build_optimizer), release=lambda: None,
                     output=output, report=report, commit=kwargs.pop('commit', lambda: None),
                     sources=kwargs.pop('sources', {'x': '0' * 64}), **kwargs)
    return report, output, holder


def files(output):
    return sorted(p.name for p in Path(output).iterdir())


# ================================================================ rates, config, membership

def test_rates_are_v3_branch_c_from_the_authoritative_chain():
    assert ADAMW_PRESET['learning_rates'] == V3.AUTHORITATIVE_A_RATES == {'encoder': 3e-4, 'mean': 3e-4, 'variance': 1e-4}
    assert C.rates() == V3.rates('C') == V3.EXPECTED_RATES['C'] == C.EXPECTED_RATES
    assert C.rates() == {'encoder': 3e-06, 'mean': 3e-06, 'variance': 1.0000000000000002e-06}
    a = ADAMW_PRESET['learning_rates']
    assert C.rates() == {g: float(float(a[g] * .1) * .1) for g in a}           # IEEE chain 0.1 x 0.1
    assert ADAMW_PRESET['betas'] == [.9, .999] and ADAMW_PRESET['eps'] == 1e-8 and ADAMW_PRESET['weight_decay'] == 1e-4


def test_config_binds_trainer_contract_schedule_and_discloses_the_inaccurate_optimizer_field():
    config = C.run_config()
    assert C.check_config(copy.deepcopy(config)) == config
    trainer = config['trainer_config']
    assert T.check_config(trainer) == trainer and trainer['arm'] == 'd_joint_qk_lora8' and trainer['adapter_rank'] == 8
    assert trainer['updates'] == 12 and trainer['development_updates'] == [0, 4, 8, 12]
    assert trainer['effective_batch_sets'] == 256 and trainer['microbatch_origins'] == 1 and trainer['seed'] == 7
    assert trainer['objective'] == T.OBJECTIVE and trainer['optimizer']['clipping'] == dict(mean_shared=1., variance=1.)
    # the reviewed trainer contract states the A preset; disclosed, and the true rates are recorded separately
    assert trainer['optimizer']['preset']['learning_rates'] == V3.AUTHORITATIVE_A_RATES
    assert 'INACCURATE' in config['disclosures']['trainer_config_optimizer_field']
    assert config['learning_rates'] == C.rates() and config['optimizer']['warmup'] is None
    assert config['optimizer']['update_cap'] is None and config['optimizer']['scheduler'] is None
    assert config['budget']['set_presentations'] == 3072 and abs(config['budget']['fit_fraction'] - .06377) < 1e-4
    assert config['schedule']['expected_first_batches'] == list(V3.EXPECTED_BATCH_SHA256)
    assert config['task_ids'] == dict(code='pair-c-run-code-r2', qa='pair-c-run-qa-r2', gpu='pair-c-run-gpu')
    for key, value in (('learning_rates', V3.rates('B')), ('stop_criteria_sha256', '0' * 64)):
        with pytest.raises(ValueError, match='differs from its contract'):
            C.check_config(dict(config, **{key: value}))
    assert C.SOURCES[:5] == C.RUN_SOURCES and set(V3.SOURCES) <= set(C.SOURCES)
    assert C.CODE_FILES == ('crypto_predictor/pair_c_run.py', 'scripts/pair_c_run.py', 'tests/test_pair_c_run.py')


def test_c_rate_optimizer_groups_membership_and_instrumentation(sets):
    model = P.tiny_double(C.RANK)
    optimizer = C.CRateCheckpointAdamW(model)
    assert {g['group_name']: g['lr'] for g in optimizer.param_groups} == C.rates()
    assert all(g['weight_decay'] == 1e-4 and tuple(g['betas']) == (.9, .999) and g['eps'] == 1e-8
               and g['foreach'] is False for g in optimizer.param_groups)
    record = C.check_membership(optimizer, expected=None)
    assert set(record) == {'encoder', 'mean', 'variance'}
    assert set(record['encoder']['families']) == {'encoder', 'identity', 'token_norm', 'Q_A', 'Q_B', 'K_A', 'K_B'}
    assert record['encoder']['prefixes'] == ['asset_embedding', 'attention', 'encoder', 'token_norm']
    assert record['mean']['families'] == {'mean': [2, record['mean']['elements']]}
    with pytest.raises(C.MembershipConflict, match='recorded real-model membership'):
        C.check_membership(optimizer)                                   # double sizes differ from the real record
    moved = [n for n in optimizer.group_names['encoder'] if n.startswith('asset_embedding.')]
    optimizer.group_names['mean'] = optimizer.group_names['mean'] + moved
    with pytest.raises(C.MembershipConflict, match='asset_embedding.*plan states'):
        C.check_membership(optimizer, expected=None)
    meta = C.CRateCheckpointAdamW(model).metadata()
    assert meta['learning_rates'] == C.rates() and meta['pair_c_run_optimizer'] == C.OPTIMIZER_SCHEMA
    assert 'never; incompatible' not in json.dumps(meta)
    assert meta != SetGPUAccumulatedCPUAdamW(P.tiny_double(C.RANK)).metadata()


def test_expected_real_membership_is_internally_consistent():
    enc = C.EXPECTED_RATE_GROUPS['encoder']
    assert sum(v[0] for v in enc['families'].values()) == enc['tensors'] == 173
    assert sum(v[1] for v in enc['families'].values()) == enc['elements'] == 105974784
    lora = sum(enc['families'][k][1] for k in ('Q_A', 'Q_B', 'K_A', 'K_B'))
    assert lora == 5324800                                              # T.INDEPENDENT: 5,324,800 LoRA parameters


# ================================================================ checkpoint save/reload and refusals

def _window(sets, tmp_path, name, build_optimizer, config, limit=1):
    output = T.open_window(tmp_path / name)
    model = P.tiny_double(C.RANK)
    optimizer = build_optimizer(model)
    binding = T.bindings(sets, config, model, sources={'x': '0' * 64})
    progress = T.initial_progress(config, binding, sets, window=T.window_record('w', output=output))
    T.run_window(model=model, optimizer=optimizer, sets=sets, config=config, binding=binding, progress=progress,
                 output=output, additional_update_limit=limit)
    return output, binding, progress, optimizer


def test_c_rate_checkpoints_reload_strictly_and_are_refused_across_optimizers(sets, tmp_path):
    config = small_config()['trainer_config']
    output, binding, progress, optimizer = _window(sets, tmp_path, 'c', C.CRateCheckpointAdamW, config)
    assert files(output) == ['best.json', 'ckpt-u0000-e1.pt', 'ckpt-u0001-e1.pt', 'latest.json']
    model = P.tiny_double(C.RANK); fresh = C.CRateCheckpointAdamW(model)
    restored, pointer = T.load_resume(output / 'latest.json', model, fresh, sets=sets, config=config, binding=binding)
    assert P.digest(restored) == P.digest(progress) and restored['updates'] == 1
    assert P._optimizer_fingerprint(fresh) == P._optimizer_fingerprint(optimizer)
    assert {g['group_name']: g['lr'] for g in fresh.param_groups} == C.rates()
    with pytest.raises(T.ResumeMismatch, match='only a latest pointer'):
        T.load_resume(output / 'best.json', P.tiny_double(C.RANK), C.CRateCheckpointAdamW(P.tiny_double(C.RANK)),
                      sets=sets, config=config, binding=binding)
    # the production A-rate optimizer refuses the C-rate checkpoint
    model = P.tiny_double(C.RANK)
    with pytest.raises(ValueError, match='optimizer state'):
        T.load_resume(output / 'latest.json', model, SetGPUAccumulatedCPUAdamW(model), sets=sets, config=config,
                      binding=binding)
    # the C-rate optimizer refuses an A-rate (production) checkpoint
    a_out, a_binding, _, _ = _window(sets, tmp_path, 'a', SetGPUAccumulatedCPUAdamW, config)
    model = P.tiny_double(C.RANK)
    with pytest.raises(ValueError, match='optimizer state'):
        T.load_resume(a_out / 'latest.json', model, C.CRateCheckpointAdamW(model), sets=sets, config=config,
                      binding=a_binding)
    # foreign native state (A rates or another order) is refused even with matching metadata
    model = P.tiny_double(C.RANK); target = C.CRateCheckpointAdamW(model)
    state = torch.load(output / 'ckpt-u0001-e1.pt', map_location='cpu', weights_only=False)['optimizer']
    for mutate, message in ((lambda g: g.update(lr=3e-4), 'A-rate or foreign'),
                            (lambda g: g.update(params=list(reversed(g['params']))), 'parameter order')):
        forged = copy.deepcopy(state); mutate(forged['native']['param_groups'][0])
        with pytest.raises(ValueError, match=message):
            target.load_state_dict(forged)
    assert {g['group_name']: g['lr'] for g in target.param_groups} == C.rates()


# ================================================================ window, schedule and watchdog

def test_schedule_keeps_the_preflight_reserve_structure_with_the_new_caps():
    opened = 1000.
    s = C.schedule(opened)
    base = P.schedule(opened)
    assert s['overall_deadline_monotonic'] - opened == C.OVERALL_SECONDS == 3000.
    assert s['overall_deadline_monotonic'] - s['terminate_at_monotonic'] == base['overall_deadline_monotonic'] - base['terminate_at_monotonic']
    assert s['terminate_at_monotonic'] - s['child_deadline_monotonic'] == P.CHILD_EXIT_RESERVE
    assert s['postload_seconds'] == C.POSTLOAD_SECONDS == 2400. <= C.POSTLOAD_CEILING_SECONDS
    assert C.validate_schedule(copy.deepcopy(s)) == s
    for bad in (base, dict(s, overall_deadline_monotonic=s['overall_deadline_monotonic'] + 1), None):
        with pytest.raises(ValueError, match='C-run window'):
            C.validate_schedule(bad)
    assert C.work_deadline(5000., 4000.) == 4000. - P.FINALIZATION_RESERVE
    table = C.runtime_table()
    assert table['postload_needed_before_watchdog'] < C.POSTLOAD_SECONDS
    assert table['overall_worst_within_caps'] < C.OVERALL_SECONDS and table['extrapolated'] == ['development']


class _Guard:
    def __init__(self, fail=None):
        self.fail, self.sampler = fail, None
    def check(self):
        if self.fail:
            from crypto_predictor.highres_memory import MemoryLimit
            raise MemoryLimit(self.fail)


@pytest.mark.filterwarnings('ignore::pytest.PytestUnhandledThreadExceptionWarning')
def test_window_watchdog_only_replaces_the_postload_budget(tmp_path, monkeypatch):
    from scripts.probe_asset_set import GuardedWatchdog
    Watchdog = C.window_watchdog_class()
    assert Watchdog is C.window_watchdog_class() and issubclass(Watchdog, GuardedWatchdog)
    assert set(vars(Watchdog)) - {'__module__', '__qualname__', '__doc__', '__init__'} == set()   # only __init__
    for bad in (600., 2399., 2401., 2400, float('inf')):
        with pytest.raises(ValueError, match='POSTLOAD_SECONDS'):
            Watchdog(tmp_path, bad, _Guard())
    dog = Watchdog(tmp_path, C.POSTLOAD_SECONDS, _Guard())
    assert dog.seconds == 2400. and dog.deadline == math.inf and not dog.armed
    dog.arm(100.)
    assert dog.deadline == 2500. and dog.armed
    with pytest.raises(RuntimeError, match='cannot be reset'):
        dog.arm(200.)
    exits = []
    def fake_exit(code):
        exits.append(code); raise SystemExit(code)
    monkeypatch.setattr(os, '_exit', fake_exit)
    with pytest.raises(SystemExit):
        dog._expire()                                                    # hard post-load deadline path
    receipt = json.loads((tmp_path / 'timeout.json').read_text())
    assert exits == [124] and receipt['postload_budget_seconds'] == 2400. and receipt['exit_code'] == 124
    # guard stop on the watchdog thread: guard-failure.json then os._exit(125)
    out = tmp_path / 'guard'; out.mkdir()
    done = threading.Event()
    def thread_exit(code):
        exits.append(code); done.set(); raise SystemExit(code)
    monkeypatch.setattr(os, '_exit', thread_exit)
    dog = Watchdog(out, C.POSTLOAD_SECONDS, _Guard('sampled total-minus-actual-free exceeds11100MiB cap')).start()
    assert done.wait(5.)
    failure = json.loads((out / 'guard-failure.json').read_text())
    assert exits[-1] == 125 and failure['error_type'] == 'MemoryLimit' and 'policy' in failure
    assert C.classify(__import__('crypto_predictor.highres_memory', fromlist=['MemoryLimit']).MemoryLimit('x')) == 'stopped_guard'


def test_outcome_of_record_reads_watchdog_and_unfinished_paths(tmp_path):
    from scripts import pair_c_run as S
    for name, files_, expected in (('t', {'timeout.json': {}, 'manifest.json': dict(status='running')}, 'stopped_watchdog_timeout'),
                                   ('g', {'guard-failure.json': {}}, 'stopped_guard'),
                                   ('r', {'manifest.json': dict(status='running')}, 'invalid_unfinished'),
                                   ('m', {}, 'invalid_unfinished'),
                                   ('c', {'manifest.json': dict(status='completed')}, 'completed'),
                                   ('s', {'manifest.json': dict(status='stopped_runaway')}, 'stopped_runaway')):
        out = tmp_path / name; out.mkdir()
        for f, v in files_.items():
            (out / f).write_text(json.dumps(v))
        assert S.outcome_of_record(out) == expected


# ================================================================ the complete schedule on the CPU double

def test_complete_schedule_commits_dev_boundaries_and_compares_with_zero_return(sets, tmp_path):
    frozen = small_frozen(sets)
    commits = []
    report, output, holder = run(sets, tmp_path, frozen=frozen, commit=lambda: commits.append(1))
    assert report['status'] == 'completed' and report['window']['stop_reason'] == 'schedule_complete'
    assert files(output) == ['best.json', 'ckpt-u0000-e1.pt', 'ckpt-u0004-e2.pt', 'ckpt-u0008-e3.pt',
                             'ckpt-u0012-e4.pt', 'latest.json']
    latest = json.loads((output / 'latest.json').read_text())
    assert latest['updates'] == 12 and latest['dev_events'] == 4 and latest['promotion'] is False
    assert [u['update'] for u in report['updates']] == list(range(1, 13))
    assert [u['origins_sha256'] for u in report['updates']] == frozen['schedule']['origins_sha256']
    for u in report['updates']:
        assert {g: r['learning_rate'] for g, r in u['rate_groups'].items()} == C.rates()
        assert set(u['clip']) == {'mean_shared', 'variance'} and all('clipped' in c for c in u['clip'].values())
        assert u['finiteness']['all_finite'] and all(r['finite'] for r in u['rate_groups'].values())
        assert set(u['fit_objective']) == {'total', 'point', 'uncertainty'}
    assert [d['update'] for d in report['development']] == [0, 4, 8, 12]
    zero = frozen['zero_return']
    for d in report['development']:
        assert d['comparator']['identical_population'] is True
        assert d['valid_cells_by_asset_horizon'] == zero['valid_cells_by_asset_horizon']
        assert d['comparator']['point'] == zero['point']
        assert math.isclose(d['comparator']['model_minus_zero_return'], d['point'] - zero['point'])
        assert d['prediction_summary']['finite'] and d['prediction_summary']['forwards'] == zero['origins']
        assert d['uncertainty_diagnostics']['applicable'] is True
    summary = report['summary']
    assert summary['trained_best_derived']['update'] in (4, 8, 12)
    best = json.loads((output / 'best.json').read_text())
    assert best['updates'] == summary['selection_of_record']['update']
    assert summary['selection_of_record']['initialization_is_best'] == (best['updates'] == 0)
    progress = torch.load(output / 'ckpt-u0012-e4.pt', map_location='cpu', weights_only=False)['progress']
    limits = progress['lineage'][-1]['limits']
    assert limits['learning_rates'] == C.rates() and limits['c_run_config_sha256'] == P.digest(frozen['config'])
    assert 'inaccurate' in limits['trainer_config_optimizer_field']
    model = P.tiny_double(C.RANK); optimizer = C.CRateCheckpointAdamW(model)
    binding = T.bindings(sets, frozen['config']['trainer_config'], model, sources={'x': '0' * 64})
    restored, _ = T.load_resume(output / 'latest.json', model, optimizer, sets=sets,
                                config=frozen['config']['trainer_config'], binding=binding)
    assert restored['updates'] == 12 and restored['sampler']['position'] == 12 * SMALL
    assert sum(len(m._forward_hooks) for m in holder['optimizer'].model.modules()) == 0   # recorder detached
    assert commits


def test_initialization_can_be_the_selection_of_record(sets, tmp_path, monkeypatch):
    real = T.evaluate_development
    def worse_after_training(model, sets_, origins, context, **kw):
        result = real(model, sets_, origins, context, **kw)
        steps = sorted({int(s['step']) for s in run_optimizer[0].state.values()}) if run_optimizer else []
        if steps:
            result['point'] = result['point'] + 10.                  # every trained state is worse than init
        return result
    run_optimizer = []
    def build_optimizer(model):
        run_optimizer.append(C.CRateCheckpointAdamW(model)); return run_optimizer[0]
    monkeypatch.setattr(T, 'evaluate_development', worse_after_training)
    criteria = copy.deepcopy(C.STOP_CRITERIA); criteria['runaway']['dev_point_ratio'] = 1e9
    report, output, _ = run(sets, tmp_path, build_optimizer=build_optimizer, criteria=criteria)
    assert report['status'] == 'completed'
    selection = report['summary']['selection_of_record']
    assert selection['update'] == 0 and selection['initialization_is_best'] is True
    assert selection['checkpoint'] == 'ckpt-u0000-e1.pt'
    assert json.loads((output / 'best.json').read_text())['name'] == 'ckpt-u0000-e1.pt'
    assert report['summary']['trained_best_derived']['update'] in (4, 8, 12)   # report-only, never a pointer


# ================================================================ admission and deadline refusals

def test_whole_schedule_admission_refuses_before_construction(sets, tmp_path):
    report, output, holder = run(sets, tmp_path, deadline=time.monotonic() + 100.)
    assert report['status'] == 'stopped_admission' and not report['admission']['admitted']
    assert holder == {} and files(output) == []


def _deadline():
    return time.monotonic() + C.sequence_estimate()['total'] + 60.


def test_deadline_refusal_before_development(sets, tmp_path):
    estimates = dict(update_seconds=1., checkpoint_seconds=1., development_origin_seconds=1e6)
    report, output, _ = run(sets, tmp_path, deadline=_deadline(), estimates=estimates)
    assert report['status'] == 'stopped_admission'
    assert report['window']['stop_reason'] == 'insufficient_budget_for_development'
    assert report['development'] == [] and files(output) == []           # nothing evaluated or committed


def test_deadline_refusal_before_update(sets, tmp_path):
    estimates = dict(update_seconds=1e6, checkpoint_seconds=1., development_origin_seconds=1e-6)
    report, output, _ = run(sets, tmp_path, deadline=_deadline(), estimates=estimates)
    assert report['status'] == 'stopped_admission'
    assert report['window']['stop_reason'] == 'insufficient_budget_for_next_update'
    assert report['window']['admission']['required_seconds'] > report['window']['admission']['seconds_left']
    assert files(output) == ['best.json', 'ckpt-u0000-e1.pt', 'latest.json'] and report['updates'] == []


def test_deadline_refusal_reserves_the_checkpoint(sets, tmp_path):
    # update and dev alone fit; with the checkpoint they do not: refused before the work starts, nothing written
    estimates = dict(update_seconds=1., checkpoint_seconds=1e6, development_origin_seconds=1e-6)
    report, output, _ = run(sets, tmp_path, deadline=_deadline(), estimates=estimates)
    assert report['status'] == 'stopped_admission' and files(output) == []
    assert report['window']['stop_reason'] == 'insufficient_budget_for_development'


def test_deadline_inside_work_stops_without_a_partial_commit(sets, tmp_path):
    holder = {}
    def build_optimizer(model):
        holder['o'] = C.CRateCheckpointAdamW(model); return holder['o']
    def check():
        if 'o' in holder and T._optimizer_steps(holder['o']) == [5]:
            raise TimeoutError('post-load or overall budget exhausted')
    report, output, _ = run(sets, tmp_path, build_optimizer=build_optimizer, check=check)
    assert report['status'] == 'stopped_deadline'
    assert json.loads((output / 'latest.json').read_text())['updates'] == 4
    assert files(output) == ['best.json', 'ckpt-u0000-e1.pt', 'ckpt-u0004-e2.pt', 'latest.json']


# ================================================================ host SIGTERM and interrupted save

def test_host_sigterm_keeps_the_last_dev_checkpoint_and_resumes_strictly(sets, tmp_path):
    from scripts.pair_preflight import HostTermination
    holder = {}
    def build_optimizer(model):
        holder['o'] = C.CRateCheckpointAdamW(model); return holder['o']
    def check():
        if 'o' in holder and T._optimizer_steps(holder['o']) == [6]:
            raise HostTermination('host SIGTERM at the overall deadline (signal 15)')
    frozen = small_frozen(sets)
    report, output, _ = run(sets, tmp_path, frozen=frozen, build_optimizer=build_optimizer, check=check)
    assert report['status'] == 'stopped_host_sigterm' and report['stop']['status'] == 'stopped_host_sigterm'
    assert files(output) == ['best.json', 'ckpt-u0000-e1.pt', 'ckpt-u0004-e2.pt', 'latest.json']
    model = P.tiny_double(C.RANK); optimizer = C.CRateCheckpointAdamW(model)
    config = frozen['config']['trainer_config']
    binding = T.bindings(sets, config, model, sources={'x': '0' * 64})
    restored, _ = T.load_resume(output / 'latest.json', model, optimizer, sets=sets, config=config, binding=binding)
    assert restored['updates'] == 4 and T._optimizer_steps(optimizer) == [4]
    with pytest.raises(RuntimeError, match='used after a failure'):
        T.commit_checkpoint(output, holder['o'].model, holder['o'], restored, ('latest',))


def test_interrupted_checkpoint_save_leaves_no_half_file(sets, tmp_path, monkeypatch):
    from scripts.pair_preflight import HostTermination
    import crypto_predictor.asset_set_checkpoint as CK
    real = torch.save
    calls = []
    def interrupted(payload, stream, *a, **kw):
        calls.append(1)
        if len(calls) == 2:
            stream.write(b'partial bytes')
            raise HostTermination('host SIGTERM during checkpoint write')
        return real(payload, stream, *a, **kw)
    monkeypatch.setattr(CK.torch, 'save', interrupted)
    report, output, _ = run(sets, tmp_path)
    assert report['status'] == 'stopped_host_sigterm'
    assert files(output) == ['best.json', 'ckpt-u0000-e1.pt', 'latest.json']        # no temp, no u4 file
    assert json.loads((output / 'latest.json').read_text())['name'] == 'ckpt-u0000-e1.pt'


# ================================================================ stop rules

def _update_record(update, point, pre, finite=True):
    group = dict(finite=finite)
    return dict(update=update, origins_sha256='h%d' % update, fit_objective=dict(total=2 * point, point=point, uncertainty=point),
                clip=dict(mean_shared=dict(pre_clip_norm=pre), variance=dict(pre_clip_norm=1.)),
                rate_groups=dict(encoder=group, mean=group, variance=group), finiteness=dict(all_finite=finite))


def test_runaway_rules_calibrated_on_the_recorded_v3_values():
    b = C.V3_BASELINES
    first = b['update_1_initial_state']
    reference = dict(fit_point=first['fit_objective']['point'], pre_clip_mean_shared=first['clip_norms']['mean_shared'])
    assert C.evaluate_update(_update_record(1, first['fit_objective']['point'], 152.6), reference) is None
    status, _ = C.evaluate_update(_update_record(2, b['B']['fit_objective_point_update_2'], 152.6), reference)
    assert status == 'stopped_runaway'                                    # B update 2: 4.48x fit point
    status, _ = C.evaluate_update(_update_record(2, 1.2, b['B']['clip_norms_update_2']['mean_shared']), reference)
    assert status == 'stopped_runaway'                                    # B update 2: 3.38x pre-clip
    assert C.evaluate_update(_update_record(2, b['C']['fit_objective_point_update_2'],
                                            b['C']['clip_norms_update_2']['mean_shared']), reference) is None
    assert C.evaluate_update(_update_record(3, math.nan, 1.), reference)[0] == 'stopped_nonfinite'
    assert C.evaluate_update(_update_record(3, 1., 1., finite=False), reference)[0] == 'stopped_nonfinite'
    assert C.evaluate_update(_update_record(3, 1., 1.), reference, expected_origins_sha256='other')[0] == 'stopped_integrity'
    dev = lambda u, point, finite=True, same=True: dict(
        update=u, point=point, prediction_summary=dict(finite=finite), uncertainty_diagnostics=dict(gaussian_nll_mean=1.),
        comparator=dict(identical_population=same))
    zero = C.ZERO_RETURN_DEV['point']
    assert C.evaluate_dev(dev(0, 1.1), None, zero) is None
    assert C.evaluate_dev(dev(4, 2.19), 1.1, zero) is None                # merely worse is not a stop
    assert C.evaluate_dev(dev(4, 2.21), 1.1, zero)[0] == 'stopped_runaway'
    assert C.evaluate_dev(dev(4, .6), .1, zero) is None                   # floor: 2 x zero-return when init is lower
    assert C.evaluate_dev(dev(4, 1., finite=False), 1.1, zero)[0] == 'stopped_nonfinite'
    assert C.evaluate_dev(dev(4, 1., same=False), 1.1, zero)[0] == 'stopped_integrity'


def test_classify_maps_predefined_stops_and_failures():
    from scripts.pair_preflight import HostTermination
    from crypto_predictor.highres_memory import MemoryLimit
    assert C.classify(C.RunStop('stopped_runaway', 'x')) == 'stopped_runaway'
    assert C.classify(MemoryLimit('stale whole-device telemetry')) == 'stopped_guard'
    assert C.classify(HostTermination('x')) == 'stopped_host_sigterm'
    assert C.classify(TimeoutError('x')) == 'stopped_deadline'
    assert C.classify(RuntimeError('nonfinite native accumulated gradient')) == 'stopped_nonfinite'
    assert C.classify(RuntimeError('frozen base fingerprint at checkpoint differs from the post-load fingerprint')) == 'stopped_integrity'
    assert C.classify(RuntimeError('missing nonzero gradient group')) == 'failed'
    assert C.classify(ValueError('valid predictions and targets must be finite')) == 'stopped_nonfinite'   # QA C2
    assert C.classify(ValueError('available features must be finite')) == 'failed'     # data defect: terminal
    assert C.classify(RuntimeError('valid predictions and targets must be finite')) == 'failed'      # exact match only
    with pytest.raises(ValueError):
        C.RunStop('stopped_whatever', 'x')


def test_fit_runaway_stop_keeps_last_dev_checkpoint_and_does_not_save_runaway_state(sets, tmp_path):
    criteria = copy.deepcopy(C.STOP_CRITERIA); criteria['runaway']['fit_point_ratio'] = 1e-9
    report, output, _ = run(sets, tmp_path, criteria=criteria)
    assert report['status'] == 'stopped_runaway' and report['stop']['committed_updates'] == 2
    assert [u['update'] for u in report['updates']] == [1, 2]
    assert files(output) == ['best.json', 'ckpt-u0000-e1.pt', 'latest.json']
    assert json.loads((output / 'latest.json').read_text())['updates'] == 0


def test_dev_runaway_stop_after_the_dev_boundary_commit(sets, tmp_path):
    criteria = copy.deepcopy(C.STOP_CRITERIA); criteria['runaway']['dev_point_ratio'] = 1e-9
    report, output, _ = run(sets, tmp_path, criteria=criteria)
    assert report['status'] == 'stopped_runaway' and [d['update'] for d in report['development']] == [0, 4]
    assert json.loads((output / 'latest.json').read_text())['updates'] == 4
    assert files(output) == ['best.json', 'ckpt-u0000-e1.pt', 'ckpt-u0004-e2.pt', 'latest.json']


def test_nonfinite_parameter_stops_the_window(sets, tmp_path):
    holder = {}
    def build_optimizer(model):
        holder['o'] = C.CRateCheckpointAdamW(model); return holder['o']
    def check():
        o = holder.get('o')
        if o is not None and T._optimizer_steps(o) == [2] and not holder.get('poisoned'):
            holder['poisoned'] = True
            with torch.no_grad():                                         # model weight AND its CPU master
                for name, param, shadow in o.pairs:
                    if name == 'encoder.weight':
                        param[0, 0] = float('nan'); shadow[0, 0] = float('nan')
    report, output, _ = run(sets, tmp_path, build_optimizer=build_optimizer, check=check)
    assert report['status'] == 'stopped_nonfinite', report.get('error')
    assert json.loads((output / 'latest.json').read_text())['updates'] == 0


def test_nonfinite_fit_forward_output_is_a_predefined_nonfinite_stop(sets, tmp_path):
    holder = {}
    def build_optimizer(model):
        holder['o'] = C.CRateCheckpointAdamW(model)
        def poison(module, args, output):                        # NaN mean forecast from update 3 (training only)
            if module.training and T._optimizer_steps(holder['o']) == [2]:
                return output[0] * float('nan'), output[1]
        model.register_forward_hook(poison)
        return holder['o']
    report, output, _ = run(sets, tmp_path, build_optimizer=build_optimizer)
    assert report['status'] == 'stopped_nonfinite', report.get('error')
    assert report['error'] == 'valid predictions and targets must be finite'
    assert json.loads((output / 'latest.json').read_text())['updates'] == 0
    assert files(output) == ['best.json', 'ckpt-u0000-e1.pt', 'latest.json']


def test_dev_prediction_recorder_matches_direct_summaries(sets):
    from crypto_predictor.mean_variance import variance_from_rho
    model = P.tiny_double(C.RANK).eval()
    origins = [int(t) for t in sets.eligible_origins('dev')[:5]]
    recorder = C.DevPredictionRecorder(sets.products).attach(model)
    mus, vars_, ids, avail = [], [], [], []
    with torch.no_grad():
        for o in origins:
            inputs = P.arm_inputs(sets.batch('dev', [o]), 'joint', KEYS)
            mu, rho = model(inputs['features'], inputs['asset_ids'], inputs['input_available'])
            mus.append(mu.double()); vars_.append(variance_from_rho(rho, C.VARIANCE_FLOOR).double())
            ids.append(inputs['asset_ids']); avail.append(inputs['input_available'])
    recorder.detach()
    summary = recorder.summary()
    assert summary['forwards'] == 5 and summary['finite'] and sum(len(m._forward_hooks) for m in model.modules()) == 0
    mu, var, ids, avail = torch.cat(mus), torch.cat(vars_), torch.cat(ids), torch.cat(avail)
    for j, p in enumerate(sets.products):
        sel = (ids == j) & avail
        for k in range(mu.shape[-1]):
            values = mu[..., k][sel]
            assert math.isclose(summary['predicted_mean']['min'][p][k], float(values.min()))
            assert math.isclose(summary['predicted_mean']['max'][p][k], float(values.max()))
            assert math.isclose(summary['predicted_mean']['mean'][p][k], float(values.mean()), rel_tol=1e-12)
            assert math.isclose(summary['predicted_variance']['mean'][p][k], float(var[..., k][sel].mean()), rel_tol=1e-12)


# ================================================================ real evidence (read-only; skip when absent)

def main_root():
    from scripts.pair_preflight import shared_root
    return shared_root(REPO)


def real_sets():
    root = main_root()
    index = REPO / P.INDEX if (REPO / P.INDEX).is_file() else root / P.INDEX
    if not index.is_file() or not all((root / P.STORE / p / 'metadata.json').is_file() for p in P.PAIR):
        pytest.skip('approved real stores/index not present')
    return P.open_pair(root / P.STORE, index)[1]


def test_real_schedule_reproduces_v3_batches_and_zero_return_baseline():
    sets = real_sets()
    schedule = C.build_schedule(sets, C.run_config())
    assert schedule['origins_sha256'][:2] == list(V3.EXPECTED_BATCH_SHA256)
    assert schedule['fit_eligible_origins'] == C.FIT_ELIGIBLE_ORIGINS == 48173
    assert schedule['distinct_origins'] == 3072 and len(set(schedule['origins_sha256'])) == 12
    assert [u['valid_cells'] for u in schedule['updates'][:2]] == [1532, 1526]
    assert all(u['last_origin'] < MC.FIT_END and u['first_origin'] < MC.FIT_END for u in schedule['updates'])
    zero = C.zero_return_record(sets)
    assert zero == C.ZERO_RETURN_DEV and schedule['dev']['origins_sha256'] == zero['origins_sha256']
    assert C.check_zero_return(zero, C.run_config()) == zero
    with pytest.raises(ValueError, match='zero-return'):
        C.check_zero_return(dict(zero, point=zero['point'] + 1e-12), C.run_config())


def test_v3_baselines_and_membership_equal_the_v3_manifest():
    path = main_root() / C.V3_MANIFEST[0]
    if not path.is_file():
        pytest.skip('v3 manifest not present')
    assert P.sha256_file(path) == C.V3_MANIFEST[1]
    manifest = json.loads(path.read_text())
    assert C.baselines_from_manifest(manifest) == C.V3_BASELINES
    c = manifest['branches']['C']
    families = c['updates'][0]['instrumentation']['families']
    groups = c['updates'][0]['instrumentation']['rate_group_summary']['groups']
    for group, expected in C.EXPECTED_RATE_GROUPS.items():
        assert groups[group]['tensors'] == expected['tensors'] and groups[group]['elements'] == expected['elements']
        assert groups[group]['learning_rate'] == C.rates()[group]
        assert {f: [families[f]['tensors'], families[f]['elements']] for f in groups[group]['families']} == expected['families']
    assert [g['parameters'] for g in c['reset']['param_groups']] == [173, 2, 2]
    trainer = main_root() / 'runs/pair-trainer-v1/actual-verification/manifest.json'
    if trainer.is_file():
        assert json.loads(trainer.read_text())['verification']['initial_trainables_sha256'] == \
            C.V3_BASELINES['initial_trainables_sha256']


def test_reverify_identities_on_the_main_checkout():
    from scripts import pair_c_run as S
    root = main_root()
    if not (root / S.REVERIFY[0]).is_file() or not (root / 'weights/phi4/config.json').exists():
        pytest.skip('re-verification record or recorded files not present')
    record = S.verify_reverify_identities(root)
    assert record['stat_identities_unchanged'] and record['record_all_pass'] is False
    assert record['recorded_hashes_equal_current_manifests'] is True
    assert record['buffered']['weights'].startswith('FAIL') and record['buffered']['BTC-USD'] == 'pass'


def test_reverify_refuses_recorded_hashes_that_differ_from_current_manifests(tmp_path):
    from scripts import pair_c_run as S
    root = main_root()
    names = [S.REVERIFY[0], S.WEIGHTS + '/download-manifest.json'] + [P.STORE + '/%s/metadata.json' % p for p in P.PAIR]
    if not all((root / n).is_file() for n in names):
        pytest.skip('re-verification record or manifests not present')
    for name in names:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, tmp_path / name)
    manifest = json.loads((tmp_path / names[1]).read_text())
    manifest['files'][0]['sha256'] = '0' * 64
    (tmp_path / names[1]).write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='differ from the current manifests'):
        S.verify_reverify_identities(tmp_path)


def _strings(value):
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return [value] if isinstance(value, str) else []


def test_new_records_carry_only_the_accurate_wrapper_text(tmp_path):
    """QA C1: no C-run record repeats the inaccurate v2/v3 "reads only the ... line" text."""
    from scripts import pair_c_run as S
    root = main_root()
    if not (root / S.WRAPPER[0]).is_file():
        pytest.skip('key wrapper not present')
    record = S.verify_wrapper(root)
    assert record['behaviour'] == S.WRAPPER_BEHAVIOUR and record['sha256'] == S.WRAPPER[1]
    assert 'reads every line' in S.WRAPPER_BEHAVIOUR and 'matching line was found' in S.WRAPPER_BEHAVIOUR
    assert S.V2.WRAPPER_BEHAVIOUR not in _strings(record) and 'reads only' not in json.dumps(record)


# ================================================================ launcher (fake routers, receipts and launch)

def evidence_root(tmp_path):
    from scripts import pair_c_run as S
    main = main_root()
    data = tmp_path / 'data-root'
    for name in (P.FULL_VERIFY[0], P.HOST_BOUNDARY[0], P.SCOPED_ROUTER_CONFIG[0], S.STOP_RECEIPT,
                 S.TS.PREFLIGHT_MANIFEST[0], S.WRAPPER[0], C.V3_MANIFEST[0]):
        if not (main / name).is_file():
            pytest.skip('immutable evidence not present: ' + name)
        (data / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(main / name, data / name)
    return data


class Ledger:
    def __init__(self, statuses):
        self.statuses, self.prepared, self.invoked = statuses, [], []


def router_class(ledger, scoped):
    class Router:
        actual_model = 'claude-opus-5-5'
        def __init__(self, root=None, config=None, state_dir=None, client=None):
            self.label = 'scoped' if config is not None and config == scoped else 'default'
        def _approved(self, entry):
            return entry['status'] == 'verified' and entry.get('approved_under') in (None, self.label)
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
    return Router


@pytest.fixture
def script(tmp_path, monkeypatch, pair):
    from scripts import pair_c_run as S
    from scripts import pair_preflight as SP
    data = evidence_root(tmp_path)
    run_dir = tmp_path / 'run'; run_dir.mkdir()
    names = dict(RUN=run_dir, OUTPUT=run_dir / 'actual-run', QA_RECEIPT=run_dir / 'code-qa-receipt.json',
                 AUTHORIZATION=run_dir / 'gpu-authorization.json', FROZEN_PLAN=run_dir / 'frozen-plan.json',
                 DRY_RUN=run_dir / 'dry-run.json', GPU_TASK=run_dir / 'gpu.task.json',
                 OPERATOR=run_dir / 'gpu-operator.json', ROUTE=run_dir / 'gpu.route.json',
                 IDENTITY=run_dir / 'gpu.identity.json', LAUNCH=run_dir / 'gpu-launch.json',
                 PROCESS=run_dir / 'gpu-process.json', EXECUTION=run_dir / 'gpu.execution.json',
                 LOG=run_dir / 'gpu-job.log', CLEANUP=run_dir / 'cleanup-receipt.json',
                 PRECHECK_FAILURE=run_dir / 'child-precheck-failure.json', DATA=data)
    for name, value in names.items():
        monkeypatch.setattr(S, name, value)
    monkeypatch.setattr(SP, 'DATA', data)
    monkeypatch.setattr(S, 'open_sets', lambda root=None: pair)
    monkeypatch.setattr(S, 'verify_reverify_identities', lambda root=None: dict(path='fake', stat_identities_unchanged=True))
    small = small_config()
    monkeypatch.setattr(C, 'run_config', lambda **kw: copy.deepcopy(small))
    bound = {}
    for task, (_, names_) in S.BYTE_BOUND_APPROVALS.items():
        worktree = tmp_path / ('approved-' + task)
        for name in names_:
            (worktree / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPO / name, worktree / name)
        bound[task] = (str(worktree), names_)
    monkeypatch.setattr(S, 'BYTE_BOUND_APPROVALS', bound)
    import crypto_predictor.task_router as TR
    from crypto_predictor.routing_policy import load_config
    statuses = {t: dict(status='verified', approved_under='scoped', invocation=dict(agent_id=PRODUCER_ID + t[:3]))
                for t in set(bound) | set(S.STATUS_APPROVALS)}
    statuses[S.CODE_TASK_ID]['invocation']['agent_id'] = PRODUCER_ID
    statuses[S.QA_TASK_ID] = dict(status='verified', invocation=dict(agent_id=REVIEWER_ID))
    ledger = Ledger(statuses)
    Router = router_class(ledger, load_config(data / P.SCOPED_ROUTER_CONFIG[0]))
    monkeypatch.setattr(TR, 'Router', Router)
    monkeypatch.setattr(SP, '_host_router_class', lambda: Router)
    return S, run_dir, data, ledger


def write_frozen(S, sets):
    content, _ = S.expected_frozen_plan(sets)
    record = dict(schema=S.FROZEN_FILE_SCHEMA, content=content, content_sha256=P.digest(content),
                  frozen_at='2026-11-01T00:00:00Z', cuda_initialized=False)
    S.FROZEN_PLAN.write_text(json.dumps(record))
    return record


def genuine_dry_run(S, sets, data, record):
    config = C.run_config()
    return dict(status='passed', mode='cpu_dry_run', schema=S.DRY_RUN_SCHEMA, binding_set=S.binding_set(),
                cuda_initialized=False, config=config, config_sha256=P.digest(config),
                sources=T.source_hashes(S.ROOT, C.SOURCES), code_root=str(S.ROOT), data_root=str(data),
                frozen_plan=dict(sha256=P.sha256_file(S.FROZEN_PLAN), content_sha256=record['content_sha256']),
                frozen_schedule_origins_sha256=record['content']['schedule']['origins_sha256'],
                full_verify=dict(sha256=P.FULL_VERIFY[1]), preflight_evidence=S.TS.validate_preflight_evidence(data),
                stop_receipt=dict(sha256=P.sha256_file(data / S.STOP_RECEIPT)), key_wrapper=S.verify_wrapper(data),
                double=dict(status='completed', reload_ok=True, production_optimizer_refused=True))


def write_bindings(S, run_dir, data, sets, tmp_path, dry=None, frozen=True):
    report = tmp_path / 'qa.md'; report.write_text('PASS\n')
    (run_dir / 'code-qa-receipt.json').write_text(json.dumps(dict(
        status='PASS', open_conditions=[], task_id=S.CODE_TASK_ID, qa_task_id=S.QA_TASK_ID,
        reviewer_actor=REVIEWER_ID, source_hashes=T.source_hashes(S.ROOT, C.SOURCES), report_path=str(report),
        report_sha256=hashlib.sha256(report.read_bytes()).hexdigest())))
    record = write_frozen(S, sets) if frozen else json.loads(S.FROZEN_PLAN.read_text())
    dry = genuine_dry_run(S, sets, data, record) if dry is None else dry
    (run_dir / 'dry-run.json').write_text(json.dumps(dry))
    ref = dict(sha256=P.sha256_file(S.FROZEN_PLAN), content_sha256=record['content_sha256'])
    auth = S.expected_authorization(P.sha256_file(run_dir / 'dry-run.json'), dry,
                                    P.sha256_file(run_dir / 'code-qa-receipt.json'), ref)
    auth['operator_agent_id'] = OPERATOR_ID
    (run_dir / 'gpu-authorization.json').write_text(json.dumps(auth))
    (run_dir / 'gpu.task.json').write_text(json.dumps(dict(task_id=S.GPU_TASK_ID, owner='systems', gpu=True,
                                                           dependencies=[S.CODE_TASK_ID])))
    (run_dir / 'gpu-operator.json').write_text(json.dumps(dict(agent_id=OPERATOR_ID)))
    return auth


def test_frozen_plan_binds_config_schedule_baselines_criteria_and_documents(script, pair):
    S, run_dir, data, _ = script
    content, _ = S.expected_frozen_plan(pair[1])
    json.dumps(content, allow_nan=False)
    assert content['schema'] == C.FROZEN_SCHEMA and content['task_ids']['code'] == 'pair-c-run-code-r2'
    assert content['task_ids']['qa'] == 'pair-c-run-qa-r2' and content['learning_rates'] == C.rates()
    assert content['binding_set']['code_task_id'] == S.CODE_TASK_ID == 'pair-c-run-code-r2'
    assert content['stop_criteria_sha256'] == P.digest(C.STOP_CRITERIA) and content['window'] == C.window_limits()
    assert content['sources'] == T.source_hashes(S.ROOT, C.SOURCES)
    assert content['plan_document']['sha256'] == P.sha256_file(S.ROOT / C.PLAN_DOCUMENT)
    assert content['corrections_document']['sha256'] == P.sha256_file(S.ROOT / C.CORRECTIONS_DOCUMENT)
    assert content['v3_baselines']['values_equal'] is True and 'NOT externally preregistered' in content['preregistration']
    record = write_frozen(S, pair[1])
    frozen, _ = S.verify_frozen_plan(pair[1])
    assert frozen['content_sha256'] == record['content_sha256']
    for key, value in (('stop_criteria', dict(C.STOP_CRITERIA, version='edited')),
                       ('learning_rates', V3.rates('B')),
                       ('window', dict(C.window_limits(), postload_seconds=3600.)),
                       ('sources', dict(content['sources'], **{'crypto_predictor/pair_c_run.py': '0' * 64}))):
        forged = dict(content, **{key: value})
        S.FROZEN_PLAN.write_text(json.dumps(dict(record, content=forged, content_sha256=P.digest(forged))))
        with pytest.raises(ValueError, match='frozen plan differs.*' + key):
            S.verify_frozen_plan(pair[1])
    S.FROZEN_PLAN.write_text(json.dumps(dict(record, content_sha256='0' * 64)))
    with pytest.raises(ValueError, match='malformed'):
        S.verify_frozen_plan(pair[1])


def test_freeze_is_exclusive_and_outputs_avoid_protected_evidence(script, pair, tmp_path):
    S, run_dir, data, _ = script
    content, _ = S.expected_frozen_plan(pair[1])
    path = tmp_path / 'frozen.json'
    record, reused = S.freeze(path, content, code_root=S.ROOT, data_root=data)
    first = path.read_bytes()
    again, reused = S.freeze(path, json.loads(json.dumps(content)), code_root=S.ROOT, data_root=data)
    assert reused and path.read_bytes() == first
    with pytest.raises(FileExistsError, match='different frozen plan'):
        S.freeze(path, dict(content, excluded=[]), code_root=S.ROOT, data_root=data)
    for protected in ('runs/pair-diagnostic-v3/x.json', 'runs/pair-trainer-v1/actual-verification/y.pt'):
        with pytest.raises(ValueError, match='preserved evidence'):
            S._output_path(main_root() / protected, tmp_path / 'out', may_exist=True)


def test_static_bindings_refuse_changed_authorization_fields(script, pair, tmp_path):
    S, run_dir, data, _ = script
    auth = write_bindings(S, run_dir, data, pair[1], tmp_path)
    static, bound = S.static_bindings(pair[1])
    assert bound['key_wrapper_behaviour'] == S.WRAPPER_BEHAVIOUR and 'reads every line' in S.WRAPPER_BEHAVIOUR
    assert auth['key_wrapper']['behaviour'] == S.WRAPPER_BEHAVIOUR != S.V2.WRAPPER_BEHAVIOUR
    assert 'host permission prompt' not in auth['host_approval']
    for key, bad in (('post_load_seconds', 600.), ('overall_seconds', 3600.), ('updates', 13),
                     ('learning_rates', V3.rates('B')), ('frozen_plan_content_sha256', '0' * 64),
                     ('key_wrapper', dict(auth['key_wrapper'], behaviour=S.V2.WRAPPER_BEHAVIOUR)),
                     ('maximum_total_device_mib', 12000), ('no_retry', False), ('stop_criteria_sha256', '0' * 64)):
        (run_dir / 'gpu-authorization.json').write_text(json.dumps(dict(auth, **{key: bad})))
        with pytest.raises(ValueError, match='authorization differs: ' + key):
            S.static_bindings(pair[1])


def test_forged_or_stale_dry_run_rejected_before_lock(script, pair, tmp_path):
    S, run_dir, data, _ = script
    write_bindings(S, run_dir, data, pair[1], tmp_path)
    record = json.loads(S.FROZEN_PLAN.read_text())
    genuine = genuine_dry_run(S, pair[1], data, record)
    forgeries = {
        'stale': dict(genuine, sources=dict(genuine['sources'], **{'crypto_predictor/pair_c_run.py': '0' * 64})),
        'main checkout': dict(genuine, data_root='/elsewhere'),
        'frozen-plan binding': dict(genuine, frozen_plan=dict(genuine['frozen_plan'], sha256='0' * 64)),
        'schedule differs': dict(genuine, frozen_schedule_origins_sha256=['0' * 64] * 12),
        'CPU double': dict(genuine, double=dict(genuine['double'], production_optimizer_refused=False)),
        'key-wrapper': dict(genuine, key_wrapper={}),
        'C-run directory': dict(genuine, binding_set=dict(genuine['binding_set'], run_dir='runs/pair-diagnostic-v3')),
    }
    for message, dry in forgeries.items():
        write_bindings(S, run_dir, data, pair[1], tmp_path, dry=dry, frozen=False)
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
        self.clock, self.returncode = clock, None
    def wait(self, timeout=None):
        self.clock.t += 1.; self.returncode = 0
        return 0
    def send_signal(self, signum):
        pass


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
    S, run_dir, data, ledger = script
    write_bindings(S, run_dir, data, pair[1], tmp_path)
    for name in ('FASTINO_API_KEY', 'ANTHROPIC_API_KEY', 'GH_TOKEN', 'DB_PASSWORD'):
        monkeypatch.setenv(name, FAKE_VALUE)
    processes = install_launch_fakes(S, monkeypatch, FakeClock())
    assert S.launch() == 0
    process, = processes
    assert not any(m in k.upper() for k in process.env for m in S.PROHIBITED_MARKERS)
    assert process.command == [str(S.PYTHON), str(S.ROOT / 'scripts/gpu_job.py'), '--nonblocking', '--',
                               str(S.PYTHON), str(S.ROOT / 'scripts/pair_c_run.py'), 'run']
    text = (run_dir / 'gpu-launch.json').read_text()
    launch = json.loads(text)
    assert FAKE_VALUE not in text and launch['schedule'] == C.schedule(launch['schedule']['opened_monotonic'])
    assert S.V2.WRAPPER_BEHAVIOUR not in _strings(launch) and launch['key_wrapper']['behaviour'] == S.WRAPPER_BEHAVIOUR
    assert launch['bindings']['key_wrapper']['behaviour'] == S.WRAPPER_BEHAVIOUR
    assert launch['schedule']['overall_seconds'] == 3000. and launch['key_wrapper_behaviour'] == S.WRAPPER_BEHAVIOUR
    assert ledger.prepared == [(S.GPU_TASK_ID, True, 'scoped')] and ledger.invoked == [(S.GPU_TASK_ID, OPERATOR_ID)]
    receipt = json.loads((run_dir / 'cleanup-receipt.json').read_text())
    assert receipt['outcome_of_record'] == 'invalid_unfinished' and receipt['checkpoint_temporaries'] == []
    with pytest.raises(RuntimeError, match='no automatic retry'):
        S.launch()


def test_launch_refuses_a_forged_frozen_plan_before_route_or_process(script, pair, tmp_path, monkeypatch):
    S, run_dir, data, ledger = script
    write_bindings(S, run_dir, data, pair[1], tmp_path)
    record = json.loads(S.FROZEN_PLAN.read_text())
    content = dict(record['content'], stop_criteria=dict(record['content']['stop_criteria'], version='edited'))
    S.FROZEN_PLAN.write_text(json.dumps(dict(record, content=content, content_sha256=P.digest(content))))
    processes = install_launch_fakes(S, monkeypatch, FakeClock())
    with pytest.raises(ValueError, match='frozen plan differs'):
        S.launch()
    assert processes == [] and ledger.prepared == [] and ledger.invoked == []
    assert not any(p.exists() for p in S.evidence_paths())


def test_child_rechecks_under_lock_then_stops_before_cuda(script, pair, tmp_path, monkeypatch):
    S, run_dir, data, _ = script
    write_bindings(S, run_dir, data, pair[1], tmp_path)
    install_launch_fakes(S, monkeypatch, FakeClock())
    S.launch()
    import scripts.gpu_probe as gpu_probe
    monkeypatch.delenv('CRYPTO_GPU_LOCK_FD', raising=False)
    with pytest.raises(RuntimeError, match='gpu_job'):
        S.run()
    assert not (run_dir / 'child-precheck-failure.json').exists() and not (run_dir / 'actual-run').exists()
    monkeypatch.setattr(gpu_probe, 'require_launcher_lock', lambda: 'fake-lock')
    import crypto_predictor.weights_direct as W
    calls = []
    def fake(weights, prior):
        calls.append((weights, prior))
        return dict(policy=W.POLICY, io_mode=W.IO_MODE, buffered_fallback=False, file_checks=[dict(name='x', digest_ok=True)])
    monkeypatch.setattr(W, 'verify_official_weights_direct', fake)
    from collections import namedtuple
    usage = namedtuple('usage', 'total used free')
    monkeypatch.setattr(S.shutil, 'disk_usage', lambda path: usage(1, 1, 0))    # stop before torch/CUDA work
    assert S.run() == S.EXIT_STOPPED
    assert calls == [(data / S.WEIGHTS, data / S.PRIOR_VERIFICATION)]
    manifest = json.loads((run_dir / 'actual-run' / 'manifest.json').read_text())
    assert manifest['status'] == 'stopped_admission' and 'NOT attested' in manifest['weights_verification_scope']
    assert manifest['disk']['free_bytes'] == 0 and 'disk' in manifest['stop']['reason']
    assert S.outcome_of_record(run_dir / 'actual-run') == 'stopped_admission'
    for path in (run_dir / 'actual-run' / 'manifest.json', run_dir / 'gpu-launch.json', run_dir / 'dry-run.json'):
        assert S.V2.WRAPPER_BEHAVIOUR not in _strings(json.loads(path.read_text()))   # QA C1: manifest, launch, dry-run
    assert not torch.cuda.is_initialized()


def test_child_weights_verification_failure_is_an_integrity_stop(script, pair, tmp_path, monkeypatch):
    S, run_dir, data, _ = script
    write_bindings(S, run_dir, data, pair[1], tmp_path)
    install_launch_fakes(S, monkeypatch, FakeClock())
    S.launch()
    import scripts.gpu_probe as gpu_probe
    monkeypatch.setattr(gpu_probe, 'require_launcher_lock', lambda: 'fake-lock')
    import crypto_predictor.weights_direct as W
    def failing(weights, prior):
        raise ValueError('Phi4 weights fingerprint mismatch: model-00002-of-00006.safetensors')
    monkeypatch.setattr(W, 'verify_official_weights_direct', failing)
    assert S.run() == S.EXIT_STOPPED
    manifest = json.loads((run_dir / 'actual-run' / 'manifest.json').read_text())
    assert manifest['status'] == 'stopped_integrity' and manifest['weights_verification']['status'] == 'failed'
    assert 'load_seconds' not in manifest and not torch.cuda.is_initialized()
