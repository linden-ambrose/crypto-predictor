"""CPU-only checks of the fixed BTC/ETH pair profiling preflight with a lightweight double.

No GPU, CUDA, Phi-4 load, gpu_job launch or router call: routers, subprocesses, the
GPU lock and clocks are fakes. Synthetic stores test mechanics only; the bounded
real-store checks read the approved stores read-only, and evidence files are
copied byte-for-byte into temporary roots. Nothing here is forecasting evidence,
and double timings are not throughput evidence.
"""
import copy
import hashlib
import json
import math
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from crypto_predictor import multiasset_contracts as C
from crypto_predictor import multiasset_sets as M
from crypto_predictor import pair_preflight as P
from crypto_predictor.highres_contracts import HighResGrid
from crypto_predictor.multiasset_store import build_asset_store, load_asset_store

REPO = Path(__file__).resolve().parents[1]
ARM_NAMES = ['d_joint_qk_lora8', 'c_joint_frozen', 'b_independent_n1']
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
def plan(pair):
    return P.build_plan(pair[1])


def optimizer_for(model, **kwargs):
    from crypto_predictor.asset_set_optim import SetGPUAccumulatedCPUAdamW
    return SetGPUAccumulatedCPUAdamW(model, **kwargs)


def double():
    pytest.importorskip('transformers', reason='asset-set model needs Transformers 4.51.3 (.venv-backbone)')
    return P.tiny_double


# ---------------------------------------------------------------- config, plan, deadlines

def test_config_is_fixed_ordered_and_within_reviewed_limits():
    from crypto_predictor.highres_memory import ADAMW_PRESET
    config = P.preflight_config()
    assert P.digest(config) == P.digest(P.preflight_config())
    assert config['arm_order'] == ARM_NAMES and [n for n, _, _ in P.ARMS] == ARM_NAMES
    assert [(a['context'], a['adapter_rank']) for a in config['arms']] == [('joint', 8), ('joint', 0), ('independent', 0)]
    assert 'a_zero_return' in config['excluded_arms'] and all(a['name'] != 'a_zero_return' for a in config['arms'])
    assert config['optimizer']['preset'] == ADAMW_PRESET and config['optimizer']['scheduler'] is None
    assert (config['microbatch_origins'], config['profile_microsteps'], config['effective_batch_sets'],
            config['updates_per_arm'], config['pilot_updates_run']) == (1, 32, 32, 1, 0)
    assert config['kind'] == 'isolated_profiling_update_effective_batch_32' and 'not a pilot update' in config['label']
    limits = config['limits']
    assert (limits['postload_seconds'], limits['overall_seconds']) == (600., 1500.)
    assert (limits['maximum_total_device_mib'], limits['freshness_seconds'], limits['launches']) == (11100, 3., 1)
    assert limits['automatic_restart'] is False and limits['oom_ladder'] is False and limits['trial_ladder'] is False
    assert limits['arm_admission']['spare_mib'] == 512
    assert config['registry'] == ['coinbase_exchange:BTC-USD', 'coinbase_exchange:ETH-USD']
    assert any('development' in s for s in config['splits_untouched']) and set(config['splits_used']) == {'fit'}
    assert '10.2' not in json.dumps(config)
    from scripts.probe_asset_set import validate_budget
    validate_budget(P.POSTLOAD_SECONDS)   # the reviewed watchdog accepts the post-load cap unchanged
    hashes = P.source_hashes(REPO)
    assert set(hashes) == set(P.SOURCES) and 'scripts/pair_preflight.py' in hashes


def test_schedule_keeps_every_reserve_inside_the_overall_cap():
    P.require_system_monotonic()
    s = P.schedule(1000.)
    assert s['overall_deadline_monotonic'] == 2500.
    assert s['terminate_at_monotonic'] + P.HOST_SHUTDOWN_RESERVE + P.HOST_RECEIPT_RESERVE == s['overall_deadline_monotonic']
    assert s['child_deadline_monotonic'] == s['terminate_at_monotonic'] - P.CHILD_EXIT_RESERVE
    assert P.HOST_RECEIPT_RESERVE >= 2 * P.NVIDIA_SMI_TIMEOUT + 1
    assert P.validate_schedule(json.loads(json.dumps(s))) == s
    for key, bad in (('terminate_at_monotonic', 2499.), ('overall_seconds', 1600.), ('child_exit_reserve_seconds', 0.)):
        with pytest.raises(ValueError, match='schedule differs'):
            P.validate_schedule(dict(s, **{key: bad}))
    with pytest.raises(ValueError):
        P.schedule(math.nan)
    assert P.work_deadline(1700., 2000.) == 1640. and P.work_deadline(2100., 1950.) == 1890.


def test_plan_is_deterministic_bounded_and_bound(pair, plan):
    _, sets = pair
    assert P.digest(P.build_plan(sets)) == P.digest(plan)
    order = sets.epoch_order('fit', seed=7, epoch=0)
    assert plan['update_origins'] == order[:32].tolist() and len(set(plan['update_origins'])) == 32
    assert set(plan['update_origins']) <= set(sets.eligible_origins('fit').tolist())
    assert plan['coverage']['set_presentations'] == 32 and plan['coverage']['repetitions'] == 0
    assert plan['sampler_state_after_update']['position'] == 32
    assert plan['config_sha256'] == P.digest(P.preflight_config()) and 'dev_slice_origins' not in plan
    assert P.check_plan(sets, json.loads(json.dumps(plan))) == P.digest(plan)
    for tampered in (dict(plan, update_origins=plan['update_origins'][::-1]), {'x': 1}, None):
        with pytest.raises(ValueError, match='plan differs'):
            P.check_plan(sets, tampered)
    assert set(plan['label_selection']) == {'fit'}


def test_plan_requires_exact_pair_registry(pair):
    stores, _ = pair
    with pytest.raises(ValueError, match='pair registry'):
        P.build_plan(M.SynchronizedSets(stores, P.PAIR))   # canonical 12-key registry
    with pytest.raises(ValueError, match='pair registry'):
        P.build_plan(M.SynchronizedSets(stores, P.PAIR[::-1], registry_keys=P.PAIR_REGISTRY))


def test_validate_batches_counts_sets_sequences_and_assets_separately(pair, plan):
    summary = P.validate_batches(pair[1], plan)['fit']
    joint, independent = summary['joint'], summary['independent']
    assert joint['valid_cells'] == independent['valid_cells'] == plan['update_valid_cells']
    assert joint['set_presentations'] == independent['set_presentations'] == 32
    assert (joint['model_sequences'], independent['model_sequences']) == (32, 64)
    assert joint['asset_presentations'] == independent['asset_presentations'] == plan['update_asset_presentations']
    with pytest.raises(ValueError, match='registry differs'):
        P.validate_batches(pair[1], plan, registry_keys=P.PAIR_REGISTRY[::-1])


def test_admission_is_fail_closed():
    assert P.admit_arm(0, {}, 200.)['admitted'] and not P.admit_arm(0, {}, 100.)['admitted']
    prior = dict(sampled_peak_conservative_bytes=10401 * P.MIB, arm_seconds=150.)
    assert P.admit_arm(1, prior, 300.)['admitted']
    assert P.admit_arm(1, dict(prior, sampled_peak_conservative_bytes=10700 * P.MIB), 300.)['reason'] == 'memory_headroom'
    assert P.admit_arm(1, dict(prior, sampled_peak_conservative_bytes=None), 300.)['reason'] == 'memory_headroom'
    assert P.admit_arm(1, dict(prior, sampled_peak_conservative_bytes=float(10401 * P.MIB)), 300.)['reason'] == 'memory_headroom'
    assert P.admit_arm(1, prior, 200.)['reason'] == 'budget_reserve'
    assert P.admit_arm(1, dict(prior, arm_seconds=None), 300.)['reason'] == 'budget_reserve'
    cap = P.MAXIMUM_TOTAL_DEVICE_MIB * P.MIB - P.SPARE_MIB * P.MIB
    assert P.admit_arm(2, dict(prior, sampled_peak_conservative_bytes=cap), 210.)['admitted']
    assert not P.admit_arm(2, dict(prior, sampled_peak_conservative_bytes=cap + 1), 210.)['admitted']
    with pytest.raises(ValueError):
        P.admit_arm(1, prior, math.nan)


# ---------------------------------------------------------------- arms on the CPU double

def test_independent_arm_has_no_cross_asset_attention(pair, plan):
    import torch
    build = double()
    sets = pair[1]
    batch = sets.batch('fit', [plan['update_origins'][0]])
    model = build(0)
    joint = P.arm_inputs(batch, 'joint', P.PAIR_REGISTRY)
    independent = P.arm_inputs(batch, 'independent', P.PAIR_REGISTRY)
    assert tuple(independent['features'].shape) == (2, 1, M.INPUT_SIZE)
    assert torch.equal(independent['features'][:, 0], joint['features'][0])
    assert torch.equal(independent['asset_ids'][:, 0], joint['asset_ids'][0])
    changed = joint['features'].clone(); changed[0, 1] += 1.
    with torch.no_grad():
        a = model(independent['features'], independent['asset_ids'], independent['input_available'])[0]
        b = model(changed.reshape(2, 1, -1), independent['asset_ids'], independent['input_available'])[0]
        j = model(joint['features'], joint['asset_ids'], joint['input_available'])[0]
        k = model(changed, joint['asset_ids'], joint['input_available'])[0]
    assert torch.equal(a[0], b[0]) and not torch.equal(a[1], b[1])      # BTC unaffected by ETH
    assert not torch.equal(j[0, 0], k[0, 0])                            # joint: ETH informs BTC


def test_run_arms_end_to_end_on_double(pair, plan, tmp_path):
    import torch
    build = double()
    torch.set_num_threads(1)
    report, commits = {}, []
    P.run_arms(sets=pair[1], plan=plan, build_model=build, build_optimizer=optimizer_for,
               release=lambda: None, output=tmp_path, report=report, commit=lambda: commits.append(1),
               memory_window=lambda: (lambda: dict(sampled_peak_conservative_bytes=0)))
    assert not torch.cuda.is_initialized()
    assert report['status'] == 'passed' and report['completed_arms'] == ARM_NAMES and report['unmeasured_arms'] == []
    assert [a['name'] for a in report['arms']] == ARM_NAMES == report['configuration_order']
    assert [a['arm'] for a in report['admissions']] == ARM_NAMES
    assert report['initial_shared_trainables_identical']
    for arm in report['arms']:
        u = arm['update']
        assert u['status'] == 'completed' and u['microsteps'] == 32 == u['unique_origins'] == u['effective_batch_sets']
        assert u['kind'] == arm['kind'] == P.UPDATE_KIND and u['pilot_update'] is False and arm['committed_update']
        assert u['valid_cells'] == u['normalization_valid_cells'] == plan['update_valid_cells']
        assert u['set_presentations'] == 32 and u['asset_presentations'] == plan['update_asset_presentations']
        assert u['model_sequences'] == (64 if arm['context'] == 'independent' else 32)
        assert len(u['timings']['microstep_seconds']) == 32
        assert u['timings']['optimizer_internal_deltas']['microsteps'] == 32
        ck = arm['checkpoint']
        assert Path(ck['path']).name == arm['name'] + '.profiling-eb32.pt' and ck['kind'] == P.UPDATE_KIND
        assert ck['reload_max_abs'] == [0., 0.] and ck['cpu_masters_exact']
        assert ck['sha256'] == hashlib.sha256(Path(ck['path']).read_bytes()).hexdigest()
        assert ck['sampler_state'] == plan['sampler_state_after_update'] and arm['promoted'] is False
        assert 'dev_timing' not in arm
    for arm in report['arms'][1:]:
        assert arm['initial_forecast_parity_max_abs'] == [0., 0.]
    assert report['arms'][0]['update']['zero_lora_a_gradient_tensors'] > 0
    est = report['estimates']
    assert set(est['per_arm']) == set(ARM_NAMES) and 'unmeasured' in est['development_evaluation']
    for arm in report['arms']:
        e, t = est['per_arm'][arm['name']], arm['update']['timings']
        assert e['estimated_256_set_accumulation_seconds'] == pytest.approx(
            t['first_microstep_seconds'] + 255 * t['steady_microstep_mean_seconds'])
        assert e['estimated_256_set_update_seconds'] == pytest.approx(
            e['estimated_256_set_accumulation_seconds'] + e['measured_fixed_update_overhead_seconds'])
        assert 'not a benchmark' in e['kind']
    assert len(commits) >= 12
    # Strictly reloadable later with complete optimizer/sampler state; never overwritten.
    from crypto_predictor.asset_set_checkpoint import load_set_checkpoint
    model = build(8); optimizer = optimizer_for(model)
    payload = load_set_checkpoint(tmp_path / 'd_joint_qk_lora8.profiling-eb32.pt', model, optimizer)
    assert payload['progress']['sampler']['position'] == 32 and payload['optimizer']['native']['state']
    assert payload['progress']['kind'] == P.UPDATE_KIND and payload['progress']['pilot_update'] is False
    with pytest.raises(FileExistsError):
        P.checkpoint_and_reload(model, optimizer, tmp_path / 'c_joint_frozen.profiling-eb32.pt', None,
                                preprocessing={}, target_scales={}, progress={})


def test_valid_label_normalization_equals_pooled_objective(pair, plan):
    """Accumulated per-microstep (loss x valid cells) / total cells == one pooled loss over all cells."""
    import torch
    from crypto_predictor.asset_set_model import set_mean_variance_loss
    build = double()
    sets = pair[1]
    def cells(origin):
        b = sets.batch('fit', [origin])
        return int((b['target_valid'] & b['input_available'][..., None]).sum())
    # Mix full and partially labelled eligible origins so weighting by valid cells matters.
    partial = [int(t) for t in sets.eligible_origins('fit')[::-1] if cells(int(t)) < 6][:2]
    origins = plan['update_origins'][:6] + partial
    assert len(partial) == 2 and len({cells(o) for o in origins}) > 1
    for context in ('joint', 'independent'):
        model = build(8 if context == 'joint' else 0)
        optimizer = optimizer_for(model, mean_clip=1e12, variance_clip=1e12)   # isolate normalization from clipping
        total = 0
        for origin in origins:
            x = P.arm_inputs(sets.batch('fit', [origin]), context, P.PAIR_REGISTRY)
            loss = set_mean_variance_loss(*model(x['features'], x['asset_ids'], x['input_available']),
                                          x['target'], x['target_valid'], x['input_available'])
            optimizer.accumulate_loss(loss); total += loss['valid_cells']
        assert optimizer.valid_cells == total
        accumulated = {k: v.clone() for k, v in optimizer.gradients().items()}
        reference = build(8 if context == 'joint' else 0)
        x = P.arm_inputs(sets.batch('fit', origins), context, P.PAIR_REGISTRY)
        pooled = set_mean_variance_loss(*reference(x['features'], x['asset_ids'], x['input_available']),
                                        x['target'], x['target_valid'], x['input_available'])
        assert pooled['valid_cells'] == total
        pooled['total'].backward()
        for name, p in reference.named_parameters():
            if p.requires_grad:
                torch.testing.assert_close(accumulated[name], p.grad, rtol=1e-3, atol=1e-6)
        # An unweighted mean of microstep means is a different objective (the test discriminates).
        unweighted = build(8 if context == 'joint' else 0)
        for origin in origins:
            x = P.arm_inputs(sets.batch('fit', [origin]), context, P.PAIR_REGISTRY)
            loss = set_mean_variance_loss(*unweighted(x['features'], x['asset_ids'], x['input_available']),
                                          x['target'], x['target_valid'], x['input_available'])
            (loss['total'] / len(origins)).backward()
        weight = 'head.mean_head.weight'
        assert not torch.allclose(dict(unweighted.named_parameters())[weight].grad, accumulated[weight], rtol=1e-3, atol=1e-6)


def test_no_cross_configuration_state_carryover(pair, plan, tmp_path):
    build = double()
    arms = (('x_joint_frozen', 'joint', 0), ('y_joint_frozen', 'joint', 0))
    window = lambda: (lambda: dict(sampled_peak_conservative_bytes=0))
    shared = {}
    def leaky_model(rank):          # returns the already-trained model for the second configuration
        return shared.setdefault('model', build(rank))
    report = {}
    with pytest.raises(RuntimeError, match='carryover'):
        P.run_arms(sets=pair[1], plan=plan, build_model=leaky_model, build_optimizer=optimizer_for,
                   release=lambda: None, output=tmp_path / 'a', report=report, commit=lambda: None, arms=arms,
                   memory_window=window)
    assert report['arms'][0]['status'] == 'completed'
    optimizers = {}
    def leaky_optimizer(model):     # reuses the stepped optimizer state
        return optimizers.setdefault('o', optimizer_for(model))
    with pytest.raises(RuntimeError, match='carried'):
        P.run_arms(sets=pair[1], plan=plan, build_model=build, build_optimizer=leaky_optimizer,
                   release=lambda: None, output=tmp_path / 'b', report={}, commit=lambda: None, arms=arms,
                   memory_window=window)


def test_insufficient_budget_interrupts_without_partial_step(pair, plan, tmp_path):
    import torch
    build = double()
    ticks = iter(range(10**9))
    clock = lambda: float(next(ticks))
    report = {}
    initial = build(8).state_dict()
    P.run_arms(sets=pair[1], plan=plan, build_model=build, build_optimizer=optimizer_for, release=lambda: None,
               output=tmp_path, report=report, commit=lambda: None, clock=clock, deadline=200.)
    assert report['status'] == 'stopped_unmeasured_configurations' and report['completed_arms'] == []
    assert report['unmeasured_arms'] == ARM_NAMES
    arm, = report['arms']
    assert arm['name'] == 'd_joint_qk_lora8' and arm['status'] == 'interrupted_insufficient_budget'
    assert arm['promoted'] is False and arm['committed_update'] is False and arm['gradients_discarded'] is True
    assert arm['estimate']['optimizer_stepped'] is False and arm['estimate']['completed_microsteps'] < 32
    assert arm['update_state']['optimizer_stepped'] is False
    assert not list(tmp_path.iterdir())                       # no checkpoint from a partial update
    assert report['stop_reasons'] == ['d_joint_qk_lora8:insufficient_budget_during_accumulation']
    assert set(report['estimates']['per_arm']) == {'d_joint_qk_lora8'}
    assert 'not measured' in report['estimates']['per_arm']['d_joint_qk_lora8']['kind']
    assert all(torch.equal(v, build(8).state_dict()[k]) for k, v in initial.items())


def test_guard_exit_during_accumulation_preserves_evidence_and_discards(pair, plan, tmp_path):
    build = double()
    calls = {'n': 0}
    def check():
        calls['n'] += 1
        if calls['n'] > 12:
            raise RuntimeError('device guard: telemetry stale')
    committed = []
    report = {}
    built = {}
    def build_and_keep(rank):
        built['model'] = build(rank); return built['model']
    def make_optimizer(model):
        built['optimizer'] = optimizer_for(model); return built['optimizer']
    with pytest.raises(RuntimeError, match='telemetry stale'):
        P.run_arms(sets=pair[1], plan=plan, build_model=build_and_keep, build_optimizer=make_optimizer,
                   release=lambda: None, output=tmp_path, report=report, check=check,
                   commit=lambda: committed.append(copy.deepcopy(report)))
    arm = committed[-1]['arms'][0]
    assert arm['status'] == 'interrupted_during_update' and arm['error_type'] == 'RuntimeError'
    assert 0 < arm['update_state']['accumulated_microsteps'] < 32 and arm['update_state']['optimizer_stepped'] is False
    assert arm['committed_update'] is False and arm['gradients_discarded'] is True and arm['promoted'] is False
    assert all(p.grad is None for _, p, _ in built['optimizer'].pairs)
    assert all(s.grad is None for _, _, s in built['optimizer'].pairs) and not built['optimizer'].state
    assert not list(tmp_path.iterdir())


def test_duplicate_origin_and_stale_optimizer_rejected(pair, plan):
    build = double()
    model = build(0)
    origins = plan['update_origins'][:4]
    with pytest.raises(ValueError, match='duplicate origin'):
        P.one_update(model, optimizer_for(model), pair[1], origins + origins[:1], 'joint')
    optimizer = optimizer_for(model)
    P.one_update(model, optimizer, pair[1], origins, 'joint')
    with pytest.raises(RuntimeError, match='fresh optimizer'):
        P.one_update(model, optimizer, pair[1], origins, 'joint')


def test_checkpoint_rejects_frozen_base_mismatch(pair, plan, tmp_path):
    build = double()
    model = build(0); optimizer = optimizer_for(model)
    P.one_update(model, optimizer, pair[1], plan['update_origins'][:4], 'joint')
    probe = tuple(P.arm_inputs(pair[1].batch('fit', plan['update_origins'][:1]), 'joint', P.PAIR_REGISTRY)[k]
                  for k in ('features', 'asset_ids', 'input_available'))
    progress = dict(kind=P.UPDATE_KIND, sampler=plan['sampler_state_after_update'])
    with pytest.raises(RuntimeError, match='frozen base'):
        P.checkpoint_and_reload(model, optimizer, tmp_path / 'x.pt', probe, preprocessing=P.preprocessing_record(pair[1]),
                                target_scales={k: pair[1].target_scales[j].tolist() for j, k in enumerate(P.PAIR_REGISTRY)},
                                progress=progress, expected_frozen='0' * 64)


# ---------------------------------------------------------------- evidence and receipts (no launch)

def main_root():
    from scripts.pair_preflight import shared_root
    return shared_root(REPO)


def evidence_root(tmp_path):
    """Byte copies of the immutable evidence the bindings read; skip if the checkout lacks them."""
    main = main_root()
    data = tmp_path / 'data-root'
    for name in (P.REFERENCE_SOURCE, P.FULL_VERIFY[0], P.HOST_BOUNDARY[0], P.SCOPED_ROUTER_CONFIG[0],
                 'runs/ltc-highres/stop-receipt.json'):
        if not (main / name).is_file():
            pytest.skip('immutable evidence not present: ' + name)
        (data / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(main / name, data / name)
    return data


def test_copy_evidence_is_byte_identical_exclusive_and_provenanced(tmp_path):
    from scripts import pair_preflight as S
    data = evidence_root(tmp_path)
    with pytest.raises(ValueError, match='durable reference copy required'):
        P.validate_reference(data, require_durable=True)
    assert P.validate_reference(data, require_durable=False)['durable'] is False
    result = S.copy_evidence(root=data)
    assert result['durable'] is True
    assert (data / P.REFERENCE_COPY).read_bytes() == (data / P.REFERENCE_SOURCE).read_bytes()
    provenance = json.loads((data / P.REFERENCE_PROVENANCE).read_text())
    assert provenance['source'] == P.REFERENCE_SOURCE and provenance['sha256'] == P.REFERENCE_SHA256
    with pytest.raises(FileExistsError):
        S.copy_evidence(root=data)
    (data / P.REFERENCE_PROVENANCE).write_text(json.dumps(dict(provenance, source='elsewhere')))
    with pytest.raises(ValueError, match='provenance differs'):
        P.validate_reference(data, require_durable=True)


def test_exclusive_json_is_atomic_and_never_overwrites(tmp_path):
    from scripts import pair_preflight as S
    S.exclusive_json(tmp_path / 'r.json', {'a': 1})
    with pytest.raises(FileExistsError):
        S.exclusive_json(tmp_path / 'r.json', {'a': 2})
    assert json.loads((tmp_path / 'r.json').read_text()) == {'a': 1}
    assert [p.name for p in tmp_path.iterdir()] == ['r.json']      # no temporary left behind


class Ledger:
    """Shared fake router state. Approvals are valid only under the config they were recorded with."""
    def __init__(self, statuses):
        self.statuses, self.prepared, self.invoked, self.built = statuses, [], [], []


def faithful_router_class(ledger, scoped):
    """Config-faithful stand-in for Router/ApprovedHostRouter: judges approvals like the real ledger."""
    class FaithfulRouter:
        actual_model = 'claude-opus-5-5'
        def __init__(self, root=None, config=None, state_dir=None, client=None):
            self.label = 'scoped' if config is not None and config == scoped else 'default'
            self.client = client
            ledger.built.append((self.label, client))
        def _approved(self, entry):
            under = entry.get('approved_under')     # None: QA approval, config-independent
            return entry['status'] == 'verified' and entry.get('valid', True) and under in (None, self.label)
        def status(self, task_id):
            entry = ledger.statuses[task_id]        # KeyError for an unknown task, like the real router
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


def approved_statuses():
    """Mirrors the real ledger: every required approval verifies only under the scoped config."""
    statuses = {t: dict(status='verified', approved_under='scoped', invocation=dict(agent_id=PRODUCER_ID + t[:3]))
                for t in set(P.BYTE_BOUND_APPROVALS) | set(P.STATUS_APPROVALS)}
    statuses[P.REVISION_TASK_ID]['invocation']['agent_id'] = PRODUCER_ID
    statuses[P.REVISION_QA_TASK_ID] = dict(status='verified', invocation=dict(agent_id=REVIEWER_ID))
    return statuses


@pytest.fixture
def script(tmp_path, monkeypatch, pair):
    """Script globals pointed at a temporary run directory and evidence root; stores are synthetic."""
    from scripts import pair_preflight as S
    data = evidence_root(tmp_path)
    S.copy_evidence(root=data)
    run = tmp_path / 'run'
    run.mkdir()
    names = dict(RUN=run, OUTPUT=run / 'actual-preflight', QA_RECEIPT=run / 'code-qa-receipt-v2.json',
                 AUTHORIZATION=run / 'gpu-authorization-v2.json', DRY_RUN=run / 'dry-run-v2.json',
                 GPU_TASK=run / 'gpu.task.json', OPERATOR=run / 'gpu-operator.json', ROUTE=run / 'gpu.route.json',
                 IDENTITY=run / 'gpu.identity.json', LAUNCH=run / 'gpu-launch.json', PROCESS=run / 'gpu-process.json',
                 EXECUTION=run / 'gpu.execution.json', LOG=run / 'gpu-job.log', CLEANUP=run / 'cleanup-receipt.json',
                 PRECHECK_FAILURE=run / 'child-precheck-failure.json', DATA=data)
    for name, value in names.items():
        monkeypatch.setattr(S, name, value)
    monkeypatch.setattr(S, 'open_sets', lambda root=None: pair)
    # Router approvals are snapshots of worktrees; bind them to temporary byte-identical copies.
    bound = {}
    for task, (_, files) in P.BYTE_BOUND_APPROVALS.items():
        worktree = tmp_path / ('approved-' + task)
        for name in files:
            (worktree / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPO / name, worktree / name)
        bound[task] = (str(worktree), files)
    monkeypatch.setattr(P, 'BYTE_BOUND_APPROVALS', bound)
    # The real status_router()/host_router() run; only the Router classes are config-faithful fakes.
    import crypto_predictor.task_router as TR
    from crypto_predictor.routing_policy import load_config
    ledger = Ledger(approved_statuses())
    Router = faithful_router_class(ledger, load_config(data / P.SCOPED_ROUTER_CONFIG[0]))
    monkeypatch.setattr(TR, 'Router', Router)
    monkeypatch.setattr(S, '_host_router_class', lambda: Router)
    return S, run, data, ledger


def genuine_dry_run(S, sets, data):
    plan = P.build_plan(sets)
    config = P.preflight_config()
    return dict(status='passed', mode='cpu_dry_run', cuda_initialized=False, config=config,
                config_sha256=P.digest(config), sources=P.source_hashes(S.ROOT), code_root=str(S.ROOT),
                data_root=str(data), plan=plan, plan_sha256=P.digest(plan),
                batch_validation=P.validate_batches(sets, plan),
                reference=P.validate_reference(data, require_durable=True),
                full_verify=P.validate_full_verify(data / P.FULL_VERIFY[0]),
                stop_receipt=dict(sha256=P.sha256_file(data / S.STOP_RECEIPT)),
                double=dict(status='passed', completed_arms=ARM_NAMES))


def write_bindings(S, run, data, sets, tmp_path, dry=None):
    report = tmp_path / 'qa.md'; report.write_text('PASS\n')
    (run / 'code-qa-receipt-v2.json').write_text(json.dumps(dict(
        status='PASS', open_conditions=[], task_id=P.REVISION_TASK_ID, qa_task_id=P.REVISION_QA_TASK_ID,
        reviewer_actor=REVIEWER_ID, source_hashes=P.source_hashes(S.ROOT), report_path=str(report),
        report_sha256=hashlib.sha256(report.read_bytes()).hexdigest())))
    dry = genuine_dry_run(S, sets, data) if dry is None else dry
    (run / 'dry-run-v2.json').write_text(json.dumps(dry))
    auth = S.expected_authorization(P.sha256_file(run / 'dry-run-v2.json'), dry,
                                    P.sha256_file(run / 'code-qa-receipt-v2.json'))
    auth['operator_agent_id'] = OPERATOR_ID
    (run / 'gpu-authorization-v2.json').write_text(json.dumps(auth))
    (run / 'gpu.task.json').write_text(json.dumps(dict(
        task_id=P.GPU_TASK_ID, owner='systems', gpu=True,
        dependencies=[P.REVISION_TASK_ID, 'multiasset-pair-preflight-code-v1'])))
    (run / 'gpu-operator.json').write_text(json.dumps(dict(agent_id=OPERATOR_ID)))
    return auth


def test_static_bindings_require_exact_receipts(script, pair, tmp_path):
    S, run, data, _ = script
    auth = write_bindings(S, run, data, pair[1], tmp_path)
    dry, bound = S.static_bindings(pair[1])
    assert bound['config_sha256'] == P.digest(P.preflight_config()) and set(bound['sources']) == set(P.SOURCES)
    assert bound['reference']['durable'] is True and bound['operator_agent_id'] == OPERATOR_ID
    for key, bad in (('post_load_seconds', 900.), ('maximum_total_device_mib', 12000), ('arms', ['c_joint_frozen']),
                     ('no_retry', False), ('dry_run_sha256', '0' * 64), ('promotion', True), ('effective_batch', 256),
                     ('profile_microsteps', 16), ('development_scoring', True), ('host_approval', 'CLI proof'),
                     ('scoped_router_config_sha256', '0' * 64)):
        (run / 'gpu-authorization-v2.json').write_text(json.dumps(dict(auth, **{key: bad})))
        with pytest.raises(ValueError, match='authorization differs'):
            S.static_bindings(pair[1])
    (run / 'gpu-authorization-v2.json').write_text(json.dumps(dict(auth, operator_agent_id='/root/x')))
    with pytest.raises(Exception, match='actor'):
        S.static_bindings(pair[1])
    (run / 'gpu-authorization-v2.json').write_text(json.dumps(auth))
    receipt = json.loads((run / 'code-qa-receipt-v2.json').read_text())
    for key, bad in (('status', 'PASS_WITH_CONDITIONS'), ('open_conditions', ['finding 1']),
                     ('task_id', 'other'), ('qa_task_id', 'other')):
        (run / 'code-qa-receipt-v2.json').write_text(json.dumps(dict(receipt, **{key: bad})))
        with pytest.raises(ValueError, match='independent PASS'):
            S.static_bindings(pair[1])
    receipt['source_hashes']['crypto_predictor/pair_preflight.py'] = '0' * 64
    (run / 'code-qa-receipt-v2.json').write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match='source changed'):
        S.static_bindings(pair[1])


def test_forged_or_stale_dry_run_rejected_before_lock(script, pair, tmp_path):
    S, run, data, _ = script
    genuine = genuine_dry_run(S, pair[1], data)
    forged_plan = {'x': 1}
    stale_sources = dict(genuine['sources'], **{'crypto_predictor/pair_preflight.py': '0' * 64})
    forgeries = {
        'plan differs': dict(genuine, plan=forged_plan, plan_sha256=P.digest(forged_plan)),
        'stale': dict(genuine, sources=stale_sources),
        'main checkout': dict(genuine, data_root='/elsewhere'),
        'durable reference': dict(genuine, reference=dict(genuine['reference'], durable=False)),
        'CPU double': dict(genuine, double=dict(status='passed', completed_arms=ARM_NAMES[:1])),
        'current config': dict(genuine, config=dict(genuine['config'], profile_microsteps=16)),
        'batch validation': dict(genuine, batch_validation={}),
    }
    for message, dry in forgeries.items():
        write_bindings(S, run, data, pair[1], tmp_path, dry=dry)
        with pytest.raises(ValueError, match=message):
            S.static_bindings(pair[1])


def test_router_binding_rejections(script, pair, tmp_path):
    S, run, data, ledger = script
    router = S.status_router()
    assert router.label == 'scoped'
    assert set(S.verify_approvals(router, REVIEWER_ID)) >= {P.REVISION_TASK_ID, P.REVISION_QA_TASK_ID}
    with pytest.raises(RuntimeError, match='reviewer differs'):
        S.verify_approvals(router, OPERATOR_ID)
    for task in sorted(set(P.BYTE_BOUND_APPROVALS) | set(P.STATUS_APPROVALS)):
        ledger.statuses[task]['valid'] = False
        with pytest.raises(RuntimeError, match='formal approval'):
            S.verify_approvals(router, REVIEWER_ID)
        ledger.statuses[task]['valid'] = True
    ledger.statuses[P.REVISION_QA_TASK_ID]['invocation']['agent_id'] = PRODUCER_ID
    with pytest.raises(RuntimeError, match='distinct'):
        S.verify_approvals(router, PRODUCER_ID)
    qa = ledger.statuses.pop(P.REVISION_QA_TASK_ID)
    with pytest.raises(KeyError):
        S.verify_approvals(router, REVIEWER_ID)
    ledger.statuses[P.REVISION_QA_TASK_ID] = dict(qa, invocation=dict(agent_id=REVIEWER_ID))
    worktree, files = P.BYTE_BOUND_APPROVALS[P.REVISION_TASK_ID]
    (Path(worktree) / files[0]).write_text('# approved bytes differ\n')
    with pytest.raises(RuntimeError, match='router-approved worktree bytes'):
        S.verify_approvals(router, REVIEWER_ID)


def test_default_config_router_is_rejected_old_behaviour_regression(script, pair, tmp_path, monkeypatch):
    """The previous design judged Claude-recorded approvals with a default-config router: it must fail."""
    S, run, data, ledger = script
    import crypto_predictor.task_router as TR
    old_default = TR.Router(root=S.ROOT, state_dir=S.ROOT / S.ROUTER_STATE)   # no config: default
    assert old_default.label == 'default'
    for task in ('multiasset-sync-adapter-v1', 'multiasset-pair-preflight-code-v1', 'asset-set-allocation-code-v1'):
        assert old_default.status(task)['independently_approved'] is False
        assert S.status_router().status(task)['independently_approved'] is True
    with pytest.raises(RuntimeError, match='formal approval'):
        S.verify_approvals(old_default, REVIEWER_ID)
    with pytest.raises(RuntimeError, match='dependency incomplete'):
        TR.Router(root=S.ROOT, client='claude_code').prepare(validate_task(run, S, pair, data, tmp_path), live=True)
    # The whole launch with the old default-config status router stops before route, lock or process.
    write_bindings(S, run, data, pair[1], tmp_path)
    processes, _ = install_launch_fakes(S, monkeypatch, FakeClock(), overrun=False)
    monkeypatch.setattr(S, 'status_router', lambda: TR.Router(root=S.ROOT, state_dir=S.ROOT / S.ROUTER_STATE))
    with pytest.raises(RuntimeError, match='formal approval'):
        S.launch()
    assert processes == [] and ledger.prepared == [] and not any(p.exists() for p in S.evidence_paths())


def validate_task(run, S, pair, data, tmp_path):
    write_bindings(S, run, data, pair[1], tmp_path)
    return S.validate_gpu_task(json.loads((run / 'gpu.task.json').read_text()))


def test_routers_use_the_sha_bound_scoped_config_read_once(tmp_path, monkeypatch):
    from scripts import pair_preflight as S
    import crypto_predictor.task_router as TR
    from crypto_predictor.routing_policy import load_config
    data = evidence_root(tmp_path)
    monkeypatch.setattr(S, 'DATA', data)
    built = []
    class Recorder:
        def __init__(self, **kwargs):
            built.append(kwargs)
    monkeypatch.setattr(TR, 'Router', Recorder)
    monkeypatch.setattr(S, '_host_router_class', lambda: Recorder)
    path = data / P.SCOPED_ROUTER_CONFIG[0]
    scoped, default = load_config(path), load_config(REPO / 'config/task_router.json')
    assert scoped != default
    reads = []
    original_bytes, original_text = Path.read_bytes, Path.read_text
    def read_bytes(self):
        if self == path:
            reads.append('bytes')
        return original_bytes(self)
    def read_text(self, *args, **kwargs):
        if self == path:
            raise AssertionError('scoped config must be parsed from the hashed bytes, not re-read')
        return original_text(self, *args, **kwargs)
    monkeypatch.setattr(Path, 'read_bytes', read_bytes)
    monkeypatch.setattr(Path, 'read_text', read_text)
    assert S.scoped_config() == scoped and reads == ['bytes']
    S.status_router(); S.host_router()
    status, host = built
    assert status['config'] == scoped and host['config'] == scoped and host['client'] == 'claude_code'
    for bad in (json.dumps(default), path.read_bytes().decode() + ' '):     # default substitute / any byte change
        path.write_text(bad)
        for make in (S.status_router, S.host_router, S.scoped_config):
            with pytest.raises(ValueError, match='scoped router config changed'):
                make()
    assert len(built) == 2


def test_route_and_invoke_requires_matching_runtime(script, pair, tmp_path):
    S, run, data, ledger = script
    write_bindings(S, run, data, pair[1], tmp_path)
    host = S.host_router(); host.actual_model = 'claude-sonnet-5-5'
    assert host.label == 'scoped'
    with pytest.raises(RuntimeError, match='does not match the effective route'):
        S.route_and_invoke(host, dict(agent_id=OPERATOR_ID))
    assert (run / 'gpu.route.json').is_file() and (run / 'gpu.identity.json').is_file()   # evidence kept
    (run / 'gpu.task.json').write_text(json.dumps(dict(task_id=P.GPU_TASK_ID, owner='qa', gpu=True, dependencies=[])))
    with pytest.raises(ValueError, match='GPU task contract'):
        S.validate_gpu_task(json.loads((run / 'gpu.task.json').read_text()))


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
    monkeypatch.setattr(S, 'clock', clock)
    monkeypatch.setattr(S, 'require_project_root', lambda: None)
    monkeypatch.setattr(S, '_lock_reacquired', lambda: True)
    processes, queries = [], []
    def popen(command, **kwargs):
        processes.append(FakeProcess(clock, overrun)); return processes[-1]
    def run_query(command, capture_output, text, timeout):
        queries.append(timeout); clock.t += timeout / 2
        return subprocess.CompletedProcess(command, 0, stdout='', stderr='')
    monkeypatch.setattr(S.subprocess, 'Popen', popen)
    monkeypatch.setattr(S.subprocess, 'run', run_query)
    return processes, queries


def test_launch_rejects_forged_dry_run_before_route_lock_or_process(script, pair, tmp_path, monkeypatch):
    S, run, data, ledger = script
    genuine = genuine_dry_run(S, pair[1], data)
    write_bindings(S, run, data, pair[1], tmp_path, dry=dict(genuine, plan={'x': 1}, plan_sha256=P.digest({'x': 1})))
    processes, _ = install_launch_fakes(S, monkeypatch, FakeClock(), overrun=False)
    with pytest.raises(ValueError, match='plan differs'):
        S.launch()
    assert processes == [] and ledger.prepared == [] and ledger.invoked == []
    assert not any(p.exists() for p in S.evidence_paths())


def test_launch_budget_terminates_inside_overall_cap_and_never_retries(script, pair, tmp_path, monkeypatch):
    S, run, data, ledger = script
    write_bindings(S, run, data, pair[1], tmp_path)
    clock = FakeClock()
    processes, queries = install_launch_fakes(S, monkeypatch, clock, overrun=True)
    assert S.launch() == 143
    process, = processes
    launch = json.loads((run / 'gpu-launch.json').read_text())
    schedule = P.validate_schedule(launch['schedule'])
    assert ledger.prepared == [(P.GPU_TASK_ID, True, 'scoped')] and ledger.invoked == [(P.GPU_TASK_ID, OPERATOR_ID)]
    assert set(ledger.built) == {('scoped', None), ('scoped', 'claude_code')}       # no default-config router
    assert launch['bindings_sha256'] == P.digest(launch['bindings']) and launch['operator_agent_id'] == OPERATOR_ID
    assert launch['route_sha256'] == P.sha256_file(run / 'gpu.route.json') and launch['host_approval'] == P.HOST_APPROVAL
    assert launch['configuration_order'] == ARM_NAMES
    assert process.waits[0] <= schedule['terminate_at_monotonic'] - schedule['opened_monotonic']
    assert process.waits[1] == P.HOST_SHUTDOWN_RESERVE and process.signals
    execution = json.loads((run / 'gpu.execution.json').read_text())
    assert execution['terminated_by_host_deadline'] is True and execution['exit_code'] == 143
    receipt = json.loads((run / 'cleanup-receipt.json').read_text())
    assert receipt['within_overall_cap'] is True and receipt['overall_wall_seconds'] <= P.OVERALL_SECONDS
    assert all(q <= P.NVIDIA_SMI_TIMEOUT for q in queries)
    with pytest.raises(RuntimeError, match='no automatic retry'):
        S.launch()


def test_cleanup_queries_are_bounded_by_remaining_budget(script, monkeypatch):
    S, run, data, _ = script
    clock = FakeClock(5000.)
    install_launch_fakes(S, monkeypatch, clock, overrun=False)
    schedule = P.schedule(5000. - P.OVERALL_SECONDS + 1.5)     # 1.5 s left
    receipt = S.cleanup_receipt(None, schedule)
    assert receipt['compute_apps'].get('skipped') and receipt['device_memory'].get('skipped')


def test_child_rechecks_under_lock_and_records_atomic_failure(script, pair, tmp_path, monkeypatch):
    S, run, data, ledger = script
    write_bindings(S, run, data, pair[1], tmp_path)
    clock = FakeClock()
    install_launch_fakes(S, monkeypatch, clock, overrun=False)
    S.launch()                                                # host phase; the child phase is driven below
    import scripts.gpu_probe as gpu_probe
    # Without the inherited lock nothing is written.
    monkeypatch.delenv('CRYPTO_GPU_LOCK_FD', raising=False)
    with pytest.raises(RuntimeError, match='gpu_job'):
        S.run()
    assert not (run / 'child-precheck-failure.json').exists() and not (run / 'actual-preflight').exists()
    monkeypatch.setattr(gpu_probe, 'require_launcher_lock', lambda: 'fake-lock')
    checked = S.child_precheck()                              # unchanged evidence passes under the lock
    assert checked['invoked'] == dict(status='invoked', agent_id=OPERATOR_ID)
    # A substitution after pre-lock validation is caught under the lock.
    auth = json.loads((run / 'gpu-authorization-v2.json').read_text())
    (run / 'gpu-authorization-v2.json').write_text(json.dumps(auth, indent=1))
    with pytest.raises(RuntimeError, match='bindings changed'):
        S.child_precheck()
    (run / 'gpu-authorization-v2.json').write_text(json.dumps(auth))
    ledger.statuses[P.GPU_TASK_ID] = dict(status='prepared', invocation=None)
    with pytest.raises(RuntimeError, match='recorded invocation'):
        S.child_precheck()
    ledger.statuses[P.GPU_TASK_ID] = dict(status='invoked', invocation=dict(agent_id=OPERATOR_ID))
    (run / 'gpu.route.json').write_text('{}')
    with pytest.raises(RuntimeError):
        S.run()
    failure = json.loads((run / 'child-precheck-failure.json').read_text())
    assert failure['status'] == 'failed' and failure['model_loaded'] is False and failure['no_retry'] is True
    assert 'route/identity evidence changed' in failure['error']
    assert not (run / 'actual-preflight').exists()
    import torch
    assert not torch.cuda.is_initialized()
    clock.t += P.OVERALL_SECONDS
    with pytest.raises(TimeoutError):
        S.child_precheck()


def test_launch_and_run_refuse_outside_main_checkout(script, monkeypatch):
    import crypto_predictor.systems as systems
    S, run, _, _ = script
    monkeypatch.setattr(systems, 'project_root', lambda cwd=None: Path('/elsewhere'))
    for entry in (S.launch, S.run):
        with pytest.raises(RuntimeError, match='main checkout'):
            entry()
    assert not any(p.exists() for p in S.evidence_paths())


def test_dry_run_refuses_visible_gpu(monkeypatch, tmp_path):
    from scripts import pair_preflight as S
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    with pytest.raises(SystemExit, match='CUDA_VISIBLE_DEVICES'):
        S.dry_run(tmp_path / 'r.json')
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES')
    with pytest.raises(SystemExit, match='CUDA_VISIBLE_DEVICES'):
        S.dry_run(tmp_path / 'r.json')


def test_proposal_drops_unsupported_adamw_figure():
    text = (REPO / 'docs/ASSET_SET_PAIR_PILOT_PROPOSAL.md').read_text()
    assert '10.2' not in text and 'effective batch 32' in text


# ---------------------------------------------------------------- real stores (read-only)

def real_root():
    root = main_root()
    index = REPO / P.INDEX
    if not index.is_file() or not all((root / P.STORE / p / 'metadata.json').is_file() for p in P.PAIR):
        pytest.skip('approved real stores/index not present')
    return root, index


def test_real_pair_plan_counts():
    root, index = real_root()
    _, sets = P.open_pair(root / P.STORE, index)
    plan = P.build_plan(sets)
    assert plan['fit_eligible_origins'] == 48173
    assert plan['coverage']['fraction_of_fit_population'] == 32 / 48173
    assert plan['label_selection']['fit']['excluded_no_valid_target_future_dependent'] == 0
    assert all(t < C.FIT_END for t in plan['update_origins'])
    summary = P.validate_batches(sets, plan)
    assert summary['fit']['joint']['valid_cells'] == plan['update_valid_cells']


def test_real_dry_run_cpu_only(tmp_path, monkeypatch):
    real_root()
    from scripts import pair_preflight as S
    monkeypatch.setattr(S, 'DATA', main_root())
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    report = S.dry_run(tmp_path / 'dry-run.json')
    assert report['status'] == 'passed' and report['cuda_initialized'] is False
    assert report['plan_sha256'] == P.digest(report['plan']) and report['sources'] == P.source_hashes(REPO)
    saved = json.loads((tmp_path / 'dry-run.json').read_text())
    assert saved['plan_sha256'] == report['plan_sha256']
    with pytest.raises(FileExistsError):
        S.dry_run(tmp_path / 'dry-run.json')
