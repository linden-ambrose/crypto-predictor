"""CPU-only tests of the pair C-rate continuation (crypto_predictor/pair_c_resume.py, scripts/pair_c_resume.py).

No GPU, CUDA, Phi-4 load, gpu_job launch, router call or .env read. The model is the lightweight CPU double
(pair_preflight.tiny_double) on the synthetic stores of tests/test_pair_c_run.py (fixtures imported, not copied):
a 12-update parent C run is produced on the double and then continued to 24. MECHANICS ONLY (strict resume,
refusals, rebinding, stops, memory/guard rules, window arithmetic). Bounded real-evidence checks read the parent
run records and the u12 checkpoint structure (memory-mapped; no full hashing) read-only and skip when absent.
GPU resume of the real configuration remains untested.
"""
import copy
import gc
import hashlib
import json
import math
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from crypto_predictor import pair_preflight as P
from crypto_predictor import pair_trainer as T
from crypto_predictor import pair_c_run as C
from crypto_predictor import pair_c_resume as R
from crypto_predictor.highres_memory import ADAMW_PRESET, MemoryLimit

pytest.importorskip('transformers', reason='asset-set model needs Transformers 4.51.3 (.venv-backbone)')
import torch  # noqa: E402
import test_pair_c_run as CT  # noqa: E402  (shared synthetic-store fixtures, imported unchanged)
from test_pair_c_run import pair, sets  # noqa: E402,F401  (pytest fixtures)

SMALL = CT.SMALL
PARENT_SOURCES = {'parent-source': '0' * 64}
RESUME_SOURCES = {'resume-source': '1' * 64}
OPERATOR_ID = CT.OPERATOR_ID


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree_hashes(directory):
    return {p.name: sha(p) for p in sorted(Path(directory).iterdir())}


@pytest.fixture(scope='module')
def parent(sets, tmp_path_factory):
    """A completed 12-update parent C run on the CPU double (the shape of runs/pair-c-run/actual-run)."""
    root = tmp_path_factory.mktemp('parent-run')
    frozen = CT.small_frozen(sets)
    output = T.open_window(root / 'actual-run')
    report = {}
    C.run_experiment(sets=sets, frozen=frozen, build_model=P.tiny_double, build_optimizer=C.CRateCheckpointAdamW,
                     release=lambda: None, output=output, report=report, commit=lambda: None, sources=PARENT_SOURCES)
    assert report['status'] == 'completed'
    pointer = json.loads((output / 'latest.json').read_text())
    progress = torch.load(output / pointer['name'], map_location='cpu', weights_only=False)['progress']
    expected = dict(pointer_sha256=sha(output / 'latest.json'), checkpoint_name=pointer['name'], sha256=pointer['sha256'],
                    bytes=pointer['bytes'], progress_sha256=pointer['progress_sha256'],
                    bindings_sha256=pointer['bindings_sha256'], config_sha256=pointer['config_sha256'], updates=12,
                    window_id=C.WINDOW_ID, kind=C.KIND, frozen_base_sha256=pointer['frozen_base_sha256'])
    return dict(output=output, report=report, frozen=frozen, pointer=pointer, progress=progress, expected=expected,
                reference=R.parent_reference_from_records(report, progress), hashes=tree_hashes(output))


@pytest.fixture(scope='module')
def frozen(sets, parent):
    config = R.run_config(effective_batch=SMALL, test_only=True)
    schedule = R.build_schedule(sets, config, parent_origins=parent['frozen']['schedule']['origins_sha256'])
    content = R.frozen_plan(config=config, schedule_record=schedule, zero_return=parent['frozen']['zero_return'],
                            sources=RESUME_SOURCES, plan_document=dict(path=R.PLAN_DOCUMENT, sha256='0' * 64),
                            binding_set={}, parent_evidence={})
    return dict(content, config=config, content_sha256=P.digest(content))


def optimizer_factory(**kwargs):
    kwargs.setdefault('expected_microsteps', R.PARENT_UPDATES * SMALL)
    kwargs.setdefault('expected_group_tensors', None)
    holder = []
    def build(model):
        holder.append(R.ResumeCRateAdamW(model, **kwargs))
        return holder[-1]
    build.holder = holder
    return build


def resume(sets, parent, frozen, tmp_path, name='resume', **kwargs):
    output = T.open_window(tmp_path / name)
    report = {}
    build = kwargs.pop('build_optimizer', None) or optimizer_factory()
    R.run_continuation(sets=sets, frozen=kwargs.pop('frozen', frozen), build_model=P.tiny_double, build_optimizer=build,
                       release=kwargs.pop('release', lambda: None), output=output,
                       parent_output=kwargs.pop('parent_output', parent['output']), report=report,
                       commit=kwargs.pop('commit', lambda: None), sources=RESUME_SOURCES,
                       parent_sources=kwargs.pop('parent_sources', PARENT_SOURCES),
                       expected=kwargs.pop('expected', parent['expected']),
                       reference=kwargs.pop('reference', parent['reference']), real_model_expectations=False, **kwargs)
    return report, output, build


def files(output):
    return sorted(p.name for p in Path(output).iterdir())


# ================================================================ config, rates and the stale-text fix

def test_config_continues_the_reviewed_contract_with_a_versioned_optimizer_description():
    config = R.run_config()
    assert R.check_config(copy.deepcopy(config)) == config
    trainer = config['trainer_config']
    assert T.check_config(trainer) == trainer and trainer['updates'] == 24
    assert trainer['development_updates'] == [0, 4, 8, 12, 16, 20, 24] and trainer['checkpoint_every_updates'] == 4
    assert trainer['effective_batch_sets'] == 256 and trainer['arm'] == 'd_joint_qk_lora8'
    # the stale A text stays byte-identical (the reviewed loader compares it); the description states the truth
    assert trainer['optimizer'] == C.trainer_config()['optimizer'] == T.OPTIMIZER
    assert trainer['optimizer']['preset']['learning_rates'] == {'encoder': 3e-4, 'mean': 3e-4, 'variance': 1e-4}
    description = config['optimizer_description']
    assert description['learning_rates'] == R.rates() == {'encoder': 3e-06, 'mean': 3e-06, 'variance': 1.0000000000000002e-06}
    assert description['group_tensors'] == {'encoder': 173, 'mean': 2, 'variance': 2}
    assert 'memory_backend.preset' in json.dumps(description['stale_text'])
    assert config['parent']['trainer_config_sha256'] == R.PARENT['trainer_config_sha256']
    assert config['parent']['run_config_sha256'] == R.PARENT['run_config_sha256']
    assert config['task_ids'] == dict(code='pair-c-resume-code-r2', qa='pair-c-resume-qa-r2', gpu='pair-c-resume-gpu')
    for key, value in (('learning_rates', {'encoder': 3e-4, 'mean': 3e-4, 'variance': 1e-4}),
                       ('memory', dict(R.MEMORY, verdict='ADMITTED'))):
        with pytest.raises(ValueError, match='differs from its contract'):
            R.check_config(dict(config, **{key: value}))
    assert R.SOURCES[:4] == R.RUN_SOURCES and set(C.SOURCES) <= set(R.SOURCES)
    assert R.CODE_FILES == ('crypto_predictor/pair_c_resume.py', 'scripts/pair_c_resume.py', 'tests/test_pair_c_resume.py')
    assert set(R.PARENT_BINDING_SOURCES) == set(C.BINDING_SOURCES)
    json.dumps(config, allow_nan=False)


def _optimizer_state(parent):
    return torch.load(Path(parent['output']) / 'ckpt-u0012-e4.pt', map_location='cpu', weights_only=False)['optimizer']


def test_inspection_reads_rates_from_saved_groups_and_refuses_every_incompatible_state(parent):
    state = _optimizer_state(parent)
    kwargs = dict(expected_updates=12, expected_microsteps=12 * SMALL, expected_group_tensors=None)
    record = R.inspect_optimizer_state(state, **kwargs)
    assert [g['learning_rate'] for g in record['groups']] == [3e-06, 3e-06, 1.0000000000000002e-06]
    assert record['steps'] == [12] and record['rates_source'] == 'native param_groups'
    assert record['stale_preset_learning_rates'] == ADAMW_PRESET['learning_rates']      # disclosed, never used
    counts = {g['group']: g['tensors'] for g in record['groups']}
    assert R.inspect_optimizer_state(state, **dict(kwargs, expected_group_tensors=counts))
    def forged(mutate):
        value = copy.deepcopy(state); mutate(value); return value
    groups = lambda s: s['native']['param_groups']
    cases = [
        (lambda s: groups(s)[0].update(lr=3e-4), 'not the C rate'),                         # A-rate group
        (lambda s: groups(s)[2].update(lr=3e-06), 'not the C rate'),                        # wrong variance rate
        (lambda s: groups(s)[1].update(lr=math.nextafter(3e-6, 1.)), 'not the C rate'),      # no rounding
        (lambda s: s['native']['param_groups'].reverse(), 'groups/order'),
        (lambda s: groups(s)[0].update(params=list(reversed(groups(s)[0]['params']))), 'parameter order'),
        (lambda s: groups(s)[0].update(weight_decay=0.), 'decay'),
        (lambda s: groups(s)[0].update(amsgrad=True), 'execution option'),
        (lambda s: s['native'].update(state={}), 'fresh optimizer is never a resume'),
        (lambda s: s['native']['state'].pop(0), 'missing or partial'),
        (lambda s: s['native']['state'][3]['step'].fill_(11.), 'differ from 12'),
        (lambda s: s['timings'].update(microsteps=12 * SMALL - 1), 'microstep counter'),
        (lambda s: s['memory_backend'].update(learning_rates=ADAMW_PRESET['learning_rates']), 'metadata'),
        (lambda s: s['memory_backend'].update(pair_c_run_optimizer='other'), 'metadata'),
        (lambda s: s['native']['state'][0].pop('exp_avg_sq'), 'components'),
    ]
    for mutate, message in cases:
        with pytest.raises(R.ResumeIncompatible, match=message):
            R.inspect_optimizer_state(forged(mutate), **kwargs)
    with pytest.raises(R.ResumeIncompatible, match='tensors, expected 173'):
        R.inspect_optimizer_state(state, **dict(kwargs, expected_group_tensors=R.EXPECTED_GROUP_TENSORS))
    with pytest.raises(R.ResumeIncompatible, match='differ from 13'):
        R.inspect_optimizer_state(state, **dict(kwargs, expected_updates=13))


def test_resume_optimizer_keeps_metadata_and_refuses_before_any_mutation(parent):
    from crypto_predictor.asset_set_checkpoint import load_set_checkpoint
    model = P.tiny_double(R.RANK)
    optimizer = R.ResumeCRateAdamW(model, expected_microsteps=12 * SMALL, expected_group_tensors=None)
    assert optimizer.metadata() == C.CRateCheckpointAdamW(P.tiny_double(R.RANK)).metadata()     # reviewed equality holds
    before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    path = Path(parent['output']) / 'ckpt-u0012-e4.pt'
    wrong = R.ResumeCRateAdamW(model, expected_microsteps=12 * SMALL, expected_group_tensors=dict(encoder=1, mean=2, variance=2))
    with pytest.raises(R.ResumeIncompatible, match='tensor counts'):
        load_set_checkpoint(path, model, wrong)                      # _validate_native(saved=True): before p.copy_
    assert all(torch.equal(p, before[n]) for n, p in model.named_parameters() if p.requires_grad)
    fresh = copy.deepcopy(_optimizer_state(parent)); fresh['native']['state'] = {}; fresh['timings']['microsteps'] = 0
    with pytest.raises(R.ResumeIncompatible, match='fresh optimizer'):
        optimizer.load_state_dict(fresh)                             # the reviewed loader would accept this as fresh
    assert not optimizer.state and optimizer.timings['microsteps'] == 0
    payload = load_set_checkpoint(path, model, optimizer)
    assert T._optimizer_steps(optimizer) == [12] and optimizer.load_record['steps'] == [12]
    assert {g['group_name']: g['lr'] for g in optimizer.param_groups} == R.rates()
    assert payload['progress']['updates'] == 12


# ================================================================ the strict resume on the CPU double

def test_resume_continues_the_saved_state_and_equals_an_uninterrupted_run(sets, parent, frozen, tmp_path):
    from scripts import pair_c_resume as SR
    commits = []
    report, output, build = resume(sets, parent, frozen, tmp_path, commit=lambda: commits.append(1))
    assert report['status'] == 'completed' and report['window']['stop_reason'] == 'schedule_complete'
    # no update-0 / update-12 re-evaluation; the parent's dev history continues
    assert [d['update'] for d in report['development']] == [16, 20, 24]
    assert [u['update'] for u in report['updates']] == list(range(13, 25))
    assert [u['origins_sha256'] for u in report['updates']] == frozen['schedule']['continued_origins_sha256']
    assert report['updates'][0]['start_position'] == 12 * SMALL and report['updates'][-1]['end_position'] == 24 * SMALL
    assert files(output) == ['best.json', 'ckpt-u0016-e5.pt', 'ckpt-u0020-e6.pt', 'ckpt-u0024-e7.pt', 'latest.json']
    latest = json.loads((output / 'latest.json').read_text())
    assert latest['updates'] == 24 and latest['dev_events'] == 7 and latest['config_sha256'] == P.digest(frozen['config']['trainer_config'])
    resume_record = report['resume']
    assert resume_record['inspection']['optimizer']['steps'] == [12] and resume_record['rng_restored'] is True
    assert resume_record['lineage'] == [C.WINDOW_ID, R.WINDOW_ID]
    assert [d['update'] for d in resume_record['parent_dev_events']] == [0, 4, 8, 12]
    startup = report['startup_checks']
    assert startup['passed'] and startup['optimizer_steps'] == [12] and startup['masters_equal_model']
    assert startup['sampler']['position'] == 12 * SMALL and startup['next_update']['update'] == 13
    assert max(startup['group_norms']['relative_difference'].values()) <= R.NORM_TOLERANCE
    assert startup['probe']['finite'] and startup['rng'] == resume_record['inspection']['rng']
    progress = torch.load(output / 'ckpt-u0024-e7.pt', map_location='cpu', weights_only=False)['progress']
    lineage = progress['lineage']
    assert [w['window_id'] for w in lineage] == [C.WINDOW_ID, R.WINDOW_ID]
    assert lineage[-1]['limits']['optimizer_description']['learning_rates'] == R.rates()
    assert lineage[-1]['limits']['parent']['sha256'] == parent['expected']['sha256']
    assert lineage[-1]['parent']['latest'] == parent['expected']['pointer_sha256']
    assert progress['bindings']['objective'] == parent['pointer']['bindings']['objective']      # stale text identical
    assert progress['bindings']['sources'] == RESUME_SOURCES and progress['kind'] == R.KIND
    assert [e['update'] for e in progress['dev_events']] == list(R.DEVELOPMENT_UPDATES)
    assert [e['window_id'] for e in progress['update_events']] == [C.WINDOW_ID] * 12 + [R.WINDOW_ID] * 12
    # best-selection continues: strict improvement over the carried u12, earliest on ties
    carried = parent['progress']['best']
    best_point, best_update = carried['score'], carried['update']
    for d in report['development']:
        if d['point'] < best_point:
            best_point, best_update = d['point'], d['update']
    best = json.loads((output / 'best.json').read_text())
    assert best['updates'] == best_update and report['best_state']['update'] == best_update
    if best_update == 12:
        assert best['path'] == str((Path(parent['output']) / 'ckpt-u0012-e4.pt').resolve()) and best.get('carried_from')
    summary = report['summary']
    assert summary['initialization']['point'] == parent['reference']['dev_points'][0]
    assert summary['update_12']['point'] == parent['reference']['dev_points'][12]
    assert [c['label'] for c in summary['checkpoints']] == ['evaluated'] * 3 and summary['latest']['evaluated']
    assert all(set(c['point_by_asset_horizon']) == set(P.PAIR) for c in summary['continued'])
    assert tree_hashes(parent['output']) == parent['hashes']                       # parent never modified
    assert commits
    # the resumed u24 state is bitwise the uninterrupted 24-update state (sampler, moments, steps all continued)
    equal, final = SR.uninterrupted_equality(sets, output, frozen['config']['trainer_config'], tmp_path / 'straight',
                                             sources=RESUME_SOURCES)
    assert equal and final['updates'] == 24


def test_resume_refuses_pointer_bytes_bindings_and_optimizer_mismatches(sets, parent, frozen, tmp_path):
    from crypto_predictor.asset_set_optim import SetGPUAccumulatedCPUAdamW
    cases = dict(
        pointer=dict(expected=dict(parent['expected'], pointer_sha256='0' * 64)),
        checkpoint=dict(expected=dict(parent['expected'], sha256='0' * 64)),
        progress=dict(expected=dict(parent['expected'], progress_sha256='0' * 64)),
        frozen=dict(expected=dict(parent['expected'], frozen_base_sha256='0' * 64)),
        sources=dict(parent_sources={'parent-source': '2' * 64}),
        production=dict(build_optimizer=lambda m: SetGPUAccumulatedCPUAdamW(m)),
        plain=dict(build_optimizer=lambda m: C.CRateCheckpointAdamW(m)),
        counts=dict(build_optimizer=optimizer_factory(expected_group_tensors=dict(encoder=1, mean=2, variance=2))),
        steps=dict(build_optimizer=optimizer_factory(expected_microsteps=12 * SMALL + 1)),
        norms=dict(reference=dict(parent['reference'], parameter_norm_after_update_12=dict(
            parent['reference']['parameter_norm_after_update_12'], mean=1e9))))
    for name, kwargs in cases.items():
        report, output, _ = resume(sets, parent, frozen, tmp_path, name=name, **kwargs)
        assert report['status'] == 'stopped_integrity', (name, report.get('error'))
        assert not any(f.endswith('.pt') for f in files(output)), name                  # nothing trained or committed
        assert 'updates' not in report or report['updates'] == []
    assert tree_hashes(parent['output']) == parent['hashes']
    # the reviewed loader itself refuses the C-rate state for the production A-rate optimizer
    model = P.tiny_double(R.RANK)
    config = C.trainer_config(effective_batch=SMALL, test_only=True)
    binding = T.bindings(sets, config, model, sources=PARENT_SOURCES)
    with pytest.raises(ValueError, match='optimizer state'):
        T.load_resume(Path(parent['output']) / 'latest.json', model, SetGPUAccumulatedCPUAdamW(model), sets=sets,
                      config=config, binding=binding)


def test_carried_best_survives_ties_and_worse_continued_states(sets, parent, frozen, tmp_path, monkeypatch):
    real = T.evaluate_development
    u12 = parent['progress']['best']['score']
    build = optimizer_factory()
    def tie_then_worse(model, sets_, origins, context, **kw):
        result = real(model, sets_, origins, context, **kw)
        steps = T._optimizer_steps(build.holder[-1])
        result['point'] = u12 if steps == [16] else u12 + 1e-3        # tie at 16, worse at 20 and 24
        return result
    monkeypatch.setattr(T, 'evaluate_development', tie_then_worse)
    report, output, _ = resume(sets, parent, frozen, tmp_path, build_optimizer=build)
    assert report['status'] == 'completed'
    assert [d['improved_over_previous_best'] for d in report['development']] == [False, False, False]
    best = json.loads((output / 'best.json').read_text())
    assert best['name'] == 'ckpt-u0012-e4.pt' and best['updates'] == 12 and best['carried_from']
    assert best['path'] == str((Path(parent['output']) / 'ckpt-u0012-e4.pt').resolve())
    assert report['summary']['selection_of_record']['carried_from_parent'] is True
    assert report['summary']['best_continued_derived']['update'] == 16                   # report-only, earliest tie
    assert tree_hashes(parent['output']) == parent['hashes']


def test_an_update_committed_without_its_evaluation_is_labelled_unevaluated(sets, parent, frozen, tmp_path):
    estimates = dict(update_seconds=1., checkpoint_seconds=1., development_origin_seconds=1e6)
    deadline = time.monotonic() + R.sequence_estimate()['total'] + 60.
    report, output, _ = resume(sets, parent, frozen, tmp_path, estimates=estimates, deadline=deadline)
    assert report['status'] == 'stopped_admission'
    assert report['window']['stop_reason'] == 'insufficient_budget_for_development'
    assert files(output) == ['best.json', 'ckpt-u0016-e4.pt', 'latest.json'] and report['development'] == []
    assert report['summary']['checkpoints'] == [dict(report['summary']['checkpoints'][0], label='unevaluated')]
    assert report['summary']['latest']['evaluated'] is False


def test_rng_mismatch_after_reload_is_refused(sets, parent, frozen, tmp_path, monkeypatch):
    real = R.live_rng_digests
    monkeypatch.setattr(R, 'live_rng_digests', lambda: dict(real(), python='0' * 64))
    report, output, _ = resume(sets, parent, frozen, tmp_path)
    assert report['status'] == 'stopped_integrity' and 'RNG' in report['error']
    assert files(output) == []


def test_rebinding_changes_only_config_sources_kind_and_label(sets, parent):
    model = P.tiny_double(R.RANK)
    parent_config = C.trainer_config(effective_batch=SMALL, test_only=True)
    config = R.trainer_config(effective_batch=SMALL, test_only=True)
    parent_binding = T.bindings(sets, parent_config, model, sources=PARENT_SOURCES)
    binding = T.bindings(sets, config, model, sources=RESUME_SOURCES)
    rebound = R.rebind(parent['progress'], parent_binding, binding, config)
    assert rebound['config_sha256'] == P.digest(config) and rebound['kind'] == R.KIND
    changed = {k for k in parent['progress'] if parent['progress'][k] != rebound[k]}
    assert changed == {'config_sha256', 'bindings', 'bindings_sha256', 'kind', 'label'}
    assert {k for k in T.BINDING_KEYS if binding[k] != parent_binding[k]} == {'config', 'sources'}
    forged = copy.deepcopy(binding); forged['objective'] = dict(forged['objective'], effective_batch_sets=SMALL + 1)
    with pytest.raises(R.ResumeIncompatible, match='objective'):
        R.rebind(parent['progress'], parent_binding, forged, config)
    with pytest.raises(R.ResumeIncompatible, match='must differ'):
        R.rebind(parent['progress'], parent_binding, parent_binding, parent_config)


# ================================================================ stops (resume-aware references)

def _update_record(update, point, pre):
    group = dict(finite=True)
    return dict(update=update, origins_sha256='h', fit_objective=dict(total=2 * point, point=point, uncertainty=point),
                clip=dict(mean_shared=dict(pre_clip_norm=pre), variance=dict(pre_clip_norm=1.)),
                rate_groups=dict(encoder=group, mean=group, variance=group), finiteness=dict(all_finite=True))


def test_runaway_rules_use_the_update_12_references():
    ref = R.PARENT_REFERENCE['update_12']
    reference = dict(fit_point=ref['fit_point'], pre_clip_mean_shared=ref['pre_clip_mean_shared'])
    criteria = R.STOP_CRITERIA
    assert criteria['runaway']['fit_point_ratio'] == 2.5 and criteria['runaway']['pre_clip_ratio'] == 3.0
    assert C.evaluate_update(_update_record(13, 2.27, 117.), reference, criteria) is None          # 2.49 x u12
    assert C.evaluate_update(_update_record(14, 2.29, 117.), reference, criteria)[0] == 'stopped_runaway'
    assert C.evaluate_update(_update_record(14, .9, 354.), reference, criteria)[0] == 'stopped_runaway'
    # the C run's own updates 2-12 stay far from the resume thresholds relative to u12
    assert 1.0862438743409175 / ref['fit_point'] < 1.2 and 138.03 / ref['pre_clip_mean_shared'] < 1.2
    u12, zero = R.PARENT_REFERENCE['dev_points'][12], R.PARENT_REFERENCE['zero_return_point']
    assert R.evaluate_dev_resume(dict(update=16, point=2 * u12 - 1e-9), u12, zero) is None
    assert R.evaluate_dev_resume(dict(update=16, point=2 * u12 + 1e-9), u12, zero)[0] == 'stopped_runaway'
    assert 2 * u12 < 2 * R.PARENT_REFERENCE['dev_points'][0]       # stricter than the C-run initialization rule


def test_fit_runaway_stop_keeps_the_parent_and_commits_nothing_new(sets, parent, frozen, tmp_path):
    reference = copy.deepcopy(parent['reference'])
    reference['update_12']['fit_point'] = 1e-9                      # any continued fit point is a runaway
    report, output, _ = resume(sets, parent, frozen, tmp_path, reference=reference)
    assert report['status'] == 'stopped_runaway' and report['window']['durable_updates'] == 12
    assert files(output) == ['best.json']                                       # only the carried best pointer
    assert [u['update'] for u in report['updates']] == [13]
    assert tree_hashes(parent['output']) == parent['hashes']


# ================================================================ memory admission

def test_memory_admission_is_blocked_on_the_measured_basis_without_rounding():
    assert R.MEMORY['verdict'] == 'BLOCKED'
    rebased = R.admission_arithmetic(R.C_RUN_PEAK_BYTES)
    assert rebased['peak_mib'] == 10593.0 and rebased['required_mib'] == 11105.0 and rebased['headroom_mib'] == 507.0
    assert rebased['margin_mib'] == -5.0 and rebased['admitted'] is False
    preflight = R.admission_arithmetic(R.PREFLIGHT_PEAK_BYTES)
    assert preflight['peak_mib'] == 10231.0 and preflight['admitted'] is True        # superseded basis
    limit = R.CAP_BYTES - R.SPARE_BYTES
    assert R.admission_arithmetic(limit)['admitted'] and not R.admission_arithmetic(limit + 1)['admitted']
    assert limit == 10588 * 1024 ** 2
    assert all(r['effect'] != 'credited' for r in R.MEMORY['reductions'])


def _samples(values, start=0.):
    return [dict(sequence=i + 1, received_monotonic=start + .1 * i, total_bytes=12_000 * 1024 ** 2,
                 free_bytes=12_000 * 1024 ** 2 - v, used_bytes=v) for i, v in enumerate(values)]


def test_memory_admission_scans_only_post_load_samples():
    mib = 1024 ** 2
    samples = _samples([11_000 * mib, 10_000 * mib, 10_500 * mib], start=0.)
    admission = R.MemoryAdmission(lambda: samples, since=.05)
    record = admission.evaluate('A0')
    assert record['admitted'] and record['peak_mib'] == 10_500 and record['peak_sample']['sequence'] == 3
    samples.append(dict(_samples([10_589 * mib], start=.3)[0], sequence=4))
    assert not admission.evaluate('A1')['admitted'] and admission.breaches[-1]['label'] == 'A1'


def test_in_window_memory_rule_stops_at_the_next_boundary_after_the_dev_commit(sets, parent, frozen, tmp_path):
    mib = 1024 ** 2
    state = dict(breach=False)
    class Probe(R.MemoryAdmission):
        def _scan(self):
            self.peak = (10_600 if state['breach'] else 10_400) * mib
            self.peak_sample = None
    build = optimizer_factory()
    def check():
        if build.holder and T._optimizer_steps(build.holder[-1]) == [16]:
            state['breach'] = True                                  # breach observed during update 16
    report, output, _ = resume(sets, parent, frozen, tmp_path, build_optimizer=build, check=check,
                               memory=Probe(lambda: [], 0.))
    assert report['status'] == 'stopped_admission' and 'memory admission' in report['stop']['reason']
    labels = [r['label'] for r in report['memory_admission']]
    assert labels[0] == 'A0 before update 13' and report['memory_admission'][0]['admitted']
    # the pending dev-16 evaluation was not cut: evaluated and committed, then the stop at the next boundary
    assert [d['update'] for d in report['development']] == [16]
    assert files(output) == ['best.json', 'ckpt-u0016-e5.pt', 'latest.json']
    assert report['stop']['committed_updates'] == 16
    assert report['summary']['checkpoints'][-1]['label'] == 'evaluated'


def test_memory_admission_before_update_13(sets, parent, frozen, tmp_path):
    class Breach(R.MemoryAdmission):
        def _scan(self):
            self.peak, self.peak_sample = R.C_RUN_PEAK_BYTES, None    # the C-run peak itself does not qualify
    report, output, _ = resume(sets, parent, frozen, tmp_path, memory=Breach(lambda: [], 0.))
    assert report['status'] == 'stopped_admission' and report['memory_admission'][0]['margin_mib'] == -5.0
    assert files(output) == ['best.json'] and report.get('updates') == []


# ================================================================ guard consumption and the release stall

class FakeSampler:
    """External publisher modelled lazily: one sample per 0.1 s tick, consumed when someone drains."""

    def __init__(self, start, tick=.1):
        self.start, self.tick, self._samples, self.errors, self.next = start, tick, [], [], 0

    @property
    def samples(self):
        now = time.monotonic()
        while self.start + self.tick * self.next <= now:
            received = self.start + self.tick * self.next
            self._samples.append(dict(sequence=self.next + 1, requested_monotonic=received - .01, query_seconds=.01,
                                      received_monotonic=received, monotonic=received,
                                      publication_started_monotonic=received, consumer_observed_monotonic=now,
                                      total_bytes=12_000 * 1024 ** 2, free_bytes=4_000 * 1024 ** 2,
                                      used_bytes=8_000 * 1024 ** 2))
            self.next += 1
        return self._samples


def test_consumption_lag_guard_fails_closed_and_is_sticky():
    start = time.monotonic() - 1.
    sampler = FakeSampler(start)
    guard = R.ConsumptionLagGuard(sampler, maximum_mib=11100, max_age=3.)
    guard.check()                                                   # 10 samples consumed ~0-1 s late: allowed
    assert 0 < guard.max_consumption_lag <= 1.05
    late = FakeSampler(time.monotonic() - 3.5)
    guard = R.ConsumptionLagGuard(late, maximum_mib=11100, max_age=3.)
    with pytest.raises(MemoryLimit, match='consumption lag'):
        guard.check()
    with pytest.raises(MemoryLimit, match='consumption lag'):
        guard.check()                                               # sticky
    assert C.classify(MemoryLimit('guard consumption lag 3.2 s')) == 'stopped_guard'
    summary = guard.summary()
    assert summary['consumption_lag']['bound_seconds'] == 3. and summary['consumption_lag']['max_seconds'] > 3.


def _cyclic_garbage(n):
    junk = []
    for _ in range(n):
        a = []; b = [a]; a.append(b); junk.append(a)
    return junk


def test_full_gc_collect_starves_the_polling_thread_and_the_lag_guard_detects_it():
    """The mechanism localized from the C-run evidence: a GIL-holding gc.collect starves the 0.1 s watchdog-style
    poller for its whole duration (no in-process drain), and only the next check can detect it."""
    stamps, stop = [], threading.Event()
    def poll():
        while not stop.wait(.005):
            stamps.append(time.monotonic())
    enabled = gc.isenabled(); gc.disable()
    try:
        junk = _cyclic_garbage(600_000)
        thread = threading.Thread(target=poll); thread.start(); time.sleep(.05)
        junk = None
        started = time.monotonic(); gc.collect(); duration = time.monotonic() - started
        time.sleep(.05); stop.set(); thread.join()
    finally:
        if enabled:
            gc.enable()
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    assert duration > .05 and max(gaps) >= .8 * duration
    sampler = FakeSampler(time.monotonic(), tick=.005)
    guard = R.ConsumptionLagGuard(sampler, maximum_mib=11100, max_age=.05)
    time.sleep(.01); guard.check()
    record = R.guarded_release([('gc_collect', lambda: (gc.collect(), time.sleep(.3)))], check=lambda: None)
    assert record['gc_collect_seconds'] >= .3 and record['longest_step'] == 'gc_collect_seconds'
    with pytest.raises(MemoryLimit, match='consumption lag'):
        guard.check()


def test_guarded_release_checks_around_every_step():
    calls = []
    record = R.guarded_release([('a', lambda: calls.append('a')), ('b', lambda: calls.append('b'))],
                               check=lambda: calls.append('check'))
    assert calls == ['check', 'a', 'check', 'b', 'check'] and set(record) == {'a_seconds', 'b_seconds', 'longest_step'}


# ================================================================ window, estimates and watchdog

def test_window_reuses_the_reviewed_caps_and_watchdog(tmp_path):
    assert R.POSTLOAD_SECONDS == C.POSTLOAD_SECONDS == 2400. and R.OVERALL_SECONDS == C.OVERALL_SECONDS == 3000.
    s = R.schedule(1000.)
    assert s['window'] == 'pair_c_resume_window_v1' and R.validate_schedule(copy.deepcopy(s)) == s
    assert {k: v for k, v in s.items() if k != 'window'} == {k: v for k, v in C.schedule(1000.).items() if k != 'window'}
    with pytest.raises(ValueError, match='resume window'):
        R.validate_schedule(C.schedule(1000.))
    table = R.runtime_table()
    assert table['postload_needed_before_watchdog'] < R.POSTLOAD_SECONDS and table['postload_margin'] > 300
    assert table['overall_worst_within_caps'] < R.OVERALL_SECONDS
    assert math.isclose(R.MEASURED['update']['value'] * 12, 1097.55) and math.isclose(R.MEASURED['development']['value'] * 4, 486.23)
    assert 'A-rate' in R.MEASURED['reload']['source'] and 'UNMEASURED' in R.MEASURED['reload']['source']
    assert R.full_estimate() < R.OVERALL_SECONDS - table['raw']['pre_lock_and_host_overhead'] - 81.6
    assert R.DISK_REQUIRED_BYTES == 2 * 4 * 1272328371
    Watchdog = C.window_watchdog_class()
    dog = Watchdog(tmp_path, R.POSTLOAD_SECONDS, CT._Guard())
    assert dog.seconds == 2400. and dog.window_record['class_'] == 'pair_c_run.WindowGuardedWatchdog'


def test_whole_continuation_admission_refuses_before_construction(sets, parent, frozen, tmp_path):
    build = optimizer_factory()
    report, output, _ = resume(sets, parent, frozen, tmp_path, build_optimizer=build, deadline=time.monotonic() + 60.)
    assert report['status'] == 'stopped_admission' and not report['admission']['admitted']
    assert build.holder == [] and files(output) == []


# ================================================================ launcher

def test_launcher_protects_the_parent_and_requires_an_explicit_memory_decision(tmp_path, monkeypatch):
    from scripts import pair_c_resume as SR
    assert 'runs/pair-c-run' in SR.PROTECTED_RUN_DIRS and SR.binding_set()['parent_output'] == 'runs/pair-c-run/actual-run'
    for protected in ('runs/pair-c-run/actual-run/latest.json', 'runs/pair-c-run/frozen-plan.json',
                      'runs/pair-trainer-v1/x.pt'):
        with pytest.raises(ValueError, match='preserved evidence'):
            SR._output_path(SR.ROOT / protected, tmp_path / 'out', may_exist=True)
    assert SR.CODE_TASK_ID in SR.BYTE_BOUND_APPROVALS and 'pair-c-run-code-r2' in SR.BYTE_BOUND_APPROVALS
    dry = dict(frozen_schedule_origins_sha256=['h'] * 24)
    frozen = dict(sha256='f' * 64, content_sha256='c' * 64)
    with pytest.raises(ValueError, match='memory-admission mode'):
        SR.expected_authorization('d' * 64, dry, 'q' * 64, frozen, None)
    for mode, message in (('blocked', 'BLOCKED'), ('in_window_measured_v1', None)):
        auth = dict(SR.expected_authorization('d' * 64, dry, 'q' * 64, frozen, mode), operator_agent_id=OPERATOR_ID)
        assert auth['memory_admission']['launch_verdict'] == 'BLOCKED' and auth['fresh_start'] is False
        assert auth['resume_from_update'] == 12 and auth['development_updates'] == [16, 20, 24]
        monkeypatch.setattr(SR, '_load_run', lambda path, auth=auth: copy.deepcopy(auth))
        if message:
            with pytest.raises(ValueError, match=message):
                SR.verify_authorization('d' * 64, dry, 'q' * 64, frozen)
        else:
            assert SR.verify_authorization('d' * 64, dry, 'q' * 64, frozen)['memory_admission']['mode'] == mode
    forged = dict(auth, post_load_seconds=3600.)
    monkeypatch.setattr(SR, '_load_run', lambda path: copy.deepcopy(forged))
    with pytest.raises(ValueError, match='authorization differs: post_load_seconds'):
        SR.verify_authorization('d' * 64, dry, 'q' * 64, frozen)


def test_outcome_reading_is_the_reviewed_rule(tmp_path):
    from scripts import pair_c_resume as SR
    out = tmp_path / 'o'; out.mkdir()
    (out / 'guard-failure.json').write_text('{}')
    assert SR.outcome_of_record(out) == 'stopped_guard'


# ================================================================ bounded real evidence (read-only; skip when absent)

def _parent_root():
    root = CT.main_root()
    if not (root / R.PARENT_OUTPUT / 'latest.json').is_file():
        pytest.skip('parent C-run evidence not present')
    return root


def test_recorded_parent_constants_equal_the_parent_records():
    from scripts import pair_c_resume as SR
    root = _parent_root()
    record = SR.verify_parent(root, inspect=False)                # small records by sha256; no checkpoint hashing
    assert record['references_equal'] and len(record['schedule_origins_sha256']) == 12
    assert record['memory']['sampled_peak_conservative_bytes'] == R.C_RUN_PEAK_BYTES
    assert (root / R.PARENT_OUTPUT / 'ckpt-u0012-e4.pt').stat().st_size == R.PARENT['checkpoint']['bytes']


def test_real_u12_checkpoint_holds_the_c_rate_groups_moments_and_rng():
    """Memory-mapped read of the ACTUAL saved state (structure only; the launcher binds its sha256)."""
    root = _parent_root()
    payload = torch.load(root / R.PARENT_OUTPUT / 'ckpt-u0012-e4.pt', map_location='cpu', weights_only=False, mmap=True)
    record = R.inspect_optimizer_state(payload['optimizer'], expected_updates=12, expected_microsteps=12 * 256)
    assert [(g['group'], g['learning_rate'], g['tensors']) for g in record['groups']] == [
        ('encoder', 3e-06, 173), ('mean', 3e-06, 2), ('variance', 1.0000000000000002e-06, 2)]
    assert record['moments'] == 177 and record['steps'] == [12] and record['microsteps'] == 3072
    assert P.digest(payload['progress']) == R.PARENT['progress_sha256']
    assert payload['frozen_base_sha256'] == R.PARENT['frozen_base_sha256']
    progress = payload['progress']
    assert progress['sampler'] == R.PARENT['sampler'] and progress['best'] == R.PARENT['best']
    assert progress['pending_dev'] is False and [e['update'] for e in progress['dev_events']] == [0, 4, 8, 12]
    assert R.parent_reference_from_records(json.loads((root / R.PARENT_OUTPUT / 'manifest.json').read_text()),
                                           progress) == R.PARENT_REFERENCE
    digests = R.rng_digests(payload['rng'])
    assert digests['cuda'] is not None and len(digests['cuda']) == 1           # CUDA RNG saved: one device
    # the stale text the reviewed loader compares, and the true rates beside it
    meta = payload['optimizer']['memory_backend']
    assert meta['preset']['learning_rates'] == ADAMW_PRESET['learning_rates'] and meta['learning_rates'] == R.rates()
    assert progress['bindings']['objective']['optimizer'] == T.OPTIMIZER
    del payload


def test_real_schedule_continues_the_saved_permutation():
    real = CT.real_sets()
    root = _parent_root()
    frozen = json.loads((root / R.PARENT['frozen_plan']['path']).read_text())
    schedule = R.build_schedule(real, R.run_config(), parent_origins=frozen['content']['schedule']['origins_sha256'])
    assert schedule['fit_order_sha256'] == R.PARENT['sampler']['order_sha256'] and schedule['start_position'] == 3072
    assert [u['start_position'] for u in schedule['updates']] == list(range(3072, 6144, 256))
    assert len(schedule['continued_origins_sha256']) == 12 and schedule['distinct_origins'] == 24 * 256
    assert schedule['dev']['origins'] == 2205 and schedule['dev']['valid_cells'] == 12858
    assert schedule['dev']['origins_sha256'] == C.ZERO_RETURN_DEV['origins_sha256']
