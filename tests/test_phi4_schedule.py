"""CPU-only invariants for committed updates and bounded profiling guards."""
import copy
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from crypto_predictor import phi4_schedule as schedule
from crypto_predictor.mean_variance import MeanVarianceHead


class Tiny(nn.Module):
    output_mode = 'mean_variance'
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(2, 4)
        self.head = MeanVarianceHead(4)
        self.dropout = nn.Dropout(.2)

    def forward(self, features, missingness, asset_valid=None):
        hidden = self.dropout(self.encoder(features[:, :, 0, :]))
        # Exercise all saved global RNGs, without altering target/data policy.
        hidden = hidden * (.9 + .1 * random.random() + .1 * np.random.random())
        return self.head(hidden)


@pytest.fixture
def inputs():
    torch.set_num_threads(1); torch.manual_seed(19)
    model = Tiny()
    data = dict(features=torch.randn(10, 1, 1, 2), missingness=torch.zeros(10, 1, 1, 2, dtype=torch.bool),
                targets=torch.randn(10, 1, 3), origin_valid=torch.ones(10, 1, dtype=torch.bool),
                scales=np.ones(3), means=np.zeros((1, 1, 2)), std=np.ones((1, 1, 2)),
                data_version='cpu-test', metadata={}, times=np.arange(10), timestamps=np.arange(10),
                partitions={name: dict(indices=np.array(rows), valid=torch.ones(10, 1, 3, dtype=torch.bool))
                            for name, rows in [('fit', range(8)), ('dev', range(8, 10))]})
    return model, data


def record(data):
    return schedule.provenance(data, 'tiny-cpu')


def plan(**kwargs):
    return schedule.Plan(**dict(dict(effective_batch=2, microbatch=1, update_budget=5, dev_every_updates=2), **kwargs))


def dev(model, data, deadline):
    assert set(data['partitions']) == {'fit', 'dev'}
    return dict(point=float(sum(p.square().sum() for p in model.parameters()).detach()), total=1., uncertainty=1.)


def equal_nested(left, right):
    if torch.is_tensor(left):
        assert torch.equal(left, right)
    elif isinstance(left, np.ndarray):
        assert np.array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left: equal_nested(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right): equal_nested(a, b)
    else:
        assert left == right


class Clock:
    def __init__(self): self.value = 0.
    def __call__(self): return self.value


def test_mid_accumulation_resume_matches_uninterrupted(inputs, tmp_path):
    model, data = inputs; initial = copy.deepcopy(model)
    cfg = plan(); provenance = record(data)
    continuous = schedule.run_updates(model, data, cfg, provenance, tmp_path / 'continuous', evaluator=dev)
    model = initial; clock = Clock(); deadline = schedule.Deadline(3., clock)
    seen = []
    def micro(m, d, rows, opt, count):
        seen.extend(rows.tolist())
        schedule._micro(m, d, rows, 'cpu', False, cfg, count, {'phase_seconds': {}}, clock)
        clock.value += 1
    partial = schedule.run_updates(model, data, cfg, provenance, tmp_path / 'partial', evaluator=dev,
                                   deadline=deadline, clock=clock, microstep=micro)
    assert partial['status'] == 'incomplete_time_cap'
    assert partial['state']['updates'] == 1
    assert partial['state']['microsteps'] == 2
    assert partial['state']['examples'] == 2
    assert len(seen) == 3
    assert all(p.grad is None for p in model.parameters())
    reloaded = Tiny()
    resumed = schedule.run_updates(reloaded, data, cfg, provenance, tmp_path / 'partial', evaluator=dev,
                                    resume=tmp_path / 'partial/latest.pt')
    for name in ('model', 'optimizer', 'rng', 'identity'): equal_nested(continuous['checkpoint'][name], resumed['checkpoint'][name])
    for name in ('permutation', 'offset', 'epoch', 'updates', 'microsteps', 'examples', 'dev_events', 'best_score', 'stale'):
        equal_nested(continuous['state'][name], resumed['state'][name])
    assert resumed['state']['epoch'] == 1  # Crossed an epoch with preserved permutation.


def test_pending_dev_replays_before_fit_and_selects_only_dev(inputs, tmp_path):
    model, data = inputs; cfg = plan(update_budget=2, dev_every_updates=1)
    class Forbidden:
        def __getitem__(self, key): raise AssertionError('Evaluation partition accessed')
    data['partitions']['calibration'] = Forbidden(); data['partitions']['validation'] = Forbidden(); data['partitions']['holdout'] = Forbidden()
    def timeout(*args): raise schedule.BudgetExpired()
    result = schedule.run_updates(model, data, cfg, record(data), tmp_path, evaluator=timeout)
    assert result['state']['updates'] == 1 and result['state']['pending_dev']
    assert not (tmp_path / 'best.pt').exists()
    events = []
    def evaluate(model, data, deadline):
        events.append('dev'); assert len(data['partitions']['dev']['indices']) == 2
        return dict(point=1., total=1., uncertainty=0.)
    def micro(m, d, rows, opt, count):
        assert events  # first resumed action was pending dev
        events.append('fit')
        schedule._micro(m, d, rows, 'cpu', False, cfg, count, {'phase_seconds': {}}, schedule.time.monotonic)
    result = schedule.run_updates(model, data, cfg, record(data), tmp_path, evaluator=evaluate,
                                 microstep=micro, resume=tmp_path / 'latest.pt')
    assert events[0] == 'dev'
    best = torch.load(tmp_path / 'best.pt', weights_only=False)
    assert best['selected'] and best['dev_score'] == 1.
    assert best['state']['best_update'] == 1
    assert [event['update'] for event in result['state']['dev_events']] == [1, 2]
    assert result['state']['epoch'] == 0  # selection happened before completing first epoch


@pytest.mark.parametrize('change', ['plan', 'data', 'source', 'selection', 'scheduler'])
def test_rejects_incompatible_resume(inputs, tmp_path, change):
    model, data = inputs; cfg = plan(update_budget=1); provenance = record(data)
    schedule.run_updates(model, data, cfg, provenance, tmp_path, evaluator=dev)
    kwargs = {}
    if change == 'plan': cfg = plan(update_budget=2)
    if change == 'data':
        data['features'][0, 0, 0, 0] += 1; provenance = record(data)
    if change == 'source': provenance = copy.deepcopy(provenance); provenance['source_sha256']['phi4_schedule.py'] = 'changed'
    if change == 'selection': kwargs['selection'] = False
    if change == 'scheduler':
        payload = torch.load(tmp_path / 'latest.pt', weights_only=False); payload['scheduler'] = {}
        torch.save(payload, tmp_path / 'latest.pt')
    with pytest.raises(ValueError, match='Incompatible'):
        schedule.run_updates(model, data, cfg, provenance, tmp_path, resume=tmp_path / 'latest.pt', **kwargs)


def test_atomic_failure_preserves_latest(tmp_path, monkeypatch):
    path = tmp_path / 'latest.pt'; schedule.atomic_save({'valid': 1}, path)
    original = path.read_bytes()
    def fail(*args): raise OSError('Injected replace failure')
    monkeypatch.setattr(schedule.os, 'replace', fail)
    with pytest.raises(OSError): schedule.atomic_save({'valid': 2}, path)
    assert path.read_bytes() == original
    assert torch.load(path, weights_only=False) == {'valid': 1}
    assert not list(tmp_path.glob('*.tmp'))


def test_serialization_failure_preserves_latest(tmp_path, monkeypatch):
    path = tmp_path / 'latest.pt'; schedule.atomic_save({'valid': 1}, path)
    original = path.read_bytes()
    def fail(*args): raise OSError('Injected save failure')
    monkeypatch.setattr(schedule.torch, 'save', fail)
    with pytest.raises(OSError): schedule.atomic_save({'valid': 2}, path)
    assert path.read_bytes() == original and not list(tmp_path.glob('*.tmp'))


def test_no_dev_score_for_unevaluated_latest(inputs, tmp_path):
    model, data = inputs
    result = schedule.run_updates(model, data, plan(update_budget=1), record(data), tmp_path, evaluator=dev)
    assert result['state']['best_score'] is None
    assert result['checkpoint']['dev_score'] is None and not result['checkpoint']['selected']
    assert not (tmp_path / 'best.pt').exists()


@pytest.mark.parametrize('partition', ['calibration', 'validation', 'holdout'])
def test_selection_partition_is_immutable(partition):
    with pytest.raises(ValueError, match='development'): plan(dev_partition=partition)


def test_cpu_rng_never_initializes_cuda(inputs, tmp_path, monkeypatch):
    def forbidden(*args, **kwargs): raise AssertionError('CUDA touched by CPU test')
    monkeypatch.setattr(torch.cuda, 'get_rng_state_all', forbidden)
    monkeypatch.setattr(torch.cuda, 'synchronize', forbidden)
    model, data = inputs
    schedule.run_updates(model, data, plan(update_budget=1), record(data), tmp_path)


def test_headroom_uses_total_device_free_and_conservative_bound():
    gib = 1024**3
    assert not schedule.micro2_admission(dict(minimum_free_bytes=gib, query_errors=[]), gib, gib)['admitted']
    assert schedule.micro2_admission(dict(minimum_free_bytes=4*gib, query_errors=[]), gib, gib + gib//2)['admitted']
    assert not schedule.micro2_admission(dict(minimum_free_bytes=None), gib, gib)['admitted']
    assert not schedule.micro2_admission(dict(minimum_free_bytes=10*gib, query_errors=['error']), gib, gib)['admitted']


def test_total_device_sampling_and_strict_deadline_without_cuda():
    clock = Clock(); sampler = schedule.DeviceSamples(lambda: (20, 100), interval=.25, clock=clock)
    sampler.sample(); sampler.query = lambda: (10, 100); sampler.sample()
    summary = sampler.summary()
    assert summary['sampled_peak_total_used_bytes'] == 90 and summary['minimum_free_bytes'] == 10
    assert summary['sampling_interval_seconds'] == .25
    deadline = schedule.Deadline(300, clock)
    clock.value = 240; deadline.check(); assert deadline.remaining() == 60
    clock.value = 300
    with pytest.raises(schedule.BudgetExpired): deadline.check()


def test_cli_exposes_only_profile():
    with pytest.raises(SystemExit) as error:
        schedule.main()  # pytest arguments cannot select a longer fit command
    assert error.value.code == 2


def test_watchdog_forces_process_exit_at_total_cap(tmp_path, monkeypatch):
    clock = Clock(); deadline = schedule.Deadline(300, clock)
    waits = []
    class Done:
        def wait(self, timeout): waits.append(timeout); return False
    exits = []
    monkeypatch.setattr(schedule.os, '_exit', lambda code: exits.append(code))
    schedule._watchdog(deadline, tmp_path, Done())
    assert waits == [300] and exits == [124]
    assert 'hard_profile_cap' in (tmp_path / 'hard-cap.json').read_text()


def test_resume_of_early_stopped_checkpoint_performs_no_more_fit(inputs, tmp_path):
    model, data = inputs; cfg = plan(update_budget=5, dev_every_updates=1, patience=1)
    evaluate = lambda *args: dict(point=1., total=1., uncertainty=0.)
    stopped = schedule.run_updates(model, data, cfg, record(data), tmp_path, evaluator=evaluate)
    assert stopped['status'] == 'early_stopped' and stopped['state']['updates'] == 2
    def forbidden(*args): raise AssertionError('Early-stopped fit resumed unexpectedly')
    resumed = schedule.run_updates(model, data, cfg, record(data), tmp_path, evaluator=evaluate,
                                    microstep=forbidden, resume=tmp_path / 'latest.pt')
    assert resumed['status'] == 'early_stopped' and resumed['state']['updates'] == 2
    equal_nested(stopped['checkpoint']['model'], resumed['checkpoint']['model'])


def test_profile_fake_cuda_loads_once_restores_cases_and_records_only_fit(inputs, tmp_path, monkeypatch):
    from scripts import gpu_probe
    from crypto_predictor import systems
    model, original_data = inputs
    model.backbone = nn.Linear(2, 2)
    for p in model.backbone.parameters(): p.requires_grad_(False)
    data = copy.deepcopy(original_data)
    n = 13121
    for key in ('features', 'missingness', 'targets', 'origin_valid'):
        data[key] = data[key][:1].expand((n,) + data[key].shape[1:]).clone()
    data['times'] = np.arange(n); data['timestamps'] = np.arange(n)
    data['partitions'] = {name: dict(indices=np.array(rows), valid=torch.ones(n, 1, 3, dtype=torch.bool))
                          for name, rows in [('fit', range(13119)), ('dev', range(13119, n))]}
    loads = []; approvals = []; starts = []
    monkeypatch.setattr(gpu_probe, 'require_launcher_lock', lambda: 'fake-lock')
    monkeypatch.setattr(systems, 'project_root', lambda: tmp_path)
    monkeypatch.setattr(schedule.legacy, 'load_verified', lambda *args: (type('Arrays', (), {'data_version': 'cpu-test'})(), {}))
    monkeypatch.setattr(schedule.legacy, 'prepare_data', lambda arrays: data)
    def approval(*args, **kwargs): approvals.append(kwargs['router_config']); return {'independently_approved': True}
    monkeypatch.setattr(schedule.legacy, 'require_data_approval', approval)
    def loader(*args): loads.append(1); return model
    monkeypatch.setattr(schedule.legacy, 'load_phi4', loader)
    monkeypatch.setattr(model, 'to', lambda device: model)
    monkeypatch.setattr(schedule, '_watchdog', lambda *args: None)
    for method in ('synchronize', 'reset_peak_memory_stats', 'manual_seed_all'):
        monkeypatch.setattr(torch.cuda, method, lambda *args: None)
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda device: (10*1024**3, 12*1024**3))
    monkeypatch.setattr(torch.cuda, 'memory_allocated', lambda device: 1024**3)
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda device: 1024**3 + 128*1024**2)
    monkeypatch.setattr(torch.cuda, 'max_memory_reserved', lambda device: 2*1024**3)
    rng = schedule._rng; restore_rng = schedule._restore_rng
    monkeypatch.setattr(schedule, '_rng', lambda device: rng('cpu'))
    monkeypatch.setattr(schedule, '_restore_rng', lambda value, device: restore_rng(value, 'cpu'))
    monkeypatch.setattr(schedule.legacy, '_forward', lambda *args: None)
    def micro(m, d, rows, device, phi4, plan, count, state, clock):
        state['phase_seconds']['forward'] = state['phase_seconds'].get('forward', 0.) + .1
        state['phase_seconds']['backward'] = state['phase_seconds'].get('backward', 0.) + .1
        for p in m.parameters():
            if p.requires_grad: p.grad = torch.ones_like(p)
        random.random(); np.random.random(); torch.rand(1)
    monkeypatch.setattr(schedule, '_micro', micro)
    def updates(m, d, plan, provenance, output, **kwargs):
        starts.append(dict(model=schedule.custom_state(m, True), rng=rng('cpu')))
        kwargs['microstep'](m, d, np.array([0, 1]), None, 6)
        with torch.no_grad():
            for p in m.parameters():
                if p.requires_grad: p.add_(.001)
        Path(output).mkdir(); (Path(output) / 'latest.pt').write_bytes(b'profile scratch')
        return dict(status='completed', state=dict(updates=2, examples=128, microsteps=128//plan.microbatch,
                    first_gradients={'encoder.weight': 1.}, phase_seconds={'optimizer': .01, 'checkpoint': .01, 'capture': .01}))
    monkeypatch.setattr(schedule, 'run_updates', updates)
    result = schedule.profile('fake-cache', tmp_path / 'profile', 'fake-baselines', 'fake-weights')
    assert result['status'] == 'completed' and len(loads) == 1
    assert approvals == [tmp_path / 'runs/ltc-first-real/scoped-config.json']
    assert [case['microbatch'] for case in result['cases']] == [1, 2]
    equal_nested(starts[0], starts[1])
    assert result['eval_proxy']['partition'] == 'fit'
    assert result['frozen_fingerprint_before'] == result['frozen_fingerprint_after']
    assert not list((tmp_path / 'profile').glob('profile-scratch*'))
    assert (tmp_path / 'profile/summary.json').exists()
