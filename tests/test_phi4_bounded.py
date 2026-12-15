"""Focused CPU/mock checks for the newly approved fixed wrapper only."""
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from crypto_predictor import phi4_bounded as bounded
from crypto_predictor import phi4_schedule as engine
from crypto_predictor.mean_variance import MeanVarianceHead


class Tiny(nn.Module):
    output_mode = 'mean_variance'
    def __init__(self):
        super().__init__(); self.encoder = nn.Linear(2, 4); self.head = MeanVarianceHead(4)
        self.dropout = nn.Dropout(.2)
    def forward(self, features, missingness, asset_valid=None):
        hidden = self.dropout(self.encoder(features[:, :, 0, :]))
        return self.head(hidden * (.9 + .1 * random.random() + .1 * np.random.random()))


@pytest.fixture
def tiny():
    torch.set_num_threads(1); torch.manual_seed(19)
    model = Tiny(); n = 9
    data = dict(features=torch.randn(n, 1, 1, 2), missingness=torch.zeros(n, 1, 1, 2, dtype=torch.bool),
                targets=torch.randn(n, 1, 3), origin_valid=torch.ones(n, 1, dtype=torch.bool),
                scales=np.ones(3), data_version='test',
                partitions={name: dict(indices=np.array(rows), valid=torch.ones(n, 1, 3, dtype=torch.bool))
                            for name, rows in [('fit', range(5)), ('dev', range(5, 7)), ('calibration', [7]), ('validation', [8])]})
    data['partitions']['fit']['valid'][4, 0, 2] = False
    return model, data


def capture(model, optimizer):
    return dict(model=engine.custom_state(model, False), optimizer=engine._cpu(optimizer.state_dict()), rng=engine._rng('cpu'),
                modes=[m.training for m in model.modules()])


def test_shadow_restores_live_model_adam_rng_modes_and_sampler(tiny, tmp_path):
    model, data = tiny; plan = engine.Plan(effective_batch=2, microbatch=1, update_budget=1, dev_every_updates=2)
    box = {}
    def micro(m, d, rows, opt, count):
        box['opt'] = opt
        engine._micro(m, d, rows, 'cpu', False, plan, count, {'phase_seconds': {}}, engine.time.monotonic)
    result = engine.run_updates(model, data, plan, {}, tmp_path, microstep=micro)
    model.eval(); model.dropout.train()  # Exercise exact per-module mode restoration.
    before = capture(model, box['opt']); checkpoint_before = (tmp_path / 'latest.pt').read_bytes()
    probe = bounded.shadow_resume(model, box['opt'], data, plan, tmp_path / 'latest.pt', engine.Deadline(30), device='cpu', phi4=False)
    assert probe['status'] == 'passed' and not probe['actual_cuda'] and probe['shadow_updates'] == 2
    assert bounded._nested_close(before, capture(model, box['opt']), 0.)
    assert checkpoint_before == (tmp_path / 'latest.pt').read_bytes()
    assert result['state']['updates'] == 1 and result['state']['examples'] == 2


def test_shadow_failure_also_restores_live_state(tiny, tmp_path, monkeypatch):
    model, data = tiny; plan = engine.Plan(effective_batch=2, microbatch=1, update_budget=1, dev_every_updates=2)
    box = {}
    def micro(m, d, rows, opt, count):
        box['opt'] = opt
        engine._micro(m, d, rows, 'cpu', False, plan, count, {'phase_seconds': {}}, engine.time.monotonic)
    engine.run_updates(model, data, plan, {}, tmp_path, microstep=micro)
    before = capture(model, box['opt']); original = engine._micro
    def fail(*args, **kwargs):
        original(*args, **kwargs); raise RuntimeError('injected failure')
    monkeypatch.setattr(engine, '_micro', fail)
    with pytest.raises(RuntimeError, match='injected'):
        bounded.shadow_resume(model, box['opt'], data, plan, tmp_path / 'latest.pt', engine.Deadline(30), device='cpu', phi4=False)
    assert bounded._nested_close(before, capture(model, box['opt']), 0.)


def test_partial_window_uses_actual_valid_targets(tiny, tmp_path):
    model, data = tiny
    plan = engine.Plan(effective_batch=4, microbatch=2, update_budget=2, dev_every_updates=3)
    windows = []
    def micro(m, d, rows, opt, count):
        windows.append((len(rows), count))
        engine._micro(m, d, rows, 'cpu', False, plan, count, {'phase_seconds': {}}, engine.time.monotonic)
    result = engine.run_updates(model, data, plan, {}, tmp_path, microstep=micro)
    assert result['state']['examples'] == 5 and result['state']['microsteps'] == 3
    permutation = result['state']['permutation']
    assert windows[-1] == (1, int(data['partitions']['fit']['valid'][permutation[-1:]].sum()))
    assert windows[0][1] == int(data['partitions']['fit']['valid'][permutation[:4]].sum())


def test_predict_checks_each_chunk_and_returns_no_partial_result(tiny, monkeypatch):
    model, data = tiny; forwards = []
    class Deadline:
        checks = 0
        def check(self):
            self.checks += 1
            if self.checks == 3: raise engine.BudgetExpired('cap')
    original = engine.legacy._forward
    def forward(*args): forwards.append(1); return original(*args)
    monkeypatch.setattr(engine.legacy, '_forward', forward)
    # CPU non-Phi4 batches normally contain 512 rows: force 513 inputs to exercise the boundary.
    for k in ('features', 'missingness', 'targets', 'origin_valid'): data[k] = data[k][:1].expand((513,) + data[k].shape[1:])
    with pytest.raises(engine.BudgetExpired): bounded.predict(model, data, np.arange(513), Deadline(), device='cpu', phi4=False)
    assert len(forwards) == 1


@pytest.mark.parametrize('mutation', ['not_selected', 'nonfinite', 'no_dev', 'wrong_identity'])
def test_scoring_requires_finite_completed_dev_selection(tiny, tmp_path, mutation):
    model, data = tiny; plan = engine.Plan(effective_batch=2, update_budget=1, dev_every_updates=1)
    result = engine.run_updates(model, data, plan, {}, tmp_path, evaluator=lambda *args: dict(point=1., total=1., uncertainty=0.))
    path = tmp_path / 'best.pt'; payload = torch.load(path, weights_only=False)
    if mutation == 'not_selected': payload['selected'] = False
    if mutation == 'nonfinite': payload['dev_score'] = float('nan')
    if mutation == 'no_dev': payload['state']['dev_events'] = []
    if mutation == 'wrong_identity': payload['identity'] = {}
    torch.save(payload, path)
    with pytest.raises(ValueError, match='dev-selected'): bounded.selected_checkpoint(path, result['checkpoint']['identity'])


def test_calibration_before_validation_and_no_holdout(tiny, tmp_path, monkeypatch):
    model, data = tiny; root = tmp_path; cp = root / 'checkpoints'
    plan = engine.Plan(effective_batch=2, update_budget=1, dev_every_updates=1)
    result = engine.run_updates(model, data, plan, {}, cp, evaluator=lambda *args: dict(point=1., total=1., uncertainty=0.))
    payload = bounded.selected_checkpoint(cp / 'best.pt', result['checkpoint']['identity'])
    calls = []
    def prediction(m, d, rows, deadline, **kwargs):
        calls.append(rows.tolist()); return np.zeros((len(rows), 1, 3)), np.ones((len(rows), 1, 3))
    monkeypatch.setattr(bounded, 'predict', prediction)
    monkeypatch.setattr(engine.legacy, 'calibration_factor', lambda *args: np.ones(3))
    monkeypatch.setattr(engine.legacy, 'prediction_records', lambda *args: [])
    monkeypatch.setattr(engine.legacy, 'compare_records', lambda records: {'verified': True})
    report = bounded.evaluate_selected(model, data, payload, root, [], engine.Deadline(30), device='cpu', phi4=False)
    assert calls[-2:] == [[7], [8]] and len(calls) == 4
    assert report['status'] == 'completed' and (root / 'evaluation.json').exists()


def test_total_watchdog_uses_3300_and_forces_exit(tmp_path, monkeypatch):
    waits = []; exits = []
    class Done:
        def wait(self, duration): waits.append(duration); return False
    monkeypatch.setattr(bounded.os, '_exit', lambda code: exits.append(code))
    bounded._watchdog(3307., tmp_path, Done(), clock=lambda: 7.)
    assert waits == [3300.] and exits == [124]
    assert json.loads((tmp_path / 'hard-cap.json').read_text())['total_cap_seconds'] == 3300


def test_cli_has_no_tuning_or_resume_flags(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['phi4_bounded', '--cache', 'c', '--output', 'o', '--baseline-predictions', 'b', '--weights', 'w', '--microbatch', '1'])
    with pytest.raises(SystemExit) as error: bounded.main()
    assert error.value.code == 2


@pytest.mark.parametrize('training_status', ['completed', 'incomplete_time_cap'])
def test_wrapper_mock_load_clock_incomplete_status_and_committed_evidence(tiny, tmp_path, monkeypatch, training_status):
    from crypto_predictor import systems
    from scripts import gpu_probe
    model, data = tiny
    model.backbone = nn.Linear(1, 1)
    for p in model.backbone.parameters(): p.requires_grad_(False)
    model.to = lambda device: model
    for name, n in dict(fit=13119, dev=2205, calibration=2205, validation=4176).items():
        data['partitions'][name]['indices'] = np.zeros(n, dtype=int)
    data['times'] = np.arange(9); data['means'] = np.ones(1); data['std'] = np.ones(1)
    project = tmp_path; output = project / 'runs/phi4-bounded/training'
    baseline = project / 'baselines.jsonl'; baseline.write_text('{}\n')
    small = project / 'runs/ltc-first-real/small/predictions.jsonl'; small.parent.mkdir(parents=True); small.write_text('{}\n')
    import hashlib
    small.with_name('manifest.json').write_text(json.dumps(dict(data_version='test', prediction_sha256=hashlib.sha256(small.read_bytes()).hexdigest())))
    calls = []; captured_deadlines = []
    class Thread:
        def __init__(self, target, args, **kwargs):
            calls.append('watchdog'); captured_deadlines.append(args[0])
        def start(self): pass
    class Samples:
        def __init__(self, *args): pass
        def start(self): return self
        def stop(self): pass
        def summary(self): return dict(sample_count=1)
    monkeypatch.setattr(bounded.threading, 'Thread', Thread)
    monkeypatch.setattr(engine, 'DeviceSamples', Samples)
    monkeypatch.setattr(systems, 'project_root', lambda: project)
    monkeypatch.setattr(gpu_probe, 'require_launcher_lock', lambda: calls.append('lock'))
    monkeypatch.setattr(bounded, '_source_gate', lambda project: dict(provenance={'source_sha256': {}}, cases=[dict(microbatch=2, peak_allocated_bytes=1)]))
    monkeypatch.setattr(engine.legacy, 'load_verified', lambda *args: (type('Arrays', (), {'data_version': 'test'})(), {}))
    monkeypatch.setattr(engine.legacy, 'require_data_approval', lambda *args, **kwargs: {'independently_approved': True})
    monkeypatch.setattr(engine.legacy, 'prepare_data', lambda *args: data)
    monkeypatch.setattr(engine.legacy, 'compare_records', lambda *args: dict(eligible_origin_timestamps=[0]*4176, dataset_id='test'))
    monkeypatch.setattr(engine, 'provenance', lambda *args, **kwargs: {'verified': True})
    def load(*args): calls.append('load'); return model
    monkeypatch.setattr(engine.legacy, 'load_phi4', load)
    for name in ('reset_peak_memory_stats', 'manual_seed_all'):
        monkeypatch.setattr(torch.cuda, name, lambda *args: None)
    for name in ('memory_allocated', 'max_memory_allocated', 'max_memory_reserved'):
        monkeypatch.setattr(torch.cuda, name, lambda *args: 1)
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda *args: (4*1024**3, 12*1024**3))
    def updates(m, d, plan, record, cp, **kwargs):
        calls.append('updates'); assert plan.microbatch == 2 and plan.update_budget == 52 and plan.hard_seconds == 2100
        assert kwargs['deadline'].end <= captured_deadlines[0] - bounded.FINAL_RESERVE
        state = dict(updates=52 if training_status == 'completed' else 13, microsteps=1664,
                     examples=13119 if training_status == 'completed' else 3328, best_update=13,
                     dev_events=[dict(update=13, partition='dev', improved=True, losses={'point': 1.})])
        selected = dict(state, updates=13)
        payload = dict(model=engine.custom_state(m, True), state=selected, identity={}, selected=True, dev_score=1.)
        engine.atomic_save(payload, cp / 'best.pt'); engine.atomic_save(payload, cp / 'latest.pt')
        return dict(status=training_status, state=state, checkpoint=payload)
    monkeypatch.setattr(engine, 'run_updates', updates)
    monkeypatch.setattr(bounded, 'evaluate_selected', lambda *args: {'status': 'completed'})
    start = bounded.time.monotonic()
    result = bounded.run('cache', output, baseline, 'weights')
    assert calls[:3] == ['watchdog', 'lock', 'load']
    assert start + 3299 <= captured_deadlines[0] <= start + 3301
    assert result['status'] == training_status and result['evaluation']['status'] == 'completed'
    assert result['frozen_fingerprint_before'] == result['frozen_fingerprint_after']
    manifest = json.loads((output / 'manifest.json').read_text())
    assert manifest['training_state']['updates'] == (52 if training_status == 'completed' else 13)
    assert not manifest['final_holdout_evaluated']
