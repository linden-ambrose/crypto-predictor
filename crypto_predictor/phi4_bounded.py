"""One fixed, approved LTC Phi-4 pass. GPU launch remains systems/host controlled."""
# Keep imports light: run() arms the total watchdog before importing torch.
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import threading
import time

TOTAL_SECONDS = 3300
TRAIN_SECONDS = 2100
FINAL_RESERVE = 60


def _write(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, default=lambda v: v.tolist() if hasattr(v, 'tolist') else str(v), allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def _watchdog(end, root, done, clock=time.monotonic):
    if not done.wait(max(0., end - clock())):
        _write(root / 'hard-cap.json', dict(status='incomplete_total_cap', total_cap_seconds=TOTAL_SECONDS))
        os._exit(124)


def _source_gate(project):
    """Reuse reviewed profile source evidence, fail closed on any changed engine."""
    profile = json.loads((project / 'runs/phi4-schedule/profile/summary.json').read_text())
    if profile.get('status') != 'completed' or profile.get('frozen_fingerprint_before') != profile.get('frozen_fingerprint_after'):
        raise ValueError('Completed intact reviewed profile required')
    hashes = profile['provenance']['source_sha256']
    for name, expected in hashes.items():
        actual = hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError('Reviewed source changed: ' + name)
    return profile


def predict(model, data, rows, deadline, *, device='cuda', phi4=True):
    """Guard every inference microbatch; never delegate to unbounded predict()."""
    import numpy as np
    import torch
    from . import phi4_schedule as engine
    from .mean_variance import variance_from_rho
    model.eval(); means = []; sigmas = []
    scale = torch.as_tensor(data['scales'], dtype=torch.float32, device=device)
    with torch.no_grad():
        for start in range(0, len(rows), 1 if phi4 else 512):
            deadline.check()
            mu, rho = engine.legacy._forward(model, data, rows[start:start + (1 if phi4 else 512)], device, phi4)
            mean = (mu.float() * scale).cpu().numpy()
            sigma = (variance_from_rho(rho, model.head.variance_floor).sqrt() * scale).cpu().numpy()
            if not np.isfinite(mean).all() or not np.isfinite(sigma).all() or (sigma <= 0).any():
                raise RuntimeError('Nonfinite prediction or invalid sigma')
            means.append(mean); sigmas.append(sigma); deadline.check()
    if not means: raise ValueError('Empty prediction partition')
    return np.concatenate(means), np.concatenate(sigmas)


def selected_checkpoint(path, identity):
    import torch
    payload = torch.load(path, map_location='cpu', weights_only=False)
    state = payload['state']; score = payload.get('dev_score')
    if (payload.get('identity') != identity or not payload.get('selected') or
        score is None or not math.isfinite(score) or state['best_update'] != state['updates'] or
        not any(e['partition'] == 'dev' and e['update'] == state['updates'] and e['improved'] and
                e['losses']['point'] == score for e in state['dev_events'])):
        raise ValueError('A finite completed dev-selected checkpoint is required for scoring')
    return payload


def _nested_close(left, right, atol):
    import numpy as np
    import torch
    if torch.is_tensor(left):
        return left.shape == right.shape and bool(torch.allclose(left, right, rtol=0., atol=atol))
    if isinstance(left, np.ndarray): return np.array_equal(left, right)
    if isinstance(left, dict): return left.keys() == right.keys() and all(_nested_close(left[k], right[k], atol) for k in left)
    if isinstance(left, (tuple, list)): return len(left) == len(right) and all(_nested_close(a, b, atol) for a, b in zip(left, right))
    return left == right


def shadow_resume(model, optimizer, data, plan, checkpoint_path, deadline, *, device='cuda', phi4=True):
    """Compare the next update twice, restoring all original live state in finally."""
    import copy
    import torch
    from . import phi4_schedule as engine
    payload = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    live = dict(model=engine.custom_state(model, phi4), optimizer=engine._cpu(optimizer.state_dict()),
                rng=engine._rng(device), modes=[(m, m.training) for m in model.modules()])
    sampler = payload['state']; rows = sampler['permutation'][sampler['offset']:sampler['offset'] + plan.effective_batch]
    count = int(data['partitions']['fit']['valid'][rows].sum())
    if not len(rows) or count <= 0: raise ValueError('No next shadow update')
    def step():
        model.train()
        if phi4: model.backbone.eval()
        optimizer.zero_grad(set_to_none=True)
        phases = dict(phase_seconds={})
        for start in range(0, len(rows), plan.microbatch):
            deadline.check()
            engine._micro(model, data, rows[start:start + plan.microbatch], device, phi4, plan, count, phases, time.monotonic)
        deadline.check(); engine._gradient_check(model); optimizer.step()
        if not all(torch.isfinite(p).all() for p in model.parameters() if p.requires_grad):
            raise RuntimeError('Nonfinite shadow update')
        return dict(model=engine.custom_state(model, phi4), optimizer=engine._cpu(optimizer.state_dict()), rng=engine._rng(device))
    started = time.monotonic()
    try:
        continuous = step()
        engine._restore_custom(model, payload['model'], phi4); optimizer.load_state_dict(copy.deepcopy(payload['optimizer']))
        engine._restore_rng(payload['rng'], device)
        resumed = step()
        checks = {key: _nested_close(continuous[key], resumed[key], 1e-6 if key != 'rng' else 0.) for key in continuous}
        if not all(checks.values()): raise RuntimeError('CUDA resume shadow mismatch: ' + str(checks))
        return dict(status='passed', device=device, actual_cuda=str(device).startswith('cuda'), comparisons=checks,
                    atol=1e-6, rtol=0., shadow_updates=2, shadow_examples=2 * len(rows),
                    shadow_microsteps=2 * math.ceil(len(rows) / plan.microbatch), seconds=time.monotonic() - started)
    finally:
        engine._restore_custom(model, live['model'], phi4); optimizer.load_state_dict(live['optimizer'])
        engine._restore_rng(live['rng'], device); optimizer.zero_grad(set_to_none=True)
        for module, mode in live['modes']: module.training = mode


def _physical_memory():
    completed = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits', '-i', '0'],
                               capture_output=True, text=True, timeout=2., check=True)
    used, total = [int(value.strip()) * 1024**2 for value in completed.stdout.strip().split(',')]
    return total - used, total


def evaluate_selected(model, data, payload, root, baselines, deadline, *, device='cuda', phi4=True):
    import numpy as np
    from . import phi4_schedule as engine
    # Eight prespecified fit origins test serialization parity without accessing holdout.
    rows = data['partitions']['fit']['indices'][:8]
    engine._restore_custom(model, payload['model'], phi4)
    reference = predict(model, data, rows, deadline, device=device, phi4=phi4)
    restored = selected_checkpoint(root / 'checkpoints/best.pt', payload['identity'])
    engine._restore_custom(model, restored['model'], phi4)
    reloaded = predict(model, data, rows, deadline, device=device, phi4=phi4)
    errors = [float(np.max(np.abs(a - b))) for a, b in zip(reference, reloaded)]
    if any(v > 1e-4 for v in errors): raise RuntimeError('Selected checkpoint prediction parity failure')
    calibration = predict(model, data, data['partitions']['calibration']['indices'], deadline, device=device, phi4=phi4)
    deadline.check(); factors = engine.legacy.calibration_factor(data, *calibration)
    if not np.isfinite(factors).all() or (factors <= 0).any(): raise RuntimeError('Invalid calibration factors')
    validation = predict(model, data, data['partitions']['validation']['indices'], deadline, device=device, phi4=phi4)
    deadline.check(); records = engine.legacy.prediction_records(data, *validation, 'phi4-bounded', factors)
    deadline.check(); comparison = engine.legacy.compare_records(baselines + records); deadline.check()
    engine.legacy._records(root / 'predictions.jsonl', records)
    _write(root / 'evaluation.json', comparison)
    engine.atomic_save(dict(model=payload['model'], identity=payload['identity'], selected_update=payload['state']['updates'],
                            calibration_factors=factors.tolist()), root / 'selected.pt')
    return dict(status='completed', selected_update=payload['state']['updates'], calibration_factors=factors.tolist(),
                checkpoint_parity_max_abs=errors, checkpoint_parity_atol=1e-4,
                sigma_min=np.min(validation[1], axis=0).tolist(), sigma_max=np.max(validation[1], axis=0).tolist(),
                variance_floor_fraction=np.mean((validation[1] / data['scales'])**2 <= 1.0001e-4, axis=0).tolist(),
                prediction_sha256=hashlib.sha256((root / 'predictions.jsonl').read_bytes()).hexdigest())


def run(cache, output, baseline_predictions, weights, *, router_config=None, router_state_dir=None):
    started = time.monotonic(); end = started + TOTAL_SECONDS
    root = Path(output); root.mkdir(parents=True, exist_ok=False)
    done = threading.Event()
    threading.Thread(target=_watchdog, args=(end, root, done), daemon=True).start()
    report = dict(status='preparing', total_cap_seconds=TOTAL_SECONDS, train_dev_cap_seconds=TRAIN_SECONDS,
                  finalization_reserve_seconds=FINAL_RESERVE, final_holdout_evaluated=False,
                  promotion='unreviewed; independent QA required', phase_seconds={},
                  shadow_resume=dict(status='untested', reason='not reached'), evaluation=dict(status='not reached'))
    stream = (root / 'progress.jsonl').open('a', buffering=1)
    def emit(value):
        stream.write(json.dumps(dict(elapsed_seconds=time.monotonic() - started, **value), default=str, allow_nan=False) + '\n')
    sampler = physical = None; model = None
    try:
        from dataclasses import asdict
        import numpy as np
        import torch
        from . import phi4_schedule as engine
        from .systems import project_root
        from scripts.gpu_probe import require_launcher_lock
        require_launcher_lock()
        total = engine.Deadline(1); total.end = end
        work = engine.Deadline(1); work.end = end - FINAL_RESERVE
        work.check(); project = project_root()
        if root.resolve() != (project / 'runs/phi4-bounded/training').resolve():
            raise ValueError('Only immutable runs/phi4-bounded/training output permitted')
        profile = _source_gate(project); report['reviewed_source_sha256'] = profile['provenance']['source_sha256']
        report['wrapper_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        old_config = project / 'runs/ltc-first-real/scoped-config.json'
        if router_config is not None and Path(router_config).resolve() != old_config.resolve():
            raise ValueError('OLD ltc-first-real data approval configuration required')
        phase_start = time.monotonic()
        arrays, audit = engine.legacy.load_verified(cache, root / 'audit.json'); work.check()
        report['data_approval'] = engine.legacy.require_data_approval(dict(data_version=arrays.data_version), Path(baseline_predictions),
                                  state_dir=router_state_dir, router_config=old_config)
        data = engine.legacy.prepare_data(arrays); work.check()
        plan = engine.Plan(microbatch=2, hard_seconds=TRAIN_SECONDS)
        report.update(plan=asdict(plan), audit=audit, data_version=data['data_version'],
                      source_data=data.get('metadata', {}), target_scales=np.asarray(data['scales']).tolist(),
                      model_revision=engine.legacy.PHI4_REVISION, token_convention=engine.legacy.PHI4_TOKEN_CONVENTION,
                      environment=dict(torch=torch.__version__, numpy=np.__version__),
                      quantization=dict(type='nf4', double_quant=True, compute_dtype='bfloat16'),
                      git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip())
        counts = {name: len(data['partitions'][name]['indices']) for name in ('fit', 'dev', 'calibration', 'validation')}
        if counts != dict(fit=13119, dev=2205, calibration=2205, validation=4176):
            raise ValueError('Approved eligible origin counts changed: ' + str(counts))
        report['partition_origins'] = counts
        baseline_path = Path(baseline_predictions)
        small_path = project / 'runs/ltc-first-real/small/predictions.jsonl'
        small_manifest = json.loads(small_path.with_name('manifest.json').read_text())
        if hashlib.sha256(small_path.read_bytes()).hexdigest() != small_manifest['prediction_sha256'] or small_manifest['data_version'] != data['data_version']:
            raise ValueError('Saved small predictions provenance changed')
        baselines = [json.loads(line) for path in (baseline_path, small_path) for line in path.read_text().splitlines() if line.strip()]
        comparison = engine.legacy.compare_records(baselines); work.check()
        expected = data['times'][data['partitions']['validation']['indices']].tolist()
        if comparison['eligible_origin_timestamps'] != expected or comparison['dataset_id'] != data['data_version']:
            raise ValueError('Saved comparison dataset/origins differ')
        report['comparison_source_sha256'] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in (baseline_path, small_path)}
        report['phase_seconds']['preparation'] = time.monotonic() - phase_start
        sampler = engine.DeviceSamples(lambda: torch.cuda.mem_get_info(0), .1).start()
        physical = engine.DeviceSamples(_physical_memory, 1.).start()
        torch.set_num_threads(1); torch.manual_seed(7); np.random.seed(7)
        phase_start = time.monotonic(); emit(dict(phase='load_start'))
        model = engine.legacy.load_phi4(weights, data).to('cuda'); work.check()
        report['phase_seconds']['load'] = time.monotonic() - phase_start
        phase_start = time.monotonic()
        report['frozen_fingerprint_before'] = engine.guarded_fingerprint(model.backbone, work)
        record = engine.provenance(data, engine.legacy.PHI4_REVISION, deadline=work)
        report['provenance'] = record
        report['phase_seconds']['initial_fingerprint_provenance'] = time.monotonic() - phase_start
        # Reuse measured micro2 transient and require current, rather than historic, free device memory.
        case = next(c for c in profile['cases'] if c['microbatch'] == 2)
        baseline_allocated = torch.cuda.memory_allocated(0)
        free, size = torch.cuda.mem_get_info(0)
        admission = engine.micro2_admission(dict(minimum_free_bytes=free, query_errors=[]), baseline_allocated,
                                           max(baseline_allocated, case['peak_allocated_bytes']))
        report['launch_headroom'] = admission
        if not admission['admitted']: raise RuntimeError('Current total-device headroom insufficient for fixed microbatch2')
        torch.cuda.reset_peak_memory_stats(0)
        train = engine.Deadline(TRAIN_SECONDS); train.end = min(train.end, work.end)
        phases = dict(phase_seconds={}); optimizer_box = {}; losses = []; attempted = 0
        def micro(m, d, rows, opt, count):
            nonlocal attempted
            train.check(); optimizer_box['value'] = opt
            loss = engine._micro(m, d, rows, 'cuda', True, plan, count, phases, time.monotonic)
            if not all(math.isfinite(v) for v in loss.values()): raise RuntimeError('Nonfinite fit loss')
            n = int(d['partitions']['fit']['valid'][rows].sum()); attempted += len(rows)
            losses.append(dict(valid_targets=n, **loss)); train.check()
        def progress(value):
            if value['phase'] == 'update':
                window_rows = min(plan.effective_batch, counts['fit'] - ((value['update'] - 1) * plan.effective_batch))
                window_losses = losses[-math.ceil(window_rows / plan.microbatch):]
                n = sum(v['valid_targets'] for v in window_losses)
                value = dict(value, window_examples=window_rows, window_valid_targets=n,
                             losses={k: sum(v[k] * v['valid_targets'] for v in window_losses) / n for k in ('total', 'point', 'uncertainty')})
                report['last_window_examples'] = window_rows; report['last_window_valid_targets'] = n
                if value['update'] == 1:
                    if train.remaining() > 140 and torch.cuda.mem_get_info(0)[0] >= admission['required_free_bytes']:
                        try:
                            report['shadow_resume'] = shadow_resume(model, optimizer_box['value'], data, plan,
                                                       root / 'checkpoints/latest.pt', train)
                        except Exception as error:
                            report['shadow_resume'] = dict(status='interrupted' if isinstance(error, engine.BudgetExpired) else 'failed',
                                                           reason=str(error), actual_cuda=True)
                            raise
                    else: report['shadow_resume'] = dict(status='untested', reason='insufficient time/headroom margin')
            emit(value); _write(root / 'training-progress.json', dict(report, latest_event=value))
        phase_start = time.monotonic(); emit(dict(phase='train_start'))
        result = engine.run_updates(model, data, plan, record, root / 'checkpoints', device='cuda', phi4=True,
                                    deadline=train, microstep=micro, progress=progress)
        report['phase_seconds']['train_dev'] = time.monotonic() - phase_start
        full_pass = result['state']['updates'] == plan.update_budget and result['state']['examples'] == counts['fit']
        status = result['status']
        if status == 'early_stopped': status = 'completed' if full_pass else 'incomplete_early_stop'
        if status == 'completed' and not full_pass: raise RuntimeError('Engine completed without the full approved pass')
        report.update(status=status, engine_status=result['status'], training_state=result['state'], micro_phase_seconds=phases['phase_seconds'],
                      attempted_examples=attempted, uncommitted_examples=attempted - result['state']['examples'])
        # Rewind live custom state explicitly; engine checkpoint is authoritative after partial accumulation.
        engine._restore_custom(model, result['checkpoint']['model'], True)
        work.check(); phase_start = time.monotonic()
        report['frozen_fingerprint_after'] = engine.guarded_fingerprint(model.backbone, work)
        report['phase_seconds']['final_fingerprint'] = time.monotonic() - phase_start
        if report['frozen_fingerprint_before'] != report['frozen_fingerprint_after']: raise RuntimeError('Frozen backbone changed')
        if (root / 'checkpoints/best.pt').exists():
            payload = selected_checkpoint(root / 'checkpoints/best.pt', result['checkpoint']['identity'])
            emit(dict(phase='selected_evaluation_start', update=payload['state']['updates']))
            phase_start = time.monotonic()
            report['evaluation'] = evaluate_selected(model, data, payload, root, baselines, work)
            report['phase_seconds']['selected_evaluation'] = time.monotonic() - phase_start
        else:
            report['evaluation'] = dict(status='not scored', reason='no completed development selection')
        # A partial training pass never becomes completed because evaluation succeeded.
        if report['status'] == 'completed' and report['evaluation']['status'] != 'completed':
            report['status'] = 'failed'; report['failure'] = 'Completed training lacks complete selected evaluation'
    except Exception as error:
        report['status'] = 'incomplete_time_cap' if type(error).__name__ in ('BudgetExpired', 'TrainingBudgetExceeded') else 'failed'
        report['failure'] = dict(type=type(error).__name__, message=str(error))
        emit(dict(phase='stopped', status=report['status'], failure=report['failure']))
    finally:
        checkpoint = root / 'checkpoints/latest.pt'
        if checkpoint.exists() and 'training_state' not in report:
            import torch
            committed = torch.load(checkpoint, map_location='cpu', weights_only=False)
            report['training_state'] = committed['state']
        if model is not None and 'frozen_fingerprint_before' in report and 'frozen_fingerprint_after' not in report:
            try:
                report['frozen_fingerprint_after'] = engine.guarded_fingerprint(model.backbone, total)
                if report['frozen_fingerprint_before'] != report['frozen_fingerprint_after']:
                    report['status'] = 'failed'; report['failure'] = dict(message='Frozen backbone changed')
            except Exception as error:
                report['frozen_integrity_status'] = 'unverified: ' + str(error)
        if sampler:
            sampler.stop(); report['memory'] = sampler.summary()
        if physical:
            physical.stop(); report['physical_device_memory_sampled_nvidia_smi'] = physical.summary()
        if model is not None:
            model.zero_grad(set_to_none=True)
            import torch
            report['peak_allocated_bytes'] = torch.cuda.max_memory_allocated(0)
            report['peak_reserved_bytes'] = torch.cuda.max_memory_reserved(0)
        report['runtime_seconds'] = time.monotonic() - started
        _write(root / 'manifest.json', report); _write(root / 'training-progress.json', report)
        emit(dict(phase='finalized', status=report['status'])); stream.close()
        # Keep watchdog armed until all evidence is durable; host bridge enforces the external cap too.
        if time.monotonic() < end: done.set()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cache', 'output', 'baseline-predictions', 'weights'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--router-config'); parser.add_argument('--router-state-dir')
    args = parser.parse_args()
    result = run(args.cache, args.output, args.baseline_predictions, args.weights,
                 router_config=args.router_config, router_state_dir=args.router_state_dir)
    print(json.dumps(dict(status=result['status'], manifest=str(Path(args.output) / 'manifest.json'))))
    return 0 if result['status'] == 'completed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
