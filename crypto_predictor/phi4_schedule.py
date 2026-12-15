"""Update-boundary resume and a locked, training-input-only Phi4 profile.

The CLI deliberately exposes only profiling. ``run_updates`` is a library
primitive, not authorization to launch a longer experiment.
"""
from dataclasses import asdict, dataclass
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
import threading
import time

import numpy as np
import torch

from . import ltc_mean_variance as legacy
from .mean_variance import mean_variance_loss


@dataclass(frozen=True)
class Plan:
    effective_batch: int = 256
    microbatch: int = 1
    seed: int = 7
    update_budget: int = 52
    dev_every_updates: int = 13
    checkpoint_every_updates: int = 1
    hard_seconds: float = 1800.
    minimum_delta: float = .0001
    patience: int = 3
    fit_partition: str = 'fit'
    dev_partition: str = 'dev'
    fit_row_policy: str = 'all matured fit'
    dev_row_policy: str = 'all matured dev'
    lr: float = .001
    weight_decay: float = .0001
    variance_floor: float = 1e-4
    uncertainty_weight: float = 1.

    def __post_init__(self):
        if min(self.effective_batch, self.microbatch, self.update_budget,
               self.dev_every_updates, self.checkpoint_every_updates, self.patience) < 1:
            raise ValueError('Positive batch, budget and cadences required')
        if self.microbatch > self.effective_batch or self.hard_seconds <= 0:
            raise ValueError('Invalid microbatch or time cap')
        if (self.fit_partition, self.dev_partition) != ('fit', 'dev'):
            raise ValueError('Only fit training and development selection permitted')
        if (self.fit_row_policy, self.dev_row_policy) != ('all matured fit', 'all matured dev'):
            raise ValueError('Row policy must be prespecified full matured fit/dev')
        if (self.lr, self.weight_decay, self.variance_floor, self.uncertainty_weight) != (.001, .0001, 1e-4, 1.):
            raise ValueError('Approved optimizer and loss preset required')
        if self.minimum_delta < 0 or not math.isfinite(self.hard_seconds):
            raise ValueError('Finite positive wall cap and nonnegative delta required')


class BudgetExpired(RuntimeError):
    pass


class Deadline:
    """Cooperative checks plus a CLI-only process watchdog for blocked CUDA/IO."""
    def __init__(self, seconds, clock=time.monotonic):
        self.clock = clock
        self.end = clock() + seconds

    def check(self):
        if self.clock() >= self.end:
            raise BudgetExpired('Wall-clock budget exhausted')

    def remaining(self):
        return max(0., self.end - self.clock())


def _rng(device):
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state().clone(),
                cuda=torch.cuda.get_rng_state_all() if str(device).startswith('cuda') else None)


def _restore_rng(state, device):
    random.setstate(state['python']); np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if str(device).startswith('cuda'):
        if state['cuda'] is None:
            raise ValueError('CUDA RNG missing from checkpoint')
        torch.cuda.set_rng_state_all(state['cuda'])


def _cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: _cpu(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_cpu(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_cpu(v) for v in value)
    return copy.deepcopy(value)


def custom_state(model, phi4):
    return {n: v.detach().cpu().clone() for n, v in model.state_dict().items()
            if not phi4 or not n.startswith('backbone.')}


def _restore_custom(model, values, phi4):
    expected = set(custom_state(model, phi4))
    if set(values) != expected:
        raise ValueError('Checkpoint custom state keys mismatch')
    model.load_state_dict(values, strict=not phi4)


def atomic_save(payload, path):
    """Flush a same-directory temporary file before replacing a valid checkpoint."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            torch.save(payload, stream); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _hash_array(value):
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    value = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode()); digest.update(str(value.shape).encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


def provenance(data, model_revision, *, partitions=('fit', 'dev'), deadline=None):
    """Bind only permitted input rows, exact transforms, chronology and source."""
    result = dict(data_version=data['data_version'], model_revision=model_revision,
                  target_scales=np.asarray(data['scales']).tolist(),
                  means=np.asarray(data['means']).tolist(), std=np.asarray(data['std']).tolist(),
                  metadata=data.get('metadata', {}), token_convention=legacy.PHI4_TOKEN_CONVENTION,
                  precision='NF4/BF16 backbone; float32 custom objective', optimizer='Adam',
                  scheduler=None, source_sha256={}, partitions={})
    for name in ('phi4_schedule.py', 'ltc_mean_variance.py', 'phi4_model.py',
                 'mean_variance.py', 'learned_train.py', 'real_features.py', 'ltc_pilot.py'):
        if deadline: deadline.check()
        result['source_sha256'][name] = hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    for name in partitions:
        if name not in ('fit', 'dev'):
            raise ValueError('Provenance cannot inspect evaluation partitions')
        rows = data['partitions'][name]['indices']
        fields = dict(indices=_hash_array(rows), valid=_hash_array(data['partitions'][name]['valid'][rows]))
        for key in ('features', 'missingness', 'targets', 'origin_valid', 'times', 'timestamps', 'endpoints', 'available'):
            if deadline: deadline.check()
            if key in data:
                fields[key] = _hash_array(data[key][rows])
        result['partitions'][name] = fields
    # Make comparison independent of numpy scalar/tuple representation.
    return json.loads(json.dumps(result, sort_keys=True, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)))


def _sync(device):
    if str(device).startswith('cuda'):
        torch.cuda.synchronize(device)


def _phase(state, name, function, device, clock):
    _sync(device); start = clock()
    try:
        return function()
    finally:
        _sync(device)
        state['phase_seconds'][name] = state['phase_seconds'].get(name, 0.) + clock() - start


def _micro(model, data, rows, device, phi4, plan, count, state, clock):
    outputs = _phase(state, 'forward', lambda: legacy._forward(model, data, rows, device, phi4), device, clock)
    mask = data['partitions']['fit']['valid'][rows].to(device)
    scales = torch.as_tensor(data['scales'], dtype=torch.float32, device=device)
    losses = mean_variance_loss(*outputs, data['targets'][rows].to(device) / scales,
                               mask, plan.uncertainty_weight, plan.variance_floor)
    _phase(state, 'backward', lambda: (losses['total'] * (int(mask.sum()) / count)).backward(), device, clock)
    return {k: float(v.detach()) for k, v in losses.items()}


def _gradient_check(model):
    norms = {}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                raise RuntimeError('Missing/nonfinite trainable gradient: ' + name)
            norms[name] = float(parameter.grad.norm())
    for family in ('encoder.', 'head.mean_head.', 'head.variance_head.'):
        members = [v for n, v in norms.items() if n.startswith(family)]
        if members and not any(v > 0 for v in members):
            raise RuntimeError('Zero gradient family: ' + family)
    return norms


def run_updates(model, data, plan, provenance_record, output, *, device='cpu', phi4=False,
                resume=None, deadline=None, clock=time.monotonic, evaluator=None,
                microstep=None, progress=None, selection=True):
    """Train committed updates, returning latest state (never restoring best implicitly).

    A resume may extend *wall time*, but its immutable plan and update budget stay
    unchanged. Pending dev is replayed before the next fit microstep. ``selection``
    false is reserved for the CLI profile and is part of checkpoint compatibility.
    """
    if str(device).startswith('cuda'):
        from scripts.gpu_probe import require_launcher_lock
        require_launcher_lock()
    if getattr(model, 'output_mode', None) != 'mean_variance' or model.head.variance_floor != plan.variance_floor:
        raise ValueError('Approved mean/variance head required')
    root = Path(output); root.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=plan.lr, weight_decay=plan.weight_decay)
    deadline = deadline or Deadline(plan.hard_seconds, clock)
    identity = dict(plan=asdict(plan), provenance=provenance_record, phi4=phi4, selection=selection)
    if resume is not None:
        payload = torch.load(resume, map_location='cpu', weights_only=False)
        if payload.get('format') != 1 or payload.get('identity') != identity or payload.get('scheduler') is not None:
            raise ValueError('Incompatible immutable plan/provenance/scheduler')
        _restore_custom(model, payload['model'], phi4); optimizer.load_state_dict(payload['optimizer'])
        state = copy.deepcopy(payload['state']); _restore_rng(payload['rng'], device)
        if not np.array_equal(np.sort(state['permutation']), np.sort(data['partitions']['fit']['indices'])):
            raise ValueError('Sampler rows disagree with fit partition')
    else:
        random.seed(plan.seed); np.random.seed(plan.seed); torch.manual_seed(plan.seed)
        if str(device).startswith('cuda'): torch.cuda.manual_seed_all(plan.seed)
        state = dict(epoch=0, permutation=np.random.default_rng(plan.seed).permutation(data['partitions']['fit']['indices']),
                     offset=0, microsteps=0, updates=0, examples=0, phase_seconds={}, pending_dev=False,
                     best_score=None, best_update=None, stale=0, evaluated_update=None, dev_events=[], first_gradients=None)
    if not len(state['permutation']):
        raise ValueError('Empty fit sampler')

    def capture():
        return dict(format=1, identity=identity, model=custom_state(model, phi4), optimizer=_cpu(optimizer.state_dict()),
                    scheduler=None, rng=_rng(device), state=copy.deepcopy(state),
                    selected=False, dev_score=None)

    def save_latest():
        committed['state']['phase_seconds'] = copy.deepcopy(state['phase_seconds'])
        _phase(state, 'checkpoint', lambda: atomic_save(committed, root / 'latest.pt'), device, clock)

    committed = _phase(state, 'capture', capture, device, clock)
    status = 'completed'
    try:
        while state['updates'] < plan.update_budget or state['pending_dev']:
            if selection and state['stale'] >= plan.patience:
                status = 'early_stopped'; break
            deadline.check()
            if state['pending_dev']:
                model.eval()
                dev = _phase(state, 'dev', lambda: (evaluator(model, data, deadline) if evaluator else
                    legacy._dev_losses(model, data, device, phi4, deadline.end)), device, clock)
                deadline.check()
                score = float(dev['point'])
                if not math.isfinite(score): raise RuntimeError('Nonfinite development score')
                state['evaluated_update'] = state['updates']; state['pending_dev'] = False
                improved = state['best_score'] is None or score < state['best_score'] - plan.minimum_delta
                state['dev_events'].append(dict(update=state['updates'], partition='dev', losses=dev, improved=improved))
                if improved:
                    state['best_score'] = score; state['best_update'] = state['updates']; state['stale'] = 0
                else:
                    state['stale'] += 1
                committed = capture()
                if improved:
                    best = copy.deepcopy(committed); best['selected'] = True; best['dev_score'] = score
                    _phase(state, 'checkpoint', lambda: atomic_save(best, root / 'best.pt'), device, clock)
                save_latest()
                if progress: progress(dict(phase='dev', **state['dev_events'][-1]))
                if state['stale'] >= plan.patience:
                    status = 'early_stopped'; break
                continue
            if state['offset'] >= len(state['permutation']):
                state['epoch'] += 1; state['offset'] = 0
                state['permutation'] = np.random.default_rng(plan.seed + state['epoch']).permutation(data['partitions']['fit']['indices'])
            window = state['permutation'][state['offset']:state['offset'] + plan.effective_batch]
            count = int(data['partitions']['fit']['valid'][window].sum())
            if count <= 0: raise ValueError('No matured targets in fit update')
            model.train()
            if phi4: model.backbone.eval()
            optimizer.zero_grad(set_to_none=True)
            micro_count = 0
            for offset in range(0, len(window), plan.microbatch):
                deadline.check()
                rows = window[offset:offset + plan.microbatch]
                if microstep:
                    microstep(model, data, rows, optimizer, count)
                else:
                    _micro(model, data, rows, device, phi4, plan, count, state, clock)
                micro_count += 1
                deadline.check()
            norms = _gradient_check(model)
            if state['first_gradients'] is None: state['first_gradients'] = norms
            _phase(state, 'optimizer', optimizer.step, device, clock)
            if not all(torch.isfinite(p).all() for p in model.parameters() if p.requires_grad):
                raise RuntimeError('Nonfinite trainable update')
            optimizer.zero_grad(set_to_none=True)
            state['offset'] += len(window); state['updates'] += 1
            state['microsteps'] += micro_count; state['examples'] += len(window)
            state['pending_dev'] = selection and state['updates'] % plan.dev_every_updates == 0
            state['evaluated_update'] = None
            committed = _phase(state, 'capture', capture, device, clock)
            if state['updates'] % plan.checkpoint_every_updates == 0 or state['pending_dev']:
                save_latest()
            if progress: progress(dict(phase='update', update=state['updates'], examples=state['examples'],
                                       epoch=state['epoch'], offset=state['offset'], phase_seconds=state['phase_seconds']))
    except (BudgetExpired, legacy.TrainingBudgetExceeded):
        status = 'incomplete_time_cap'
        # Only uncommitted accumulation is discarded. Model/Adam reflect the
        # captured completed update; sampler and RNG rewind across partial work.
        optimizer.zero_grad(set_to_none=True)
        attempted_times = copy.deepcopy(state['phase_seconds'])
        state = copy.deepcopy(committed['state']); state['phase_seconds'] = attempted_times
        _restore_rng(committed['rng'], device)
    finally:
        optimizer.zero_grad(set_to_none=True)
    save_latest()
    committed['state']['phase_seconds'] = copy.deepcopy(state['phase_seconds'])
    return dict(status=status, state=copy.deepcopy(state), checkpoint=committed)


class DeviceSamples:
    """Sample total device usage, including driver and unrelated processes."""
    def __init__(self, query, interval=.1, clock=time.monotonic):
        self.query = query; self.interval = interval; self.clock = clock
        self.samples = []; self.errors = []; self.stop_event = threading.Event()
        self.thread = None

    def sample(self):
        try:
            free, total = self.query()
            self.samples.append(dict(time=self.clock(), free=int(free), total=int(total), used=int(total-free)))
        except Exception as error:
            self.errors.append(str(error))

    def start(self):
        self.sample()
        def loop():
            while not self.stop_event.wait(self.interval): self.sample()
        self.thread = threading.Thread(target=loop, daemon=True); self.thread.start()
        return self

    def stop(self):
        self.stop_event.set()
        if self.thread: self.thread.join(timeout=1.)
        self.sample()

    def summary(self, since=0):
        samples = self.samples[since:]
        return dict(sampling_interval_seconds=self.interval, sample_count=len(samples),
                    sampled_peak_total_used_bytes=max((s['used'] for s in samples), default=None),
                    minimum_free_bytes=min((s['free'] for s in samples), default=None),
                    query_errors=list(self.errors))


def micro2_admission(memory, baseline_allocated, peak_allocated, *, safety_bytes=1024**3):
    transient = max(peak_allocated - baseline_allocated, 512 * 1024**2)
    required = 2 * transient + safety_bytes
    free = memory.get('minimum_free_bytes')
    admitted = free is not None and not memory.get('query_errors') and free >= required
    return dict(admitted=admitted, minimum_observed_free_bytes=free,
                measured_allocator_transient_bytes=max(0, peak_allocated-baseline_allocated),
                conservative_additional_transient_bytes=2*transient,
                safety_bytes=safety_bytes, required_free_bytes=required,
                reason='measured conservative headroom' if admitted else 'insufficient or unknown total-device headroom')


def guarded_fingerprint(backbone, deadline):
    digest = hashlib.sha256()
    for name, value in backbone.named_parameters():
        deadline.check()
        digest.update(name.encode()); digest.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    deadline.check()
    return digest.hexdigest()


def _watchdog(deadline, root, done):
    if not done.wait(deadline.remaining()):
        # A blocked CUDA call cannot be stopped cooperatively. The CLI process
        # exits; inherited shared GPU lock closes with it. Never a background fit.
        (root / 'hard-cap.json').write_text(json.dumps(dict(status='hard_profile_cap', seconds=300)))
        os._exit(124)


def profile(cache, output, baseline_predictions, weights, *, effective_batch=64,
            router_config=None, router_state_dir=None):
    """Five-minute TOTAL post-load cap; at most micro1 and admitted micro2."""
    from scripts.gpu_probe import require_launcher_lock
    require_launcher_lock()
    if effective_batch not in (64, 256): raise ValueError('Predeclare profiling effective batch 64 or 256')
    root = Path(output); root.mkdir(parents=True, exist_ok=False)
    progress_stream = (root / 'progress.jsonl').open('a', buffering=1)
    def emit(value):
        progress_stream.write(json.dumps(dict(monotonic=time.monotonic(), **value), default=str) + '\n')
    arrays, audit = legacy.load_verified(cache, root / 'audit.json')
    # This is the OLD signed data approval, separate from new implementation routing.
    from .systems import project_root
    approved_config = project_root() / 'runs/ltc-first-real/scoped-config.json'
    if router_config is None:
        router_config = approved_config
    if Path(router_config).resolve() != approved_config.resolve():
        raise ValueError('Profile data gate requires OLD ltc-first-real/scoped-config.json')
    approval = legacy.require_data_approval(dict(data_version=arrays.data_version), Path(baseline_predictions),
                    state_dir=router_state_dir, router_config=router_config)
    data = legacy.prepare_data(arrays)
    fit_rows = data['partitions']['fit']['indices']
    if len(fit_rows) != 13119:
        raise ValueError('Approved full-fit origin count changed; expected 13119')
    random.seed(7); np.random.seed(7); torch.manual_seed(7)
    load_start = time.monotonic(); model = legacy.load_phi4(weights, data).to('cuda')
    load_seconds = time.monotonic() - load_start
    total = Deadline(300.); compute = Deadline(240.)
    done = threading.Event()
    threading.Thread(target=_watchdog, args=(total, root, done), daemon=True).start()
    sampler = DeviceSamples(lambda: torch.cuda.mem_get_info(0), .1).start()
    report = dict(scope='training-input throughput only; profile weights are not a model result',
                  effective_batch=effective_batch, full_fit_origins=len(fit_rows), full_epoch_updates_256=52,
                  load_seconds=load_seconds, postload_cap_seconds=300, compute_stop_seconds=240,
                  finalization_reserve_seconds=60, data_approval=approval, cases=[],
                  micro2_admission=dict(admitted=False, reason='not reached'),
                  eval_proxy=dict(status='not reached', partition='fit'))
    try:
        emit(dict(phase='postload_start', load_seconds=load_seconds))
        before_start = time.monotonic()
        frozen_before = guarded_fingerprint(model.backbone, compute)
        report['fingerprint_before_seconds'] = time.monotonic() - before_start
        provenance_start = time.monotonic()
        record = provenance(data, legacy.PHI4_REVISION, partitions=('fit',), deadline=compute)
        report['provenance_seconds'] = time.monotonic() - provenance_start
        report['provenance'] = record
        initial = custom_state(model, True); initial_rng = _rng('cuda')
        baseline_allocated = torch.cuda.memory_allocated(0)
        headroom = None
        for micro in (1, 2):
            if compute.remaining() <= 0:
                if micro == 2:
                    report['micro2_admission'] = dict(admitted=False, reason='compute time cap after baseline')
                    emit(dict(phase='micro2_skipped', **report['micro2_admission']))
                raise BudgetExpired('Compute cap before next case')
            compute.check()
            if micro == 2:
                headroom = micro2_admission(sampler.summary(), baseline_allocated, report['cases'][0]['peak_allocated_bytes'])
                report['micro2_admission'] = headroom
                if not headroom['admitted']:
                    emit(dict(phase='micro2_skipped', **headroom)); break
            emit(dict(phase='warmup_start', microbatch=micro))
            case_start = time.monotonic(); sample_start = len(sampler.samples)
            _restore_custom(model, initial, True); _restore_rng(initial_rng, 'cuda')
            torch.cuda.reset_peak_memory_stats(0)
            # One actual forward/backward/Adam step warms kernels and state. It is
            # measured separately and its parameters, optimizer and RNG discarded.
            warm_optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=.001, weight_decay=.0001)
            warm_state = dict(phase_seconds={}); model.train(); model.backbone.eval()
            warm_rows = fit_rows[:micro]; warm_count = int(data['partitions']['fit']['valid'][warm_rows].sum())
            compute.check(); _micro(model, data, warm_rows, 'cuda', True, Plan(microbatch=micro), warm_count, warm_state, time.monotonic)
            compute.check(); warm_gradients = _gradient_check(model)
            _phase(warm_state, 'optimizer', warm_optimizer.step, 'cuda', time.monotonic)
            warm_optimizer.zero_grad(set_to_none=True); del warm_optimizer
            warm_seconds = time.monotonic() - case_start
            emit(dict(phase='warmup_completed', microbatch=micro, seconds=warm_seconds, phase_seconds=warm_state['phase_seconds']))
            _restore_custom(model, initial, True); _restore_rng(initial_rng, 'cuda')
            rows_seen = []
            def measured_micro(m, d, rows, opt, count):
                rows_seen.extend(int(row) for row in rows)
                return _micro(m, d, rows, 'cuda', True, plan, count, measured_state, time.monotonic)
            # Equal row permutation and fresh Adam/RNG across the two cases.
            plan = Plan(effective_batch=effective_batch, microbatch=micro, update_budget=2,
                        dev_every_updates=3, hard_seconds=300.)
            measured_state = dict(phase_seconds={})
            emit(dict(phase='steady_start', microbatch=micro, effective_batch=effective_batch))
            steady_start = time.monotonic()
            scratch = root / ('profile-scratch-micro' + str(micro))
            result = run_updates(model, data, plan, record, scratch, device='cuda', phi4=True,
                                 deadline=compute, microstep=measured_micro, progress=emit, selection=False)
            steady_seconds = time.monotonic() - steady_start
            case = dict(microbatch=micro, warmup_examples=micro, warmup_updates=1,
                        warmup_seconds=warm_seconds, warmup_phase_seconds=warm_state['phase_seconds'],
                        warmup_gradient_norms=warm_gradients, steady_seconds=steady_seconds, plan=asdict(plan),
                        steady_updates=result['state']['updates'], steady_examples=result['state']['examples'],
                        steady_microsteps=result['state']['microsteps'], status=result['status'],
                        phase_seconds={**result['state']['phase_seconds'], **measured_state['phase_seconds']},
                        first_gradient_norms=result['state']['first_gradients'],
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(0),
                        peak_reserved_bytes=torch.cuda.max_memory_reserved(0),
                        memory=sampler.summary(sample_start),
                        sampled_training_rows=[dict(index=r, forecast_timestamp=int(data['times'][r]),
                            origin_timestamp=int(data['timestamps'][r])) for r in rows_seen],
                        attempted_examples=len(rows_seen), effective_batch=effective_batch,
                        incomplete_microsteps_not_committed=len(rows_seen)-result['state']['examples'])
            phase_compute = sum(measured_state['phase_seconds'].values())
            case['compute_examples_per_second'] = len(rows_seen) / phase_compute if phase_compute else None
            case['committed_examples_per_second'] = result['state']['examples'] / steady_seconds if steady_seconds else None
            case['trainable_updates_finite'] = all(bool(torch.isfinite(p).all()) for p in model.parameters() if p.requires_grad)
            case['changed_trainable_families'] = sorted({'.'.join(n.split('.')[:2]) if n.startswith('head.') else n.split('.')[0] for n, p in custom_state(model, True).items()
                                                        if not torch.equal(p, initial[n])})
            case['head_families_updated'] = all(family in case['changed_trainable_families']
                                               for family in ('head.mean_head', 'head.variance_head'))
            if case['steady_updates'] and not case['head_families_updated']:
                raise RuntimeError('Both head families must update in the steady profile')
            report['cases'].append(case); emit(dict(phase='case_completed', microbatch=micro, updates=case['steady_updates']))
            # No profiling weights survive as a purported experiment result.
            (scratch / 'latest.pt').unlink(missing_ok=True); scratch.rmdir()
        compute.check()
        # Forward-only cost proxy uses representative FIT inputs, never dev/cal/val.
        emit(dict(phase='training_input_eval_proxy_start'))
        model.eval(); proxy_rows = fit_rows[:8]; eval_start = time.monotonic(); evaluated = 0
        with torch.no_grad():
            for row in proxy_rows:
                compute.check(); legacy._forward(model, data, np.array([row]), 'cuda', True); _sync('cuda'); evaluated += 1
        eval_seconds = time.monotonic() - eval_start
        report['eval_proxy'] = dict(status='completed', partition='fit', examples=evaluated, seconds=eval_seconds,
                    examples_per_second=evaluated / eval_seconds, training_row_ids=proxy_rows[:evaluated].tolist(),
                    dev_origins=len(data['partitions']['dev']['indices']),
                    estimated_full_dev_seconds=len(data['partitions']['dev']['indices']) * eval_seconds / evaluated)
        report['status'] = 'completed'
    except BudgetExpired:
        report['status'] = 'incomplete_compute_cap'
        if report['eval_proxy'].get('status') == 'not reached':
            report['eval_proxy']['status'] = 'unavailable at compute cap'
        emit(dict(phase='compute_cap', completed_cases=len(report['cases'])))
    except Exception as error:
        report['status'] = 'failed'; report['failure'] = repr(error)
    finally:
        try:
            finalization_start = time.monotonic()
            sampler.stop(); total.check()
            after_start = time.monotonic()
            if total.remaining() > 15:
                report['frozen_fingerprint_after'] = guarded_fingerprint(model.backbone, total)
                report['fingerprint_after_seconds'] = time.monotonic() - after_start
                report['frozen_fingerprint_before'] = locals().get('frozen_before')
                if report['frozen_fingerprint_after'] != report['frozen_fingerprint_before']:
                    report['status'] = 'failed'; report['failure'] = 'Frozen fingerprint changed'
            else:
                report['frozen_fingerprint_after'] = None; report['fingerprint_status'] = 'deadline prevented final hash'
            report['memory'] = sampler.summary()
            cleanup_start = time.monotonic()
            model.zero_grad(set_to_none=True)
            for scratch in root.glob('profile-scratch-micro*'):
                (scratch / 'latest.pt').unlink(missing_ok=True)
                scratch.rmdir()
            del model
            report['cleanup_seconds'] = time.monotonic() - cleanup_start
            total.check()
            for case in report['cases']:
                compute_seconds = case['phase_seconds'].get('forward', 0.) + case['phase_seconds'].get('backward', 0.)
                attempted = case['attempted_examples']
                if attempted:
                    updates = max(1, case['steady_updates'])
                    case['estimated_full_epoch_256_seconds'] = len(fit_rows) * compute_seconds / attempted + 52 * (
                        case['phase_seconds'].get('optimizer', 0.) + case['phase_seconds'].get('checkpoint', 0.) +
                        case['phase_seconds'].get('capture', 0.)) / updates
                    case['estimate_note'] = '13119 row compute + 52 measured Adam/checkpoint/capture costs; effective64 optimizer frequency is profiling only' if effective_batch == 64 else '13119 row compute + 52 measured Adam/checkpoint/capture costs'
            report['postload_seconds'] = 300. - total.remaining(); total.check()
            (root / 'summary.json').write_text(json.dumps(report, indent=2, default=str) + '\n')
            emit(dict(phase='finalized', status=report['status'], postload_seconds=report['postload_seconds']))
            progress_stream.close(); total.check()
            report['finalization_seconds'] = time.monotonic() - finalization_start
            report['postload_seconds'] = 300. - total.remaining()
            (root / 'summary.json').write_text(json.dumps(report, indent=2, default=str) + '\n')
            total.check(); done.set()
        except BudgetExpired:
            # Keep watchdog armed until process exits at the strict total cap.
            raise
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['profile'])
    parser.add_argument('--cache', required=True); parser.add_argument('--output', required=True)
    parser.add_argument('--baseline-predictions', required=True); parser.add_argument('--weights', required=True)
    parser.add_argument('--effective-batch', type=int, choices=[64, 256], default=64)
    parser.add_argument('--router-config'); parser.add_argument('--router-state-dir')
    args = parser.parse_args()
    result = profile(args.cache, args.output, args.baseline_predictions, args.weights,
                     effective_batch=args.effective_batch, router_config=args.router_config, router_state_dir=args.router_state_dir)
    print(json.dumps(dict(status=result['status'], summary=str(Path(args.output) / 'summary.json'))))
    return 0 if result['status'] == 'completed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
