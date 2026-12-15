"""Explicit bounded manual continuation; no automatic launch, retry or tuning.

Epoch zero is the original seed-7 permutation; epoch e uses seed 7+e.
Only this opt-in entrypoint creates a NEW invocation budget. Parent checkpoints,
source identities and expired budget snapshots remain immutable lineage.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
import threading
import traceback

import numpy as np
from . import highres_full as core
from .highres_full import (IncompleteRun, ResourceBlocked, CLIPPING, MIN_UPDATE_FREE_MIB,
    validated_schedule, eligible_rows, accumulated_backward, gradient_evidence,
    point_development, write_json, initial_host_memory, comparison_module, common_validation_rows,
    load_qa_replay, identity_record, sampled_headroom, stream_predictions, fit_calibration,
    run_qa_replay, read_records)

FORMAT = 'ltc-highres-manual-resume-v1'
# Exact independently reviewed predecessor, with the same manual state schema.
COMPATIBLE_MANUAL_SOURCES = {
    '369c85af532cf2ba6e58f108438ed64d58bbf8cb5e66ae319559e4eaf106cf5b': FORMAT,
}
EPOCH_POLICY = 'default_rng(seed+epoch); epoch0=legacy; no cross-epoch batch'


class _ChunkedWake:
    """Bound each OS wait; the inherited watchdog retains the actual deadline."""
    def __init__(self):
        self.event = threading.Event()
    def set(self):
        self.event.set()
    def clear(self):
        self.event.clear()
    def wait(self, timeout=None):
        return self.event.wait(60. if timeout is None else min(timeout, 60.))


class Caps(core.Caps):
    """Offline watchdog supports long finite windows without OS wait overflow."""
    def __init__(self, *args, hard=True, **kwargs):
        super().__init__(*args, hard=False, **kwargs)
        self.wake = _ChunkedWake()
        self.hard = hard
        if hard:
            self.thread.start()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def source_sha256():
    return file_sha256(__file__)


def epoch_order(fit, seed, epoch):
    if type(epoch) is not int or epoch < 0:
        raise ValueError('invalid epoch')
    return np.random.default_rng(seed + epoch).permutation(fit)


def attempt_limits(train_dev, overall):
    """Offline user-chosen window only; guarded core/agent policies stay intact."""
    if not math.isfinite(train_dev) or train_dev <= 0:
        raise ValueError('manual train/dev cap must be positive and finite')
    if not math.isfinite(overall) or overall <= 10:
        raise ValueError('manual overall cap must be finite and exceed10s cleanup reserve')
    return dict(train_dev_seconds=train_dev, overall_seconds=overall,
                process_hard_seconds=overall-10., cleanup_reserve_seconds=10.)


def new_window(output, train_dev, overall):
    limits = attempt_limits(train_dev, overall)
    return limits, Caps(output, overall=limits['process_hard_seconds'],
                        train_dev=limits['train_dev_seconds'])


def checked_manual_source(payload):
    digest = payload['identity'].get('manual_resume_source')
    if digest == source_sha256():
        return
    if payload.get('format') == core.FORMAT and digest is None:
        return  # Original reviewed single-pass checkpoints predate this module.
    if digest in COMPATIBLE_MANUAL_SOURCES and payload.get('format') == COMPATIBLE_MANUAL_SOURCES[digest]:
        return
    raise ValueError('manual checkpoint executable identity missing or changed')


def target_update(completed, updates_per_epoch, additional_updates=None, additional_epochs=None):
    if (additional_updates is None) == (additional_epochs is None):
        raise ValueError('require exactly one additional update or epoch bound')
    amount = additional_updates if additional_updates is not None else additional_epochs
    if type(amount) is not int or amount <= 0:
        raise ValueError('additional work bound must be a positive integer')
    return (completed + amount if additional_updates is not None else
            (completed // updates_per_epoch + amount) * updates_per_epoch)


def compatible_identity(saved, current):
    # Only invocation limits and this separately pinned entrypoint are new.
    # All model, source, preprocessing, scale, schedule and telemetry values match.
    def immutable(value):
        return {k: v for k, v in value.items() if k not in ('attempt_limits', 'manual_resume_source')}
    if immutable(saved) != immutable(current):
        raise ValueError('incompatible immutable resume identity/preprocessing/scales')
    if 'manual_resume_source' in saved and saved['manual_resume_source'] not in (source_sha256(), *COMPATIBLE_MANUAL_SOURCES):
        raise ValueError('manual resume executable source changed')


def strict_payload(payload, model, optimizer, device):
    """Adam's permissive loader alone does not prove complete moment restoration."""
    import torch
    from .highres_memory import finite_chunks
    required = {'format', 'identity', 'model', 'optimizer', 'scheduler', 'rng', 'state', 'selected'}
    if not required <= payload.keys() or payload['scheduler'] is not None or type(payload['selected']) is not bool:
        raise ValueError('checkpoint required fields missing or scheduler changed')
    checked_manual_source(payload)
    state = payload['state']
    if type(state.get('updates')) is not int or state['updates'] < 0:
        raise ValueError('invalid durable update count')
    expected = {n: t for n, t in model.state_dict().items() if not n.startswith('backbone.')}
    if set(payload['model']) != set(expected):
        raise ValueError('custom model state incomplete')
    for name, tensor in payload['model'].items():
        if tensor.shape != expected[name].shape or tensor.dtype != expected[name].dtype or not finite_chunks(tensor):
            raise ValueError('custom model shape/dtype/finite mismatch: ' + name)
    saved = payload['optimizer']
    if saved.get('memory_backend') != optimizer.metadata() or not {'native', 'timings'} <= saved.keys():
        raise ValueError('optimizer backend/state missing or changed')
    optimizer._validate_native(saved['native']['param_groups'], saved=True)
    ids = [key for group in saved['native']['param_groups'] for key in group['params']]
    moments = saved['native']['state']
    if set(moments) != (set(ids) if state['updates'] else set()):
        raise ValueError('optimizer moments incomplete')
    for key, (_, parameter, _) in zip(ids, optimizer.pairs):
        if not state['updates']:
            break
        moment = moments[key]
        if set(moment) != {'step', 'exp_avg', 'exp_avg_sq'}:
            raise ValueError('optimizer moment fields incomplete')
        step = moment['step']
        if not torch.is_tensor(step) or step.dtype != torch.float32 or step.device.type != 'cpu' or step.numel() != 1 or not bool(torch.isfinite(step).all()) or step.item() != state['updates']:
            raise ValueError('optimizer step differs from durable update count')
        for name in ('exp_avg', 'exp_avg_sq'):
            tensor = moment[name]
            if tensor.shape != parameter.shape or tensor.dtype != torch.float32 or tensor.device.type != 'cpu' or not finite_chunks(tensor):
                raise ValueError('optimizer moment shape/dtype/finite mismatch')
        if bool((moment['exp_avg_sq'] < 0).any()):
            raise ValueError('negative second moment')
    rng = payload['rng']
    if set(rng) != {'python', 'numpy', 'torch', 'cuda'}:
        raise ValueError('RNG state incomplete')
    if not torch.is_tensor(rng['torch']) or rng['torch'].dtype != torch.uint8 or rng['torch'].shape != torch.get_rng_state().shape:
        raise ValueError('torch RNG state incomplete')
    torch.Generator(device='cpu').set_state(rng['torch'].cpu())
    # Validate Python/NumPy states using isolated generators, without changing globals.
    random.Random().setstate(rng['python'])
    np.random.RandomState().set_state(rng['numpy'])
    if str(device).startswith('cuda'):
        if not isinstance(rng['cuda'], list) or len(rng['cuda']) != torch.cuda.device_count():
            raise ValueError('CUDA RNG state incomplete')
        if any(not torch.is_tensor(t) or t.dtype != torch.uint8 or t.ndim != 1 or not t.numel() for t in rng['cuda']):
            raise ValueError('CUDA RNG tensor incomplete')


def validate_state(state, schedule, store, *, legacy=False):
    required = {'permutation', 'offset', 'examples', 'microsteps', 'updates', 'pending_dev',
                'best_score', 'best_update', 'stale', 'dev_events', 'valid_cells_completed',
                'phase_seconds', 'first_update', 'selection_complete', 'execution_contract',
                'initial_point', 'update_events', 'budget'}
    if not required <= state.keys() or (not legacy and not {'epoch', 'epoch_policy', 'lineage'} <= state.keys()):
        raise ValueError('checkpoint training state incomplete')
    if state['execution_contract'] != core.constant_contract(schedule):
        raise ValueError('execution contract changed')
    if not legacy and (type(state['epoch']) is not int or state['epoch_policy'] != EPOCH_POLICY):
        raise ValueError('epoch policy changed')
    for key in ('offset', 'examples', 'microsteps', 'updates', 'valid_cells_completed', 'stale'):
        if type(state[key]) is not int or state[key] < 0:
            raise ValueError('invalid integer progress: ' + key)
    if type(state['pending_dev']) is not bool or type(state['selection_complete']) is not bool:
        raise ValueError('invalid pending/selection state')
    fit = eligible_rows(store, 'fit'); dev = eligible_rows(store, 'dev')
    per_epoch = schedule['updates']; batch = schedule['effective_batch']; count = state['updates']
    if legacy and count > per_epoch:
        raise ValueError('legacy state exceeds original pass')
    epoch = (count - 1) // per_epoch if count else 0
    local = (count - 1) % per_epoch + 1 if count else 0
    order = epoch_order(fit, schedule['seed'], epoch)
    if (not legacy and state['epoch'] != epoch) or state['offset'] != min(local * batch, len(fit)) or not np.array_equal(state['permutation'], order):
        raise ValueError('epoch sampler/offset differs')
    logs = state['update_events']
    if len(logs) != count:
        raise ValueError('committed update history incomplete')
    examples = cells = 0
    for index, event in enumerate(logs):
        e, u = divmod(index, per_epoch)
        rows = epoch_order(fit, schedule['seed'], e)[u * batch:(u + 1) * batch]
        n_cells = int(np.asarray(store['validlabels'][rows], dtype=bool).sum())
        examples += len(rows); cells += n_cells
        if (event.get('update') != index + 1 or event.get('origins') != len(rows) or event.get('microsteps') != len(rows)
            or event.get('valid_cells') != n_cells or event.get('cumulative_examples') != examples
            or event.get('learning_rates') != schedule['optimizer']['learning_rates'] or event.get('clipping_applied') is not False):
            raise ValueError('committed update/tail/cell/rate history differs')
        if not legacy and (event.get('epoch') != e or event.get('epoch_update') != u + 1):
            raise ValueError('committed epoch history differs')
    if (state['examples'], state['microsteps'], state['valid_cells_completed']) != (examples, examples, cells):
        raise ValueError('global examples/microsteps/valid-cell counters differ')
    boundaries = [0] + [e * per_epoch + u for e in range(count // per_epoch + 1)
                        for u in schedule['development_updates'] if u and e * per_epoch + u <= count]
    if state['pending_dev']:
        if count not in boundaries:
            raise ValueError('pending DEV outside prespecified boundary')
        boundaries.remove(count)
    if [event['update'] for event in state['dev_events']] != boundaries:
        raise ValueError('DEV history incomplete or unexpected')
    best = best_update = initial = None; stale = 0
    for event in state['dev_events']:
        score = event['score']
        if not math.isfinite(score) or event.get('point') != score or event.get('partition') != 'dev' or event.get('criterion') != 'point' or event.get('origins') != len(dev) or event.get('valid_cells') != int(np.asarray(store['validlabels'][dev]).sum()):
            raise ValueError('DEV score/population differs')
        if initial is None: initial = score
        improved = best is None or score < best
        if event['improved'] != improved or event.get('point_change_from_initial') != score - initial:
            raise ValueError('DEV selection history differs')
        if improved: best = score; best_update = event['update']; stale = 0
        else: stale += 1
    if (state['best_score'], state['best_update'], state['initial_point'], state['stale']) != (best, best_update, initial, stale):
        raise ValueError('best/initial/stale selection state differs')
    if state['selection_complete'] and (not count or count % per_epoch or state['pending_dev']):
        raise ValueError('selection completeness inconsistent with epoch boundary')
    if count:
        def without_epoch(event):
            return {k: v for k, v in event.items() if k not in ('epoch', 'epoch_update')}
        if not {'first_update', 'last_update'} <= state.keys() or without_epoch(state['first_update']) != without_epoch(logs[0]) or without_epoch(state['last_update']) != without_epoch(logs[-1]):
            raise ValueError('first/last committed evidence missing or changed')
    if not legacy:
        if not isinstance(state['lineage'], list) or not state['lineage']:
            raise ValueError('parent lineage missing')
        prior_updates = -1
        parent_digests = set()
        for parent in state['lineage']:
            if not {'checkpoint', 'checkpoint_sha256', 'selected_checkpoint', 'selected_sha256', 'parent_identity', 'parent_budget', 'parent_updates'} <= parent.keys():
                raise ValueError('parent lineage fields incomplete')
            # Pending DEV can durably commit without an optimizer update.
            # Such a new parent has the same count but a distinct checkpoint.
            if type(parent['parent_updates']) is not int or not 0 <= parent['parent_updates'] <= count or parent['parent_updates'] < prior_updates:
                raise ValueError('parent lineage update sequence differs')
            prior_updates = parent['parent_updates']
            if not isinstance(parent['parent_identity'], dict) or not isinstance(parent['parent_budget'], dict) or set(parent['parent_budget']) != {'overall_end', 'train_end', 'started'}:
                raise ValueError('parent identity/budget lineage incomplete')
            for key in ('checkpoint_sha256', 'selected_sha256'):
                digest = parent[key]
                if key == 'selected_sha256' and parent['selected_checkpoint'] is None and digest is None:
                    continue
                if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
                    raise ValueError('parent checkpoint hash lineage incomplete')
            if parent['checkpoint_sha256'] in parent_digests:
                raise ValueError('repeated checkpoint in parent lineage')
            parent_digests.add(parent['checkpoint_sha256'])
    budget = state['budget']
    if set(budget) != {'overall_end', 'train_end', 'started'} or any(not math.isfinite(budget[k]) for k in ('overall_end', 'started')) or (budget['train_end'] is not None and not math.isfinite(budget['train_end'])):
        raise ValueError('parent budget snapshot incomplete')
    return epoch


def read_checkpoint(path, expected_sha256=None):
    import torch
    before = file_sha256(path)
    if expected_sha256 is not None and before != expected_sha256:
        raise ValueError('checkpoint changed since invocation plan')
    result = torch.load(path, map_location='cpu', weights_only=False)
    if file_sha256(path) != before:
        raise ValueError('checkpoint changed during read')
    return result


def load_resume(path, companion, model, optimizer, identity, schedule, store, device, checkpoint_sha256=None, best_sha256=None):
    """Validate both payloads before restoring any mutable model/optimizer/RNG."""
    from .phi4_schedule import _restore_rng
    payload = read_checkpoint(path, checkpoint_sha256)
    if payload.get('format') not in (core.FORMAT, FORMAT):
        raise ValueError('unsupported checkpoint format')
    compatible_identity(payload['identity'], identity)
    checked_manual_source(payload)
    strict_payload(payload, model, optimizer, device)
    legacy = payload['format'] == core.FORMAT
    validate_state(payload['state'], schedule, store, legacy=legacy)
    state = copy.deepcopy(payload['state'])
    best_path = None
    if state['best_update'] is None:
        if state['updates'] != 0 or not state['pending_dev'] or state['dev_events']:
            raise ValueError('missing historical selection state')
    else:
        best_path = Path(companion) if companion else Path(path).with_name('best.pt')
        selected = read_checkpoint(best_path, best_sha256)
        if selected.get('format') not in (core.FORMAT, FORMAT) or not selected.get('selected'):
            raise ValueError('selected companion format/identity/selection differs')
        compatible_identity(selected['identity'], identity)
        strict_payload(selected, model, optimizer, device)
        validate_state(selected['state'], schedule, store, legacy=selected['format'] == core.FORMAT)
        selected_state = copy.deepcopy(selected['state'])
        if selected['format'] == core.FORMAT and not legacy:
            for event in selected_state['update_events']:
                event['epoch'] = 0; event['epoch_update'] = event['update']
        if (selected_state['updates'] != state['best_update'] or selected_state['best_update'] != state['best_update']
            or selected_state['best_score'] != state['best_score'] or selected_state['pending_dev']
            or selected_state['dev_events'] != state['dev_events'][:len(selected_state['dev_events'])]
            or selected_state['update_events'] != state['update_events'][:len(selected_state['update_events'])]):
            raise ValueError('selected companion does not match historical best')
    if legacy:
        state['epoch'] = 0; state['epoch_policy'] = EPOCH_POLICY; state['lineage'] = []
        for event in state['update_events']:
            event['epoch'] = 0; event['epoch_update'] = event['update']
    state['lineage'].append(dict(checkpoint=str(Path(path).resolve()),
        checkpoint_sha256=file_sha256(path),
        selected_checkpoint=str(best_path.resolve()) if best_path else None,
        selected_sha256=file_sha256(best_path) if best_path else None,
        parent_identity=copy.deepcopy(payload['identity']), parent_budget=copy.deepcopy(state['budget']),
        parent_updates=state['updates']))
    model.load_state_dict(payload['model'], strict=False)
    optimizer.load_state_dict(payload['optimizer'])
    _restore_rng(payload['rng'], device)
    return state, best_path


def save_checkpoint(model, optimizer, state, identity, path, device, selected=False):
    from .phi4_schedule import atomic_save, custom_state, _cpu, _rng
    atomic_save(dict(format=FORMAT, identity=identity, model=custom_state(model, True),
        optimizer=_cpu(optimizer.state_dict()), scheduler=None, rng=_rng(device),
        state=copy.deepcopy(state), selected=selected), path)


def run_updates(model, store, schedule, identity, output, scales, *, resume, companion=None,
                additional_updates=None, additional_epochs=None, device='cpu', caps=None,
                evaluator=None, progress=None, after_update=None, checkpoint_sha256=None, best_sha256=None):
    """Commit complete updates, replay pending DEV and preserve global selection."""
    import torch
    from .highres_memory import CPUAdamW, GPUAccumulatedCPUAdamW, GPU_ACCUM_ADAMW_BACKEND
    if str(device).startswith('cuda'):
        from scripts.gpu_probe import require_launcher_lock
        require_launcher_lock()
    root = Path(output)
    if root.resolve() == Path(resume).resolve().parent:
        raise ValueError('resume output must be a new artifact directory')
    root.mkdir(parents=True, exist_ok=True)
    if any((root/name).exists() for name in ('latest.pt', 'best.pt', 'resume-lineage.json')):
        raise ValueError('resume output already contains artifacts')
    identity = copy.deepcopy(identity)
    identity['manual_resume_source'] = source_sha256()
    caps = caps or Caps(root, hard=False)
    fit = eligible_rows(store, 'fit'); dev = eligible_rows(store, 'dev')
    if len(fit) != schedule['fit_origins'] or len(dev) != schedule['development_rows']:
        raise ValueError('fit/dev admission count changed')
    contract = core.constant_contract(schedule)
    if contract is None:
        raise ValueError('only reviewed constant AdamW resume supported')
    cls = GPUAccumulatedCPUAdamW if schedule['memory_backend'] == GPU_ACCUM_ADAMW_BACKEND else CPUAdamW
    optimizer = cls(model, schedule['optimizer'])
    optimizer.progress_callback = lambda values: caps.cache_runtime(**values)
    state, best_path = load_resume(resume, companion, model, optimizer, identity, schedule, store, device, checkpoint_sha256, best_sha256)
    target = target_update(state['updates'], schedule['updates'], additional_updates, additional_epochs)
    # Explicit new invocation window, without restoring or revising parent deadlines.
    state['budget'] = caps.snapshot()
    state['selection_complete'] = False
    if best_path is not None:
        shutil.copyfile(best_path, root/'best.pt')
        if file_sha256(root/'best.pt') != state['lineage'][-1]['selected_sha256']:
            raise ValueError('selected companion changed during copy')
    write_json(root/'resume-lineage.json', dict(lineage=state['lineage'], target_update=target,
        invocation_budget=state['budget'], epoch_policy=EPOCH_POLICY))
    durable_update=state['updates'];candidate=None;completed_candidate=None
    def emit(phase,**fields):
        caps.mark(phase,durable_updates=durable_update,**fields)
        if progress:progress(dict(phase=phase,**fields))
    try:
        if contract is not None:
            write_json(root/'updates.json',state['update_events'])
        while state['updates'] < target or state['pending_dev']:
            caps.check()
            if state['pending_dev']:
                if str(device).startswith('cuda'):torch.cuda.empty_cache();caps.check()
                emit('development',update=state['updates']);started=time.monotonic()
                result=(evaluator or point_development)(model,store,scales,device,caps);caps.check()
                if result['valid_cells']!=int(np.asarray(store['validlabels'][dev]).sum()):raise ValueError('development omitted matured target cells')
                if result['origins']!=len(dev):raise ValueError('development omitted eligible origins')
                score=float(result['point'])
                if not math.isfinite(score):raise RuntimeError('nonfinite development point criterion')
                improved=state['best_score'] is None or score<state['best_score']-(0. if contract is not None else 1e-4)
                event=dict(update=state['updates'],partition='dev',criterion='point',score=score,improved=improved,**result)
                if contract is not None:
                    if state['updates']==0:state['initial_point']=score
                    event['point_change_from_initial']=score-state['initial_point']
                state['dev_events'].append(event);state['pending_dev']=False
                state['phase_seconds']['dev']=state['phase_seconds'].get('dev',0)+time.monotonic()-started
                if improved:state['best_score']=score;state['best_update']=state['updates'];state['stale']=0
                else:state['stale']+=1
                state['budget']=caps.snapshot()
                if improved:save_checkpoint(model,optimizer,state,identity,root/'best.pt',device,selected=True)
                save_checkpoint(model,optimizer,state,identity,root/'latest.pt',device)
                write_json(root/'selection.json',dict(events=state['dev_events'],best_update=state['best_update'],best_score=state['best_score']))
                emit('development_committed',update=state['updates'],score=score,improved=improved)
                continue
            if state['offset'] == len(fit):
                state['epoch'] += 1
                state['offset'] = 0
                state['permutation'] = epoch_order(fit, schedule['seed'], state['epoch'])
            window=state['permutation'][state['offset']:state['offset']+schedule['effective_batch']]
            candidate=state['updates']+1;emit('accumulation',candidate_update=candidate,origins=len(window))
            model.train();model.backbone.eval();optimizer.zero_grad(set_to_none=True)
            started=time.monotonic();evidence=accumulated_backward(model,store,window,scales,device,caps,optimizer=optimizer)
            gradients=gradient_evidence(model,optimizer);caps.check()
            old_prefix={name:p.detach().flatten()[:1024].clone() for name,p in model.named_parameters() if p.requires_grad}
            if hasattr(optimizer,'memory_evidence'):evidence['backend_memory_before_step']=optimizer.memory_evidence()
            optimizer.step()
            if hasattr(optimizer,'memory_evidence'):evidence['backend_memory_after_step']=optimizer.memory_evidence()
            if str(device).startswith('cuda'):torch.cuda.synchronize()
            from .highres_memory import finite_chunks
            if not all(finite_chunks(p) for p in model.parameters() if p.requires_grad):raise RuntimeError('nonfinite optimizer update')
            optimizer.zero_grad(set_to_none=True);completed_candidate=candidate;caps.check()
            updates={name:(p.detach().flatten()[:1024]-old_prefix[name]).norm().item() for name,p in model.named_parameters() if p.requires_grad}
            del old_prefix
            evidence.update(seconds=time.monotonic()-started,gradients=gradients,update_prefix_norms=updates,update_prefix_max_elements=1024)
            if hasattr(optimizer,'timings'):evidence['memory_backend_timings']=copy.deepcopy(optimizer.timings)
            if contract is not None:
                evidence.update(learning_rates={g['group_name']:g['lr'] for g in optimizer.param_groups},clipping_applied=False,
                    microsteps=len(window),update=candidate,cumulative_examples=state['examples']+len(window),
                    epoch=state['epoch'],epoch_update=(candidate-1)%schedule['updates']+1)
                evidence['gradients']['group_norms']={family:math.sqrt(sum(value**2 for name,value in gradients['norms'].items() if name in members))
                    for family,members in optimizer.group_names.items()}
            if after_update: evidence['memory']=after_update(candidate,optimizer)
            state['phase_seconds']['training']=state['phase_seconds'].get('training',0)+evidence['seconds']
            state['offset']+=len(window);state['examples']+=len(window);state['microsteps']+=len(window);state['updates']=candidate
            state['valid_cells_completed']+=evidence['valid_cells'];state['pending_dev']=(candidate - 1) % schedule['updates'] + 1 in schedule['development_updates']
            if state['first_update'] is None:state['first_update']=evidence
            state['last_update']=evidence
            if contract is not None:state['update_events'].append(copy.deepcopy(evidence))
            state['budget']=caps.snapshot()
            started=time.monotonic();save_checkpoint(model,optimizer,state,identity,root/'latest.pt',device)
            state['phase_seconds']['checkpoint']=state['phase_seconds'].get('checkpoint',0)+time.monotonic()-started
            durable_update=candidate;candidate=None;completed_candidate=None
            if contract is not None:write_json(root/'updates.json',state['update_events'])
            emit('update_committed',update=durable_update,offset=state['offset'],valid_cells=evidence['valid_cells'])
            if str(device).startswith('cuda'):
                torch.cuda.empty_cache();caps.check()
            if evidence.get('memory',{}).get('safety_pass') is False:
                raise ResourceBlocked('completed update committed; sampled physical headroom below approved safety gate')
        if state['updates'] != target or state['pending_dev']:
            raise IncompleteRun('bounded additional updates/DEV incomplete')
        state['selection_complete'] = state['updates'] % schedule['updates'] == 0
        state['budget'] = caps.snapshot()
        validate_state(state, schedule, store)
        save_checkpoint(model, optimizer, state, identity, root/'latest.pt', device)
        return dict(state=state, optimizer=optimizer, status='completed_manual_window',
                    target_update=target, epoch_complete=state['selection_complete'])
    except Exception as error:
        optimizer.zero_grad(set_to_none=True)
        write_json(root/'training-failure.json',dict(status='incomplete',error_type=type(error).__name__,error=str(error),
            durable_updates=durable_update,candidate_requested=candidate,candidate_completed_not_durable=completed_candidate,
            full_comparison_complete=False,policy='previous atomic checkpoints preserved; no retry/automatic resume'))
        raise


def dispatch_updates(model, store, schedule, identity, output, scales, *, args, caps, after_update=None):
    if args.resume:
        return run_updates(model, store, schedule, identity, output, scales, device='cuda',
            resume=args.resume, companion=args.best_checkpoint,
            additional_updates=args.additional_updates, additional_epochs=args.additional_epochs,
            caps=caps, after_update=after_update, checkpoint_sha256=args.resume_sha256,
            best_sha256=args.best_checkpoint_sha256)
    return core.run_updates(model, store, schedule, identity, output, scales, device='cuda',
                            caps=caps, after_update=after_update)


def full_run(args):
    """Offline bootstrap: fresh finalizes; resume finalizes only by explicit request."""
    root=Path(args.output)
    root.mkdir(parents=True,exist_ok=False)
    limits,caps=new_window(root,args.train_dev_cap_seconds,args.overall_cap_seconds)
    finalize=not args.resume or args.finalize
    report=dict(status='running',full_comparison_complete=False,clipping=CLIPPING,
                minimum_update_free_mib=MIN_UPDATE_FREE_MIB,overall_hard_seconds=limits['process_hard_seconds'],
                overall_budget_seconds=limits['overall_seconds'],attempt_limits=limits)
    sampler=None;optimizer=None;model=None;gpu_started=False
    try:
        schedule=validated_schedule(args.schedule)
        from scripts.gpu_probe import require_launcher_lock
        report['lock']=require_launcher_lock()
        oracle=load_qa_replay(args.qa_replay_script,args.qa_replay_sha256)
        report['qa_replay_source']=dict(path=oracle['path'],sha256=oracle['sha256'])
        report['preload_memory']=initial_host_memory(schedule['minimum_preload_free_mib'])
        memory_case=schedule.get('maximum_total_device_mib')==11100
        if memory_case:
            from .highres_memory import DeviceGuard,RuntimeSampler
            sampler=RuntimeSampler();sampler.__enter__()
            guard=DeviceGuard(sampler);caps.telemetry_sampler=sampler;caps.memory_guard=guard;caps.wake.set();caps.check()
        if shutil.disk_usage(root).free<6*1024**3:raise OSError('bounded latest/best/atomic staging requires6GiB free disk')
        meminfo=Path('/proc/meminfo').read_text()
        available=next(int(line.split()[1])*1024 for line in meminfo.splitlines() if line.startswith('MemAvailable:'))
        if available<8*1024**3:raise MemoryError('checkpoint staging/bootstrap requires8GiB available host RAM')
        alignment=json.loads(Path(args.alignment_report).read_text())
        if alignment.get('status')!='PASS':raise ValueError('independently reviewed target alignment must PASS')
        from .highres_features import load_store
        store=load_store(args.store)
        for key in ('data_version','layout_hash','preprocessing_hash'):
            if store['metadata'].get(key)!=schedule[key]:raise ValueError('schedule/data identity mismatch: '+key)
        from scripts.highres_probe import target_scales,verify_official_weights,REVISION,PhysicalSampler,device_snapshot,tensor_bytes
        scales,scale_record=target_scales(store);report['horizon_scales']=scale_record
        if len(store['partitionindices']['fit'])!=schedule['fit_feature_rows']:raise ValueError('fit feature origin count differs')
        fit=eligible_rows(store,'fit')
        if len(store['partitionindices']['fit'])-len(fit)!=schedule['excluded_no_mature_targets']:raise ValueError('fit empty-label exclusions differ')
        permutation=np.random.default_rng(7).permutation(fit)
        final=permutation[-schedule['final_update_origins']:]
        if len(fit)!=schedule['fit_origins'] or int(store['validlabels'][final].sum())!=schedule['final_update_valid_cells']:
            raise ValueError('approved fit/final sampler arithmetic mismatch')
        if finalize:
            comparison=comparison_module()
            canonical=comparison.canonical_records(args.baseline_predictions,store,alignment)
            val_rows,canonical=common_validation_rows(canonical,store,schedule['validation_origins'])
        if args.resume:
            previous=read_checkpoint(args.resume,args.resume_sha256)
            if previous.get('format') not in (core.FORMAT,FORMAT) or previous.get('identity',{}).get('schedule')!=schedule:
                raise ValueError('resume preflight schedule/format differs')
            planned_target=target_update(previous['state']['updates'],schedule['updates'],args.additional_updates,args.additional_epochs)
            if finalize and planned_target % schedule['updates']:
                raise ValueError('explicit finalization requires an epoch-complete target')
            report['parent_checkpoint_sha256']=file_sha256(args.resume)
            report['parent_budget']=copy.deepcopy(previous['state']['budget'])
            if previous['state']['best_update'] is not None:
                companion=Path(args.best_checkpoint) if args.best_checkpoint else Path(args.resume).with_name('best.pt')
                prior_best=read_checkpoint(companion,args.best_checkpoint_sha256)
                compatible_identity(prior_best['identity'],previous['identity'])
                if not prior_best.get('selected') or prior_best['state']['updates']!=previous['state']['best_update'] or prior_best['state']['best_score']!=previous['state']['best_score']:
                    raise ValueError('preflight selected companion does not match historical best')
                del prior_best
            del previous
        report['weights_verification']=verify_official_weights(Path(args.weights),Path(args.weights).parents[1]/'runs/phi4-nf4-feasibility/manifest.json')
        caps.check();caps.mark('load')
        import torch,bitsandbytes,transformers,accelerate
        from transformers import Phi3Model,BitsAndBytesConfig
        from .highres_model import HighResPhi4Model,ENCODER_PARAMETERS
        from .phi4_schedule import guarded_fingerprint
        torch.set_num_threads(1);random.seed(7);np.random.seed(7);torch.manual_seed(7)
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('CUDA/BF16 required')
        report['environment']=dict(torch=torch.__version__,bitsandbytes=bitsandbytes.__version__,transformers=transformers.__version__,accelerate=accelerate.__version__,cuda=torch.version.cuda)
        quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
        if sampler is None:sampler=PhysicalSampler();sampler.__enter__()
        if memory_case:
            from .highres_memory import allocator_budget
            gpu_started=True;torch.cuda.init();stamp=time.monotonic();sample=guard.fresh(stamp)
            allocation=allocator_budget(sample,torch.cuda.memory_reserved(),torch.cuda.get_device_properties(0).total_memory)
            torch.cuda.set_per_process_memory_fraction(allocation['fraction'],0)
            report['allocator_preload_budget']=allocation;caps.allocator_cache=copy.deepcopy(allocation);caps.check()
        start=time.monotonic()
        gpu_started=True
        backbone=Phi3Model.from_pretrained(args.weights,local_files_only=True,quantization_config=quant,device_map={'':0},
            torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,attn_implementation='sdpa')
        model=HighResPhi4Model(backbone,initial_variance=scale_record['initial_variance'])
        for name,module in model.named_children():
            if name!='backbone':module.to('cuda')
        model.eval();torch.cuda.synchronize();report['load_seconds']=time.monotonic()-start
        if sum(p.numel() for p in model.encoder.parameters())!=ENCODER_PARAMETERS or any(p.dtype!=torch.float32 for p in model.encoder.parameters()):
            raise ValueError('exact FP32 full encoder required')
        observed=[]
        for name,module in backbone.named_modules():
            if isinstance(module,bitsandbytes.nn.Linear4bit):
                q=module.weight.quant_state
                if q.quant_type!='nf4' or not q.nested or module.compute_dtype!=torch.bfloat16 or module.weight.dtype!=torch.uint8 or module.weight.device.type!='cuda':raise ValueError('wrong NF4 module: '+name)
                observed.append(name)
        if len(observed)!=160:raise ValueError('exact160 quantized modules required')
        report['observed_quantized_modules']=observed
        if memory_case:
            torch.cuda.empty_cache()  # unused blocks at the completed load boundary, never per microstep
            stamp=time.monotonic();sample=guard.fresh(stamp)
            allocation=allocator_budget(sample,torch.cuda.memory_reserved(),torch.cuda.get_device_properties(0).total_memory,
                previous_fraction=allocation['fraction'])
            torch.cuda.set_per_process_memory_fraction(allocation['fraction'],0)
            report['allocator_postload_budget']=allocation;caps.allocator_cache=copy.deepcopy(allocation);caps.check()
        caps.model_ready()
        report['frozen_before']=guarded_fingerprint(backbone,caps)
        identity=identity_record(store,schedule,scales,model,alignment,args.schedule)
        from .highres_memory import telemetry_contract
        identity['telemetry_contract']=telemetry_contract() if memory_case else 'legacy_probe_sampler'
        identity['attempt_limits']=report['attempt_limits']
        identity['qa_replay']=report['qa_replay_source']
        identity['manual_resume_source']=source_sha256();report['identity']=identity
        torch.cuda.reset_peak_memory_stats()
        first_sample=len(sampler.samples)
        def after_update(update,optimizer):
            memory=device_snapshot(torch);samples=sampler.samples[first_sample:]
            memory.update(sampled_headroom(samples,sampler.errors))
            memory.update(post_zero_grad_free_bytes=torch.cuda.mem_get_info()[0],adam_state_bytes=tensor_bytes(optimizer.state),
                host_cpu_gradient_bytes=tensor_bytes(list(optimizer.gradients().values())) if hasattr(optimizer,'gradients') else 0)
            return memory
        result=dispatch_updates(model,store,schedule,identity,root,scales,args=args,caps=caps,after_update=after_update)
        optimizer=result.pop('optimizer');report['training']=result;caps.training_complete()
        # Live gradients and Adam disappear before loading selected CPU checkpoint into this same model.
        optimizer.zero_grad(set_to_none=True);optimizer.state.clear();del optimizer;optimizer=None
        for p in model.parameters():p.grad=None
        torch.cuda.empty_cache();report['allocator_release_before_selected_reload']=device_snapshot(torch)
        if finalize:
            caps.mark('selected_reload');selected=torch.load(root/'best.pt',map_location='cpu',weights_only=False)
            if not selected['selected']:raise ValueError('selected checkpoint selection flag differs')
            compatible_identity(selected['identity'],identity)
            expected_custom={name for name in model.state_dict() if not name.startswith('backbone.')}
            if set(selected['model'])!=expected_custom:raise ValueError('selected custom model state incomplete')
            model.load_state_dict(selected['model'],strict=False);report['selected_update']=selected['state']['best_update'];del selected
            calibration=eligible_rows(store,'calibration')
            if len(calibration)!=schedule['calibration_rows']:raise ValueError('full calibration eligibility count differs')
            caps.mark('calibration');report['calibration']=stream_predictions(model,store,calibration,scales,'cuda',caps,root/'calibration-raw.jsonl','calibration')
            factors=fit_calibration(root/'calibration-raw.jsonl',root)
            caps.mark('validation');report['validation']=stream_predictions(model,store,val_rows,scales,'cuda',caps,root/'predictions.jsonl','validation',factors=factors)
            caps.mark('qa_selected_prediction_replay')
            report['qa_prediction_replay']=run_qa_replay(oracle,model,store,scales,root/'best.pt',
                root/'calibration-raw.jsonl',root/'predictions.jsonl',root/'qa-selected-predictions.json',caps,'cuda')
            records=canonical+read_records(root/'predictions.jsonl');caps.mark('comparison_metrics')
            # Archived calibrated forecasts retain legacy calibration provenance in canonical_records.
            evaluation=comparison.metrics(records)
            write_json(root/'metrics.json',evaluation)
            write_json(root/'paired-blocks.json',dict(primary=comparison.paired_block_differences(records,block_hours=336,seed=7,repetitions=1000),
                weekly_sensitivity=comparison.paired_block_differences(records,block_hours=168,seed=7,repetitions=1000)))
            with (root/'canonical-comparison.jsonl').open('w') as stream:
                for record in records:stream.write(json.dumps(record,allow_nan=False)+'\n')
                stream.flush();os.fsync(stream.fileno())
            report['calibration_factors']=factors.tolist()
        caps.mark('final_fingerprint');report['frozen_after']=guarded_fingerprint(backbone,caps)
        if report['frozen_before']!=report['frozen_after']:raise RuntimeError('frozen backbone changed')
        report['final_memory']=device_snapshot(torch)
        caps.check()
        report.update(status='completed_finalization' if finalize else 'completed_dev_only',
            full_comparison_complete=bool(finalize),elapsed_seconds=time.monotonic()-caps.started)
    except Exception as error:
        report.update(status='incomplete',error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc(),full_comparison_complete=False,
            elapsed_seconds=time.monotonic()-caps.started,policy='no autoextend/retry; durable checkpoints remain; partial files not full comparison')
        if 'torch' in locals() and torch.cuda.is_available():
            report['failure_allocator']=dict(allocated_bytes=torch.cuda.memory_allocated(),reserved_bytes=torch.cuda.memory_reserved(),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
        raise
    finally:
        # No further GPU work may follow this synchronized terminal boundary.
        original_error=report.get('error');terminal_error=None
        try:
            if gpu_started:torch.cuda.synchronize()
            report['terminal_memory_transition']=caps.terminal_memory_transition(
                gpu_work_complete=True,original_error=original_error)
        except Exception as error:
            terminal_error=error
            if original_error is None:
                report.update(status='incomplete',error_type=type(error).__name__,error=str(error),full_comparison_complete=False)
            else:report['terminal_auxiliary_error']=dict(error_type=type(error).__name__,error=str(error))
            if not caps.gpu_terminal:
                # GPU completion could not be established. Preserve the real failure,
                # then exit under the existing launcher; do not detach a live guard.
                report['terminal_gpu_completion_unconfirmed']=True
                write_json(root/'manifest.json',report)
                os._exit(1)
        if sampler is not None:
            try:
                sampler.__exit__()  # deadline watchdog remains active through the potentially slow join
                from .highres_memory import stopped_sample_snapshot
                report['physical_memory']=stopped_sample_snapshot(sampler)
                if 'guard' in locals():report['whole_device_cap']=guard.summary(samples=report['physical_memory']['samples'])
            except Exception as error:
                report['terminal_sampler_error']=dict(error_type=type(error).__name__,error=str(error))
                if original_error is None:
                    terminal_error=terminal_error or error
                    report.update(status='incomplete',error_type=type(terminal_error).__name__,error=str(terminal_error),full_comparison_complete=False)
        write_json(root/'manifest.json',report)
        caps.finish()
        if terminal_error is not None and original_error is None:raise terminal_error
    return report



def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('store','weights','schedule','alignment-report','output'):
        parser.add_argument('--'+name,required=True)
    parser.add_argument('--baseline-predictions',action='append',required=True)
    parser.add_argument('--qa-replay-script',required=True)
    parser.add_argument('--qa-replay-sha256',required=True)
    parser.add_argument('--train-dev-cap-seconds',type=float,required=True)
    parser.add_argument('--overall-cap-seconds',type=float,required=True)
    parser.add_argument('--resume')
    parser.add_argument('--best-checkpoint')
    parser.add_argument('--resume-sha256')
    parser.add_argument('--best-checkpoint-sha256')
    bounds=parser.add_mutually_exclusive_group()
    bounds.add_argument('--additional-updates',type=int)
    bounds.add_argument('--additional-epochs',type=int)
    parser.add_argument('--finalize',action='store_true')
    args=parser.parse_args(argv)
    if args.resume:
        target_update(0,52,args.additional_updates,args.additional_epochs)
    elif any(value is not None for value in (args.additional_updates,args.additional_epochs,args.best_checkpoint,args.resume_sha256,args.best_checkpoint_sha256)) or args.finalize:
        parser.error('resume options require --resume')
    report=full_run(args)
    print(json.dumps(dict(status=report['status'],output=args.output,elapsed_seconds=report['elapsed_seconds'])),flush=True)


if __name__=='__main__':
    main()
