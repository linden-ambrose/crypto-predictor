"""One approved high-resolution pass; exact update commits and streamed evaluation.

The CLI requires the canonical inherited GPU lock and external approval bridge.
CPU helpers do not authorize jobs. No holdout prediction, auto-resume or retry.
"""
import argparse
import copy
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import threading
import time
import traceback

import numpy as np

Z80 = 1.2815515655446004
FORMAT = 'ltc-highres-full-v1'
CLIPPING = dict(mean=None, variance=None)
MIN_UPDATE_FREE_MIB = 512


class IncompleteRun(RuntimeError):
    pass


class ResourceBlocked(IncompleteRun):
    pass


class Caps:
    """Overall and model-ready train/dev deadlines; daemon hard-exits blocked work."""
    def __init__(self, output, overall=8390., train_dev=6300., clock=time.monotonic, hard=True):
        self.root=Path(output);self.clock=clock;self.started=clock();self.overall_end=self.started+overall
        self.train_seconds=train_dev;self.train_end=None;self.progress=dict(phase='preflight',durable_updates=0)
        self.runtime_cache={};self.allocator_cache={};self.telemetry_sampler=None
        self.memory_guard=None;self.guard_lock=threading.RLock();self.gpu_terminal=False
        self.done=threading.Event();self.wake=threading.Event();self.hard=hard
        self.thread=threading.Thread(target=self._watch,name='full-run-hard-cap',daemon=True)
        if hard:self.thread.start()
    def cache_runtime(self,**fields):
        self.runtime_cache=dict(self.runtime_cache,runtime_phase=self.progress.get('phase'),**fields)
    def hard_diagnostics(self,guard=None):
        guard=guard or self.memory_guard
        sampler=getattr(guard,'sampler',None) or self.telemetry_sampler
        telemetry=sampler.diagnostics() if callable(getattr(sampler,'diagnostics',None)) else None
        return dict(runtime=copy.deepcopy(self.runtime_cache),allocator_budget=copy.deepcopy(self.allocator_cache),telemetry=telemetry)
    def model_ready(self):
        self.train_end=min(self.train_end or float('inf'),self.clock()+self.train_seconds);self.wake.set()
    def training_complete(self):
        self.train_end=None;self.wake.set()
    def end(self):
        return min(self.overall_end,self.train_end) if self.train_end is not None else self.overall_end
    def remaining(self):return max(0.,self.end()-self.clock())
    def check(self):
        with self.guard_lock:
            guard=self.memory_guard
            if guard is not None:guard.check()
        if self.clock()>=self.end():raise IncompleteRun('approved phase/overall deadline reached')
    def mark(self,phase,**fields):
        self.progress=dict(self.progress,phase=phase,**fields)
        write_json(self.root/'progress.json',dict(self.progress,elapsed_seconds=self.clock()-self.started))
    def _watch(self):
        while not self.done.is_set():
            wait=max(0,self.end()-self.clock())
            if self.memory_guard is not None:wait=min(wait,.1)
            if self.wake.wait(wait):self.wake.clear();continue
            if self.done.is_set():return
            with self.guard_lock:
                guard=self.memory_guard
                if guard is not None:
                    try:guard.check()
                    except Exception as error:
                        receipt=dict(status='incomplete_memory_cap',error_type=type(error).__name__,error=str(error),
                            progress=self.progress,elapsed_seconds=self.clock()-self.started,full_comparison_complete=False,exit_code=125,diagnostics=self.hard_diagnostics(guard))
                        try:
                            write_json(self.root/'memory-cap.json',receipt);write_json(self.root/'manifest.json',receipt)
                        finally:os._exit(125)
            if self.clock()<self.end():continue
            self._expire()
    def terminal_memory_transition(self,*,gpu_work_complete,original_error=None):
        """End memory polling only after GPU completion; deadline remains active.

        A successful run requires a fresh final sample. An already failed run
        retains its original error and records any final telemetry failure as
        auxiliary evidence instead of a spurious stopped-sampler stale exit.
        """
        if not gpu_work_complete:raise ValueError('cannot detach memory guard during GPU work')
        with self.guard_lock:guard=self.memory_guard
        validation=dict(status='not_applicable')
        problem=None
        if guard is not None and original_error is None:
            try:guard.fresh(self.clock())
            except Exception as error:problem=error
        with self.guard_lock:
            guard=self.memory_guard
            if guard is not None:
                try:
                    if problem is not None:raise problem
                    guard.check();validation=dict(status='PASS',last_sample=dict(guard.sampler.samples[-1]) if guard.sampler.samples else None)
                except Exception as error:
                    problem=error;validation=dict(status='FAIL',error_type=type(error).__name__,error=str(error))
                self.memory_guard=None
            self.gpu_terminal=True
        self.wake.set()
        self.check()  # deadline-only checks continue throughout terminal IO
        if problem is not None and original_error is None:raise problem
        return dict(gpu_work_complete=True,terminal_monotonic=self.clock(),final_telemetry=validation,
                    original_error_preserved=original_error is not None)

    def _expire(self):
        receipt=dict(status='incomplete_time_cap',progress=self.progress,
            elapsed_seconds=self.clock()-self.started,exit_code=124,full_comparison_complete=False,diagnostics=self.hard_diagnostics())
        try:
            write_json(self.root/'hard-cap.json',receipt)
            write_json(self.root/'manifest.json',receipt)
        finally:os._exit(124)
    def snapshot(self):
        return dict(overall_end=self.overall_end,train_end=self.train_end,started=self.started)
    def restore(self,record):
        # Same-host monotonic deadlines persist; an approved resume never resets caps.
        self.overall_end=min(self.overall_end,record['overall_end'])
        if record['train_end'] is not None:
            self.train_end=min(self.train_end or record['train_end'],record['train_end'])
        self.started=record['started'];self.wake.set();self.check()
    def finish(self):
        if self.hard and self.clock()>=self.end():self._expire()
        self.check();self.done.set();self.wake.set()
        if self.hard:self.thread.join(timeout=1)


def write_json(path,value):
    from scripts.highres_probe import durable_json
    durable_json(path,json_value(value))


def json_value(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {key:json_value(v) for key,v in value.items()}
    if isinstance(value,(list,tuple)):return [json_value(v) for v in value]
    return value


def validated_schedule(path):
    schedule=json.loads(Path(path).read_text())
    exact=dict(seed=7,microbatch=1,effective_batch=256,fit_origins=13116,fit_feature_rows=13119,
        excluded_no_mature_targets=3,updates=52,final_update_origins=60,final_update_valid_cells=178,
        development_rows=2205,development_updates=[13,26,39,52],calibration_rows=2204,validation_origins=4176,
        variance_floor=1e-4,uncertainty_weight=1.,train_dev_cap_seconds=6300,overall_cap_seconds=8400,
        checkpoint_every_updates=1,minimum_first_update_free_mib=MIN_UPDATE_FREE_MIB)
    backend=schedule.get('memory_backend','gpu_native_adam_fp32')
    from .highres_memory import ADAMW_BACKEND,ADAMW_PRESET,GPU_ACCUM_ADAMW_BACKEND
    adamw_backends=(ADAMW_BACKEND,GPU_ACCUM_ADAMW_BACKEND)
    if backend not in ('cpu_accumulated_native_adam_fp32_v1',*adamw_backends,'gpu_native_adam_fp32'):raise ValueError('unknown optimizer memory backend')
    if backend in adamw_backends:
        exact.update(development_updates=[0,13,26,39,52],initial_checkpoint_eligible=True,
            selection_minimum_delta=0.,selection_tie_break='earliest',scheduler=None,experiment_version='ltc-full-constant-adamw-v1')
    if backend in ('cpu_accumulated_native_adam_fp32_v1',*adamw_backends) or 'maximum_total_device_mib' in schedule:
        exact.update(minimum_preload_free_mib=11100,maximum_total_device_mib=11100,
            allocator_non_torch_margin_mib=128,memory_accounting='total_minus_actual_free_including_reserved')
    else:exact.update(minimum_preload_free_mib=11301)
    for key,value in exact.items():
        if schedule.get(key)!=value:raise ValueError('approved schedule mismatch: '+key)
    approved=ADAMW_PRESET if backend in adamw_backends else dict(type='Adam',lr=.001,weight_decay=.0001,foreach=False)
    if schedule.get('optimizer')!=approved:
        raise ValueError('approved explicit optimizer/foreach preset required')
    return schedule


def eligible_rows(store,partition):
    if partition not in ('fit','dev','calibration','validation'):raise ValueError('holdout access forbidden')
    rows=np.asarray(store['partitionindices'][partition],dtype=np.int64)
    return rows[np.asarray(store['validlabels'][rows],dtype=bool).any(axis=1)]


def batch(store,rows,scales,device):
    """Mask targets before normalization; zero unavailable feature cells."""
    import torch
    rows=np.asarray(rows,dtype=np.int64)
    x=np.array(store['features'][rows],dtype=np.float32,copy=True)
    missing=np.array(store['missingness'][rows],dtype=bool,copy=True)
    valid=np.array(store['validlabels'][rows],dtype=bool,copy=True)
    target=np.array(store['targets'][rows],dtype=np.float32,copy=True)
    if not np.isfinite(x[~missing]).all() or not np.isfinite(target[valid]).all():raise ValueError('nonfinite observed input/valid target')
    x=np.where(missing,0,x)
    target=np.where(valid,target,0)/np.asarray(scales,dtype=np.float32)
    return tuple(torch.as_tensor(v,device=device) for v in (x,missing,target,valid))


def parameter_groups(model):
    groups=dict(mean=[],variance=[]);names=dict(mean=[],variance=[])
    for name,p in model.named_parameters():
        if not p.requires_grad:continue
        family='variance' if name.startswith('head.variance_head.') else 'mean'
        groups[family].append(p);names[family].append(name)
    if not groups['mean'] or not groups['variance']:raise ValueError('both disjoint mean/variance parameter groups required')
    return groups,names


def gradient_evidence(model,optimizer=None):
    import torch
    from .highres_memory import finite_chunks
    _,names=parameter_groups(model);norms={}
    cpu_gradients=optimizer.gradients() if hasattr(optimizer,'gradients') else None
    for name,p in model.named_parameters():
        if p.requires_grad:
            gradient=cpu_gradients[name] if cpu_gradients is not None else p.grad
            if gradient is None or not finite_chunks(gradient):raise RuntimeError('missing/nonfinite gradient: '+name)
            norms[name]=gradient.norm().item()
            if not math.isfinite(norms[name]):raise RuntimeError('nonfinite gradient norm: '+name)
    for prefix in ('encoder.','head.mean_head.','head.variance_head.'):
        if not any(v>0 for n,v in norms.items() if n.startswith(prefix)):raise RuntimeError('zero required gradient family: '+prefix)
    if any(p.requires_grad or p.grad is not None for p in model.backbone.parameters()):raise RuntimeError('frozen backbone gradient/trainability changed')
    return dict(norms=norms,groups=names,clipping=CLIPPING)


def accumulated_backward(model,store,window,scales,device,caps,optimizer=None,event_callback=None):
    """Each valid-cell mean is weighted by actual update cells, including partial tails."""
    from .mean_variance import mean_variance_loss
    count=int(np.asarray(store['validlabels'][window],dtype=bool).sum())
    if count<=0:raise ValueError('empty valid-cell update')
    totals=dict(total=0.,point=0.,uncertainty=0.)
    deferred=getattr(optimizer,'defer_metrics',False);metric_rows=[]
    sigma=dict(cells=0,sum=0.,minimum=None,maximum=None,floor_saturated=0,units='standardized',floor=model.head.variance_floor)
    for microstep,row in enumerate(window):
        caps.cache_runtime(microstep_in_update=microstep+1,completed_microsteps_in_update=microstep,origin_index=int(row),stage='microstep_forward')
        caps.check();x,missing,y,valid=batch(store,[row],scales,device)
        if event_callback:event_callback('forward_start')
        mu,rho=model(x,missing)
        if event_callback:event_callback('forward_end')
        losses=mean_variance_loss(mu,rho,y,valid,variance_floor=model.head.variance_floor)
        # Masks are already in the immutable host store; no GPU scalar transfer.
        micro_valid_cells=(int(np.asarray(store['validlabels'][int(row)],dtype=bool).sum())
            if deferred else int(valid.sum().item()));weight=micro_valid_cells/count
        scalar_losses=None if deferred else {key:float(value.detach()) for key,value in losses.items()}
        if deferred:
            import torch
            metrics=[losses[key].detach()*weight for key in totals]
        if getattr(optimizer,'constant_adamw',False):
            from .mean_variance import variance_from_rho
            variance=variance_from_rho(rho.detach()[valid],model.head.variance_floor)
            sd=variance.sqrt();sigma['cells']+=int(sd.numel())
            if deferred:
                metrics.extend([sd.sum(),sd.min(),sd.max(),(variance<=model.head.variance_floor*(1+.001)).sum()])
            else:
                lo=float(sd.min());hi=float(sd.max());sigma['sum']+=float(sd.sum())
                sigma['minimum']=lo if sigma['minimum'] is None else min(sigma['minimum'],lo)
                sigma['maximum']=hi if sigma['maximum'] is None else max(sigma['maximum'],hi)
                sigma['floor_saturated']+=int((variance<=model.head.variance_floor*(1+.001)).sum())
            del variance,sd
        if deferred:metric_rows.append(torch.stack(metrics))
        caps.cache_runtime(stage='microstep_backward',loss=scalar_losses,valid_cells=micro_valid_cells,update_valid_cells=count)
        if event_callback:event_callback('backward_start')
        (losses['total']*weight).backward()
        if event_callback:event_callback('backward_end')
        if hasattr(optimizer,'accumulate_gradients'):optimizer.accumulate_gradients()
        if not deferred:
            for key in totals:totals[key]+=scalar_losses[key]*weight
        caps.cache_runtime(stage='microstep_complete',completed_microsteps_in_update=microstep+1,
            weighted_losses=None if deferred else dict(totals),metrics_pending=deferred)
        del x,missing,y,valid,mu,rho,losses
        caps.check()
    if deferred:
        # At most 256x7 detached scalars, no retained forward/backward graph.
        values=torch.stack(metric_rows).to('cpu').double()
        if not torch.isfinite(values).all():raise RuntimeError('nonfinite update metrics')
        totals={key:float(values[:,i].sum()) for i,key in enumerate(totals)}
        if sigma['cells']:
            sigma.update(sum=float(values[:,3].sum()),minimum=float(values[:,4].min()),
                maximum=float(values[:,5].max()),floor_saturated=int(values[:,6].sum()))
        optimizer.finalize_gradients();caps.check()
        caps.cache_runtime(stage='update_metrics_complete',weighted_losses=dict(totals),metrics_pending=False)
    result=dict(valid_cells=count,origins=len(window),losses=totals)
    if sigma['cells']:
        sigma['mean']=sigma.pop('sum')/sigma['cells'];sigma['floor_fraction']=sigma['floor_saturated']/sigma['cells'];result['sigma']=sigma
    return result


def point_development(model,store,scales,device,caps):
    """Complete dev-only standardized point loss, microbatch1, no retained graphs."""
    import torch
    if str(device).startswith('cuda'):
        from scripts.gpu_probe import require_launcher_lock
        require_launcher_lock()
    rows=eligible_rows(store,'dev');total=0.;count=0;model.eval();model.backbone.eval()
    with torch.no_grad():
        for row in rows:
            caps.check();x,missing,y,valid=batch(store,[row],scales,device);mu,rho=model(x,missing)
            selected_mu,selected_y=mu[valid].float(),y[valid].float()
            if not torch.isfinite(selected_mu).all():raise RuntimeError('nonfinite dev mean')
            total+=float((.5*(selected_y-selected_mu).square()).sum().cpu());count+=int(valid.sum())
            del x,missing,y,valid,mu,rho,selected_mu,selected_y
    if not count:raise ValueError('no valid dev cells')
    return dict(point=total/count,origins=len(rows),valid_cells=count)


def identity_record(store,schedule,scales,model,alignment,path):
    root=Path(__file__).resolve().parents[1]
    source_paths=[Path(__file__),root/'crypto_predictor/highres_model.py',root/'crypto_predictor/highres_features.py',
        root/'crypto_predictor/highres_contracts.py',root/'crypto_predictor/mean_variance.py',
        root/'crypto_predictor/phi4_schedule.py',root/'crypto_predictor/ltc_target_comparison.py',root/'crypto_predictor/highres_memory.py',
        root/'scripts/highres_probe.py',root/'scripts/phi4_probe.py',root/'scripts/gpu_probe.py',root/'crypto_predictor/systems.py']
    return dict(schedule=schedule,schedule_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        source_hashes={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
        data=store['metadata'],mean=np.asarray(store['mean']).tolist(),std=np.asarray(store['std']).tolist(),
        scales=np.asarray(scales).tolist(),model=model.checkpoint_metadata(),alignment=alignment,
        clipping=CLIPPING,optimizer=schedule['optimizer'],scheduler=None,
        precision='FP32 custom encoder/loss; frozen official Phi4 NF4/double-quant/BF16; no backbone offload',
        memory_backend=schedule.get('memory_backend','gpu_native_adam_fp32'),
        memory_rounding=('FP32 native model .grad additions; once-per-update CPU transfer; CPU shadow AdamW decoupled decay'
            if schedule.get('memory_backend')=='gpu_accumulated_cpu_adamw_fp32_v1' else
            'FP32 CPU fixed-order gradient additions; AdamW uses decoupled decay distinct from legacy Adam'
            if constant_contract(schedule) is not None else 'FP32 CPU fixed-order gradient additions/native Adam may differ in rounding from CUDA; no objective/preset change'),
        minimum_update_free_mib=MIN_UPDATE_FREE_MIB,selection=dict(criterion='standardized point only',minimum_delta=schedule.get('selection_minimum_delta',1e-4),
            patience=3,ties='earliest',full_pass_required=True))


def constant_contract(schedule):
    from .highres_memory import ADAMW_BACKEND,ADAMW_PRESET,GPU_ACCUM_ADAMW_BACKEND
    if schedule.get('memory_backend') not in (ADAMW_BACKEND,GPU_ACCUM_ADAMW_BACKEND):return None
    if schedule.get('optimizer')!=ADAMW_PRESET or schedule.get('scheduler','missing') is not None:
        raise ValueError('constant AdamW preset/scheduler differs')
    if schedule.get('initial_checkpoint_eligible') is not True or schedule.get('selection_minimum_delta')!=0 or schedule.get('selection_tie_break')!='earliest':
        raise ValueError('constant AdamW initialization/selection differs')
    events=schedule['development_updates']
    if events!=sorted(set(events)) or not events or events[0]!=0 or events[-1]!=schedule['updates']:
        raise ValueError('constant AdamW development boundaries differ')
    keys=('memory_backend','optimizer','scheduler','initial_checkpoint_eligible','selection_minimum_delta','selection_tie_break',
          'seed','effective_batch','fit_origins','development_rows','updates','development_updates','final_update_origins','final_update_valid_cells')
    return {key:copy.deepcopy(schedule[key]) for key in keys}


def save_checkpoint(model,optimizer,state,identity,path,device,selected=False):
    from .phi4_schedule import atomic_save,custom_state,_cpu,_rng
    payload=dict(format=FORMAT,identity=identity,model=custom_state(model,True),optimizer=_cpu(optimizer.state_dict()),
        scheduler=None,rng=_rng(device),state=copy.deepcopy(state),selected=selected)
    atomic_save(payload,path)
    del payload


def restore_checkpoint(model,optimizer,path,identity,fit_rows,seed,device,schedule,store):
    import torch
    from .phi4_schedule import _restore_rng
    payload=torch.load(path,map_location='cpu',weights_only=False)
    if payload.get('format')!=FORMAT or payload.get('identity')!=identity or payload.get('scheduler') is not None:
        raise ValueError('incompatible immutable checkpoint identity')
    expected={n for n in model.state_dict() if not n.startswith('backbone.')}
    if set(payload['model'])!=expected:raise ValueError('custom checkpoint state incomplete')
    model.load_state_dict(payload['model'],strict=False)
    optimizer.state.clear();optimizer.load_state_dict(payload['optimizer'])
    state=payload['state']
    contract=constant_contract(schedule)
    if contract is not None and state.get('execution_contract')!=contract:raise ValueError('saved constant execution contract differs')
    if type(state['updates']) is not int or not 0<=state['updates']<=schedule['updates'] or type(state['pending_dev']) is not bool:
        raise ValueError('saved update/pending progress differs')
    if state['pending_dev'] and state['updates'] not in schedule['development_updates']:raise ValueError('saved pending development boundary differs')
    expected_permutation=np.random.default_rng(seed).permutation(fit_rows)
    if not np.array_equal(state['permutation'],expected_permutation):raise ValueError('saved sampler/permutation differs')
    offset=min(state['updates']*schedule['effective_batch'],len(fit_rows))
    if state['offset']!=offset or state['examples']!=offset or state['microsteps']!=offset:
        raise ValueError('saved sampler offset differs')
    expected_cells=int(np.asarray(store['validlabels'][expected_permutation[:offset]],dtype=bool).sum())
    if state['valid_cells_completed']!=expected_cells:raise ValueError('saved valid-cell progress differs')
    events=[event['update'] for event in state['dev_events']]
    expected_events=[update for update in schedule['development_updates'] if update<state['updates'] or (update==state['updates'] and not state['pending_dev'])]
    if events!=expected_events:raise ValueError('saved development progress differs')
    if contract is not None:
        if len(state.get('update_events',[]))!=state['updates'] or [e['update'] for e in state['update_events']]!=list(range(1,state['updates']+1)):
            raise ValueError('saved committed update log differs')
        from .highres_memory import ADAMW_PRESET
        for event in state['update_events']:
            start=(event['update']-1)*schedule['effective_batch'];window=expected_permutation[start:start+schedule['effective_batch']]
            if event.get('learning_rates')!=ADAMW_PRESET['learning_rates'] or event.get('clipping_applied') is not False:
                raise ValueError('saved committed rate/clipping log differs')
            if event.get('origins')!=len(window) or event.get('microsteps')!=len(window) or event.get('valid_cells')!=int(np.asarray(store['validlabels'][window],dtype=bool).sum()):
                raise ValueError('saved committed cell/count log differs')
        best=None;best_update=None
        for event in state['dev_events']:
            score=event['score']
            if (not math.isfinite(score) or event.get('point')!=score or event.get('partition')!='dev' or event.get('criterion')!='point'
                or event.get('origins')!=len(eligible_rows(store,'dev')) or event.get('valid_cells')!=int(np.asarray(store['validlabels'][eligible_rows(store,'dev')],dtype=bool).sum())):
                raise ValueError('saved development event differs')
            improved=best is None or score<best
            if event['improved']!=improved:raise ValueError('saved selection decision differs')
            if improved:best=score;best_update=event['update']
        initial=state['dev_events'][0]['score'] if state['dev_events'] else None
        if state['best_score']!=best or state['best_update']!=best_update or state.get('initial_point')!=initial:
            raise ValueError('saved initial/best eligibility differs')
        if any(event.get('point_change_from_initial')!=event['score']-initial for event in state['dev_events']):
            raise ValueError('saved development baseline change differs')
    _restore_rng(payload['rng'],device)
    del payload
    return state


def run_updates(model,store,schedule,identity,output,scales,*,device='cpu',resume=None,caps=None,evaluator=None,progress=None,after_update=None):
    """Commit only complete optimizer updates; pending dev replays before further fitting."""
    import torch
    if str(device).startswith('cuda'):
        from scripts.gpu_probe import require_launcher_lock
        require_launcher_lock()
    root=Path(output);root.mkdir(parents=True,exist_ok=True)
    caps=caps or Caps(root,hard=False)
    fit=eligible_rows(store,'fit');dev=eligible_rows(store,'dev')
    if len(fit)!=schedule['fit_origins'] or len(dev)!=schedule['development_rows']:raise ValueError('full fit/dev admission count changed')
    groups,names=parameter_groups(model)
    contract=constant_contract(schedule)
    if contract is not None:
        from .highres_memory import CPUAdamW,GPUAccumulatedCPUAdamW,GPU_ACCUM_ADAMW_BACKEND
        cls=GPUAccumulatedCPUAdamW if schedule['memory_backend']==GPU_ACCUM_ADAMW_BACKEND else CPUAdamW
        optimizer=cls(model,schedule['optimizer']);optimizer.progress_callback=lambda values:caps.cache_runtime(**values)
    elif schedule.get('memory_backend')=='cpu_accumulated_native_adam_fp32_v1':
        from .highres_memory import CPUAdam
        optimizer=CPUAdam(model)
        optimizer.progress_callback=lambda values:caps.cache_runtime(**values)
    else:
        optimizer=torch.optim.Adam([{'params':groups['mean']},{'params':groups['variance']}],lr=.001,weight_decay=.0001,foreach=False)
    if resume:
        state=restore_checkpoint(model,optimizer,resume,identity,fit,schedule['seed'],device,schedule,store)
        caps.restore(state['budget'])
    else:
        random.seed(schedule['seed']);np.random.seed(schedule['seed']);torch.manual_seed(schedule['seed'])
        if str(device).startswith('cuda'):torch.cuda.manual_seed_all(schedule['seed'])
        state=dict(permutation=np.random.default_rng(schedule['seed']).permutation(fit),offset=0,examples=0,
            microsteps=0,updates=0,pending_dev=False,best_score=None,best_update=None,stale=0,dev_events=[],
            valid_cells_completed=0,phase_seconds={},first_update=None,selection_complete=False)
        if contract is not None:
            state.update(execution_contract=contract,pending_dev=True,initial_point=None,update_events=[])
            state['budget']=caps.snapshot();save_checkpoint(model,optimizer,state,identity,root/'latest.pt',device)
    durable_update=state['updates'];candidate=None;completed_candidate=None
    def emit(phase,**fields):
        caps.mark(phase,durable_updates=durable_update,**fields)
        if progress:progress(dict(phase=phase,**fields))
    try:
        if contract is not None:
            write_json(root/'updates.json',state['update_events'])
        while state['offset']<len(fit) or state['pending_dev']:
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
                    microsteps=len(window),update=candidate,cumulative_examples=state['examples']+len(window))
                evidence['gradients']['group_norms']={family:math.sqrt(sum(value**2 for name,value in gradients['norms'].items() if name in members))
                    for family,members in optimizer.group_names.items()}
            if after_update: evidence['memory']=after_update(candidate,optimizer)
            state['phase_seconds']['training']=state['phase_seconds'].get('training',0)+evidence['seconds']
            state['offset']+=len(window);state['examples']+=len(window);state['microsteps']+=len(window);state['updates']=candidate
            state['valid_cells_completed']+=evidence['valid_cells'];state['pending_dev']=candidate in schedule['development_updates']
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
        if state['updates']!=schedule['updates'] or [e['update'] for e in state['dev_events']]!=schedule['development_updates']:
            raise IncompleteRun('pass/development events incomplete')
        final_window=state['permutation'][-schedule['final_update_origins']:]
        if len(final_window)!=schedule['final_update_origins'] or state['last_update']['valid_cells']!=schedule['final_update_valid_cells']:
            raise ValueError('final partial-window normalization differs')
        state['selection_complete']=True;state['budget']=caps.snapshot()
        state['budget']['train_end']=None  # future resume has no remaining fit/dev work; current save stays capped
        save_checkpoint(model,optimizer,state,identity,root/'latest.pt',device)
        return dict(state=state,optimizer=optimizer,status='complete_pass')
    except Exception as error:
        optimizer.zero_grad(set_to_none=True)
        write_json(root/'training-failure.json',dict(status='incomplete',error_type=type(error).__name__,error=str(error),
            durable_updates=durable_update,candidate_requested=candidate,candidate_completed_not_durable=completed_candidate,
            full_comparison_complete=False,policy='previous atomic checkpoints preserved; no retry/automatic resume'))
        raise


def stream_predictions(model,store,rows,scales,device,caps,path,partition,*,factors=None):
    """CPU JSONL append per microbatch; atomic rename only on complete evaluation."""
    import torch
    from .highres_contracts import HORIZONS
    from .mean_variance import variance_from_rho
    if partition not in ('calibration','validation'):raise ValueError('only prespecified calibration/validation prediction phases')
    if str(device).startswith('cuda'):
        from scripts.gpu_probe import require_launcher_lock
        require_launcher_lock()
    permitted=set(eligible_rows(store,partition).tolist())
    rows=np.asarray(rows,dtype=np.int64)
    if len(set(rows.tolist()))!=len(rows) or not set(rows.tolist())<=permitted:raise ValueError('evaluation rows out of permitted scope')
    path=Path(path);partial=path.with_name(path.name+'.partial');written=0
    model.eval();model.backbone.eval();factors=np.ones(3) if factors is None else np.asarray(factors,dtype=float)
    with partial.open('w') as stream,torch.no_grad():
        for row in rows:
            caps.check();x,missing,_,valid=batch(store,[row],scales,device)
            mu,rho=model(x,missing);v=variance_from_rho(rho,model.head.variance_floor)
            mean=mu[0].float().cpu().numpy()*scales;sigma=v[0].sqrt().cpu().numpy()*scales
            raw_v=v[0].cpu().numpy();mask=valid[0].cpu().numpy()
            if not np.isfinite(mean[mask]).all() or not np.isfinite(sigma[mask]).all() or (sigma[mask]<=0).any():raise RuntimeError('invalid streamed Gaussian prediction')
            origin=int(store['origins'][row]);forecast=int(store['forecasts'][row])
            for h,horizon in enumerate(HORIZONS):
                if not mask[h]:continue
                target=float(store['targets'][row,h]);endpoint=int(store['label_endpoints'][row,h])
                modes=('raw','calibrated') if partition=='validation' else ('raw',)
                for mode in modes:
                    sd=float(sigma[h]*(factors[h] if mode=='calibrated' else 1))
                    record=dict(asset='LTC-USD',horizon=horizon,origin_timestamp=origin,forecast_timestamp=forecast,
                        label_endpoint=endpoint,label_available=endpoint+60,label_valid=True,valid_horizons=mask.tolist(),
                        center=float(mean[h]),mean=float(mean[h]),sigma=sd,distribution='gaussian',gaussian=True,
                        lower=float(mean[h])-Z80*sd,upper=float(mean[h])+Z80*sd,target=target,
                        mode=mode,model_id='highres-phi4-seed7-'+mode,split_id=partition+'-'+('2024Q4' if partition=='calibration' else '2025H1'),
                        seed=7,training_cutoff=1719792000,fit_cutoff=1719792000,selection_cutoff=1727740800,dataset_id=store['metadata']['data_version'],
                        raw_standardized_variance=float(raw_v[h]),variance_floor=model.head.variance_floor,
                        raw_variance_floor_saturated=bool(raw_v[h]<=model.head.variance_floor*(1+.001)),
                        variance_floor_saturated=bool(raw_v[h]<=model.head.variance_floor*(1+.001)),
                        raw_sigma=float(sigma[h]),calibration_factor=float(factors[h]) if mode=='calibrated' else 1.,
                        target_scale=float(scales[h]),source_granularity_seconds=300)
                    stream.write(json.dumps(record,allow_nan=False)+'\n');written+=1
            del x,missing,valid,mu,rho,v,mean,sigma,raw_v,mask
        stream.flush();os.fsync(stream.fileno())
    caps.check();os.replace(partial,path)
    directory=os.open(path.parent,os.O_RDONLY)
    try:os.fsync(directory)
    finally:os.close(directory)
    return dict(origins=len(rows),records=written,path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def read_records(path):
    with Path(path).open() as stream:return [json.loads(line) for line in stream if line.strip()]


def fit_calibration(path,output):
    from .highres_contracts import HORIZONS
    rows=read_records(path);ratios={h:[] for h in HORIZONS}
    for row in rows:
        if row['split_id']!='calibration-2024Q4' or row['mode']!='raw' or not row['label_valid']:
            raise ValueError('calibration factor input must be raw Q4 matured records')
        ratio=abs(row['target']-row['mean'])/row['sigma']
        if not math.isfinite(ratio):raise ValueError('nonfinite calibration ratio')
        ratios[row['horizon']].append(ratio)
    if any(not ratios[h] for h in HORIZONS):raise ValueError('missing calibration horizon')
    factors=[max(float(np.quantile(ratios[h],.8)/Z80),1e-6) for h in HORIZONS]
    record=dict(factors=factors,counts=[len(ratios[h]) for h in HORIZONS],ratios={str(h):ratios[h] for h in HORIZONS},
        source_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),quantile=.8,quantile_method='linear',
        gaussian_z80=Z80,factor_floor=1e-6,policy='Q4 only; frozen factors; point predictions/checkpoint unchanged')
    write_json(Path(output)/'calibration.json',record)
    return np.asarray(factors)


def common_validation_rows(canonical,store,expected):
    from .highres_contracts import HORIZONS
    groups={}
    for record in canonical:
        if record['asset']!='LTC-USD' or not record['label_valid']:raise ValueError('invalid canonical comparison record')
        if not 1735689600<=record['origin_timestamp']<1751328000:raise ValueError('non-H1 comparison record')
        groups.setdefault(record['model_id'],set()).add((record['origin_timestamp'],record['horizon']))
    if not groups:raise ValueError('no approved archived comparison records')
    common=set.intersection(*groups.values());origins={t for t,h in common if all((t,x) in common for x in HORIZONS)}
    rows=eligible_rows(store,'validation')
    rows=np.asarray([r for r in rows if int(store['origins'][r]) in origins and np.asarray(store['validlabels'][r]).all()],dtype=np.int64)
    if len(rows)!=expected:raise ValueError('canonical common-origin count differs from approved schedule')
    keys={(int(store['origins'][r]),h) for r in rows for h in HORIZONS}
    canonical=[record for record in canonical if (record['origin_timestamp'],record['horizon']) in keys]
    return rows,canonical


def comparison_module():
    module=importlib.import_module('crypto_predictor.ltc_target_comparison')
    for name in ('canonical_records','metrics','paired_block_differences'):
        if not callable(getattr(module,name,None)):raise ValueError('approved comparison API missing: '+name)
    return module


def sampled_headroom(samples,errors,minimum_mib=MIN_UPDATE_FREE_MIB):
    """Use observed free directly: vendor total minus used includes reserved gaps."""
    minimum=min((sample['free_bytes'] for sample in samples),default=None)
    return dict(sampled_minimum_free_bytes=minimum,sampled_interval_seconds=.1,samples=len(samples),
        sample_errors=list(errors),minimum_required_free_bytes=minimum_mib*1024**2,
        safety_pass=minimum is not None and not errors and minimum>=minimum_mib*1024**2)


def load_qa_replay(script,expected_sha256):
    """Load only the fixed independently reviewed MAIN oracle, from verified bytes.

    The external fixed host bridge authorizes and binds this source. This local
    check never accepts provider code, arbitrary paths or execution permission.
    """
    import importlib.util
    from .systems import project_root
    fixed=project_root()/ 'tests' / 'qa_ltc_full_predictions.py'
    candidate=Path(script)
    if not candidate.is_absolute() or candidate!=fixed or candidate.is_symlink() or not candidate.is_file():
        raise ValueError('QA replay must be the fixed MAIN/tests/qa_ltc_full_predictions.py regular file')
    if not isinstance(expected_sha256,str) or len(expected_sha256)!=64 or any(c not in '0123456789abcdef' for c in expected_sha256):
        raise ValueError('exact lowercase QA replay SHA256 required')
    source=candidate.read_bytes();observed=hashlib.sha256(source).hexdigest()
    if observed!=expected_sha256:raise ValueError('QA replay source SHA256 mismatch')
    spec=importlib.util.spec_from_file_location('ltc_full_qa_predictions',candidate)
    module=importlib.util.module_from_spec(spec)
    # Compile precisely the hashed bytes instead of reopening a potentially changed source.
    exec(compile(source,str(candidate),'exec'),module.__dict__)
    callback=getattr(module,'verify_predictions',None)
    if not callable(callback):raise ValueError('reviewed QA replay callable missing')
    return dict(callback=callback,path=str(candidate),sha256=observed)


def run_qa_replay(oracle,model,store,scales,selected_checkpoint,calibration_path,validation_path,output_path,caps,device):
    """Call the reviewed six-origin oracle with the same selected backbone, no graph."""
    import torch
    caps.check()
    if hashlib.sha256(Path(oracle['path']).read_bytes()).hexdigest()!=oracle['sha256']:
        raise ValueError('QA replay source changed after preflight')
    if str(device).startswith('cuda'):
        from scripts.gpu_probe import require_launcher_lock
        require_launcher_lock()
    model.eval();model.backbone.eval();started=time.monotonic()
    with torch.no_grad():
        receipt=oracle['callback'](model,store,scales,selected_checkpoint,calibration_path,validation_path,output_path,caps,device)
    caps.check()
    if not isinstance(receipt,dict) or receipt.get('status')!='PASS':
        raise RuntimeError('independent selected-checkpoint prediction replay did not PASS')
    path=Path(output_path)
    if not path.is_file():raise RuntimeError('independent selected-checkpoint prediction replay receipt missing')
    saved=json.loads(path.read_text())
    if saved!=receipt:raise RuntimeError('independent selected-checkpoint replay receipt differs from returned evidence')
    return dict(status='PASS',source_path=oracle['path'],source_sha256=oracle['sha256'],
                receipt_path=str(path),receipt_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),seconds=time.monotonic()-started)


def initial_host_memory(minimum_free):
    response=subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,memory.used,memory.free','--format=csv,noheader,nounits'],
        capture_output=True,text=True,timeout=3,check=True)
    lines=response.stdout.strip().splitlines()
    if len(lines)!=1:raise ValueError('exact single GPU required')
    name,total,used,free=[v.strip() for v in lines[0].split(',')]
    if 'RTX 5070' not in name or int(free)<minimum_free:raise ValueError('fresh locked preload GPU free-memory gate failed')
    processes=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=3,check=True)
    pids=[int(v.strip()) for v in processes.stdout.splitlines() if v.strip()]
    if any(pid!=os.getpid() for pid in pids):raise ValueError('competing GPU compute process; never preempt other jobs')
    return dict(name=name,total_mib=int(total),used_mib=int(used),free_mib=int(free),compute_pids=pids)


def attempt_limits(train_dev=6300.,overall=8400.):
    if not math.isfinite(train_dev) or not 0<train_dev<=6300:
        raise ValueError('attempt train/dev cap must be positive and <=6300s')
    if not math.isfinite(overall) or not 10<overall<=8400:
        raise ValueError('attempt overall cap must exceed10s cleanup reserve and be <=8400s')
    return dict(train_dev_seconds=train_dev,overall_seconds=overall,process_hard_seconds=overall-10.,cleanup_reserve_seconds=10.)


def full_run(args):
    """CLI integration; missing comparison/target approval blocks before official loading."""
    root=Path(args.output)
    root.mkdir(parents=True,exist_ok=bool(args.resume))
    limits=attempt_limits(getattr(args,'train_dev_cap_seconds',6300.),getattr(args,'overall_cap_seconds',8400.))
    caps=Caps(root,overall=limits['process_hard_seconds'],train_dev=limits['train_dev_seconds'])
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
        comparison=comparison_module()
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
        canonical=comparison.canonical_records(args.baseline_predictions,store,alignment)
        val_rows,canonical=common_validation_rows(canonical,store,schedule['validation_origins'])
        native=np.asarray(store['validlabels'][store['partitionindices']['validation']]).sum(axis=0)
        report['validation_population']=dict(native_eligible_by_horizon=native.tolist(),common_origins=len(val_rows),
            common_exclusions_by_horizon=(native-len(val_rows)).tolist(),canonical_archived_models=sorted({r['model_id'] for r in canonical}))
        if args.resume:
            import torch
            previous=torch.load(args.resume,map_location='cpu',weights_only=False)
            if previous.get('format')!=FORMAT or previous.get('identity',{}).get('schedule')!=schedule:
                raise ValueError('resume preflight schedule/format differs')
            prior_budget=copy.deepcopy(previous['state']['budget']);del previous
            caps.restore(prior_budget)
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
        identity['qa_replay']=report['qa_replay_source'];report['identity']=identity
        torch.cuda.reset_peak_memory_stats()
        first_sample=len(sampler.samples)
        def after_update(update,optimizer):
            memory=device_snapshot(torch);samples=sampler.samples[first_sample:]
            memory.update(sampled_headroom(samples,sampler.errors))
            memory.update(post_zero_grad_free_bytes=torch.cuda.mem_get_info()[0],adam_state_bytes=tensor_bytes(optimizer.state),
                host_cpu_gradient_bytes=tensor_bytes(list(optimizer.gradients().values())) if hasattr(optimizer,'gradients') else 0)
            return memory
        result=run_updates(model,store,schedule,identity,root,scales,device='cuda',resume=args.resume,caps=caps,after_update=after_update)
        optimizer=result.pop('optimizer');report['training']=result;caps.training_complete()
        # Live gradients and Adam disappear before loading selected CPU checkpoint into this same model.
        optimizer.zero_grad(set_to_none=True);optimizer.state.clear();del optimizer;optimizer=None
        for p in model.parameters():p.grad=None
        torch.cuda.empty_cache();report['allocator_release_before_selected_reload']=device_snapshot(torch)
        caps.mark('selected_reload');selected=torch.load(root/'best.pt',map_location='cpu',weights_only=False)
        if selected['identity']!=identity or not selected['selected']:raise ValueError('selected checkpoint identity differs')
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
        caps.mark('final_fingerprint');report['frozen_after']=guarded_fingerprint(backbone,caps)
        if report['frozen_before']!=report['frozen_after']:raise RuntimeError('frozen backbone changed')
        records=canonical+read_records(root/'predictions.jsonl');caps.mark('comparison_metrics')
        # Archived calibrated forecasts retain legacy calibration provenance in canonical_records.
        evaluation=comparison.metrics(records)
        write_json(root/'metrics.json',evaluation)
        write_json(root/'paired-blocks.json',dict(primary=comparison.paired_block_differences(records,block_hours=336,seed=7,repetitions=1000),
            weekly_sensitivity=comparison.paired_block_differences(records,block_hours=168,seed=7,repetitions=1000)))
        with (root/'canonical-comparison.jsonl').open('w') as stream:
            for record in records:stream.write(json.dumps(record,allow_nan=False)+'\n')
            stream.flush();os.fsync(stream.fileno())
        report['final_memory']=device_snapshot(torch);report['calibration_factors']=factors.tolist()
        caps.check()
        report.update(status='completed',full_comparison_complete=True,elapsed_seconds=time.monotonic()-caps.started)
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


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('store','weights','schedule','alignment-report','output'):parser.add_argument('--'+name,required=True)
    parser.add_argument('--baseline-predictions',action='append',required=True)
    parser.add_argument('--qa-replay-script',required=True)
    parser.add_argument('--qa-replay-sha256',required=True)
    parser.add_argument('--train-dev-cap-seconds',type=float,default=6300.)
    parser.add_argument('--overall-cap-seconds',type=float,default=8400.)
    parser.add_argument('--resume')
    args=parser.parse_args();report=full_run(args)
    print(json.dumps(dict(status=report['status'],output=args.output,elapsed_seconds=report['elapsed_seconds'])),flush=True)

if __name__=='__main__':main()
