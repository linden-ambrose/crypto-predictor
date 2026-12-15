"""FP32 CPU gradient accumulation/native optimizers and sampled GPU guard.

Model parameters and frozen backbone stay on their original device. This changes
execution/storage of custom gradients and optimizer state. Legacy Adam is retained;
the separately selected v2 AdamW preset explicitly changes to decoupled decay.
"""
import copy
import math
import time
import subprocess
import threading

MIB = 1024**2
BACKEND = 'cpu_accumulated_native_adam_fp32_v1'
ADAMW_BACKEND = 'cpu_accumulated_native_adamw_fp32_v2'
GPU_ACCUM_ADAMW_BACKEND = 'gpu_accumulated_cpu_adamw_fp32_v1'
ADAMW_PRESET = dict(type='AdamW',learning_rates=dict(encoder=.0003,mean=.0003,variance=.0001),
                    weight_decay=.0001,betas=[.9,.999],eps=1e-8,foreach=False)
QUERY_TIMEOUT_SECONDS=2.
SAMPLE_INTERVAL_SECONDS=.1
RECEIPT_AGE_SECONDS=3.  # timeout2 + interval.1 + scheduling allowance.9
FRESH_QUERY_WAIT_SECONDS=5.  # finish prior query + new query + interval/scheduling



class MemoryLimit(RuntimeError):
    pass


def finite_chunks(value,chunk_elements=262144):
    import torch
    flat=value.detach().reshape(-1)
    return all(bool(torch.isfinite(flat[start:start+chunk_elements]).all())
               for start in range(0,len(flat),chunk_elements))


class CPUAdam:
    """Native CPU Adam over FP32 shadow parameters; synchronous microstep transfer."""
    def __init__(self,model,lr=.001,weight_decay=.0001,foreach=False):
        import torch
        if (lr,weight_decay,foreach)!=(.001,.0001,False):raise ValueError('approved Adam preset required')
        self.progress_callback=None
        self.model=model;self.pairs=[];groups={'mean':[],'variance':[]}
        for name,p in model.named_parameters():
            if not p.requires_grad:continue
            if p.dtype!=torch.float32:raise ValueError('CPU Adam requires unchanged FP32 custom parameters')
            shadow=torch.nn.Parameter(p.detach().to('cpu',copy=True),requires_grad=True)
            self.pairs.append((name,p,shadow))
            groups['variance' if name.startswith('head.variance_head.') else 'mean'].append(shadow)
        self.optimizer=torch.optim.Adam([{'params':groups['mean']},{'params':groups['variance']}],
            lr=lr,weight_decay=weight_decay,foreach=False,betas=(.9,.999),eps=1e-8)
        self.timings=dict(gradient_transfer_seconds=0.,cpu_accumulation_seconds=0.,cpu_optimizer_seconds=0.,
                          weight_transfer_seconds=0.,microsteps=0)
    def _progress(self,stage,parameter=None):
        if self.progress_callback:self.progress_callback(dict(stage=stage,parameter=parameter,
            cpu_transfer_optimizer=copy.deepcopy(self.timings)))
    @property
    def state(self):return self.optimizer.state
    @property
    def param_groups(self):return self.optimizer.param_groups
    def zero_grad(self,set_to_none=True):
        self.optimizer.zero_grad(set_to_none=set_to_none)
        for _,p,_ in self.pairs:p.grad=None
    def accumulate_gradients(self):
        for name,p,shadow in self.pairs:
            if p.grad is None:raise RuntimeError('missing GPU/microstep gradient: '+name)
            self._progress('gradient_copy_to_cpu',name)
            start=time.monotonic();gradient=p.grad.detach().to('cpu',dtype=shadow.dtype,non_blocking=False,copy=True)
            self.timings['gradient_transfer_seconds']+=time.monotonic()-start
            p.grad=None
            if not finite_chunks(gradient):raise RuntimeError('nonfinite transferred gradient: '+name)
            start=time.monotonic()
            if shadow.grad is None:shadow.grad=gradient
            else:shadow.grad.add_(gradient)
            self.timings['cpu_accumulation_seconds']+=time.monotonic()-start
            del gradient
        self.timings['microsteps']+=1;self._progress('microstep_cpu_accumulated')
    def gradients(self):return {name:shadow.grad for name,_,shadow in self.pairs}
    def sync_from_model(self):
        import torch
        with torch.no_grad():
            for _,p,shadow in self.pairs:shadow.copy_(p.detach().to('cpu',non_blocking=False))
    def step(self):
        import torch
        if any(shadow.grad is None for _,_,shadow in self.pairs):raise RuntimeError('no complete CPU accumulation')
        self._progress('native_cpu_adamw' if getattr(self,'constant_adamw',False) else 'native_cpu_adam')
        start=time.monotonic();self.optimizer.step();self.timings['cpu_optimizer_seconds']+=time.monotonic()-start
        if any(not finite_chunks(value) for state in self.state.values() for value in state.values() if hasattr(value,'numel')):
            raise RuntimeError('nonfinite native CPU Adam state')
        if any(not finite_chunks(shadow) for _,_,shadow in self.pairs):raise RuntimeError('nonfinite CPU Adam weight')
        start=time.monotonic()
        with torch.no_grad():
            for name,p,shadow in self.pairs:
                self._progress('updated_weight_copy_to_model',name);p.copy_(shadow,non_blocking=False)
        if any(p.device.type=='cuda' for _,p,_ in self.pairs):torch.cuda.synchronize()
        self.timings['weight_transfer_seconds']+=time.monotonic()-start
    def memory_evidence(self):
        def size(t):return 0 if t is None else t.numel()*t.element_size()
        return dict(cpu_master_bytes=sum(size(s) for _,_,s in self.pairs),
            cpu_accumulator_bytes=sum(size(s.grad) for _,_,s in self.pairs),
            model_gradient_bytes=sum(size(p.grad) for _,p,_ in self.pairs),
            cpu_adam_bytes=sum(size(v) for state in self.state.values() for v in state.values() if hasattr(v,'numel')))
    def metadata(self):
        return dict(backend=BACKEND,version=1,names_shapes=[(name,list(p.shape)) for name,p,_ in self.pairs],
                    dtype='torch.float32',optimizer='torch.optim.Adam',foreach=False,lr=.001,weight_decay=.0001,
                    betas=[.9,.999],eps=1e-8,clipping=None)
    def state_dict(self):
        if any(shadow.grad is not None for _,_,shadow in self.pairs):raise ValueError('partial/uncleared accumulation cannot be checkpointed')
        return dict(memory_backend=self.metadata(),native=self.optimizer.state_dict(),timings=copy.deepcopy(self.timings))
    def load_state_dict(self,state):
        if state.get('memory_backend')!=self.metadata():raise ValueError('incompatible CPU optimizer backend/names/shapes/preset')
        for group in state['native']['param_groups']:
            if (group.get('lr'),group.get('weight_decay'),group.get('foreach'),tuple(group.get('betas',())),group.get('eps'))!=(.001,.0001,False,(.9,.999),1e-8):
                raise ValueError('incompatible native Adam hyperparameters')
        self.sync_from_model()  # caller loaded custom model first; old CPU masters must not survive
        self.optimizer.load_state_dict(state['native']);self.timings=copy.deepcopy(state['timings'])
        self.zero_grad(set_to_none=True)


def adamw_parameter_groups(model):
    """Strict named rate families; shared trainable aliases cannot count twice."""
    groups={key:[] for key in ADAMW_PRESET['learning_rates']};names={key:[] for key in groups};seen=set()
    for name,p in model.named_parameters(remove_duplicate=False):
        if not p.requires_grad:continue
        if id(p) in seen:raise ValueError('duplicate trainable parameter: '+name)
        seen.add(id(p))
        if name.startswith(('encoder.','readout_queries.','asset_embedding.')):family='encoder'
        elif name.startswith('head.mean_head.'):family='mean'
        elif name.startswith('head.variance_head.'):family='variance'
        else:raise ValueError('unknown trainable family: '+name)
        groups[family].append(p);names[family].append(name)
    if any(not group for group in groups.values()):raise ValueError('all three AdamW rate families required')
    return groups,names


class CPUAdamW(CPUAdam):
    """Constant native FP32 CPU AdamW; decay is decoupled, unlike legacy Adam."""
    constant_adamw=True
    def __init__(self,model,preset=None):
        import torch
        if preset is not None and preset!=ADAMW_PRESET:raise ValueError('approved constant AdamW preset required')
        groups,self.group_names=adamw_parameter_groups(model)
        self.progress_callback=None;self.model=model;self.pairs=[];native=[]
        for family,parameters in groups.items():
            shadows=[]
            for name,p in zip(self.group_names[family],parameters):
                if p.dtype!=torch.float32:raise ValueError('CPU AdamW requires unchanged FP32 custom parameters')
                shadow=torch.nn.Parameter(p.detach().to('cpu',copy=True),requires_grad=True)
                self.pairs.append((name,p,shadow));shadows.append(shadow)
            native.append(dict(params=shadows,group_name=family,lr=ADAMW_PRESET['learning_rates'][family]))
        self.optimizer=torch.optim.AdamW(native,weight_decay=.0001,foreach=False,betas=(.9,.999),eps=1e-8)
        self.timings=dict(gradient_transfer_seconds=0.,cpu_accumulation_seconds=0.,cpu_optimizer_seconds=0.,weight_transfer_seconds=0.,microsteps=0)
    def metadata(self):
        return dict(backend=ADAMW_BACKEND,version=2,names_shapes=[(n,list(p.shape)) for n,p,_ in self.pairs],
                    groups=copy.deepcopy(self.group_names),preset=copy.deepcopy(ADAMW_PRESET),dtype='torch.float32',
                    optimizer='torch.optim.AdamW',scheduler=None,clipping=None,decay='decoupled')
    def _validate_native(self,groups,saved=False):
        expected=self.optimizer.state_dict()['param_groups'] if saved else None
        if len(groups)!=3:raise ValueError('constant AdamW group count differs')
        for i,(family,names) in enumerate(self.group_names.items()):
            g=groups[i]
            if (g.get('group_name'),g.get('lr'),g.get('weight_decay'),tuple(g.get('betas',())),g.get('eps'),g.get('foreach'))!=(family,ADAMW_PRESET['learning_rates'][family],.0001,(.9,.999),1e-8,False):
                raise ValueError('constant AdamW group/rate/preset changed')
            for key in ('amsgrad','maximize','capturable','differentiable','fused'):
                if g.get(key) not in (False,None):raise ValueError('constant AdamW execution option changed')
            if saved:
                if g['params']!=expected[i]['params']:raise ValueError('constant AdamW parameter order differs')
            else:
                wanted=[s for n,_,s in self.pairs if n in names]
                if len(g['params'])!=len(wanted) or any(a is not b for a,b in zip(g['params'],wanted)):
                    raise ValueError('constant AdamW parameter membership differs')
    def step(self):
        self._validate_native(self.param_groups);super().step()
    def state_dict(self):
        self._validate_native(self.param_groups);return super().state_dict()
    def load_state_dict(self,state):
        if state.get('memory_backend')!=self.metadata():raise ValueError('incompatible CPU AdamW backend/names/shapes/preset')
        self._validate_native(state['native']['param_groups'],saved=True)
        self.sync_from_model();self.optimizer.load_state_dict(state['native']);self.timings=copy.deepcopy(state['timings'])
        self._validate_native(self.param_groups);self.zero_grad(set_to_none=True)


class GPUAccumulatedCPUAdamW(CPUAdamW):
    """Accumulate in the model's native .grad; CPU masters/moments are unchanged.

    No second device gradient buffer exists. A single boolean synchronization per
    backward preserves immediate nonfinite-gradient rejection; loss validation
    remains in the unchanged objective. Metrics synchronize only after the window.
    """
    defer_metrics=True
    def __init__(self,model,preset=None):
        super().__init__(model,preset);self.pending_microsteps=0;self.transferred=False
    def metadata(self):
        result=super().metadata();result.update(backend=GPU_ACCUM_ADAMW_BACKEND,version=1,
            accumulation='native_model_grad_fp32',gradient_transfer='once_per_effective_update')
        return result
    def zero_grad(self,set_to_none=True):
        super().zero_grad(set_to_none);self.pending_microsteps=0;self.transferred=False
    def accumulate_gradients(self):
        import torch
        if self.transferred:raise RuntimeError('cannot append after finalized gradient window')
        finite=None
        for name,p,_ in self.pairs:
            if p.grad is None:raise RuntimeError('missing GPU/microstep gradient: '+name)
            # Bound temporary allocations; combine on device, then one scalar sync.
            flat=p.grad.detach().reshape(-1)
            for start in range(0,flat.numel(),262144):
                part=torch.isfinite(flat[start:start+262144]).all()
                finite=part if finite is None else finite & part
        if finite is None or not bool(finite):raise RuntimeError('nonfinite native accumulated gradient')
        self.pending_microsteps+=1;self.timings['microsteps']+=1
        self._progress('microstep_native_accumulated')
    def finalize_gradients(self):
        if self.transferred:return
        if not self.pending_microsteps:raise RuntimeError('no native gradient accumulation')
        for name,p,shadow in self.pairs:
            if p.grad is None:raise RuntimeError('missing accumulated gradient: '+name)
            self._progress('accumulated_gradient_copy_to_cpu',name)
            start=time.monotonic()
            shadow.grad=p.grad.detach().to('cpu',dtype=shadow.dtype,non_blocking=False,copy=True)
            self.timings['gradient_transfer_seconds']+=time.monotonic()-start
            if not finite_chunks(shadow.grad):raise RuntimeError('nonfinite transferred gradient: '+name)
        self.transferred=True
    def gradients(self):
        if self.pending_microsteps:self.finalize_gradients()
        return super().gradients()
    def step(self):
        self.finalize_gradients();super().step()
    def state_dict(self):
        if self.pending_microsteps or any(p.grad is not None for _,p,_ in self.pairs):
            raise ValueError('partial/uncleared accumulation cannot be checkpointed')
        return super().state_dict()


def transport_only_optimizer_state(state,source_metadata,target_metadata):
    """Explicit scratch migration, never ordinary resume or an identity bypass.

    Callers must first audit the entire original checkpoint with its immutable
    identity. Only transport fields change; preset, names/shapes, native state,
    progress, RNG, sources and expired production deadlines are not rewritten.
    """
    if state.get('memory_backend')!=source_metadata:raise ValueError('source optimizer metadata differs')
    allowed={'backend','version','accumulation','gradient_transfer'}
    source={k:v for k,v in source_metadata.items() if k not in allowed}
    target={k:v for k,v in target_metadata.items() if k not in allowed}
    if source_metadata.get('backend')!=ADAMW_BACKEND or target_metadata.get('backend')!=GPU_ACCUM_ADAMW_BACKEND or source!=target:
        raise ValueError('only approved CPU-to-native transport transition allowed')
    result=copy.deepcopy(state);result['memory_backend']=copy.deepcopy(target_metadata)
    return result


def telemetry_contract():
    return dict(version='independent_query_process_v2',query_timeout_seconds=QUERY_TIMEOUT_SECONDS,
        interval_seconds=SAMPLE_INTERVAL_SECONDS,maximum_receipt_age_seconds=RECEIPT_AGE_SECONDS,
        scheduling_allowance_seconds=.9,fresh_query_wait_seconds=FRESH_QUERY_WAIT_SECONDS,measurement_time='unknown within request/receive acquisition interval',
        actual_failure_cause='prior production stale-query latency/root cause unconfirmed')


class _SynchronousSampler:
    """Runner-local fixed nvidia-smi query; timestamps bracket acquisition, not GPU measurement."""
    COMMAND=('nvidia-smi','--query-gpu=memory.used,memory.total,memory.free','--format=csv,noheader,nounits')
    def __init__(self,query=None,clock=time.monotonic):
        self.clock=clock;self.query=query or self._query;self.samples=[];self.errors=[]
        self.stop=threading.Event();self.lock=threading.Lock();self.inflight=None;self.last_query=None
        self.stats=dict(query_count=0,sample_count=0,peak_used_bytes=None,peak_conservative_bytes=None,max_query_seconds=0.)
        self.thread=threading.Thread(target=self._loop,name='runner-device-sampler',daemon=True)
    @staticmethod
    def _query(timeout):
        return subprocess.run(_SynchronousSampler.COMMAND,capture_output=True,text=True,timeout=timeout)
    def acquire(self):
        requested=self.clock()
        with self.lock:self.inflight=dict(requested_monotonic=requested,timeout_seconds=QUERY_TIMEOUT_SECONDS)
        try:
            result=self.query(QUERY_TIMEOUT_SECONDS);received=self.clock();duration=received-requested
            if result.returncode:raise MemoryLimit('nvidia-smi query exit'+str(result.returncode))
            if not math.isfinite(duration) or not 0<=duration<=QUERY_TIMEOUT_SECONDS:
                raise MemoryLimit('query acquisition exceeded bounded2s contract')
            lines=result.stdout.strip().splitlines()
            if len(lines)!=1:raise MemoryLimit('single-device telemetry required')
            used,total,free=[int(value.strip())*MIB for value in lines[0].split(',')]
            if total<=0 or used<0 or not 0<=free<=total:raise MemoryLimit('invalid acquired GPU memory values')
            sample=dict(monotonic=received,requested_monotonic=requested,received_monotonic=received,
                query_seconds=duration,acquisition_uncertainty_seconds=duration,
                used_bytes=used,total_bytes=total,free_bytes=free)
            with self.lock:
                self.samples.append(sample);self.stats['sample_count']+=1
                self.stats['peak_used_bytes']=max(self.stats['peak_used_bytes'] or 0,used)
                self.stats['peak_conservative_bytes']=max(self.stats['peak_conservative_bytes'] or 0,total-free)
                self.last_query=dict(status='received',**sample)
        except Exception as error:
            received=self.clock();duration=received-requested
            with self.lock:
                self.errors.append(type(error).__name__+': '+str(error))
                self.last_query=dict(status='error',requested_monotonic=requested,received_monotonic=received,
                    query_seconds=duration,error_type=type(error).__name__,error=str(error))
        finally:
            with self.lock:
                self.stats['query_count']+=1;self.stats['max_query_seconds']=max(self.stats['max_query_seconds'],duration)
                self.inflight=None
    def _loop(self):
        while not self.stop.is_set():
            self.acquire()
            if self.stop.wait(SAMPLE_INTERVAL_SECONDS):break
    def __enter__(self):self.thread.start();return self
    def __exit__(self,*args):self.stop.set();self.thread.join(timeout=QUERY_TIMEOUT_SECONDS+1.)
    def diagnostics(self):
        with self.lock:
            observed=self.clock();last=self.samples[-1] if self.samples else None
            return dict(contract=telemetry_contract(),stats=dict(self.stats),last_samples=[dict(s) for s in self.samples[-16:]],
                observed_monotonic=observed,receipt_age_seconds=observed-last['received_monotonic'] if last else None,
                query_inflight_age_seconds=observed-self.inflight['requested_monotonic'] if self.inflight else None,
                errors=list(self.errors[-16:]),query_inflight=copy.deepcopy(self.inflight),last_query=copy.deepcopy(self.last_query))


class RuntimeSampler:
    """Production uses an independent query process; injection is synchronous test-only."""
    COMMAND=_SynchronousSampler.COMMAND
    def __new__(cls,query=None,clock=time.monotonic):
        if query is not None or clock is not time.monotonic:
            return _SynchronousSampler(query=query,clock=clock)
        from .highres_telemetry import ProcessTelemetry
        return ProcessTelemetry()


class DeviceGuard:
    """Fail closed on any observed overcap/invalid/stale telemetry; not a global cap."""
    def __init__(self,sampler,maximum_mib=11100,clock=time.monotonic,max_age=RECEIPT_AGE_SECONDS,bootstrap=RECEIPT_AGE_SECONDS):
        self.sampler=sampler;self.maximum_bytes=maximum_mib*MIB;self.clock=clock
        self.max_age=max_age;self.bootstrap=bootstrap;self.started=clock();self.checked=0
    def check(self):
        if self.sampler.errors:raise MemoryLimit('whole-device telemetry query failed')
        samples=self.sampler.samples
        if self.sampler.errors:raise MemoryLimit('whole-device telemetry query failed')
        if not samples:
            if self.clock()-self.started<=self.bootstrap:return
            raise MemoryLimit('missing whole-device telemetry after bounded bootstrap')
        end=len(samples)
        for sample in samples[self.checked:end]:
            if 'publication_started_monotonic' in sample:
                started=sample['publication_started_monotonic'];observed=sample.get('consumer_observed_monotonic')
                completed=sample.get('received_monotonic')
                if any(not isinstance(value,(int,float)) or not math.isfinite(value) for value in (completed,started,observed)) or not completed<=started<=observed<=self.clock():
                    raise MemoryLimit('invalid telemetry publication bounds')
            total,free=sample.get('total_bytes'),sample.get('free_bytes');stamp=sample.get('received_monotonic',sample.get('monotonic'))
            if not isinstance(stamp,(int,float)) or not math.isfinite(stamp):raise MemoryLimit('invalid receipt timestamp')
            if 'received_monotonic' in sample:
                requested=sample.get('requested_monotonic');duration=sample.get('query_seconds')
                if not isinstance(requested,(int,float)) or not math.isfinite(requested) or not isinstance(duration,(int,float)) or not math.isfinite(duration) or duration<0 or duration>QUERY_TIMEOUT_SECONDS or abs(stamp-requested-duration)>1e-6:
                    raise MemoryLimit('invalid telemetry acquisition interval')
            if type(total) is not int or type(free) is not int or total<=0 or not 0<=free<=total:
                raise MemoryLimit('invalid whole-device total/actual-free telemetry')
            if not isinstance(stamp,(int,float)) or not math.isfinite(stamp) or stamp>self.clock():
                raise MemoryLimit('invalid whole-device sample timestamp')
            if total-free>self.maximum_bytes:raise MemoryLimit('sampled total-minus-actual-free exceeds11100MiB cap')
        self.checked=max(self.checked,end)
        if self.clock()-samples[-1].get('received_monotonic',samples[-1]['monotonic'])>self.max_age:raise MemoryLimit('stale whole-device telemetry')
    def fresh(self,since):
        self.check()
        end=self.clock()+FRESH_QUERY_WAIT_SECONDS
        # Receipt freshness is separate: the acquisition itself must begin after GPU completion.
        while not self.sampler.samples or self.sampler.samples[-1].get('requested_monotonic',self.sampler.samples[-1]['monotonic'])<since:
            self.check()
            if self.clock()>=end:raise MemoryLimit('fresh whole-device sample unavailable')
            time.sleep(.025)
        self.check();return dict(self.sampler.samples[-1])
    def summary(self,samples=None):
        samples=self.sampler.samples if samples is None else samples
        return dict(maximum_total_device_bytes=self.maximum_bytes,accounting='total minus actualfree including reserved',
            sampled_peak_conservative_bytes=max((s['total_bytes']-s['free_bytes'] for s in samples),default=None),
            sampling_interval_seconds=.1,maximum_receipt_age_seconds=self.max_age,bootstrap_seconds=self.bootstrap,
            telemetry_contract=telemetry_contract(),
            limitations='sampled observations can miss brief spikes; allocator cap bounds this process only; external processes are not controlled')


def stopped_sample_snapshot(sampler):
    """Copy a stopped sampler into internally consistent immutable report values."""
    process=getattr(sampler,'process',None)
    if process is not None and process.poll() is None:raise MemoryLimit('sampler process did not stop')
    thread=getattr(sampler,'thread',None)
    if thread is not None and thread.is_alive():raise MemoryLimit('sampler did not stop after terminal join')
    samples=[dict(sample) for sample in sampler.samples]
    errors=list(sampler.errors)
    snapshot=dict(interval_seconds=.1,count=len(samples),errors=errors,samples=samples,
                peak_used_bytes=max((sample['used_bytes'] for sample in samples),default=None))
    if callable(getattr(sampler,'diagnostics',None)):snapshot['acquisition_diagnostics']=sampler.diagnostics()
    return snapshot


def allocator_budget(sample,torch_reserved,cuda_total,previous_fraction=None,maximum_mib=11100,margin_mib=128):
    """Reserve measured non-PyTorch whole-device usage plus128MiB, then only tighten."""
    total,free=sample['total_bytes'],sample['free_bytes']
    if type(total) is not int or type(free) is not int or not 0<=free<=total or cuda_total<=0:
        raise MemoryLimit('invalid quota telemetry')
    nonallocator=max(0,total-free-torch_reserved)
    quota=maximum_mib*MIB-nonallocator-margin_mib*MIB
    if quota<=0 or quota<torch_reserved:raise MemoryLimit('no safe PyTorch allocator quota remains')
    fraction=min(1.,quota/cuda_total)
    if previous_fraction is not None:
        if not math.isfinite(previous_fraction) or not 0<previous_fraction<=1:raise MemoryLimit('invalid previous allocator quota')
        fraction=min(previous_fraction,fraction)
    return dict(fraction=fraction,quota_bytes=int(fraction*cuda_total),nonallocator_bytes=nonallocator,
                guard_bytes=margin_mib*MIB,observed_conservative_bytes=total-free,cuda_total_bytes=cuda_total,
                previous_fraction=previous_fraction,policy='only this allocator; only tightening; no external GPU control')
