#!/usr/bin/env python3
"""One locked actual Phi-4 asset-set synthetic feasibility session; never a fit."""
import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.highres_probe import (DeadlineWatchdog, durable_json, verify_official_weights,
                                  validate_stop_receipt, device_snapshot)

MIB = 1024**2
CAP = 11100 * MIB
SOURCES = ('scripts/probe_asset_set.py', 'tests/test_asset_set_probe.py',
           'docs/ASSET_SET_GPU_PROBE.md', 'crypto_predictor/asset_set_model.py',
           'crypto_predictor/asset_set_attention.py', 'crypto_predictor/asset_set_optim.py',
           'crypto_predictor/asset_set_checkpoint.py')


def validate_budget(seconds):
    if type(seconds) not in (float, int) or not math.isfinite(seconds) or not 0 < seconds <= 600:
        raise ValueError('one positive post-load budget <=600 seconds required')


def verify_qa(path, root=ROOT):
    receipt = json.loads(Path(path).read_text())
    actual = {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in SOURCES}
    if receipt.get('status') != 'PASS' or receipt.get('source_hashes') != actual:
        raise ValueError('independent PASS receipt must bind exact current probe and model sources')
    return actual


def admit_next(current_n, next_n, measured_peak, baseline_used, seconds_left, step_seconds):
    """Conservative observed incremental memory projection plus512MiB spare.

    This is admission evidence, not a guarantee: the guard and allocator remain
    active. Quadratic scaling covers attention; at least256MiB increment prevents
    a tiny observed difference from admitting all sizes on a noisy baseline.
    """
    values = (measured_peak, baseline_used, seconds_left, step_seconds)
    if any(type(v) not in (float, int) or not math.isfinite(v) or v < 0 for v in values):
        raise ValueError('finite nonnegative measured admission evidence required')
    if (current_n, next_n) not in ((2,4), (4,8), (8,12)):
        raise ValueError('only measured2 ->4 ->8 ->12 progression allowed')
    increment = max(256*MIB, measured_peak-baseline_used)
    projected = measured_peak + increment*((next_n/current_n)**2-1)
    memory_ok = projected+512*MIB <= CAP
    time_ok = seconds_left >= 90+4*max(step_seconds, 1.)
    return dict(admitted=memory_ok and time_ok, projected_bytes=projected,
                measured_peak_bytes=measured_peak, baseline_bytes=baseline_used,
                spare_bytes=512*MIB, seconds_left=seconds_left,
                reason='admitted' if memory_ok and time_ok else ('memory_headroom' if not memory_ok else 'budget_reserve'))


def _tensor_inventory(named_tensors):
    """Logical tensor totals plus unique underlying storage (never allocator peaks)."""
    import torch
    seen=set();elements=logical=unique=0;count=0;devices={}
    for _,tensor in named_tensors:
        if not isinstance(tensor,torch.Tensor):
            continue
        count+=1;elements+=tensor.numel();logical+=tensor.numel()*tensor.element_size()
        storage=tensor.untyped_storage()
        key=(str(tensor.device),storage.data_ptr(),storage.nbytes())
        if key not in seen:
            seen.add(key);unique+=storage.nbytes()
            devices[str(tensor.device)]=devices.get(str(tensor.device),0)+storage.nbytes()
    return dict(tensors=count,elements=elements,logical_tensor_bytes=logical,
                unique_storage_bytes=unique,unique_storage_bytes_by_device=devices)


def _quantization_tensors(value,prefix='',seen=None):
    """Read quant-state tensor references without packing/dequantizing/copying."""
    import torch
    if seen is None: seen=set()
    if isinstance(value,torch.Tensor):
        return [(prefix,value)]
    if id(value) in seen:
        return []
    seen.add(id(value))
    if isinstance(value,dict):
        items=value.items()
    elif isinstance(value,(tuple,list)):
        items=enumerate(value)
    elif hasattr(value,'__dict__'):
        items=vars(value).items()
    else:
        return []
    result=[]
    for key,child in items:
        result.extend(_quantization_tensors(child,prefix+'.'+str(key),seen))
    return result


def parameter_accounting(model,optimizer=None):
    """Observed counts/storage at a boundary; no tensor copies or CUDA queries.

    Per-category unique totals can overlap; only combined totals deduplicate
    across categories. Logical sums intentionally count aliases and views.
    """
    trainable=[];frozen=[];quant=[];gradients=[];masters=[];master_grads=[];moments=[]
    families={};adapters={}
    for name,p in model.named_parameters(remove_duplicate=False):
        if p.requires_grad:
            trainable.append((name,p));families.setdefault(family(name),[]).append((name,p))
            if name.startswith('attention.adapters.'):
                adapters.setdefault(name.split('.')[2],[]).append((name,p))
            if p.grad is not None: gradients.append((name,p.grad))
        else:
            frozen.append((name,p))
        state=getattr(p,'quant_state',None)
        if state is not None:
            quant.extend(_quantization_tensors(state,name+'.quant_state'))
    buffers=list(model.named_buffers(remove_duplicate=False))
    if optimizer is not None:
        masters=[(name,shadow) for name,_,shadow in optimizer.pairs]
        master_grads=[(name,shadow.grad) for name,_,shadow in optimizer.pairs if shadow.grad is not None]
        for index,state in enumerate(optimizer.state.values()):
            moments.extend(_quantization_tensors(state,'cpu_state.'+str(index)))
    categories=dict(trainable_parameters=trainable,frozen_parameters=frozen,
                    model_buffers=buffers,quantization_metadata=quant,
                    native_gradients=gradients,cpu_masters=masters,
                    cpu_master_gradients=master_grads,cpu_optimizer_state=moments)
    result={key:_tensor_inventory(values) for key,values in categories.items()}
    result['trainable_families']={k:_tensor_inventory(v) for k,v in families.items()}
    result['adapter_layers']={k:_tensor_inventory(v) for k,v in adapters.items()}
    result['frozen_with_quantization']=_tensor_inventory(frozen+buffers+quant)
    result['all_observed_unique_storage']=_tensor_inventory([pair for values in categories.values() for pair in values])
    result['semantics']='logical sums count views/aliases; unique storage deduplicates by device/address/size; category totals can overlap; these are not allocator usage or peaks'
    return result


def failure_diagnostics(torch_module,cached):
    """Best effort live normal-exception queries; primary error always survives."""
    result=dict(cached=cached,live_allocator={},diagnostic_errors={})
    if torch_module is None:
        return result
    for name in ('memory_allocated','memory_reserved','max_memory_allocated','max_memory_reserved','memory_stats'):
        try:
            result['live_allocator'][name]=getattr(torch_module.cuda,name)()
        except Exception as error:
            result['diagnostic_errors'][name]=dict(type=type(error).__name__,error=str(error))
    return result


class GuardedWatchdog(DeadlineWatchdog):
    """Reuse reviewed hard-exit/launcher cleanup; watch load and CPU native work."""
    def __init__(self, output, seconds, guard):
        validate_budget(seconds)
        super().__init__(output, min(seconds,300.))
        self.seconds=seconds
        self.deadline=float('inf')  # post-load budget is armed exactly once
        self.guard=guard
        self.armed=False
        self.cached_diagnostics={}
        self.loading_active=False
        self.loading_last_sample=None
        self.loading_quota={'status':'unknown','observation_monotonic':'unknown','measurement_monotonic':'unknown','value':'unknown'}
        self.loading_write_error=None
        self.loading_last_write=0.

    def cache(self, diagnostics):
        # Publish an immutable CPU/JSON snapshot; watchdog never inspects tensors.
        self.cached_diagnostics=json.loads(json.dumps(diagnostics,allow_nan=False))

    def mark(self,phase,completed_steps=0):
        super().mark(phase,completed_steps)
        self.progress=dict(self.progress,marked_monotonic=time.monotonic())

    def loading_quota_observed(self,quota,sample,*,status):
        # Quota calculation/apply times do not refresh its underlying measurement.
        self.loading_quota=dict(status=status,observation_monotonic=time.monotonic(),
            measurement_monotonic=sample.get('received_monotonic',sample.get('monotonic','unknown')),
            sample_sequence=sample.get('sequence','unknown'),value=dict(quota))
        self.loading_last_sample=dict(sample)

    def begin_loading(self):
        self.loading_active=True
        self.mark('loading')
        self._persist_loading(force=True)

    def _loading_snapshot(self,stop_reason='unknown'):
        sample=self.loading_last_sample
        # ProcessTelemetry's accepted samples are CPU-native validated records.
        # Read only that existing stream; never query CUDA from the watchdog.
        try:
            sampler=getattr(self.guard,'sampler',None)
            samples=sampler.samples if sampler is not None else []
            if samples:
                sample=dict(samples[-1]);self.loading_last_sample=sample
        except Exception:
            pass  # retain last accepted measurement; original stop reason survives
        now=time.monotonic()  # after draining accepted records, never before a new receipt
        stamp=sample.get('received_monotonic',sample.get('monotonic')) if sample else None
        valid_stamp=isinstance(stamp,(int,float)) and math.isfinite(stamp) and 0<=stamp<=now
        age=now-stamp if valid_stamp else 'unknown'
        fields=('sequence','requested_monotonic','received_monotonic','total_bytes','free_bytes','used_bytes')
        selected={key:sample.get(key,'unknown') for key in fields} if sample else 'unknown'
        bound='unknown'
        if sample and type(sample.get('total_bytes')) is int and type(sample.get('free_bytes')) is int:
            bound=sample['total_bytes']-sample['free_bytes']
        quota=dict(self.loading_quota)
        qstamp=quota['measurement_monotonic']
        quota['measurement_age_seconds']=now-qstamp if isinstance(qstamp,(int,float)) and 0<=qstamp<=now else 'unknown'
        return dict(schema='asset_set_loading_snapshot_v1',phase=self.progress.get('phase','loading'),
            snapshot_monotonic=now,phase_mark_monotonic=self.progress.get('marked_monotonic','unknown'),
            last_valid_telemetry=selected,telemetry_receipt_age_seconds=age,
            telemetry_status=('unknown' if age=='unknown' else 'fresh' if age<=3. else 'stale'),
            maximum_total_device_mib=11100,maximum_total_device_bytes=CAP,
            observed_conservative_bytes=bound,current_device_usage='unknown; last observation only',
            allocator_quota=quota,stop_reason=stop_reason,
            previous_snapshot_write_error=self.loading_write_error,
            snapshot_interval_seconds=.5)

    def _persist_loading(self,*,force=False,stop_reason='unknown'):
        if not self.loading_active:
            return
        now=time.monotonic()
        if not force and now-self.loading_last_write<.5:
            return
        try:
            snapshot=self._loading_snapshot(stop_reason)
            # Keep receipt diagnostics small even if post-load accounting is large.
            self.cached_diagnostics=dict(self.cached_diagnostics,loading_snapshot=snapshot)
            durable_json(self.output/'loading-snapshot.json',snapshot)
            self.loading_last_write=now
        except Exception as error:
            self.loading_write_error=dict(type=type(error).__name__,error=str(error))
            # Evidence failure cannot interfere with the unchanged hard-exit path.

    def _terminal_receipt(self,error_type,error,exit_code):
        return dict(status='failed',error_type=error_type,error=error,exit_code=exit_code,
                    progress=self.progress,cached_diagnostics=self.cached_diagnostics,
                    loading_snapshot_write_error=self.loading_write_error,
                    committed_manifest=str(self.output/'manifest.json'),
                    policy='terminal guard stop; no retry')

    def _expire(self):
        self.expired.set()
        self._persist_loading(force=True,stop_reason='hard post-load deadline exceeded')
        receipt=self._terminal_receipt('TimeoutError','hard post-load deadline exceeded',124)
        receipt.update(postload_budget_seconds=self.seconds,postload_seconds=time.monotonic()-self.started)
        try:
            durable_json(self.output/'timeout.json',receipt)
        finally:
            os._exit(124)

    def arm(self, started):
        if self.armed:
            raise RuntimeError('post-load deadline cannot be reset')
        self.started=started
        self.deadline=started+self.seconds
        self.armed=True
        self._persist_loading(force=True,stop_reason='loader returned; post-load deadline armed')
        self.loading_active=False
        self.mark('loaded')

    def _wait(self):
        while not self.cancel.wait(.1):
            try:
                self.guard.check()
            except Exception as error:
                self._persist_loading(force=True,stop_reason=type(error).__name__+': '+str(error))
                receipt=self._terminal_receipt(type(error).__name__,str(error),125)
                try:
                    durable_json(self.output/'guard-failure.json',receipt)
                finally:
                    os._exit(125)
            self._persist_loading()
            if time.monotonic() >= self.deadline:
                self._expire()


def family(name):
    for prefix,key in (('encoder.','encoder'),('asset_embedding.','identity'),
                       ('token_norm.','token_norm'),('head.mean_head.','mean'),
                       ('head.variance_head.','variance')):
        if name.startswith(prefix):
            return key
    if name.startswith('attention.adapters.'):
        return 'Q' if '.q_' in name else 'K' if '.k_' in name else 'unknown'
    raise ValueError('unknown trainable '+name)


def sampled_weights(model):
    # Evidence is explicitly sampled; full frozen-base fingerprint is separate.
    return {n:p.detach().flatten()[:1024].cpu().clone()
            for n,p in model.named_parameters() if p.requires_grad}


def synthetic_batch(n, device='cuda', offset=0):
    import torch
    # Fixed observations: permutations below only reorder these exact tensors.
    generator=torch.Generator(device=device).manual_seed(170+offset+n)
    values=torch.randn(1,n,880,10,generator=generator,device=device)
    missing=torch.rand(1,n,880,10,generator=generator,device=device)<.1
    values=values.masked_fill(missing,0.)
    features=torch.cat((values,missing.float()),dim=-1).flatten(-2)
    ids=torch.arange(n,device=device).unsqueeze(0)
    available=torch.ones(1,n,dtype=torch.bool,device=device)
    targets=torch.randn(1,n,3,generator=generator,device=device)*.1
    valid=torch.ones_like(targets,dtype=torch.bool)
    if offset % 2:
        valid[:,-1,-1]=False  # unequal counts test actual-cell accumulation
    return features,ids,available,targets,valid


def complete_update(model, optimizer, batches, check, *, allow_zero_a=False, evidence=None):
    import torch
    from crypto_predictor.asset_set_model import set_mean_variance_loss
    check();torch.cuda.synchronize();started=time.monotonic()
    old=sampled_weights(model)
    optimizer.zero_grad()
    counts=[];loss_values=[]
    for features,ids,available,targets,valid in batches:
        check()
        mu,rho=model(features,ids,available)
        if not all(torch.isfinite(t).all() for t in (mu,rho)):
            raise RuntimeError('nonfinite forecasts')
        loss=set_mean_variance_loss(mu,rho,targets,valid,available)
        if loss is None:
            raise RuntimeError('synthetic probe unexpectedly has no valid cells')
        counts.append(loss['valid_cells']);loss_values.append(float(loss['total'].detach()))
        optimizer.accumulate_loss(loss)
    if evidence is not None: evidence('native_gradients',parameter_accounting(model,optimizer))
    gradients=optimizer.gradients()
    if evidence is not None: evidence('finalized_gradients',parameter_accounting(model,optimizer))
    norms={};per_parameter={}
    for name,grad in gradients.items():
        if grad is None or not torch.isfinite(grad).all():
            raise RuntimeError('missing/nonfinite gradient '+name)
        value=float(grad.norm());per_parameter[name]=value
        group=family(name);norms[group]=norms.get(group,0.)+value
        if '.adapters.' in name and name.endswith(('_A',)) and value==0 and not allow_zero_a:
            raise RuntimeError('zero LoRA A gradient after first update '+name)
    required={'encoder','identity','token_norm','mean','variance'}
    if model.config.adapter_rank:
        required|={'Q','K'}
    if any(norms.get(key,0)<=0 for key in required):
        raise RuntimeError('missing nonzero gradient group '+repr(norms))
    check();optimizer.step();torch.cuda.synchronize();check()
    if evidence is not None: evidence('optimizer_complete',parameter_accounting(model,optimizer))
    updates={}
    for name,p in model.named_parameters():
        if not p.requires_grad:
            continue
        diff=float((p.detach().flatten()[:1024].cpu()-old[name]).abs().max())
        group=family(name);updates[group]=max(updates.get(group,0.),diff)
    if any(updates.get(key,0)<=0 for key in required):
        raise RuntimeError('missing sampled update group '+repr(updates))
    result=dict(seconds=time.monotonic()-started,microsteps=len(counts),valid_cells=counts,
                loss_values=loss_values,gradient_group_norm_sums=norms,gradients=per_parameter,
                sampled_update_group_max_abs=updates,update_sample_elements_per_parameter=1024,
                optimizer_memory=optimizer.memory_evidence(),optimizer_timings=dict(optimizer.timings),
                clip_norms=optimizer.last_clip_norms,
                accounting_after_step=parameter_accounting(model,optimizer))
    optimizer.zero_grad()
    return result


def invariants(model,batch,check):
    import torch
    features,ids,available,_,_=batch
    check();started=time.monotonic()
    with torch.no_grad():
        baseline=model(features,ids,available)
        perm=torch.arange(ids.shape[1]-1,-1,-1,device=ids.device)
        reordered=model(features[:,perm],ids[:,perm],available[:,perm])
        errors=[float((a[:,perm]-b).abs().max()) for a,b in zip(baseline,reordered)]
        # BF16 precision (~0.8% mantissa step), with reordered SDPA reduction:
        # atol2e-3 plus rtol2e-2, recorded maxima prevent tolerance hiding drift.
        for a,b in zip(baseline,reordered):
            torch.testing.assert_close(a[:,perm],b,atol=.002,rtol=.02)
        mask=available.clone();mask[:,-1]=False
        corrupt=features.clone();corrupt[:,-1]=float('nan')
        clean=model(features,ids,mask);masked=model(corrupt,ids,mask)
        for a,b in zip(clean,masked):
            torch.testing.assert_close(a,b,atol=0,rtol=0)
            if not torch.isfinite(b).all() or torch.count_nonzero(b[:,-1]):
                raise RuntimeError('unavailable outputs must be finite zero')
        empty=model(corrupt,ids,torch.zeros_like(mask))
        if any(not torch.isfinite(t).all() or torch.count_nonzero(t) for t in empty):
            raise RuntimeError('allmasked outputs must be finite zero')
        pair_effects=[]
        if ids.shape[1]==2:
            for source in range(2):
                changed=features.clone()
                buckets=changed[:,source].reshape(1,880,20)
                buckets[...,:10].add_(.25*(buckets[...,10:]==0))
                perturbed=model(changed,ids,available)
                effects=[float((baseline[0][:,target]-perturbed[0][:,target]).abs().max()) for target in range(2)]
                if effects[1-source]<=1e-8:
                    raise RuntimeError('missing other-asset influence')
                pair_effects.append(effects)
        vzero=[]
        for key,adapter in model.attention.adapters.items():
            h=torch.randn(1,ids.shape[1],model.config.hidden_size,device=features.device,dtype=torch.bfloat16)
            dq,dk=adapter(h)
            audit=model.attention.audit[int(key)]
            vsize=audit['v'][1]-audit['v'][0]
            # Actual attention forward splits native V and adds only these Q/K
            # branches. Reconstruct its fused delta to audit exact zero V.
            delta=torch.cat((dq,dk,torch.zeros(*dq.shape[:-1],vsize,device=h.device)),dim=-1)
            if torch.count_nonzero(delta[...,audit['v'][0]:audit['v'][1]]):
                raise RuntimeError('nonzero V adapter slice')
            vzero.append(int(key))
    check()
    return dict(seconds=time.monotonic()-started,permutation_max_abs=errors,
                permutation_atol=.002,permutation_rtol=.02,
                tolerance_reason='BF16 mantissa and reordered SDPA reduction; actual maxima recorded',
                masked_nan_invariance=True,allmasked_finite_zero=True,V_exact_zero_layers=vzero,
                N2_all_pair_mean_max_abs_effects=pair_effects)


def checkpoint_roundtrip(model,optimizer,batch,path,check,*,evidence=None):
    import torch
    from crypto_predictor.asset_set_checkpoint import save_set_checkpoint,load_set_checkpoint
    check();started=time.monotonic()
    preprocessing={'synthetic':True,'version':'asset-set-probe-v1','fit':'none'}
    with torch.no_grad():
        expected=tuple(t.cpu().clone() for t in model(*batch[:3]))
    payload=save_set_checkpoint(path,model,optimizer,preprocessing=preprocessing,
        target_scales={k:[1.,1.,1.] for k in model.registry.keys},
        progress={'updates':2,'sampler':{'kind':'fixed_synthetic','offset':4,'seed':7}})
    del payload
    check();saved=time.monotonic()
    # Mutate one head value then prove strict restore and CPU-master synchronization.
    with torch.no_grad():
        model.head.mean_head.weight.flatten()[0].add_(.1)
    load_set_checkpoint(path,model,optimizer,expected_preprocessing=preprocessing)
    check()
    with torch.no_grad():
        actual=model(*batch[:3])
    errors=[float((a-b.cpu()).abs().max()) for a,b in zip(expected,actual)]
    for a,b in zip(expected,actual):
        torch.testing.assert_close(a,b.cpu(),atol=0,rtol=0)
    if any(not torch.equal(p.detach().cpu(),shadow) for _,p,shadow in optimizer.pairs):
        raise RuntimeError('CPU masters differ after checkpoint restore')
    # Full resumed optimizer update exercises restored moments without duplicate model.
    resumed=complete_update(model,optimizer,[batch],check,evidence=evidence)
    return dict(save_seconds=saved-started,total_seconds=time.monotonic()-started,
                bytes=path.stat().st_size,reload_max_abs=errors,cpu_masters_exact=True,
                resumed_update=resumed,resume_vs_uninterrupted_update_parity='not measured; no duplicate encoder')


def run(args):
    validate_budget(args.seconds)
    output=Path(args.output);output.mkdir(parents=True,exist_ok=False)
    report=dict(status='running',mode='synthetic_only',seed=7,revision='2db69c1c3e91a05d2c64a3185acfbaf36f744e25',
                created_at=datetime.now(timezone.utc).isoformat(),postload_budget_seconds=args.seconds,
                configurations=[],admissions=[],stop_reasons=[],data_version='fixed_generated_v1',
                split='none; synthetic; no real data read',performance_claim=False)
    watchdog=None;sampler=None;backbone=None;model=None;optimizer=None;loaded=None
    cached={}
    durable_json(output/'manifest.json',report)
    try:
        report['source_hashes']=verify_qa(args.qa_receipt)
        validate_stop_receipt(json.loads(Path(args.stop_receipt).read_text()))
        from scripts.gpu_probe import require_launcher_lock
        report['lock']=require_launcher_lock()
        report['weights_verification']=verify_official_weights(Path(args.weights),Path(args.prior_verification))
        import torch,bitsandbytes,transformers
        from transformers import Phi3Model,BitsAndBytesConfig
        from crypto_predictor.asset_set_model import AssetRegistry,AssetSetConfig,AssetSetPhi4Model
        from crypto_predictor.asset_set_optim import SetGPUAccumulatedCPUAdamW
        from crypto_predictor.asset_set_checkpoint import frozen_base_fingerprint
        from crypto_predictor.highres_model import ENCODER_PARAMETERS
        from crypto_predictor.highres_memory import DeviceGuard,allocator_budget,stopped_sample_snapshot
        from crypto_predictor.highres_telemetry import ProcessTelemetry
        torch.set_num_threads(1);torch.manual_seed(7)
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('CUDA and BF16 required')
        report['environment']=dict(torch=torch.__version__,transformers=transformers.__version__,bitsandbytes=bitsandbytes.__version__)
        sampler=ProcessTelemetry();sampler.__enter__();guard=DeviceGuard(sampler,maximum_mib=11100,max_age=3.)
        watchdog=GuardedWatchdog(output,args.seconds,guard).start()
        allocation=None
        def check():
            nonlocal allocation
            guard.check()
            cached['phase']=dict(watchdog.progress)
            cached['allocator_quota']=allocation
            if sampler.samples: cached['last_telemetry']=dict(sampler.samples[-1])
            watchdog.cache(cached)
            if time.monotonic()>=watchdog.deadline:
                raise TimeoutError('post-load budget exhausted')
        def snapshot():
            check();torch.cuda.synchronize();sample=guard.fresh(time.monotonic())
            result=dict(**device_snapshot(torch),conservative_total_bytes=sample['total_bytes']-sample['free_bytes'])
            cached['allocator_snapshot']=result;cached['last_telemetry']=dict(sample);watchdog.cache(cached)
            return result
        def tighten():
            nonlocal allocation
            torch.cuda.synchronize();sample=guard.fresh(time.monotonic())
            allocation=allocator_budget(sample,torch.cuda.memory_reserved(),torch.cuda.get_device_properties(0).total_memory,
                previous_fraction=None if allocation is None else allocation['fraction'])
            watchdog.loading_quota_observed(allocation,sample,status='computed_not_applied')
            torch.cuda.set_per_process_memory_fraction(allocation['fraction'],0)
            watchdog.loading_quota_observed(allocation,sample,status='applied')
            cached['allocator_quota']=allocation;cached['last_telemetry']=dict(sample)
            watchdog.cache(cached)
            report.setdefault('allocator_quotas',[]).append(allocation)
        tighten();started=time.monotonic()
        quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
        durable_json(output/'manifest.json',report)
        watchdog.begin_loading()
        backbone=Phi3Model.from_pretrained(args.weights,local_files_only=True,quantization_config=quant,
            device_map={'':0},torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,attn_implementation='sdpa')
        torch.cuda.synchronize();loaded=time.monotonic();watchdog.arm(loaded)
        for parameter in backbone.parameters(): parameter.requires_grad_(False)
        report['load_seconds']=loaded-started
        quantized=[]
        for name,module in backbone.named_modules():
            if isinstance(module,bitsandbytes.nn.Linear4bit):
                state=module.weight.quant_state
                if state.quant_type!='nf4' or not state.nested or module.compute_dtype!=torch.bfloat16 or module.weight.dtype!=torch.uint8 or module.weight.device.type!='cuda':
                    raise ValueError('unapproved quantization '+name)
                quantized.append(name)
        if len(quantized)!=160:
            raise ValueError('exact160 quantized modules required')
        report['quantized_modules']=quantized;report['load_memory']=snapshot()
        report['loaded_base_accounting']=parameter_accounting(backbone)
        cached['accounting']=report['loaded_base_accounting'];watchdog.cache(cached)
        durable_json(output/'manifest.json',report)
        zero_adapter_reference=None
        registry=AssetRegistry(tuple('synthetic:ASSET-'+str(i) for i in range(12)))
        for rank in (0,8):
            check();watchdog.mark('construct_rank'+str(rank))
            if time.monotonic()+90>=watchdog.deadline:
                report['stop_reasons'].append('insufficient_reserve_before_rank'+str(rank));break
            # Release prior encoder, optimizer shadows/moments/gradients BEFORE next construction.
            optimizer=None;model=None;gc.collect();torch.cuda.empty_cache();tighten()
            torch.manual_seed(7)  # identical custom initialization before adapter construction
            durable_json(output/'manifest.json',report)
            model=AssetSetPhi4Model(backbone,registry,AssetSetConfig(adapter_rank=rank))
            cached['accounting']=parameter_accounting(model);watchdog.cache(cached)
            for child in (model.encoder,model.asset_embedding,model.token_norm,model.head,model.attention.adapters):
                child.to('cuda')
                cached['accounting']=parameter_accounting(model);watchdog.cache(cached)
                cached['allocator_snapshot']=snapshot();watchdog.cache(cached)
            model.eval()
            if sum(p.numel() for p in model.encoder.parameters())!=ENCODER_PARAMETERS or any(p.dtype!=torch.float32 for p in model.parameters() if p.requires_grad):
                raise ValueError('exact full FP32 encoder/custom parameters required')
            audit=model.attention.audit
            if len(audit)!=40 or any(a['q']!=(0,5120) or a['k']!=(5120,6400) or a['v']!=(6400,7680) for a in audit):
                raise ValueError('actual Phi4 per-layer fused-slice audit differs')
            check();before=frozen_base_fingerprint(model);check()
            cached['accounting']=parameter_accounting(model);watchdog.cache(cached)
            optimizer=SetGPUAccumulatedCPUAdamW(model)
            construction_accounting=parameter_accounting(model,optimizer)
            cached['accounting']=construction_accounting;watchdog.cache(cached)
            optimizer.progress_callback=lambda _:check()
            baseline=snapshot()['conservative_total_bytes']
            variant=dict(rank=rank,layer_audit=audit,frozen_before=before,configurations=[],construction_accounting=construction_accounting)
            def evidence(boundary,accounting):
                cached['accounting_boundary']=boundary;cached['accounting']=accounting
                watchdog.cache(cached)
                cached['allocator_snapshot']=snapshot();watchdog.cache(cached)
            variant['projection_audit']=[dict(layer=i,**{key:dict(type=type(proj).__name__,storage_dtype=str(proj.weight.dtype),compute_dtype=str(proj.compute_dtype),quant_type=proj.weight.quant_state.quant_type,nested=proj.weight.quant_state.nested) for key,proj in [('qkv',layer.self_attn.qkv_proj),('out',layer.self_attn.o_proj),('gate_up',layer.mlp.gate_up_proj),('down',layer.mlp.down_proj)]}) for i,layer in enumerate(backbone.layers)]
            warmup_started=time.monotonic()
            with torch.no_grad():
                initial=tuple(t.cpu().clone() for t in model(*synthetic_batch(2)[:3]))
            variant['initial_warmup_forward_seconds']=time.monotonic()-warmup_started
            if rank==0:
                zero_adapter_reference=initial
            else:
                variant['zero_adapter_parity_max_abs']=[float((a-b).abs().max()) for a,b in zip(zero_adapter_reference,initial)]
                for a,b in zip(zero_adapter_reference,initial):
                    torch.testing.assert_close(a,b,atol=0,rtol=0)
            report['configurations'].append(variant)
            for n in (2,4,8,12):
                if n!=2:
                    prior=variant['configurations'][-1]
                    decision=admit_next(prior['assets'],n,prior['memory']['conservative_total_bytes'],baseline,
                        watchdog.deadline-time.monotonic(),max(s['seconds'] for s in prior['updates']))
                    report['admissions'].append(dict(rank=rank,next_assets=n,**decision))
                    if not decision['admitted']:
                        report['stop_reasons'].append('rank'+str(rank)+':'+decision['reason']);break
                check();watchdog.mark('rank'+str(rank)+'_N'+str(n));torch.cuda.reset_peak_memory_stats()
                sample_start=len(sampler.samples)
                batches=[synthetic_batch(n,offset=i) for i in range(2)]
                cell=dict(assets=n,microbatch=1,effective_microsteps=2,updates=[],status='running')
                variant['configurations'].append(cell)
                durable_json(output/'manifest.json',report)
                start=time.monotonic()
                for step in range(2):
                    cell['updates'].append(complete_update(model,optimizer,batches,check,allow_zero_a=(rank==8 and step==0 and n==2),evidence=evidence))
                    durable_json(output/'manifest.json',report)
                cell['optimizer_inclusive_seconds']=time.monotonic()-start
                cell['first_step_seconds']=cell['updates'][0]['seconds'];cell['steady_step_seconds']=cell['updates'][1]['seconds']
                cell['invariants']=invariants(model,batches[0],check)
                cell['memory']=snapshot()
                cell['memory']['end_conservative_total_bytes']=cell['memory']['conservative_total_bytes']
                cell['memory']['conservative_total_bytes']=max(s['total_bytes']-s['free_bytes'] for s in sampler.samples[sample_start:])
                cell['status']='completed'
                if n==2 and watchdog.deadline-time.monotonic()>180:
                    cell['checkpoint']=checkpoint_roundtrip(model,optimizer,batches[0],output/('rank'+str(rank)+'.pt'),check,evidence=evidence)
                elif n==2:
                    cell['checkpoint']={'status':'skipped','reason':'bounded_time_reserve'}
                del batches
                durable_json(output/'manifest.json',report)
            check();variant['frozen_after']=frozen_base_fingerprint(model);check()
            if variant['frozen_before']!=variant['frozen_after']:
                raise RuntimeError('frozen base changed')
            variant['max_assets_measured']=max(c['assets'] for c in variant['configurations'])
            if variant['max_assets_measured']==12:
                report['stop_reasons'].append('rank'+str(rank)+':maximum_prespecified_N12_measured')
        if not report['configurations']:
            raise RuntimeError('no complete configuration')
        report['status']='passed'
        report['scope']='systems feasibility only; accumulated separate sets do not create all-to-all context'
        report['final_memory']=snapshot();report['device_guard']=guard.summary()
    except Exception as error:
        if watchdog is not None:
            watchdog._persist_loading(force=True,stop_reason=type(error).__name__+': '+str(error))
        report.update(status='failed',error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc())
        report['failure_diagnostics']=failure_diagnostics(locals().get('torch'),cached)
        if model is not None:
            try:
                report['failure_diagnostics']['current_parameter_accounting']=parameter_accounting(model,optimizer)
            except Exception as diagnostic_error:
                report['failure_diagnostics']['diagnostic_errors']['parameter_accounting']=dict(type=type(diagnostic_error).__name__,error=str(diagnostic_error))
        report['stop_reasons'].append('terminal_failure_no_retry')
        raise
    finally:
        # Keep telemetry/watchdog through CUDA cleanup and final report publication.
        optimizer=None;model=None;backbone=None;gc.collect()
        try:
            if 'torch' in locals() and torch.cuda.is_initialized():
                torch.cuda.empty_cache()
        except Exception as cleanup_error:
            report.setdefault('cleanup_errors',[]).append(str(cleanup_error))
        if loaded is not None:
            report['postload_seconds']=time.monotonic()-loaded
        report['host_memory']=dict(max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            mem_available_line=next((s for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')),None))
        if sampler is not None:
            try:
                sampler.__exit__(None,None,None)
                report['telemetry']=stopped_sample_snapshot(sampler)
            except Exception as cleanup_error:
                report.setdefault('cleanup_errors',[]).append(str(cleanup_error))
        if report.get('cleanup_errors') and report['status']!='failed':
            report.update(status='failed',error_type='CleanupError',error='; '.join(report['cleanup_errors']))
        durable_json(output/'manifest.json',report)
        if watchdog is not None:
            watchdog.finish()
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('weights','output','qa-receipt','stop-receipt','prior-verification'):
        parser.add_argument('--'+name,required=True)
    parser.add_argument('--seconds',type=float,default=600.)
    args=parser.parse_args()
    run(args)


if __name__=='__main__':
    main()
