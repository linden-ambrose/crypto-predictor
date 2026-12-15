#!/usr/bin/env python3
"""Separate checkpointed asset-set probe; reuse frozen original controls verbatim."""
import argparse
from datetime import datetime,timezone
import gc
import hashlib
import json
from pathlib import Path
import resource
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import probe_asset_set as original
from scripts.probe_asset_set import (validate_budget,validate_stop_receipt,durable_json,
    verify_official_weights,GuardedWatchdog,device_snapshot,parameter_accounting,
    failure_diagnostics,synthetic_batch,invariants,checkpoint_roundtrip)

# Same function object: no rewritten projection, spare, cap or timing formula.
REFERENCE_SHA256='f5e99ec89fd6cffacb1e86525f247c860fb0f04a161e6c5df3d94025548f74f4'
admit_next=original.admit_next
SOURCES=original.SOURCES+('crypto_predictor/asset_set_checkpointed.py',
    'tests/test_asset_set_checkpointed.py','scripts/probe_asset_set_memory.py',
    'tests/test_asset_set_memory_probe.py','docs/ASSET_SET_MEMORY_DESIGN.md')


def verify_qa(path,root=ROOT):
    receipt=json.loads(Path(path).read_text())
    actual={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in SOURCES}
    if receipt.get('status')!='PASS' or receipt.get('source_hashes')!=actual:
        raise ValueError('independent PASS must bind exact checkpointed and unchanged original sources')
    return actual


def diagnose_saved_memory(path):
    """Immutable prior measurements; growing allocator increments are not activations."""
    path=Path(path)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if digest!=REFERENCE_SHA256:
        raise ValueError('immutable original reference manifest hash differs')
    manifest=json.loads(path.read_text())
    if manifest.get('status')!='passed' or manifest.get('revision')!='2db69c1c3e91a05d2c64a3185acfbaf36f744e25':
        raise ValueError('passing pinned original actual-model evidence required')
    variants=[]
    for variant in manifest['configurations']:
        cell=variant['configurations'][0]
        if cell['assets']!=2:
            raise ValueError('original N2 reference required')
        saved=next(x for x in manifest['admissions'] if x['rank']==variant['rank'] and x['next_assets']==4)
        reproduced=admit_next(2,4,saved['measured_peak_bytes'],saved['baseline_bytes'],saved['seconds_left'],max(s['seconds'] for s in cell['updates']))
        if reproduced!= {k:v for k,v in saved.items() if k not in ('rank','next_assets')}:
            raise ValueError('saved admission does not reproduce exact original rule')
        accounting=variant['construction_accounting'];state=cell['updates'][-1]['optimizer_memory']
        variants.append(dict(rank=variant['rank'],baseline_bytes=saved['baseline_bytes'],
            observed_peak_bytes=saved['measured_peak_bytes'],measured_increment_bytes=saved['measured_peak_bytes']-saved['baseline_bytes'],
            exact_N4_admission=reproduced,
            fixed_observed_storage=dict(frozen_with_quantization_bytes=accounting['frozen_with_quantization']['unique_storage_bytes'],
                trainable_bytes=accounting['trainable_parameters']['unique_storage_bytes'],**state),
            unknowns='increment mixes gradients, activations, scratch, allocator reservation and external use; no activation attribution from peaks',
            N_dependent='inputs/activations and attention intermediates may grow; parameters/registry/native gradient shapes and CPU Adam state do not grow with N'))
    return dict(path=str(path),sha256=digest,variants=variants,
        allocation_investigation='approved optimizer accumulates in unique native .grad; CPU masters/moments; backward per microstep, no retain_graph or repeated device gradient buffer found in targeted source inspection')


def storage_key(tensor):
    storage=tensor.untyped_storage()
    return (str(tensor.device),storage.data_ptr(),storage.nbytes())


class SavedTensorInventory:
    """Numeric union of saved-storage references, not a live activation peak.

    No tensor/graph is retained by this observer. Pack returns a detached alias
    solely as autograd's saved payload, preventing a reference cycle; it is not
    substituted for model inputs/outputs and does not detach their computation.
    """
    def __init__(self,model):
        self.preexisting=set()
        for _,tensor in list(model.named_parameters())+list(model.named_buffers()):
            self.preexisting.add(storage_key(tensor))
            state=getattr(tensor,'quant_state',None)
            if state is not None:
                for _,q in original._quantization_tensors(state):
                    self.preexisting.add(storage_key(q))
        self.observed=set();self.pack_events=0;self.logical_bytes=0
        self.preexisting_alias_bytes=0;self.new_storage_union_bytes=0

    def pack(self,tensor):
        key=storage_key(tensor)
        self.pack_events+=1;self.logical_bytes+=tensor.numel()*tensor.element_size()
        if key not in self.observed:
            self.observed.add(key)
            if key in self.preexisting:self.preexisting_alias_bytes+=key[2]
            else:self.new_storage_union_bytes+=key[2]
        return tensor.detach()  # same storage, saved payload only; no clone/copy

    @staticmethod
    def unpack(tensor):return tensor

    def summary(self):
        return dict(pack_events=self.pack_events,logical_saved_tensor_bytes=self.logical_bytes,
            preexisting_storage_alias_union_bytes=self.preexisting_alias_bytes,
            new_saved_storage_union_bytes=self.new_storage_union_bytes,
            unique_storage_keys=len(self.observed),retained_observer_tensors=0,
            limitations='union over hooks, not simultaneous/live/peak bytes; addresses can be reused; internal checkpoint hooks and nonstandard autograd ctx fields may not be visible; excludes CUDA workspaces and external allocations')


def observed_update(model,optimizer,batches,check,*,allow_zero_a=False,evidence=None,measure=lambda:{}):
    """Original complete step unchanged; hooks keep only numeric summaries."""
    import torch
    inventory=SavedTensorInventory(model);boundaries=[]
    def record(phase):
        boundaries.append(dict(phase=phase,monotonic=time.monotonic(),memory=measure(),saved_tensors=inventory.summary()))
    def forward_done(_module,_inputs,_output):record('after_forward')
    def boundary(phase,accounting):
        record(phase)
        if evidence is not None:evidence(phase,accounting)
    handle=model.register_forward_hook(forward_done)
    previous_callback=optimizer.progress_callback
    def progress(event):
        if event.get('stage')=='microstep_native_accumulated':
            record('after_backward_microstep')
        if previous_callback is not None:previous_callback(event)
    optimizer.progress_callback=progress
    try:
        record('before_forward')
        with torch.autograd.graph.saved_tensors_hooks(inventory.pack,inventory.unpack):
            result=original.complete_update(model,optimizer,batches,check,
                allow_zero_a=allow_zero_a,evidence=boundary)
        record('after_zero_grad')
    finally:
        optimizer.progress_callback=previous_callback
        handle.remove()
    result['phase_measurements']=boundaries
    result['saved_for_backward']=inventory.summary()
    return result


def capture_baseline(snapshot):
    """Call exactly once after CPU optimizer construction, before any forward."""
    return dict(phase='after_model_and_CPUoptimizer_before_forward_or_gradients',
                observed_monotonic=time.monotonic(),memory=snapshot())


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
        report['original_comparison']=diagnose_saved_memory(args.reference_manifest)
        report['execution_configuration']={'activation_checkpointing':True,'microbatch':1,'ranks':[0,8]}
        validate_stop_receipt(json.loads(Path(args.stop_receipt).read_text()))
        from scripts.gpu_probe import require_launcher_lock
        report['lock']=require_launcher_lock()
        report['weights_verification']=verify_official_weights(Path(args.weights),Path(args.prior_verification))
        import torch,bitsandbytes,transformers
        from transformers import Phi3Model,BitsAndBytesConfig
        from crypto_predictor.asset_set_model import AssetRegistry,AssetSetConfig
        from crypto_predictor.asset_set_checkpointed import CheckpointedAssetSetPhi4Model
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
            model=CheckpointedAssetSetPhi4Model(backbone,registry,AssetSetConfig(adapter_rank=rank),activation_checkpointing=True)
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
            baseline_record=capture_baseline(snapshot)
            baseline=baseline_record['memory']['conservative_total_bytes']
            variant=dict(rank=rank,layer_audit=audit,frozen_before=before,configurations=[],construction_accounting=construction_accounting,baseline=baseline_record)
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
                    cell['updates'].append(observed_update(model,optimizer,batches,check,allow_zero_a=(rank==8 and step==0 and n==2),evidence=evidence,measure=snapshot))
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
    for name in ('weights','output','qa-receipt','stop-receipt','prior-verification','reference-manifest'):
        parser.add_argument('--'+name,required=True)
    parser.add_argument('--seconds',type=float,default=600.)
    args=parser.parse_args()
    run(args)


if __name__=='__main__':
    main()
