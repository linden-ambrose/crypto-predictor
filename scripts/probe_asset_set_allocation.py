#!/usr/bin/env python3
"""Diagnostic-only shared-gradient/dequant allocator probe; original admission."""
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
import crypto_predictor
SHARED=Path('/home/linde/Desktop/crypto-predictor')
if SHARED!=ROOT:crypto_predictor.__path__.append(str(SHARED/'crypto_predictor'))
from scripts import probe_asset_set as original
from scripts import probe_asset_set_memory as memory_probe
from scripts.probe_asset_set import (validate_budget,validate_stop_receipt,durable_json,
    verify_official_weights,GuardedWatchdog,device_snapshot,parameter_accounting,
    failure_diagnostics,synthetic_batch,invariants,checkpoint_roundtrip)
from crypto_predictor.asset_set_allocation import allocation_update,trace_full_projection
admit_next=original.admit_next
REFERENCE_SHA256='4400614951072b6982f2dd272e26ba62ba0092d4e0abdf19cf2e6630694c791a'
SOURCES=memory_probe.SOURCES+('crypto_predictor/asset_set_allocation.py',
    'scripts/probe_asset_set_allocation.py','tests/test_asset_set_allocation.py',
    'docs/ASSET_SET_ALLOCATION_DESIGN.md')


def verify_qa(path,root=ROOT):
    receipt=json.loads(Path(path).read_text())
    actual={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in SOURCES}
    if receipt.get('status')!='PASS' or receipt.get('source_hashes')!=actual:
        raise ValueError('independent PASS must bind exact16 diagnostic/original sources')
    return actual


def diagnose_saved_memory(path):
    path=Path(path);digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if digest!=REFERENCE_SHA256:raise ValueError('immutable checkpointed reference manifest differs')
    manifest=json.loads(path.read_text())
    if manifest.get('status')!='passed':raise ValueError('passing checkpointed reference required')
    return dict(path=str(path),sha256=digest,admissions=manifest['admissions'],
        baseline_phase='after_model_and_CPUoptimizer_before_forward_or_gradients',
        scope='diagnostic only; original rule and model unchanged')


def capture_baseline(snapshot):return memory_probe.capture_baseline(snapshot)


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
        report['execution_configuration']={'activation_checkpointing':True,'microbatch':1,'ranks':[0,8],'admission_version':'original_v1','diagnostic_only':True}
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
                    if n==2 and step==0:
                        update=allocation_update(model,optimizer,batches,check,output=output/('allocator-rank'+str(rank)),allow_zero_a=(rank==8),evidence=evidence)
                    else:
                        update=original.complete_update(model,optimizer,batches,check,allow_zero_a=False,evidence=evidence)
                    cell['updates'].append(update)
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
    parser.add_argument('--cpu-output')
    for name in ('weights','output','qa-receipt','stop-receipt','prior-verification','reference-manifest'):
        parser.add_argument('--'+name)
    parser.add_argument('--seconds',type=float,default=600.)
    args=parser.parse_args()
    if args.cpu_output:
        trace_full_projection(args.cpu_output)
    else:
        if any(getattr(args,name.replace('-','_')) is None for name in ('weights','output','qa-receipt','stop-receipt','prior-verification','reference-manifest')):
            parser.error('all reviewed GPU probe arguments are required')
        run(args)


if __name__=='__main__':main()
