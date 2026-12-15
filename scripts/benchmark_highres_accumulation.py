#!/usr/bin/env python3
"""One real full256 update per transport from pinned CP27; scratch only.

Must be invoked by the systems worker through scripts/gpu_job.py after code QA.
This is an explicit new benchmark window, never a production training resume.
"""
import argparse
import copy
import hashlib
import json
import math
import shutil
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
CP27_SHA256='44000843118204ce0ce798d5992e9bb788a5df0c7dcab38630ae63548d0dd6d6'
SCOPE=('crypto_predictor/highres_memory.py','crypto_predictor/highres_full.py',
       'scripts/benchmark_highres_accumulation.py','tests/test_highres_gpu_accumulation.py',
       'docs/LTC_GPU_ACCUMULATION.md')


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda:stream.read(8*1024**2),b''):digest.update(part)
    return digest.hexdigest()


def audit_sources(payload,archived_root,current_root=ROOT):
    """Every original source must match; edited source needs an exact archive."""
    result={}
    for relative,expected in payload['identity']['source_hashes'].items():
        if Path(relative).is_absolute() or '..' in Path(relative).parts:raise ValueError('unsafe source path')
        archived=Path(archived_root)/relative;current=Path(current_root)/relative
        source=archived if archived.is_file() else current
        if sha256(source)!=expected:raise ValueError('original checkpoint source mismatch: '+relative)
        result[relative]=dict(path=str(source),sha256=expected)
    if not result:raise ValueError('empty original source identity')
    return result


def validate_qa(path):
    qa=json.loads(Path(path).read_text())
    if qa.get('status')!='PASS':raise ValueError('independent code QA must PASS')
    for relative in SCOPE:
        if qa.get('source_hashes',{}).get(relative)!=sha256(ROOT/relative):
            raise ValueError('QA source scope stale/incomplete: '+relative)
    report=Path(qa['report_path'])
    if qa.get('report_sha256')!=sha256(report):raise ValueError('QA report hash differs')
    return dict(path=str(path),sha256=sha256(path),report_path=str(report),report_sha256=sha256(report))


def check_budget_record(record):
    # Audit the historical deadlines without applying or modifying them. A
    # benchmark has a separately labelled budget; production Caps.restore is intact.
    if set(record)!={'overall_end','train_end','started'}:raise ValueError('original deadline record differs')
    for key in ('overall_end','started'):
        if not isinstance(record[key],(float,int)) or not math.isfinite(record[key]):raise ValueError('invalid original deadline')
    if record['train_end'] is not None and (not isinstance(record['train_end'],(float,int)) or not math.isfinite(record['train_end'])):
        raise ValueError('invalid original training deadline')
    if record['overall_end']<=record['started']:raise ValueError('invalid original budget interval')
    return copy.deepcopy(record)


def main(args):
    import torch
    from scripts.gpu_probe import require_launcher_lock
    from crypto_predictor.highres_full import (Caps,FORMAT,initial_host_memory,validated_schedule,
        eligible_rows,identity_record,restore_checkpoint,accumulated_backward,gradient_evidence,
        save_checkpoint,write_json)
    from crypto_predictor.highres_memory import (CPUAdamW,GPUAccumulatedCPUAdamW,RuntimeSampler,
        DeviceGuard,allocator_budget,transport_only_optimizer_state,stopped_sample_snapshot,finite_chunks)
    from crypto_predictor.highres_features import load_store
    from crypto_predictor.phi4_schedule import guarded_fingerprint
    from scripts.highres_probe import target_scales,verify_official_weights,device_snapshot

    output=Path(args.output).resolve()
    if output.exists():raise ValueError('choose a new scratch output directory')
    checkpoint=Path(args.checkpoint).resolve()
    if checkpoint==output or checkpoint.is_relative_to(output):raise ValueError('source checkpoint cannot be scratch output')
    output.mkdir(parents=True)
    report=dict(status='preflight',production_promoted=False,benchmark_only=True,
        post_load_cap_seconds=600,source_checkpoint=str(checkpoint),source_checkpoint_sha256=CP27_SHA256,
        source_hashes={relative:sha256(ROOT/relative) for relative in SCOPE},arms=[])
    caps=Caps(output,overall=1200,train_dev=600)
    sampler=None;model=None;optimizer=None;error=None;loaded=None;gpu_started=False
    try:
        report['code_qa']=validate_qa(args.code_qa_json)
        report['lock']=require_launcher_lock()
        if sha256(checkpoint)!=CP27_SHA256:raise ValueError('expected immutable committed CP27 SHA256')
        schedule=validated_schedule(args.schedule)
        payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if payload.get('format')!=FORMAT or payload['state']['updates']!=27 or payload['selected'] or payload['state']['pending_dev']:
            raise ValueError('committed unselected CP27 required')
        if payload['identity']['schedule']!=schedule or sha256(args.schedule)!=payload['identity']['schedule_sha256']:
            raise ValueError('original schedule identity differs')
        report['original_sources']=audit_sources(payload,args.original_sources)
        report['original_production_budget_unchanged']=check_budget_record(payload['state']['budget'])
        report['preload_memory']=initial_host_memory(11100)
        if shutil.disk_usage(output).free<8*1024**3:raise OSError('8GiB scratch free disk required')
        available=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
        if available<8*1024**3:raise MemoryError('8GiB available host RAM required')
        store=load_store(args.store);scales,scale_record=target_scales(store)
        alignment=json.loads(Path(args.alignment_report).read_text())
        if alignment.get('status')!='PASS':raise ValueError('alignment must PASS')
        if store['metadata']!=payload['identity']['data']:raise ValueError('checkpoint/data identity differs')
        fit=eligible_rows(store,'fit');offset=payload['state']['offset']
        expected=np_permutation(fit)
        if len(fit)!=13116 or offset!=27*256:raise ValueError('CP27 full fit sampler differs')
        window=expected[offset:offset+256]
        if len(window)!=256:raise ValueError('one full256 update required')
        report['window']=dict(offset=offset,origins=window.tolist(),valid_cells=int(store['validlabels'][window].sum()),
            permutation_sha256=hashlib.sha256(expected.tobytes()).hexdigest())
        report['weights_verification']=verify_official_weights(Path(args.weights),Path(args.weights).parents[1]/'runs/phi4-nf4-feasibility/manifest.json')
        import bitsandbytes,transformers,accelerate
        from transformers import Phi3Model,BitsAndBytesConfig
        from crypto_predictor.highres_model import HighResPhi4Model,ENCODER_PARAMETERS
        torch.set_num_threads(1)
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('CUDA/BF16 required')
        report['environment']=dict(torch=torch.__version__,cuda=torch.version.cuda,bitsandbytes=bitsandbytes.__version__,
            transformers=transformers.__version__,accelerate=accelerate.__version__)
        sampler=RuntimeSampler();sampler.__enter__();guard=DeviceGuard(sampler)
        caps.telemetry_sampler=sampler;caps.memory_guard=guard;caps.wake.set()
        gpu_started=True;torch.cuda.init();sample=guard.fresh(time.monotonic())
        allocation=allocator_budget(sample,torch.cuda.memory_reserved(),torch.cuda.get_device_properties(0).total_memory)
        torch.cuda.set_per_process_memory_fraction(allocation['fraction'],0);caps.allocator_cache=allocation
        quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
        start=time.monotonic()
        backbone=Phi3Model.from_pretrained(args.weights,local_files_only=True,quantization_config=quant,device_map={'':0},
            torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,attn_implementation='sdpa')
        model=HighResPhi4Model(backbone,initial_variance=scale_record['initial_variance'])
        for name,module in model.named_children():
            if name!='backbone':module.to('cuda')
        model.eval();torch.cuda.synchronize();loaded=time.monotonic();caps.model_ready()
        report['load_seconds_excluded']=loaded-start
        report['post_load_started_monotonic']=loaded
        if sum(p.numel() for p in model.encoder.parameters())!=ENCODER_PARAMETERS:raise ValueError('encoder size differs')
        if any(p.dtype!=torch.float32 for p in model.parameters() if p.requires_grad):raise ValueError('custom FP32 required')
        observed=[]
        for name,module in backbone.named_modules():
            if isinstance(module,bitsandbytes.nn.Linear4bit):
                q=module.weight.quant_state
                if q.quant_type!='nf4' or not q.nested or module.compute_dtype!=torch.bfloat16 or module.weight.dtype!=torch.uint8 or module.weight.device.type!='cuda':raise ValueError('quantized module differs: '+name)
                observed.append(name)
        if len(observed)!=160:raise ValueError('exact160 NF4 modules required')
        report['quantized_module_count']=len(observed)
        torch.cuda.empty_cache();sample=guard.fresh(time.monotonic())
        allocation=allocator_budget(sample,torch.cuda.memory_reserved(),torch.cuda.get_device_properties(0).total_memory,previous_fraction=allocation['fraction'])
        torch.cuda.set_per_process_memory_fraction(allocation['fraction'],0);caps.allocator_cache=allocation
        current_identity=identity_record(store,schedule,scales,model,alignment,args.schedule)
        for key,value in current_identity.items():
            if key=='source_hashes':continue  # exact original sources audited individually above
            if payload['identity'].get(key)!=value:raise ValueError('original immutable identity differs: '+key)
        original_identity=copy.deepcopy(payload['identity']);del payload
        report['frozen_before']=guarded_fingerprint(backbone,caps)
        caps.check();start=time.monotonic();scratch=output/'original-cp27.pt'
        shutil.copyfile(checkpoint,scratch)
        if sha256(scratch)!=CP27_SHA256:raise ValueError('scratch CP27 copy changed')
        report['scratch_copy_verify_seconds']=time.monotonic()-start
        baseline_result=None
        for arm in ('baseline','native_grad'):
            caps.mark('benchmark_'+arm);caps.check();start=time.monotonic()
            # Strict normal checkpoint validation runs first, against the audited
            # original identity. Historical caps remain historical; this script
            # never calls Caps.restore or rewrites a checkpoint deadline/identity.
            optimizer=CPUAdamW(model)
            state=restore_checkpoint(model,optimizer,scratch,original_identity,fit,7,'cuda',schedule,store)
            if arm=='native_grad':
                new=GPUAccumulatedCPUAdamW(model)
                migrated=transport_only_optimizer_state(optimizer.state_dict(),optimizer.metadata(),new.metadata())
                new.load_state_dict(migrated);del migrated,optimizer;optimizer=new;del new
            optimizer.progress_callback=lambda values:caps.cache_runtime(**values)
            report_arm=dict(arm=arm,restore_and_transport_transition_seconds=time.monotonic()-start,
                optimizer_metadata=optimizer.metadata(),source_update=state['updates'])
            caps.check();model.train();model.backbone.eval();optimizer.zero_grad();torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats();sample_index=len(sampler.samples);events={}
            def event(stage):
                mark=torch.cuda.Event(enable_timing=True);mark.record();events.setdefault(stage,[]).append(mark)
            before_timings=copy.deepcopy(optimizer.timings);start=time.monotonic()
            evidence=accumulated_backward(model,store,window,scales,'cuda',caps,optimizer,event_callback=event)
            gradients=gradient_evidence(model,optimizer)
            # Deterministic complete CPU snapshots permit cross-arm QA without
            # another GPU buffer. Snapshot time is reported within update wall.
            grad_snapshot={n:g.clone() for n,g in optimizer.gradients().items()}
            optimizer.step();torch.cuda.synchronize();caps.check()
            if not all(finite_chunks(p) for p in model.parameters() if p.requires_grad):raise RuntimeError('nonfinite update')
            if any(p.requires_grad or p.grad is not None for p in backbone.parameters()):raise RuntimeError('frozen backbone gradient changed')
            report_arm['full_update_wall_seconds']=time.monotonic()-start
            report_arm['cuda_event_forward_seconds']=sum(a.elapsed_time(b) for a,b in zip(events['forward_start'],events['forward_end']))/1000
            report_arm['cuda_event_backward_seconds']=sum(a.elapsed_time(b) for a,b in zip(events['backward_start'],events['backward_end']))/1000
            report_arm['host_phase_seconds']={k:optimizer.timings[k]-before_timings[k] for k in before_timings if k.endswith('_seconds')}
            report_arm['timing_caveat']='Blocking transfer includes preceding queued CUDA work; host phases and CUDA events overlap and must not be added. CUDA event intervals include host idle gaps within each operation.'
            report_arm['memory']=dict(device_snapshot(torch),optimizer=optimizer.memory_evidence(),guard=guard.summary(sampler.samples[sample_index:]))
            report_arm['evidence']=evidence;report_arm['gradients']=gradients
            optimizer.zero_grad();caps.check();start=time.monotonic()
            scratch_identity=dict(original_identity,benchmark_only=True,benchmark_transport=optimizer.metadata(),benchmark_scope=report['source_hashes'])
            save_checkpoint(model,optimizer,state,scratch_identity,output/(arm+'-scratch.pt'),'cuda')
            report_arm['scratch_checkpoint_seconds']=time.monotonic()-start
            if arm=='baseline':
                baseline_result=(grad_snapshot,torch.load(output/(arm+'-scratch.pt'),map_location='cpu',weights_only=False))
            else:
                baseline_grads,baseline_payload=baseline_result
                for key,value in evidence['losses'].items():
                    if not math.isclose(value,report['arms'][0]['evidence']['losses'][key],rel_tol=2e-5,abs_tol=2e-7):
                        raise RuntimeError('cross-arm objective metrics differ: '+key)
                for name,gradient in grad_snapshot.items():torch.testing.assert_close(gradient,baseline_grads[name],rtol=2e-5,atol=2e-7)
                candidate_payload=torch.load(output/(arm+'-scratch.pt'),map_location='cpu',weights_only=False)
                for name,value in candidate_payload['model'].items():torch.testing.assert_close(value,baseline_payload['model'][name],rtol=2e-5,atol=2e-7)
                for index,values in candidate_payload['optimizer']['native']['state'].items():
                    for key,value in values.items():torch.testing.assert_close(value,baseline_payload['optimizer']['native']['state'][index][key],rtol=2e-5,atol=2e-7)
                report_arm['cross_arm_numerical_check']=dict(status='PASS',rtol=2e-5,atol=2e-7,
                    scope='all accumulated gradients/custom parameters/AdamW moments; FP32 host versus CUDA additions may round differently')
                del candidate_payload,baseline_payload,baseline_grads,baseline_result
            del grad_snapshot,events
            report['arms'].append(report_arm);write_json(output/'benchmark.json',report)
            optimizer.state.clear();del optimizer;optimizer=None
            for p in model.parameters():p.grad=None
            torch.cuda.empty_cache();caps.check()
        report['frozen_after']=guarded_fingerprint(backbone,caps)
        if report['frozen_before']!=report['frozen_after']:raise RuntimeError('frozen backbone changed')
        report['status']='PASS'
        report['speedup_ratio']=report['arms'][0]['full_update_wall_seconds']/report['arms'][1]['full_update_wall_seconds']
        report['performance_limitation']='One ordered baseline/candidate pair only; cache/order and sampling uncertainty remain. No predictive-performance inference or production promotion.'
    except BaseException as caught:
        error=caught;report.update(status='FAIL',error_type=type(caught).__name__,error=str(caught))
    finally:
        try:
            if gpu_started:torch.cuda.synchronize()
            report['terminal']=caps.terminal_memory_transition(gpu_work_complete=True,original_error=error)
        except Exception as caught:
            if error is None:error=caught;report.update(status='FAIL',error_type=type(caught).__name__,error=str(caught))
        if sampler is not None:
            sampler.__exit__(None,None,None);report['telemetry']=stopped_sample_snapshot(sampler)
        report['post_load_seconds']=None if loaded is None else time.monotonic()-loaded
        report['total_seconds']=time.monotonic()-caps.started
        write_json(output/'benchmark.json',report)
        caps.finish()
    if error is not None:raise error
    return 0


def np_permutation(fit):
    import numpy as np
    return np.random.default_rng(7).permutation(fit)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','original-sources','store','weights','schedule','alignment-report','code-qa-json','output'):
        parser.add_argument('--'+name,required=True)
    raise SystemExit(main(parser.parse_args()))
