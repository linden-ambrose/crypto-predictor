#!/usr/bin/env python3
"""Locked exact-encoder feasibility and bounded fit-input throughput, never full fit."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REVISION = '2db69c1c3e91a05d2c64a3185acfbaf36f744e25'
MAX_SECONDS = 300.
FINALIZATION_RESERVE = 45.
ENCODER_BYTES = 100629504 * 4


def validate_budget(seconds, steps):
    if not math.isfinite(seconds) or not 0 < seconds <= MAX_SECONDS:
        raise ValueError('post-load budget must be positive and <=300 seconds')
    if steps < 2 or steps > 1000:
        raise ValueError('steps must be between 2 and 1000')


def validate_stop_receipt(receipt):
    """Validate evidence shape only; this never authorizes a GPU job."""
    if (receipt.get('status') != 'PASS' or
            receipt.get('test') != 'actual_host_existing_launcher_SIGTERM' or
            receipt.get('child_absent') is not True or receipt.get('lock_reacquired') is not True):
        raise ValueError('actual host launcher-stop and lock-reacquisition evidence required')
    for key in ('launcher_pid','child_pid'):
        if type(receipt.get(key)) is not int or receipt[key] <= 0:
            raise ValueError('positive CPU-stop receipt process IDs required')
    elapsed = receipt.get('cleanup_seconds')
    if type(elapsed) not in (int,float) or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError('finite nonnegative cleanup_seconds required')
    start = datetime.fromisoformat(receipt['started_at'])
    end = datetime.fromisoformat(receipt['finished_at'])
    if start.tzinfo is None or end.tzinfo is None or end < start:
        raise ValueError('ordered timezone-aware CPU-stop timestamps required')


def durable_json(path, value):
    """Atomic replacement and fsync make timeout/progress evidence survive hard exit."""
    path=Path(path)
    temporary=path.with_name(path.name+'.'+str(threading.get_ident())+'.tmp')
    with temporary.open('w') as stream:
        json.dump(value,stream,indent=2);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path)
    descriptor=os.open(path.parent,os.O_RDONLY)
    try: os.fsync(descriptor)
    finally: os.close(descriptor)


class DeadlineWatchdog:
    """Independent daemon ends blocked native work; existing launcher cleans the group.

    timeout.json is authoritative failure evidence even if a concurrent manifest
    write was underway. No CUDA calls or agent availability are needed to stop.
    """
    def __init__(self, output, seconds, started=None):
        validate_budget(seconds,2)
        self.output=Path(output);self.started=time.monotonic() if started is None else started
        self.deadline=self.started+seconds;self.seconds=seconds
        self.cancel=threading.Event();self.expired=threading.Event()
        self.progress=dict(phase='postload',completed_steps=0)
        self.thread=threading.Thread(target=self._wait,name='postload-hard-deadline',daemon=True)
    def start(self):
        self.thread.start()
        self.mark('postload')
        return self
    def mark(self,phase,completed_steps=0):
        # Replace an immutable snapshot; watchdog never waits on the compute thread.
        self.progress=dict(phase=phase,completed_steps=completed_steps,
                           elapsed_seconds=time.monotonic()-self.started,pid=os.getpid())
        durable_json(self.output/'progress.json',self.progress)
    def _wait(self):
        if self.cancel.wait(max(0,self.deadline-time.monotonic())): return
        self._expire()
    def _expire(self):
        self.expired.set()
        receipt=dict(status='failed',error_type='TimeoutError',error='hard post-load deadline exceeded',
                     postload_budget_seconds=self.seconds,postload_seconds=time.monotonic()-self.started,
                     progress=self.progress,exit_code=124,recorded_at=datetime.now(timezone.utc).isoformat(),
                     policy='no PASS; hard process exit; existing launcher owns descendant cleanup/shared lock')
        try:
            durable_json(self.output/'timeout.json',receipt)
            durable_json(self.output/'manifest.json',receipt)
        finally:
            os._exit(124)
    def finish(self):
        if self.expired.is_set() or time.monotonic()>=self.deadline:
            self._expire()
        self.cancel.set();self.thread.join(timeout=1)
        if self.expired.is_set(): self._expire()


def verify_official_weights(weights, prior_path):
    """Local full SHA checks from reviewed ltc_mean_variance.load_phi4, no legacy import."""
    weights=Path(weights)
    manifest=json.loads((weights/'download-manifest.json').read_text())
    expected={'config.json','model.safetensors.index.json'} | {f'model-{i:05d}-of-00006.safetensors' for i in range(1,7)}
    if manifest.get('repo')!='microsoft/phi-4' or manifest.get('revision')!=REVISION or len(manifest['files'])!=8 or {e['name'] for e in manifest['files']}!=expected:
        raise ValueError('Official frozen Phi4 revision/files required')
    for entry in manifest['files']:
        path=weights/entry['name']
        with path.open('rb') as stream: digest=hashlib.file_digest(stream,'sha256').hexdigest()
        if path.stat().st_size!=entry['bytes'] or digest!=entry['sha256'] or (entry.get('official_lfs_sha256') and digest!=entry['official_lfs_sha256']):
            raise ValueError('Phi4 weights fingerprint mismatch: '+entry['name'])
    return dict(manifest=manifest,policy='full current SHA256 verification; reviewed load_phi4 checks',
                prior_evidence=str(prior_path),prior_evidence_sha256=hashlib.sha256(Path(prior_path).read_bytes()).hexdigest())


def tensor_bytes(values):
    import torch
    if isinstance(values, torch.Tensor):
        return values.numel() * values.element_size()
    if isinstance(values, dict):
        return sum(tensor_bytes(v) for v in values.values())
    if isinstance(values, (tuple, list)):
        return sum(tensor_bytes(v) for v in values)
    return 0


def cpu_tree(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(v) for v in value)
    return value


def complete_step(model, batch, optimizer, synchronize=lambda: None):
    """No full encoder clone: verify changes on saved parameter prefixes."""
    import torch
    from crypto_predictor.mean_variance import mean_variance_loss
    synchronize(); start = time.monotonic()
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    old = {n: p.detach().flatten()[:1024].clone() for n, p in params.items()}
    optimizer.zero_grad(set_to_none=True)
    features, missing, targets, valid = batch
    mu, rho = model(features, missing)
    losses = mean_variance_loss(mu, rho, targets, valid, variance_floor=model.head.variance_floor)
    losses['total'].backward()
    gradients = {}
    for name, parameter in params.items():
        if parameter.grad is None or not torch.isfinite(parameter.grad).all():
            raise RuntimeError('missing/nonfinite gradient: ' + name)
        gradients[name] = parameter.grad.norm().item()
    required = ('encoder.', 'head.mean_head.', 'head.variance_head.')
    for prefix in required:
        if not any(v > 0 for n, v in gradients.items() if n.startswith(prefix)):
            raise RuntimeError('zero required gradient group: ' + prefix)
    optimizer.step(); synchronize()
    seconds = time.monotonic() - start
    changes = {n: (p.detach().flatten()[:1024] - old[n]).norm().item() for n, p in params.items()}
    for prefix in required:
        if not any(v > 0 for n, v in changes.items() if n.startswith(prefix)):
            raise RuntimeError('no observed update: ' + prefix)
    if any(not torch.isfinite(p).all() for p in params.values()):
        raise RuntimeError('nonfinite updated parameter')
    if any(p.requires_grad or p.grad is not None for p in model.backbone.parameters()):
        raise RuntimeError('frozen backbone has trainable weights/gradients')
    return dict(seconds=time.monotonic()-start, forward_backward_optimizer_seconds=seconds, loss={k: v.detach().item() for k,v in losses.items()},
                gradients=gradients, update_prefix_norms=changes, update_prefix_elements=1024,
                adam_state_bytes=tensor_bytes(optimizer.state),
                trainable_weight_bytes=tensor_bytes(list(params.values())),
                gradient_bytes=tensor_bytes([p.grad for p in params.values()]))


def target_scales(store):
    """RMS from eligible fit labels only; never read other partition targets."""
    import numpy as np
    fit = np.asarray(store['partitionindices']['fit'], dtype=np.int64)
    if not len(fit):
        raise ValueError('No eligible fit origins')
    if np.any(np.asarray(store['partitions'])[fit] != 0):
        raise ValueError('fit partition index contains non-fit rows')
    total = np.zeros(3); sums = np.zeros(3); count = np.zeros(3, dtype=np.int64)
    for start in range(0, len(fit), 1024):
        rows = fit[start:start+1024]
        valid = np.asarray(store['validlabels'][rows], dtype=bool)
        y = np.asarray(store['targets'][rows], dtype=np.float64)
        if not np.isfinite(y[valid]).all():
            raise ValueError('nonfinite eligible fit target')
        selected = np.where(valid, y, 0)
        total += np.square(selected).sum(axis=0)
        sums += selected.sum(axis=0)
        count += valid.sum(axis=0)
    if (count == 0).any():
        raise ValueError('Missing eligible fit labels for horizon')
    scales = np.maximum(np.sqrt(total / count), 1e-4)
    provided = store['metadata'].get('horizon_scales')
    if provided is not None and not np.allclose(provided, scales, rtol=1e-7, atol=1e-12):
        raise ValueError('stored scales disagree with fit-only RMS')
    return scales, dict(policy='eligible fit-only RMS; existing floor1e-4; computed once before load',
                        counts=count.tolist(), eligible_origins=len(fit), values=scales.tolist(),
                        initial_variance=np.maximum((total/count-np.square(sums/count))/np.square(scales),1e-4).tolist())


def fit_batch(store, rows, scales, device):
    import numpy as np
    import torch
    rows = np.asarray(rows, dtype=np.int64)
    if not len(rows) or np.any(np.asarray(store['partitions'])[rows] != 0):
        raise ValueError('probe batch must use fit partition only')
    x = np.array(store['features'][rows], dtype=np.float32, copy=True)
    missing = np.array(store['missingness'][rows], dtype=bool, copy=True)
    y = np.array(store['targets'][rows], dtype=np.float32, copy=True) / scales
    valid = np.array(store['validlabels'][rows], dtype=bool, copy=True)
    if x.shape[1:] != (880,10) or not np.isfinite(x[~missing]).all() or not valid.any():
        raise ValueError('invalid fit-input shape/features/labels')
    return tuple(torch.as_tensor(v, device=device) for v in (x, missing, y.astype(np.float32), valid))


def checkpoint_roundtrip(model, optimizer, batch, path, metadata, completed_steps, synchronize=lambda: None):
    import torch
    start = time.monotonic()
    with torch.no_grad():
        reference = tuple(t.cpu() for t in model(batch[0], batch[1]))
    custom = {n: t.detach().cpu() for n,t in model.state_dict().items() if not n.startswith('backbone.')}
    checkpoint = dict(custom=custom, optimizer=cpu_tree(optimizer.state_dict()), completed_steps=completed_steps,
                      metadata=metadata, rng=torch.get_rng_state(),
                      cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
    torch.save(checkpoint, path)
    del checkpoint, custom
    loaded = torch.load(path, map_location='cpu', weights_only=False)
    # Perturb a small tensor so prediction parity cannot pass without restoration.
    with torch.no_grad():
        model.head.mean_head.bias.add_(1)
    result = model.load_state_dict(loaded['custom'], strict=False)
    if result.unexpected_keys or any(not n.startswith('backbone.') for n in result.missing_keys):
        raise ValueError('checkpoint omitted custom model state')
    optimizer.state.clear()  # avoids a second Adam footprint during reload
    optimizer.load_state_dict(loaded['optimizer'])
    torch.set_rng_state(loaded['rng'])
    if loaded['cuda_rng'] is not None:
        torch.cuda.set_rng_state_all(loaded['cuda_rng'])
    del loaded
    with torch.no_grad():
        restored = tuple(t.cpu() for t in model(batch[0], batch[1]))
    error = max((a-b).abs().max().item() for a,b in zip(reference, restored))
    if error > 1e-4:
        raise RuntimeError('custom checkpoint prediction mismatch')
    steps_before = [float(state['step']) for state in optimizer.state.values() if 'step' in state]
    resumed = complete_step(model, batch, optimizer, synchronize)
    steps_after = [float(state['step']) for state in optimizer.state.values() if 'step' in state]
    if not steps_before or len(steps_before)!=len(steps_after) or any(b != a+1 for a,b in zip(steps_before,steps_after)):
        raise RuntimeError('Adam state failed to resume')
    with path.open('rb') as stream:
        digest=hashlib.file_digest(stream,'sha256').hexdigest()
    return dict(seconds=time.monotonic()-start, bytes=path.stat().st_size,
                sha256=digest,
                max_prediction_error=error, atol=1e-4, resumed_step=resumed,
                optimizer_steps_before=sorted(set(steps_before)), optimizer_steps_after=sorted(set(steps_after)))


def device_snapshot(torch):
    from scripts.phi4_probe import memory
    return dict(memory(), allocated_bytes=torch.cuda.memory_allocated(), reserved_bytes=torch.cuda.memory_reserved(),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved())


def batch2_admission(total, sampled_used, reserved, allocated, step_peak, trainable_bytes):
    """Require 1.5GiB whole-device headroom after conservative incremental scratch."""
    slack = max(0, reserved-allocated)
    extra = max(512*1024**2, step_peak-allocated) + trainable_bytes//4
    expected = sampled_used + max(0, extra-slack)
    return dict(admitted=total-expected >= 1.5*1024**3, total_bytes=total,
                sampled_whole_device_used_bytes=sampled_used, incremental_scratch_bytes=extra,
                allocator_slack_bytes=slack, expected_free_bytes=total-expected,
                required_headroom_bytes=int(1.5*1024**3))


class PhysicalSampler:
    def __init__(self):
        self.stop = threading.Event(); self.samples=[]; self.errors=[]
        self.thread = threading.Thread(target=self._loop, daemon=True)
    def _loop(self):
        while not self.stop.is_set():
            start=time.monotonic()
            try:
                result=subprocess.run(['nvidia-smi','--query-gpu=memory.used,memory.total,memory.free',
                    '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=2)
                if result.returncode: raise RuntimeError(result.stderr.strip())
                used,total,free=[int(v.strip())*1024**2 for v in result.stdout.strip().split(',')]
                self.samples.append(dict(monotonic=start,used_bytes=used,total_bytes=total,free_bytes=free))
            except Exception as e: self.errors.append(str(e))
            self.stop.wait(.1)
    def __enter__(self): self.thread.start(); return self
    def __exit__(self,*args): self.stop.set(); self.thread.join(timeout=3)
    def summary(self):
        return dict(interval_seconds=.1,count=len(self.samples),errors=self.errors,
                    peak_used_bytes=max((s['used_bytes'] for s in self.samples),default=None),samples=self.samples)


def failure_record(error, phase, torch=None):
    return dict(status='failed', phase=phase, error_type=type(error).__name__, error=str(error),
                traceback=traceback.format_exc(), encoder_fp32_bytes=ENCODER_BYTES,
                expected_encoder_grad_bytes=ENCODER_BYTES, expected_encoder_adam_bytes=2*ENCODER_BYTES,
                memory=device_snapshot(torch) if torch is not None and torch.cuda.is_available() else None,
                policy='no retry, offload, input shrink, precision change or predictive claim')


def run(args):
    output=Path(args.output); output.mkdir(parents=True,exist_ok=False)
    report=dict(created_at=datetime.now(timezone.utc).isoformat(),status='running',mode=args.mode,
                seed=7,revision=REVISION,postload_budget_seconds=args.seconds,steps_limit=args.steps,
                no_offload=True,no_precision_change=True,input_shape=[1,880,10],context_tokens=1,query_tokens=1,
                encoder_memory_plan=dict(weights_fp32_bytes=ENCODER_BYTES,grad_bytes=ENCODER_BYTES,adam_bytes=ENCODER_BYTES*2,
                                         excludes_heads_backbone_activations_and_scratch=True),configurations=[])
    torch=None; phase='preflight'; postload_start=None; watchdog=None
    try:
        validate_budget(args.seconds,args.steps)
        from scripts.gpu_probe import require_launcher_lock
        report['lock']=require_launcher_lock()
        report['git_commit']=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
        report['git_dirty']=bool(subprocess.check_output(['git','-C',str(ROOT),'status','--porcelain'],text=True).strip())
        report['source_hashes']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__),ROOT/'crypto_predictor/highres_model.py',ROOT/'crypto_predictor/highres_features.py',
             ROOT/'crypto_predictor/highres_contracts.py',ROOT/'crypto_predictor/mean_variance.py',
             ROOT/'scripts/phi4_probe.py',ROOT/'scripts/gpu_probe.py',ROOT/'crypto_predictor/systems.py']}
        # Receipts are evidence references; overseer independently admits their exact revisions.
        receipts={name:json.loads(Path(path).read_text()) for name,path in
                  [('qa',args.qa_receipt),('stop',args.stop_receipt)]}
        validate_stop_receipt(receipts['stop'])
        if receipts['qa'].get('status') != 'PASS':
            raise ValueError('PASS independent QA and CPU-tested direct host-stop receipts required')
        report['receipts']={name:dict(path=str(path),sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())
                           for name,path in [('qa',args.qa_receipt),('stop',args.stop_receipt)]}
        report['weights_verification']=verify_official_weights(Path(args.weights),Path(args.prior_verification))
        import torch, bitsandbytes, transformers, accelerate
        from transformers import Phi3Model,BitsAndBytesConfig
        from crypto_predictor.highres_model import HighResPhi4Model,ENCODER_PARAMETERS
        from scripts.phi4_probe import fingerprint
        torch.set_num_threads(1);torch.manual_seed(7)
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(): raise RuntimeError('CUDA/BF16 required')
        report['environment']=dict(torch=torch.__version__,bitsandbytes=bitsandbytes.__version__,transformers=transformers.__version__,accelerate=accelerate.__version__,cuda=torch.version.cuda)
        store=None; scales=[1.,1.,1.]
        if args.mode=='real':
            if not args.store or not args.synthetic_receipt or not args.data_receipt: raise ValueError('real mode needs store, data and synthetic receipts')
            synthetic=json.loads(Path(args.synthetic_receipt).read_text()); data=json.loads(Path(args.data_receipt).read_text())
            if synthetic.get('status')!='passed' or synthetic.get('mode')!='synthetic' or data.get('status')!='PASS': raise ValueError('real mode requires passing exact synthetic/data receipts')
            if synthetic.get('source_hashes') != report['source_hashes']: raise ValueError('synthetic evidence revision changed')
            from crypto_predictor.highres_features import load_store
            store=load_store(args.store); scales,report['horizon_scales']=target_scales(store)
            report['data']=store['metadata'];report['normalization']=dict(mean=store['mean'].tolist(),std=store['std'].tolist())
            report['data_receipts']={str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (args.data_receipt,args.synthetic_receipt)}
        else: report['horizon_scales']=dict(values=scales,policy='synthetic unit scales; no real data')
        quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
        phase='load'; start=time.monotonic();torch.cuda.reset_peak_memory_stats()
        with PhysicalSampler() as sampler:
            backbone=Phi3Model.from_pretrained(args.weights,local_files_only=True,quantization_config=quant,
                device_map={'':0},torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,attn_implementation='sdpa')
            torch.cuda.synchronize();report['load_seconds']=time.monotonic()-start
            postload_start=time.monotonic();deadline=postload_start+args.seconds
            watchdog=DeadlineWatchdog(output,args.seconds,postload_start).start()
            report['load_memory']=device_snapshot(torch)
            observed=[]
            for name,module in backbone.named_modules():
                if isinstance(module,bitsandbytes.nn.Linear4bit):
                    q=module.weight.quant_state
                    if q.quant_type!='nf4' or not q.nested or module.compute_dtype!=torch.bfloat16 or module.weight.dtype!=torch.uint8 or module.weight.device.type!='cuda': raise ValueError('wrong NF4/BF16/device '+name)
                    observed.append(name)
            if len(observed)!=160: raise ValueError('expected 160 quantized modules')
            report['observed_quantized_modules']=observed
            phase='encoder_creation';watchdog.mark(phase);model=HighResPhi4Model(backbone,initial_variance=report['horizon_scales'].get('initial_variance',1.))
            for name,module in model.named_children():
                if name!='backbone':module.to('cuda')
            model.eval()
            if any(p.dtype!=torch.float32 for p in model.encoder.parameters()): raise ValueError('encoder must retain FP32 parameters')
            if sum(p.numel() for p in model.encoder.parameters())!=ENCODER_PARAMETERS: raise ValueError('wrong encoder size')
            report['model_spec']=model.checkpoint_metadata();report['model_memory']=device_snapshot(torch)
            report['frozen_hash_before']=fingerprint(backbone)
            torch.cuda.reset_peak_memory_stats()
            params=[p for p in model.parameters() if p.requires_grad]
            optimizer=torch.optim.Adam(params,lr=1e-4,foreach=False)
            def get_batch(size,offset=0):
                if store is None:
                    return (torch.randn(size,880,10,device='cuda'),torch.zeros(size,880,10,dtype=torch.bool,device='cuda'),
                            torch.tensor([[.1,-.2,.3]],device='cuda').expand(size,-1),torch.ones(size,3,dtype=torch.bool,device='cuda'))
                rows=store['partitionindices']['fit']; selected=[int(rows[(offset+i)%len(rows)]) for i in range(size)]
                return fit_batch(store,selected,scales,'cuda')
            phase='microbatch1';watchdog.mark(phase);batch=get_batch(1);record=dict(microbatch=1,steps=[])
            for step in range(args.steps):
                if step>=2 and time.monotonic()+FINALIZATION_RESERVE>=deadline: break
                if time.monotonic()>=deadline: raise TimeoutError('postload deadline before complete step')
                io=time.monotonic();batch=get_batch(1,step);io=time.monotonic()-io
                metrics=complete_step(model,batch,optimizer,torch.cuda.synchronize);metrics.update(io_seconds=io,memory=device_snapshot(torch),examples=1)
                record['steps'].append(metrics);watchdog.mark(phase,len(record['steps']))
            if len(record['steps'])<2: raise TimeoutError('insufficient complete microbatch1 steps')
            record['first_step_seconds']=record['steps'][0]['seconds'];record['steady_seconds']=sum(s['seconds'] for s in record['steps'][1:])/len(record['steps'][1:])
            report['configurations'].append(record)
            used=sampler.summary()['peak_used_bytes'];free,total=torch.cuda.mem_get_info()
            if used is None: raise RuntimeError('no whole-device memory sample')
            admission=batch2_admission(total,max(used,total-free),torch.cuda.memory_reserved(),torch.cuda.memory_allocated(),torch.cuda.max_memory_allocated(),tensor_bytes(params))
            report['microbatch2_admission']=admission
            if args.mode=='real' and admission['admitted'] and time.monotonic()+FINALIZATION_RESERVE+10<deadline:
                phase='microbatch2';watchdog.mark(phase,len(record['steps']));two=dict(microbatch=2,steps=[])
                for step in range(2):
                    batch2=get_batch(2,step*2);metrics=complete_step(model,batch2,optimizer,torch.cuda.synchronize)
                    metrics.update(memory=device_snapshot(torch),examples=2);two['steps'].append(metrics);watchdog.mark(phase,len(record['steps'])+len(two['steps']))
                report['configurations'].append(two);del batch2
            phase='checkpoint_resume';watchdog.mark(phase,sum(len(c['steps']) for c in report['configurations']))
            metadata=dict(model=report['model_spec'],data=report.get('data'),normalization=report.get('normalization'),
                          horizon_scales=report['horizon_scales'],source_hashes=report['source_hashes'],revision=REVISION,seed=7)
            completed=sum(len(c['steps']) for c in report['configurations'])
            report['checkpoint']=checkpoint_roundtrip(model,optimizer,batch,output/'custom-checkpoint.pt',metadata,completed,torch.cuda.synchronize)
            phase='frozen_hash_final';watchdog.mark(phase,completed+1);report['frozen_hash_after']=fingerprint(backbone)
            if report['frozen_hash_before']!=report['frozen_hash_after']: raise RuntimeError('frozen backbone changed')
            report['completed_steps']=completed+1
            report['final_memory']=device_snapshot(torch)
        report['physical_memory']=sampler.summary();report['postload_seconds']=time.monotonic()-postload_start
        if report['postload_seconds']>args.seconds: raise TimeoutError('postload budget exceeded including warmup/checkpoint/resume/finalization')
        for c in report['configurations']:
            seconds=sum(s['seconds']+s.get('io_seconds',0) for s in c['steps']);examples=sum(s['examples'] for s in c['steps'])
            c.update(examples_per_second=examples/seconds,checkpoints_per_second=1/report['checkpoint']['seconds'])
        report['checkpoint']['bytes_per_second']=report['checkpoint']['bytes']/report['checkpoint']['seconds']
        usage=resource.getrusage(resource.RUSAGE_SELF)
        report['host_io']=dict(inblock=usage.ru_inblock,outblock=usage.ru_oublock,max_rss_kib=usage.ru_maxrss)
        watchdog.mark('finalization',report['completed_steps'])
        report.update(status='passed',outcome='systems feasibility only; no predictive performance, full fit or holdout access')
    except Exception as error:
        report.update(failure_record(error,phase,torch))
        if 'sampler' in locals(): report['physical_memory']=sampler.summary()
        if postload_start is not None: report['postload_seconds']=time.monotonic()-postload_start
        durable_json(output/'manifest.json',report)
        raise
    finally:
        durable_json(output/'manifest.json',report)
        if watchdog is not None: watchdog.finish()
    print(json.dumps(dict(status=report['status'],output=str(output),postload_seconds=report['postload_seconds'])),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['synthetic','real'],required=True)
    for name in ('weights','output','prior-verification','qa-receipt','stop-receipt'): parser.add_argument('--'+name,required=True)
    for name in ('store','synthetic-receipt','data-receipt'): parser.add_argument('--'+name)
    parser.add_argument('--seconds',type=float,default=300.)
    parser.add_argument('--steps',type=int,default=4)
    args=parser.parse_args();run(args)

if __name__=='__main__': main()
