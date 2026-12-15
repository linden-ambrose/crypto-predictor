"""Numeric allocation observation only; no model or admission correction."""
import json
from pathlib import Path
import resource
import time
import traceback
import weakref
import torch
from torch.utils._python_dispatch import TorchDispatchMode


def tensor_record(tensor):
    storage=tensor.untyped_storage()
    return dict(shape=list(tensor.shape),dtype=str(tensor.dtype),device=str(tensor.device),
        logical_bytes=tensor.numel()*tensor.element_size(),storage_bytes=storage.nbytes(),
        storage_pointer=storage.data_ptr())


def select_frames(frames,*,maximum=8):
    """Keep attribution callers without assuming allocator frame order."""
    ranked=[]
    for i,f in enumerate(frames):
        name=str(f.get('name',''));filename=str(f.get('filename',''))
        rank=None
        if 'dequantize_4bit' in name or ('bitsandbytes' in filename and 'backward' in name):rank=0
        elif 'bitsandbytes' in filename:rank=1
        elif 'highres_model' in filename:rank=2
        elif 'asset_set_checkpointed' in filename:rank=3
        elif 'asset_set_allocation' in filename or 'backward' in name:rank=4
        if rank is not None:ranked.append((rank,i))
    preferred=[i for _,i in sorted(ranked)]
    candidates=preferred[:max(0,maximum-2)]+([0,len(frames)-1] if frames else [])+list(range(len(frames)))
    chosen=[]
    for i in candidates:
        if i not in chosen:chosen.append(i)
        if len(chosen)>=maximum:break
    return [dict(filename=str(frames[i].get('filename',''))[-320:],line=frames[i].get('line'),
                 name=str(frames[i].get('name',''))[:160],original_frame_index=i) for i in sorted(chosen)]


class AllocationTrace(TorchDispatchMode):
    """Bounded metadata only. Wrapper death is a lifetime bound, not storage free."""
    def __init__(self,*,minimum_bytes=8*1024**2,max_events=2048):
        super().__init__();self.minimum_bytes=minimum_bytes;self.max_events=max_events
        self.events=[];self.references=[];self.seen=set();self.phase='unmarked';self.dropped=0;self.enabled=True

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        result=func(*args,**(kwargs or {}))
        if not self.enabled:return result
        def visit(value):
            if isinstance(value,torch.Tensor):
                if value.numel()*value.element_size()<self.minimum_bytes:return
                if len(self.events)>=self.max_events:self.dropped+=1;return
                record=tensor_record(value)
                key=(record['device'],record['storage_pointer'],record['storage_bytes'])
                record.update(op=str(func),phase=self.phase,created_or_observed_monotonic=time.monotonic(),
                    new_storage_key_in_trace=key not in self.seen,
                    tensor_wrapper_released_monotonic='unknown',evidence='measured CPU tensor metadata',
                    lifetime_limit='Python tensor wrapper only; aliases may retain physical storage',
                    python_stack=select_frames([dict(filename=f.filename,line=f.lineno,name=f.name) for f in traceback.extract_stack(limit=40)[:-1]],maximum=10))
                self.seen.add(key);index=len(self.events);self.events.append(record)
                def released(_reference,index=index):
                    self.events[index]['tensor_wrapper_released_monotonic']=time.monotonic()
                self.references.append(weakref.ref(value,released))
            elif isinstance(value,(tuple,list)):
                for item in value:visit(item)
        visit(result)
        return result

    def mark(self,phase):self.phase=phase

    def report(self):
        return dict(events=self.events,dropped_events=self.dropped,minimum_bytes=self.minimum_bytes,
                    max_events=self.max_events,retained_tensor_or_graph_references=0,
                    limitations='numeric address keys can be reused; new key does not prove new allocation; wrapper death is not physical storage release; CPU trace does not establish CUDA scratch or dequantization behavior')


def host_memory():
    return dict(max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        current_rss_line=next((s for s in Path('/proc/self/status').read_text().splitlines() if s.startswith('VmRSS:')),None))


def trace_full_projection(output,*,asset_counts=(2,4)):
    """Actual full encoder + approved optimizer on CPU; no Phi4/backbone load.

    This investigates shared projection/gradient lifetimes, not a complete model
    or predictive performance. CPU optimizer transfer is a same-device copy proxy.
    """
    from types import SimpleNamespace
    from .highres_model import HistoryEncoder,ENCODER_PARAMETERS
    from .mean_variance import MeanVarianceHead
    from .asset_set_model import set_mean_variance_loss
    from .asset_set_optim import SetGPUAccumulatedCPUAdamW
    from scripts.probe_asset_set import parameter_accounting
    destination=Path(output);destination.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.manual_seed(419)
    class SharedEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__();self.encoder=HistoryEncoder()
            self.asset_embedding=torch.nn.Embedding(12,5120);self.token_norm=torch.nn.LayerNorm(5120)
            self.head=MeanVarianceHead(5120,3);self.config=SimpleNamespace(adapter_rank=0)
        def forward(self,features,ids,available):
            clean=torch.where(available[...,None],features,torch.zeros_like(features))
            h=self.encoder(clean.reshape(-1,17600)).reshape(*ids.shape,5120)
            return self.head(self.token_norm(h+self.asset_embedding(ids)))
    trace=AllocationTrace();boundaries=[];gradient_events=[]
    def boundary(name,model=None,optimizer=None):
        record=dict(phase=name,observed_monotonic=time.monotonic(),host_memory=host_memory())
        if model is not None:record['accounting']=parameter_accounting(model,optimizer)
        boundaries.append(record)
    started=time.monotonic()
    with trace:
        trace.mark('construct_full_encoder');model=SharedEncoder()
        assert sum(p.numel() for p in model.encoder.parameters())==ENCODER_PARAMETERS
        weight=model.encoder.input_projection.weight
        def incoming(gradient):
            gradient_events.append(dict(phase=trace.phase,stage='incoming_before_accumulate',
                incoming=tensor_record(gradient),existing_native_gradient=None if weight.grad is None else tensor_record(weight.grad),
                observed_monotonic=time.monotonic()))
        def accumulated(parameter):
            gradient_events.append(dict(phase=trace.phase,stage='native_after_accumulate',
                native_gradient=tensor_record(parameter.grad),observed_monotonic=time.monotonic()))
        before=weight.register_hook(incoming);after=weight.register_post_accumulate_grad_hook(accumulated)
        trace.mark('construct_CPUAdamW');optimizer=SetGPUAccumulatedCPUAdamW(model)
        boundary('constructed',model,optimizer)
        for n in asset_counts:
            optimizer.zero_grad();boundary('N'+str(n)+'_before_forward',model,optimizer)
            for micro in range(2):
                trace.mark('N'+str(n)+'_micro'+str(micro+1)+'_forward')
                features=torch.randn(1,n,17600);ids=torch.arange(n).unsqueeze(0)
                available=torch.ones(1,n,dtype=torch.bool)
                mu,rho=model(features,ids,available)
                valid=torch.ones(1,n,3,dtype=torch.bool)
                if micro:valid[:,-1,-1]=False
                targets=torch.randn(1,n,3)*.1
                loss=set_mean_variance_loss(mu,rho,targets,valid,available)
                boundary(trace.phase+'_complete',model,optimizer)
                trace.mark('N'+str(n)+'_micro'+str(micro+1)+'_backward')
                optimizer.accumulate_loss(loss)
                boundary(trace.phase+'_complete',model,optimizer)
                del features,ids,available,mu,rho,valid,targets,loss
            trace.mark('N'+str(n)+'_normalize_clip_CPUcopy');optimizer.gradients()
            boundary(trace.phase+'_complete',model,optimizer)
            trace.mark('N'+str(n)+'_CPUAdamW_step_weight_sync');optimizer.step()
            boundary(trace.phase+'_complete',model,optimizer)
            optimizer.zero_grad();boundary('N'+str(n)+'_zero_grad_complete',model,optimizer)
        before.remove();after.remove()
        trace.mark('cleanup');del weight,optimizer,model
    report=dict(scope='CPU actual full HistoryEncoder and approved AdamW; no Phi4/backbone, CUDA or forecast evidence',
        elapsed_seconds=time.monotonic()-started,asset_counts=list(asset_counts),seed=419,
        encoder_parameters=ENCODER_PARAMETERS,projection_shape=[5120,17600],projection_fp32_bytes=5120*17600*4,
        gradient_events=gradient_events,boundaries=boundaries,trace=trace.report(),host_memory=host_memory(),
        correction='none; phase1 evidence only; original model/admission unchanged')
    (destination/'cpu-trace.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


class CudaAllocationHistory:
    """Bounded allocator actions, distinct from Python wrapper lifetime evidence."""
    def __init__(self,output,*,memory_api=None,max_entries=8192,max_snapshots=6):
        self.output=Path(output);self.memory_api=memory_api or torch.cuda.memory
        self.max_entries=max_entries;self.max_snapshots=max_snapshots
        self.active=False;self.snapshots=[]

    def start(self):
        if self.active:raise RuntimeError('history already active')
        self.memory_api._record_memory_history(enabled='all',context='all',stacks='python',max_entries=self.max_entries)
        self.active=True

    @staticmethod
    def _frames(frames):
        return select_frames(frames,maximum=8)

    def capture(self,phase):
        if not self.active:return
        if len(self.snapshots)>=self.max_snapshots:return
        from scripts.probe_asset_set import durable_json
        started=time.monotonic();raw=self.memory_api._snapshot()
        device=raw.get('device_traces',[[]])[0]
        relevant=[(i,e) for i,e in enumerate(device) if e.get('size',0)>=128*1024**2 or e.get('action')=='oom']
        truncated=len(relevant)>512
        events=[dict(ordinal=i,action=e.get('action'),addr=e.get('addr'),size=e.get('size'),stream=e.get('stream'),
                     frames=self._frames(e.get('frames',[])),original_frame_count=len(e.get('frames',[])),
                     frame_selection='prefer attribution callers, then stack edges; preserve original indices') for i,e in relevant[-512:]]
        blocks=[]
        for segment in raw.get('segments',[]):
            for block in segment.get('blocks',[]):
                if block.get('size',0)>=128*1024**2:
                    blocks.append({k:block.get(k) for k in ('address','size','requested_size','state')})
        value=dict(phase=phase,snapshot_started_monotonic=started,snapshot_finished_monotonic=time.monotonic(),
            allocator_events=events,large_blocks=blocks[-64:],history_entries=len(device),
            history_ring_may_have_wrapped=len(device)>=self.max_entries,filtered_events_truncated=truncated,
            block_filter_truncated=len(blocks)>64,max_entries=self.max_entries,
            semantics='allocator alloc/free_requested/free_completed actions and block states; ordinals have no wall-clock timestamp; missing release can be async or truncated, not proof of leak; outside-PyTorch/CUDA workspace allocations may be absent')
        self.output.mkdir(parents=True,exist_ok=True)
        path=self.output/(str(len(self.snapshots))+'-'+phase+'.json')
        durable_json(path,value)
        self.snapshots.append(dict(path=str(path),phase=phase,large_allocator_event_count=len(events),
            history_ring_may_have_wrapped=value['history_ring_may_have_wrapped'],filtered_events_truncated=truncated))

    def stop(self):
        if self.active:
            self.memory_api._record_memory_history(enabled=None)
            self.active=False


def allocation_update(model,optimizer,batches,check,*,output,allow_zero_a=False,evidence=None,
                      history=None,allocator_counters=None,dispatch_minimum_bytes=8*1024**2):
    """Original optimizer step with bounded observation; no changed computation."""
    from scripts import probe_asset_set as original
    history=history or CudaAllocationHistory(output)
    if allocator_counters is None:
        def allocator_counters():
            # Allocator host counters only: no extra device synchronization.
            return dict(allocated_bytes=torch.cuda.memory_allocated(),reserved_bytes=torch.cuda.memory_reserved(),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
    trace=AllocationTrace(minimum_bytes=dispatch_minimum_bytes,max_events=4096)
    trace.enabled=False
    gradient_events=[];boundaries=[];microsteps=0
    weight=model.encoder.input_projection.weight
    previous_callback=optimizer.progress_callback
    def boundary(name):
        boundaries.append(dict(phase=name,observed_monotonic=time.monotonic(),allocator=allocator_counters()))
    def incoming(gradient):
        if microsteps!=1:return
        gradient_events.append(dict(stage='second_incoming_before_accumulate',observed_monotonic=time.monotonic(),
            incoming=tensor_record(gradient),existing_native_gradient=None if weight.grad is None else tensor_record(weight.grad)))
        history.capture('second-incoming')
    def accumulated(parameter):
        if microsteps!=1:return
        gradient_events.append(dict(stage='second_native_after_accumulate',observed_monotonic=time.monotonic(),native_gradient=tensor_record(parameter.grad)))
        history.capture('second-accumulated')
    def progress(event):
        nonlocal microsteps
        stage=event.get('stage')
        if stage=='microstep_native_accumulated':
            microsteps+=1;boundary('after_backward_micro'+str(microsteps))
            if microsteps==1:history.start();trace.mark('second_forward_backward');trace.enabled=True
            elif microsteps==2:history.capture('second-backward')
        if previous_callback is not None:previous_callback(event)
    def observed_evidence(phase,accounting):
        trace.mark(phase);boundary(phase)
        if phase in ('finalized_gradients','optimizer_complete'):history.capture(phase)
        if evidence is not None:evidence(phase,accounting)
    before=weight.register_hook(incoming);after=weight.register_post_accumulate_grad_hook(accumulated)
    optimizer.progress_callback=progress
    primary_error=None
    try:
        boundary('before_update')
        with trace:
            trace.mark('first_forward_backward')
            result=original.complete_update(model,optimizer,batches,check,allow_zero_a=allow_zero_a,evidence=observed_evidence)
        boundary('after_zero_grad');history.capture('after-zero-grad')
        result['allocation_diagnostics']=dict(gradient_events=gradient_events,allocator_boundaries=boundaries,
            dispatch=trace.report(),allocator_snapshots=list(history.snapshots),
            competing_hypotheses=dict(shared_encoder_incoming_fp32_bytes=5120*17600*4,
                frozen_gate_up_dequant_bf16_bytes=35840*5120*2),
            no_correction=True)
        return result
    except BaseException as error:
        primary_error=error
        raise
    finally:
        optimizer.progress_callback=previous_callback;before.remove();after.remove()
        try:history.stop()
        except Exception as cleanup_error:
            if primary_error is None:raise
            primary_error.add_note('allocator history cleanup failed: '+str(cleanup_error))
