"""CPU-only allocation observation controls; never start actual CUDA history."""
import copy
import gc
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
import crypto_predictor
crypto_predictor.__path__.append('/home/linde/Desktop/crypto-predictor/crypto_predictor')
from crypto_predictor.asset_set_allocation import AllocationTrace,CudaAllocationHistory,tensor_record,allocation_update


def test_dispatch_retains_metadata_only_and_bounds_events():
    t=AllocationTrace(minimum_bytes=1,max_events=2)
    with t:
        x=torch.ones(3);y=x+1;z=y+2
    assert len(t.events)==2 and t.dropped>0
    assert all(isinstance(r,dict) and 'python_stack' in r for r in t.events)
    assert all(not isinstance(x,torch.Tensor) for x in vars(t).values())
    del x,y,z;gc.collect()
    assert all(e['tensor_wrapper_released_monotonic']!='unknown' for e in t.events)
    assert t.report()['retained_tensor_or_graph_references']==0


def test_shared_incoming_gradient_is_fixed_across_N_and_accumulated_in_place():
    layer=torch.nn.Linear(7,5,bias=False)
    seen=[]
    def incoming(g):seen.append((g.data_ptr(),None if layer.weight.grad is None else layer.weight.grad.data_ptr(),tuple(g.shape)))
    hook=layer.weight.register_hook(incoming)
    for n in (2,4):
        layer.weight.grad=None
        for _ in range(2):layer(torch.ones(n,7)).sum().backward()
        assert seen[-2][1] is None
        assert seen[-1][0]!=seen[-1][1]
        assert layer.weight.grad.data_ptr()==seen[-1][1]
        assert seen[-1][2]==(5,7)
    hook.remove()


class FakeMemory:
    def __init__(self):self.calls=[]
    def _record_memory_history(self,**kwargs):self.calls.append(kwargs)
    def _snapshot(self):
        frames=[{'filename':'x'*1000,'line':2,'name':'y'*1000} for _ in range(12)]
        events=[{'action':action,'addr':11,'size':367001600,'stream':0,'frames':frames}
                for action in ('alloc','free_requested','free_completed')]
        return {'device_traces':[events], 'segments':[{'blocks':[{'address':11,'size':367001600,'requested_size':367001600,'state':'inactive'}]}]}


def test_allocator_lifetimes_are_distinct_from_wrapper_lifetimes(tmp_path):
    memory=FakeMemory();history=CudaAllocationHistory(tmp_path,memory_api=memory)
    history.start();history.capture('second-backward');history.stop()
    value=json.loads((tmp_path/'0-second-backward.json').read_text())
    assert [e['action'] for e in value['allocator_events']]==['alloc','free_requested','free_completed']
    assert value['large_blocks'][0]['state']=='inactive'
    assert len(value['allocator_events'][0]['frames'])==8
    assert len(value['allocator_events'][0]['frames'][0]['filename'])==320
    assert memory.calls[0]=={'enabled':'all','context':'all','stacks':'python','max_entries':8192}
    assert memory.calls[-1]=={'enabled':None}


def test_allocator_snapshot_count_ring_and_filter_bounds(tmp_path):
    class Many(FakeMemory):
        def _snapshot(self):
            event=super()._snapshot()['device_traces'][0][0]
            return {'device_traces':[[event]*9000],'segments':[]}
    memory=Many();h=CudaAllocationHistory(tmp_path,memory_api=memory,max_snapshots=1)
    h.start();h.capture('bounded');h.capture('ignored');h.stop()
    value=json.loads((tmp_path/'0-bounded.json').read_text())
    assert len(value['allocator_events'])==512
    assert value['filtered_events_truncated'] and value['history_ring_may_have_wrapped']
    assert len(h.snapshots)==1 and not (tmp_path/'1-ignored.json').exists()


class ToyEncoder(torch.nn.Module):
    def __init__(self):super().__init__();self.input_projection=torch.nn.Linear(7,16)
    def forward(self,x):return self.input_projection(x).tanh()


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from crypto_predictor.mean_variance import MeanVarianceHead
        self.encoder=ToyEncoder();self.asset_embedding=torch.nn.Embedding(2,16)
        self.token_norm=torch.nn.LayerNorm(16);self.head=MeanVarianceHead(16,3)
        self.config=SimpleNamespace(adapter_rank=0)
    def forward(self,x,ids,available):
        x=torch.where(available[...,None],x,torch.zeros_like(x))
        return self.head(self.token_norm(self.encoder(x)+self.asset_embedding(ids)))


def batches():
    g=torch.Generator().manual_seed(117)
    batch=(torch.randn(1,2,7,generator=g),torch.arange(2).unsqueeze(0),torch.ones(1,2,dtype=torch.bool),torch.randn(1,2,3,generator=g),torch.ones(1,2,3,dtype=torch.bool))
    other=list(batch);other[-1]=batch[-1].clone();other[-1][0,1,2]=False
    return [batch,other]


def test_observation_preserves_weighted_updates_gradients_and_moments(tmp_path,monkeypatch):
    from crypto_predictor.asset_set_optim import SetGPUAccumulatedCPUAdamW
    from scripts import probe_asset_set as original
    monkeypatch.setattr(torch.cuda,'synchronize',lambda:None)
    torch.manual_seed(419);reference=Toy();model=copy.deepcopy(reference)
    a,b=SetGPUAccumulatedCPUAdamW(reference),SetGPUAccumulatedCPUAdamW(model)
    callback=lambda e:None;b.progress_callback=callback
    expected=original.complete_update(reference,a,batches(),lambda:None)
    history=CudaAllocationHistory(tmp_path,memory_api=FakeMemory())
    observed=allocation_update(model,b,batches(),lambda:None,output=tmp_path,history=history,allocator_counters=lambda:{'mocked':True},dispatch_minimum_bytes=1)
    assert expected['valid_cells']==observed['valid_cells']==[6,5]
    for x,y in zip(reference.parameters(),model.parameters()):torch.testing.assert_close(x,y,atol=0,rtol=0)
    for x,y in zip(a.state.values(),b.state.values()):
        for k in x:torch.testing.assert_close(x[k],y[k],atol=0,rtol=0)
    d=observed['allocation_diagnostics'];g=d['gradient_events']
    assert len(g)==2 and g[0]['incoming']['storage_pointer']!=g[0]['existing_native_gradient']['storage_pointer']
    assert g[1]['native_gradient']['storage_pointer']==g[0]['existing_native_gradient']['storage_pointer']
    assert len(history.snapshots)==6 and not history.active
    assert b.progress_callback is callback
    assert not model.encoder.input_projection.weight._backward_hooks
    assert d['no_correction']


def test_failure_restores_hooks_callback_and_primary_error(tmp_path,monkeypatch):
    from crypto_predictor.asset_set_optim import SetGPUAccumulatedCPUAdamW
    from scripts import probe_asset_set as original
    model=Toy();optimizer=SetGPUAccumulatedCPUAdamW(model);callback=lambda e:None;optimizer.progress_callback=callback
    class BadStop:
        snapshots=[]
        def stop(self):raise RuntimeError('cleanup failure')
    def fail(*args,**kwargs):raise ValueError('primary missing gradient')
    monkeypatch.setattr(original,'complete_update',fail)
    with pytest.raises(ValueError,match='primary missing gradient') as caught:
        allocation_update(model,optimizer,[],lambda:None,output=tmp_path,history=BadStop(),allocator_counters=lambda:{})
    assert 'cleanup failure' in caught.value.__notes__[0]
    assert optimizer.progress_callback is callback
    assert not model.encoder.input_projection.weight._backward_hooks
    assert not model.encoder.input_projection.weight._post_accumulate_grad_hooks


def test_variance_isolation_and_partial_gradients_stay_blocking(tmp_path,monkeypatch):
    from crypto_predictor.asset_set_model import set_mean_variance_loss
    from crypto_predictor.asset_set_optim import SetGPUAccumulatedCPUAdamW
    model=Toy();batch=batches()[0]
    result=set_mean_variance_loss(*model(*batch[:3]),batch[3],batch[4],batch[2]);result['uncertainty'].backward()
    assert model.encoder.input_projection.weight.grad is None
    assert model.head.variance_head.weight.grad is not None
    opt=SetGPUAccumulatedCPUAdamW(model)
    with pytest.raises(RuntimeError,match='missing'):
        opt.accumulate_gradients(valid_cells=6)


def test_diagnostic_driver_uses_original_admission_and_exact16_sources():
    spec=importlib.util.spec_from_file_location('allocation_probe',Path(__file__).parents[1]/'scripts/probe_asset_set_allocation.py')
    p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
    assert p.admit_next is p.original.admit_next
    assert len(p.SOURCES)==16 and len(set(p.SOURCES))==16
    assert p.REFERENCE_SHA256=='4400614951072b6982f2dd272e26ba62ba0092d4e0abdf19cf2e6630694c791a'


def test_checkpointed_model_diagnostic_equivalence_masks_and_strict_resume(tmp_path):
    import subprocess
    root=Path('/home/linde/Desktop/crypto-predictor')
    code=r'''
import sys,importlib.util
from pathlib import Path
root=Path(sys.argv[1]);work=Path(sys.argv[2]);out=Path(sys.argv[3]);sys.path.insert(0,str(root))
import crypto_predictor
crypto_predictor.__path__.insert(0,str(work/'crypto_predictor'))
import torch
from transformers import Phi3Config,Phi3Model
from crypto_predictor.asset_set_checkpointed import CheckpointedAssetSetPhi4Model
from crypto_predictor.asset_set_model import AssetRegistry,AssetSetConfig
from crypto_predictor.asset_set_optim import SetGPUAccumulatedCPUAdamW
from crypto_predictor.asset_set_checkpoint import save_set_checkpoint,load_set_checkpoint
from crypto_predictor.asset_set_allocation import allocation_update
from scripts import probe_asset_set as original
torch.set_num_threads(1);torch.cuda.synchronize=lambda:None
class Encoder(torch.nn.Module):
 def __init__(self):super().__init__();self.input_projection=torch.nn.Linear(7,16)
 def forward(self,x):return self.input_projection(x)
class History:
 def __init__(self):self.active=False;self.snapshots=[]
 def start(self):self.active=True
 def capture(self,phase):
  if self.active:self.snapshots.append({'phase':phase})
 def stop(self):self.active=False
def make(rank):
 torch.manual_seed(419)
 c=Phi3Config(hidden_size=16,intermediate_size=32,num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=2,vocab_size=32,pad_token_id=0,max_position_embeddings=32,original_max_position_embeddings=32,attention_dropout=0.,resid_pdrop=0.,embd_pdrop=0.)
 return CheckpointedAssetSetPhi4Model(Phi3Model(c).float().eval(),AssetRegistry(('x:A','x:B')),AssetSetConfig(input_size=7,hidden_size=16,adapter_rank=rank),encoder=Encoder(),test_only=True).eval()
g=torch.Generator().manual_seed(71)
b=(torch.randn(1,2,7,generator=g),torch.arange(2).unsqueeze(0),torch.ones(1,2,dtype=torch.bool),torch.randn(1,2,3,generator=g),torch.ones(1,2,3,dtype=torch.bool))
b2=list(b);b2[-1]=b[-1].clone();b2[-1][0,1,2]=False
for rank in (0,8):
 a,m=make(rank),make(rank);ao,mo=SetGPUAccumulatedCPUAdamW(a),SetGPUAccumulatedCPUAdamW(m)
 with torch.no_grad():
  x=b[0].clone();mask=b[2].clone();mask[:,1]=False
  clean=m(x,b[1],mask);x[:,1]=float('nan');dirty=m(x,b[1],mask)
  for l,r in zip(clean,dirty):torch.testing.assert_close(l,r,atol=0,rtol=0)
 original.complete_update(a,ao,[b,b2],lambda:None,allow_zero_a=rank==8)
 observed=allocation_update(m,mo,[b,b2],lambda:None,output=out,history=History(),allocator_counters=lambda:{},allow_zero_a=rank==8,dispatch_minimum_bytes=1)
 assert observed['valid_cells']==[6,5]
 for l,r in zip(a.parameters(),m.parameters()):torch.testing.assert_close(l,r,atol=0,rtol=0)
 for l,r in zip(ao.state.values(),mo.state.values()):
  for k in l:torch.testing.assert_close(l[k],r[k],atol=0,rtol=0)
 path=out/('rank'+str(rank)+'.pt');pre={'synthetic':True}
 save_set_checkpoint(path,m,mo,preprocessing=pre,target_scales={'x:A':[1.,1.,1.],'x:B':[1.,1.,1.]},progress={'sampler':{'offset':4}})
 resumed=make(rank);ro=SetGPUAccumulatedCPUAdamW(resumed);load_set_checkpoint(path,resumed,ro,expected_preprocessing=pre)
 original.complete_update(m,mo,[b,b2],lambda:None)
 allocation_update(resumed,ro,[b,b2],lambda:None,output=out,history=History(),allocator_counters=lambda:{},dispatch_minimum_bytes=1)
 for l,r in zip(m.parameters(),resumed.parameters()):torch.testing.assert_close(l,r,atol=0,rtol=0)
 for l,r in zip(mo.state.values(),ro.state.values()):
  for k in l:torch.testing.assert_close(l[k],r[k],atol=0,rtol=0)
print('3-layer checkpointed Phi3 rank0/rank8 observation/masking/weighted-update/strict-resume exact PASS')
'''
    result=subprocess.run([str(root/'.venv-backbone/bin/python'),'-c',code,str(root),str(Path(__file__).parents[1]),str(tmp_path)],text=True,capture_output=True,timeout=60)
    assert result.returncode==0,result.stdout+result.stderr


def test_history_start_failure_is_terminal_and_restores_observer(tmp_path,monkeypatch):
    from crypto_predictor.asset_set_optim import SetGPUAccumulatedCPUAdamW
    monkeypatch.setattr(torch.cuda,'synchronize',lambda:None)
    class NoHistory:
        snapshots=[]
        stopped=False
        def start(self):raise RuntimeError('allocator API unavailable')
        def stop(self):self.stopped=True
    model=Toy();optimizer=SetGPUAccumulatedCPUAdamW(model);history=NoHistory()
    with pytest.raises(RuntimeError,match='allocator API unavailable'):
        allocation_update(model,optimizer,batches(),lambda:None,output=tmp_path,history=history,allocator_counters=lambda:{})
    assert history.stopped and optimizer.progress_callback is None
    assert not model.encoder.input_projection.weight._backward_hooks


def test_old_twelve_approved_sources_remain_byte_identical():
    import hashlib
    root=Path('/home/linde/Desktop/crypto-predictor')
    receipt=json.loads((root/'runs/asset-set-memory-v1/code-qa-receipt.json').read_text())
    assert len(receipt['source_hashes'])==12
    for name,digest in receipt['source_hashes'].items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
        p=Path(__file__).parents[1]/name
        if p.exists():assert hashlib.sha256(p.read_bytes()).hexdigest()==digest,name


def test_frame_selection_keeps_bnb_backward_without_assuming_stack_order():
    from crypto_predictor.asset_set_allocation import select_frames
    frames=[dict(filename='asset_set_allocation'+str(i),line=i,name='other') for i in range(30)]
    frames[3]=dict(filename='bitsandbytes/autograd/_functions.py',line=384,name='backward')
    frames[20]=dict(filename='bitsandbytes/functional.py',line=1060,name='dequantize_4bit')
    for order in (frames,list(reversed(frames))):
        selected=select_frames(order)
        assert len(selected)==8
        assert {'backward','dequantize_4bit'} <= {x['name'] for x in selected}
        assert all(isinstance(x['original_frame_index'],int) for x in selected)
