"""CPU controls for the separate activation-checkpointing feasibility driver."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
import crypto_predictor
# Read shared immutable approved modules; never copy them into this worktree.
crypto_predictor.__path__.append('/home/linde/Desktop/crypto-predictor/crypto_predictor')

SPEC=importlib.util.spec_from_file_location('memory_probe',Path(__file__).parents[1]/'scripts/probe_asset_set_memory.py')
p=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(p)


def test_admission_is_exact_original_function_and_threshold():
    assert p.admit_next is p.original.admit_next
    for baseline,peak,projection in ((9411,10325,13067),(9453,10372,13129)):
        d=p.admit_next(2,4,peak*1024**2,baseline*1024**2,500,4)
        assert not d['admitted'] and d['reason']=='memory_headroom'
        assert d['projected_bytes']==projection*1024**2
        assert d['spare_bytes']==512*1024**2


def test_pre_forward_baseline_uses_supplied_whole_device_sample_once():
    sequence=[]
    def snapshot():sequence.append('baseline');return {'conservative_total_bytes':123,'allocated_bytes':999}
    baseline=p.capture_baseline(snapshot)
    sequence.append('forward')
    assert sequence==['baseline','forward']
    assert baseline['memory']['conservative_total_bytes']==123
    assert baseline['phase']=='after_model_and_CPUoptimizer_before_forward_or_gradients'


def test_saved_inventory_distinguishes_parameter_aliases_and_new_storage():
    model=torch.nn.Linear(3,2,bias=False)
    inventory=p.SavedTensorInventory(model)
    alias=inventory.pack(model.weight[:,0])
    activation=torch.ones(5,requires_grad=True)
    payload=inventory.pack(activation)
    inventory.pack(activation[:2])
    s=inventory.summary()
    assert alias.untyped_storage().data_ptr()==model.weight.untyped_storage().data_ptr()
    assert payload.untyped_storage().data_ptr()==activation.untyped_storage().data_ptr()
    assert not payload.requires_grad  # saved payload only, not a model input substitution
    assert s['preexisting_storage_alias_union_bytes']==24
    assert s['new_saved_storage_union_bytes']==20
    assert s['logical_saved_tensor_bytes']==8+20+8
    assert s['pack_events']==3 and s['retained_observer_tensors']==0
    assert all(not isinstance(x,torch.Tensor) for x in vars(inventory).values())
    assert all(isinstance(x,(str,int)) for k in inventory.observed for x in k)


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from crypto_predictor.mean_variance import MeanVarianceHead
        self.encoder=torch.nn.Linear(8,16)
        self.asset_embedding=torch.nn.Embedding(2,16)
        self.token_norm=torch.nn.LayerNorm(16)
        self.head=MeanVarianceHead(16,3)
        self.config=SimpleNamespace(adapter_rank=0)
    def forward(self,x,ids,available):
        hidden=self.token_norm(self.encoder(x)+self.asset_embedding(ids))
        return self.head(hidden)


def test_instrumentation_preserves_gradient_updates_and_adam_moments(monkeypatch):
    from crypto_predictor.asset_set_optim import SetGPUAccumulatedCPUAdamW
    monkeypatch.setattr(torch.cuda,'synchronize',lambda:None)
    torch.manual_seed(17)
    reference=Toy();candidate=copy.deepcopy(reference)
    a=SetGPUAccumulatedCPUAdamW(reference);b=SetGPUAccumulatedCPUAdamW(candidate)
    batch=(torch.randn(1,2,8),torch.arange(2).unsqueeze(0),torch.ones(1,2,dtype=torch.bool),
           torch.randn(1,2,3),torch.ones(1,2,3,dtype=torch.bool))
    other=list(batch);other[-1]=batch[-1].clone();other[-1][0,1,2]=False
    events=[];b.progress_callback=lambda e:events.append(e['stage'])
    callback=b.progress_callback
    expected=p.original.complete_update(reference,a,[batch,other],lambda:None)
    result=p.observed_update(candidate,b,[batch,other],lambda:None,
        measure=lambda:{'conservative_total_bytes':100})
    assert b.progress_callback is callback
    assert not candidate._forward_hooks
    assert expected['valid_cells']==result['valid_cells']==[6,5]
    for x,y in zip(reference.parameters(),candidate.parameters()):torch.testing.assert_close(x,y,atol=0,rtol=0)
    for x,y in zip(a.state.values(),b.state.values()):
        for key in x:torch.testing.assert_close(x[key],y[key],atol=0,rtol=0)
    phases=[x['phase'] for x in result['phase_measurements']]
    assert phases.count('after_forward')==2 and phases.count('after_backward_microstep')==2
    assert phases.index('native_gradients')<phases.index('optimizer_complete')
    assert phases[-1]=='after_zero_grad'
    assert result['saved_for_backward']['pack_events']>0
    assert result['saved_for_backward']['retained_observer_tensors']==0
    assert events.count('microstep_native_accumulated')==2


def test_instrumentation_restores_hooks_and_callback_on_terminal_error(monkeypatch):
    from crypto_predictor.asset_set_optim import SetGPUAccumulatedCPUAdamW
    model=Toy();optimizer=SetGPUAccumulatedCPUAdamW(model)
    old=lambda e:None;optimizer.progress_callback=old
    def fail(*args,**kwargs):raise RuntimeError('injected OOM boundary')
    monkeypatch.setattr(p.original,'complete_update',fail)
    with pytest.raises(RuntimeError,match='injected OOM'):
        p.observed_update(model,optimizer,[],lambda:None)
    assert optimizer.progress_callback is old and not model._forward_hooks


def test_new_receipt_binds_new_and_old_sources(tmp_path):
    for name in p.SOURCES:
        path=tmp_path/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(name)
    hashes={n:hashlib.sha256((tmp_path/n).read_bytes()).hexdigest() for n in p.SOURCES}
    receipt=tmp_path/'receipt.json';receipt.write_text(json.dumps({'status':'PASS','source_hashes':hashes}))
    assert p.verify_qa(receipt,tmp_path)==hashes
    (tmp_path/'scripts/probe_asset_set.py').write_text('old source changed')
    with pytest.raises(ValueError):p.verify_qa(receipt,tmp_path)


def test_baseline_is_captured_before_warmup_and_same_rule_is_called():
    import ast
    tree=ast.parse(Path(p.__file__).read_text())
    run=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
    calls=[n for n in ast.walk(run) if isinstance(n,ast.Call)]
    baseline=next(n for n in calls if isinstance(n.func,ast.Name) and n.func.id=='capture_baseline')
    warmup=next(n for n in ast.walk(run) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='warmup_started' for t in n.targets))
    assert baseline.lineno<warmup.lineno
    constructors=[n for n in calls if isinstance(n.func,ast.Name) and n.func.id=='CheckpointedAssetSetPhi4Model']
    assert len(constructors)==1
    assert any(k.arg=='activation_checkpointing' and isinstance(k.value,ast.Constant) and k.value.value is True for k in constructors[0].keywords)
    admits=[n for n in calls if isinstance(n.func,ast.Name) and n.func.id=='admit_next']
    assert len(admits)==1 and isinstance(admits[0].args[3],ast.Name) and admits[0].args[3].id=='baseline'


def test_original_measurements_reproduce_without_activation_claim(tmp_path,monkeypatch):
    fixture={'status':'passed','revision':'2db69c1c3e91a05d2c64a3185acfbaf36f744e25','configurations':[], 'admissions':[]}
    for rank,baseline,peak in ((0,9411,10325),(8,9453,10372)):
        d=p.admit_next(2,4,peak*1024**2,baseline*1024**2,500,4.)
        fixture['admissions'].append(dict(rank=rank,next_assets=4,**d))
        fixture['configurations'].append({'rank':rank,'construction_accounting':{
            'frozen_with_quantization':{'unique_storage_bytes':9},'trainable_parameters':{'unique_storage_bytes':2}},
            'configurations':[{'assets':2,'updates':[{'seconds':4.,'optimizer_memory':{'cpu_master_bytes':2}}]}]})
    path=tmp_path/'reference.json';path.write_text(json.dumps(fixture))
    with pytest.raises(ValueError,match='immutable original reference'):
        p.diagnose_saved_memory(path)
    monkeypatch.setattr(p,'REFERENCE_SHA256',hashlib.sha256(path.read_bytes()).hexdigest())
    diagnostic=p.diagnose_saved_memory(path)
    assert diagnostic['sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
    assert [v['measured_increment_bytes']//1024**2 for v in diagnostic['variants']]==[914,919]
    assert all('no activation attribution' in v['unknowns'] for v in diagnostic['variants'])


def test_instrumented_checkpointed_tiny_phi3_matches_uninstrumented(tmp_path):
    import subprocess
    root=Path('/home/linde/Desktop/crypto-predictor')
    code=r'''
import sys,importlib.util
from pathlib import Path
root=Path(sys.argv[1]);candidate=Path(sys.argv[2]);sys.path.insert(0,str(root))
import crypto_predictor
crypto_predictor.__path__.insert(0,str(root/'.worktrees/learned-stats/crypto_predictor'))
import torch
from transformers import Phi3Config,Phi3Model
from crypto_predictor.asset_set_checkpointed import CheckpointedAssetSetPhi4Model
from crypto_predictor.asset_set_model import AssetRegistry,AssetSetConfig
from crypto_predictor.asset_set_optim import SetGPUAccumulatedCPUAdamW
spec=importlib.util.spec_from_file_location('probe',candidate);p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
torch.set_num_threads(1);torch.cuda.synchronize=lambda:None
def make(rank):
 torch.manual_seed(419)
 c=Phi3Config(hidden_size=16,intermediate_size=32,num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=2,vocab_size=32,pad_token_id=0,max_position_embeddings=32,original_max_position_embeddings=32,attention_dropout=0.,resid_pdrop=0.,embd_pdrop=0.)
 return CheckpointedAssetSetPhi4Model(Phi3Model(c).float().eval(),AssetRegistry(('x:A','x:B')),AssetSetConfig(input_size=7,hidden_size=16,adapter_rank=rank),encoder=torch.nn.Linear(7,16),test_only=True).eval()
g=torch.Generator().manual_seed(71)
batch=(torch.randn(1,2,7,generator=g),torch.arange(2).unsqueeze(0),torch.ones(1,2,dtype=torch.bool),torch.randn(1,2,3,generator=g),torch.ones(1,2,3,dtype=torch.bool))
other=list(batch);other[-1]=batch[-1].clone();other[-1][0,1,2]=False
for rank in (0,8):
 a,b=make(rank),make(rank);ao,bo=SetGPUAccumulatedCPUAdamW(a),SetGPUAccumulatedCPUAdamW(b)
 for step in range(2):
  reference=p.original.complete_update(a,ao,[batch,other],lambda:None,allow_zero_a=(rank==8 and step==0))
  observed=p.observed_update(b,bo,[batch,other],lambda:None,allow_zero_a=(rank==8 and step==0),measure=lambda:{'mocked':True})
  for (name,x),(othername,y) in zip(a.named_parameters(),b.named_parameters()):
   assert name==othername;torch.testing.assert_close(x,y,atol=0,rtol=0)
  for x,y in zip(ao.state.values(),bo.state.values()):
   for key in x:torch.testing.assert_close(x[key],y[key],atol=0,rtol=0)
  assert observed['valid_cells']==[6,5] and observed['saved_for_backward']['pack_events']>0
  assert observed['saved_for_backward']['retained_observer_tensors']==0
 assert b.checkpoint_metadata()['activation_checkpointing']=='enabled'
print('rank0/rank8 3-layer checkpointed Phi3 instrumented/uninstrumented exact update and Adam moments PASS')
'''
    result=subprocess.run([str(root/'.venv-backbone/bin/python'),'-c',code,str(root),
        str(Path(__file__).parents[1]/'scripts/probe_asset_set_memory.py')],text=True,capture_output=True,timeout=60)
    assert result.returncode==0,result.stdout+result.stderr


def test_original_approval_bound_sources_remain_byte_identical():
    root=Path('/home/linde/Desktop/crypto-predictor')
    receipt=json.loads((root/'runs/asset-set-v1/code-qa-receipt.json').read_text())
    assert set(receipt['source_hashes'])==set(p.original.SOURCES)
    for name,expected in receipt['source_hashes'].items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==expected,name
        worktree=Path(__file__).parents[1]/name
        if worktree.exists():assert hashlib.sha256(worktree.read_bytes()).hexdigest()==expected,name
