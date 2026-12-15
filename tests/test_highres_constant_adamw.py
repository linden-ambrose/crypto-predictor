"""CPU-only checks for constant AdamW and initialization-eligible selection."""
import copy
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from torch import nn
from crypto_predictor.highres_memory import CPUAdamW,ADAMW_BACKEND,ADAMW_PRESET,adamw_parameter_groups
from crypto_predictor.highres_full import (Caps,IncompleteRun,accumulated_backward,run_updates,validated_schedule)
from tests.test_highres_full import MockModel,store,schedule


class ConstantModel(MockModel):
    def __init__(self):
        super().__init__();self.readout_queries=nn.Embedding(1,4);self.asset_embedding=nn.Embedding(1,4)
    def forward(self,x,missing):
        hidden=self.backbone(torch.tanh(self.encoder(x)))+self.readout_queries.weight[0]+self.asset_embedding.weight[0]
        return self.head(hidden)


def model():torch.manual_seed(11);return ConstantModel()
def config():
    cfg=schedule();cfg.update(memory_backend=ADAMW_BACKEND,optimizer=copy.deepcopy(ADAMW_PRESET),
        development_updates=[0,1,3],initial_checkpoint_eligible=True,selection_minimum_delta=0.,selection_tie_break='earliest',scheduler=None)
    return cfg


def test_groups_are_exact_and_unknown_shared_or_nonfp32_rejected():
    m=model();groups,names=adamw_parameter_groups(m)
    assert list(groups)==['encoder','mean','variance']
    assert set(names['encoder'])=={'encoder.weight','encoder.bias','readout_queries.weight','asset_embedding.weight'}
    assert set(sum(names.values(),[]))=={n for n,p in m.named_parameters() if p.requires_grad}
    assert len({id(p) for group in groups.values() for p in group})==sum(len(group) for group in groups.values())
    m.extra=nn.Parameter(torch.ones(1))
    with pytest.raises(ValueError,match='unknown trainable'):CPUAdamW(m)
    m=model();m.encoder.alias=m.encoder.weight
    with pytest.raises(ValueError,match='duplicate'):CPUAdamW(m)
    with pytest.raises(ValueError,match='FP32'):CPUAdamW(model().double())
    m=model();m.backbone.weight.requires_grad_(True)
    with pytest.raises(ValueError,match='unknown trainable'):CPUAdamW(m)


def test_native_adamw_trajectory_first_last_groups_and_resume(tmp_path):
    left=model();right=copy.deepcopy(left);groups,_=adamw_parameter_groups(left)
    native=torch.optim.AdamW([dict(params=p,lr=ADAMW_PRESET['learning_rates'][n]) for n,p in groups.items()],
        weight_decay=.0001,betas=(.9,.999),eps=1e-8,foreach=False)
    actual=CPUAdamW(right);data=store()
    for update in range(52):
        rows=np.array([3,4]) if update%2 else np.array([4])
        native.zero_grad(set_to_none=True);actual.zero_grad(set_to_none=True)
        accumulated_backward(left,data,rows,np.ones(3),'cpu',Caps(tmp_path,hard=False))
        accumulated_backward(right,data,rows,np.ones(3),'cpu',Caps(tmp_path,hard=False),optimizer=actual)
        native.step();actual.step();actual.zero_grad(set_to_none=True)
        for name,p in left.named_parameters():torch.testing.assert_close(p,dict(right.named_parameters())[name],rtol=0,atol=0)
        assert [g['lr'] for g in actual.param_groups]==[.0003,.0003,.0001]
        if update==25:
            saved=copy.deepcopy(actual.state_dict());weights=copy.deepcopy(right.state_dict())
            right=model();right.load_state_dict(weights);actual=CPUAdamW(right);actual.load_state_dict(saved)
    assert all(p.device.type=='cpu' and p.dtype==torch.float32 for p in actual.state)


@pytest.mark.parametrize('field,value',[('lr',.001),('weight_decay',0.),('betas',(.8,.999)),('eps',1e-7),('foreach',True),('group_name','encoder')])
def test_saved_rate_or_group_override_rejected(field,value):
    opt=CPUAdamW(model());saved=copy.deepcopy(opt.state_dict());saved['native']['param_groups'][2][field]=value
    with pytest.raises(ValueError,match='changed'):opt.load_state_dict(saved)


def test_live_rate_change_and_pending_accumulation_rejected(tmp_path):
    m=model();opt=CPUAdamW(m);accumulated_backward(m,store(),np.array([4]),np.ones(3),'cpu',Caps(tmp_path,hard=False),optimizer=opt)
    with pytest.raises(ValueError,match='uncleared'):opt.state_dict()
    opt.param_groups[0]['lr']=.001
    with pytest.raises(ValueError,match='changed'):opt.step()


@pytest.mark.parametrize('scores,best',[( [1.,2.,3.],0),([1.,1.,1.],0),([1.,.99995,2.],1)])
def test_initial_eligible_strict_point_tie_and_committed_logs(tmp_path,scores,best):
    values=iter(scores);calls=[]
    def evaluate(*args):calls.append(args[1]);return dict(point=next(values),origins=2,valid_cells=6)
    result=run_updates(model(),store(),config(),{'test':'constant'},tmp_path,np.ones(3),evaluator=evaluate)
    state=result['state'];selected=torch.load(tmp_path/'best.pt',weights_only=False)
    assert state['best_update']==best and selected['state']['best_update']==best
    assert [e['update'] for e in state['dev_events']]==[0,1,3] and len(calls)==3
    assert [e['point_change_from_initial'] for e in state['dev_events']]==[s-scores[0] for s in scores]
    logs=json.loads((tmp_path/'updates.json').read_text());assert [e['update'] for e in logs]==[1,2,3]
    assert logs[-1]['origins']==1 and logs[-1]['valid_cells']==config()['final_update_valid_cells']
    assert [e['microsteps'] for e in logs]==[2,2,1]
    for e in logs:
        assert e['learning_rates']==ADAMW_PRESET['learning_rates'] and not e['clipping_applied']
        assert e['gradients']['clipping']==dict(mean=None,variance=None)
        assert e['sigma']['cells']==e['valid_cells'] and 0<=e['sigma']['floor_fraction']<=1
        assert all(np.isfinite(v) for v in e['losses'].values())


@pytest.mark.parametrize('failure_event',[0,1])
def test_initial_or_later_pending_event_resume_exact_trajectory(tmp_path,failure_event):
    cfg=config();identity={'test':'pending'};normal=model()
    expected=run_updates(normal,store(),cfg,identity,tmp_path/'normal',np.ones(3))
    count=[0]
    def fail(model,data,scales,device,caps):
        from crypto_predictor.highres_full import point_development
        index=count[0];count[0]+=1
        if index==failure_event:raise IncompleteRun('pending dev interruption')
        return point_development(model,data,scales,device,caps)
    path=tmp_path/'resume'
    with pytest.raises(IncompleteRun):run_updates(model(),store(),cfg,identity,path,np.ones(3),evaluator=fail)
    saved=torch.load(path/'latest.pt',weights_only=False)
    assert saved['state']['pending_dev'] and saved['state']['updates']==failure_event
    resumed=model();actual=run_updates(resumed,store(),cfg,identity,path,np.ones(3),resume=path/'latest.pt')
    for name,value in normal.state_dict().items():torch.testing.assert_close(value,resumed.state_dict()[name],rtol=0,atol=0)
    assert actual['state']['dev_events']==expected['state']['dev_events']
    assert len(actual['state']['update_events'])==3


@pytest.mark.parametrize('corrupt',['contract','event','initial','pending','sampler','rng','native_rate','log_rate','log_count'])
def test_resume_rejects_immutable_or_progress_corruption(tmp_path,corrupt):
    cfg=config();identity={'test':'tamper'};run_updates(model(),store(),cfg,identity,tmp_path,np.ones(3))
    p=tmp_path/'latest.pt';saved=torch.load(p,weights_only=False)
    if corrupt=='contract':saved['state']['execution_contract']['optimizer']['learning_rates']['mean']=.001
    elif corrupt=='event':saved['state']['dev_events'][0]['update']=1
    elif corrupt=='initial':saved['state']['initial_point']+=1
    elif corrupt=='pending':saved['state']['pending_dev']=True
    elif corrupt=='sampler':saved['state']['permutation']=saved['state']['permutation'][::-1].copy()
    elif corrupt=='rng':saved['rng']={}
    elif corrupt=='log_rate':saved['state']['update_events'][0]['learning_rates']['variance']=.001
    elif corrupt=='log_count':saved['state']['update_events'][0]['valid_cells']+=1
    else:saved['optimizer']['native']['param_groups'][0]['lr']=.001
    torch.save(saved,p)
    with pytest.raises((ValueError,KeyError)):run_updates(model(),store(),cfg,identity,tmp_path,np.ones(3),resume=p)


def test_production_schedule_only_fixed_boundaries_and_no_scheduler(tmp_path):
    source=Path('/home/linde/Desktop/crypto-predictor/runs/ltc-highres/constant-adamw/schedule.json')
    cfg=json.loads(source.read_text());p=tmp_path/'schedule.json';p.write_text(json.dumps(cfg));validated_schedule(p)
    for key,value in [('development_updates',[0,1,13,26,39,52]),('scheduler','plateau'),('selection_minimum_delta',1e-4),('initial_checkpoint_eligible',False)]:
        altered=copy.deepcopy(cfg);altered[key]=value;p.write_text(json.dumps(altered))
        with pytest.raises(ValueError):validated_schedule(p)
