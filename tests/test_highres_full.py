"""Focused CPU mocks for full-run update, selection and persistence semantics."""
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from torch import nn

from crypto_predictor.highres_full import (Caps,IncompleteRun,ResourceBlocked,accumulated_backward,batch,
    eligible_rows,gradient_evidence,run_updates,point_development,stream_predictions,fit_calibration,
    validated_schedule,parameter_groups,comparison_module,write_json)
from crypto_predictor.mean_variance import MeanVarianceHead,mean_variance_loss


class MockModel(nn.Module):
    def __init__(self):
        super().__init__();self.encoder=nn.Linear(2,4);self.backbone=nn.Linear(4,4)
        for p in self.backbone.parameters():p.requires_grad_(False)
        self.head=MeanVarianceHead(4);self.calls=[]
    def forward(self,x,missing):
        self.calls.append((len(x),torch.is_grad_enabled()))
        return self.head(self.backbone(torch.tanh(self.encoder(x))))


def store():
    random=np.random.default_rng(3);n=13
    features=random.normal(size=(n,2)).astype('float32');targets=random.normal(size=(n,3))*.01
    valid=np.ones((n,3),dtype=bool);valid[4,2]=False;valid[5]=False;valid[9,1]=False;valid[12]=False
    targets[~valid]=np.nan
    origins=np.arange(n,dtype=np.int64)*3600+1672531200
    origins[6:8]=1720000000+np.arange(2)*3600;origins[8:10]=1730400000+np.arange(2)*3600
    origins[10:12]=1735700000+np.arange(2)*3600
    return dict(features=features,missingness=np.zeros_like(features,dtype=bool),targets=targets,validlabels=valid,
        partitionindices=dict(fit=np.arange(6),dev=np.arange(6,8),calibration=np.arange(8,10),validation=np.arange(10,12),holdout_availability=np.array([12])),
        partitions=np.array([0]*6+[1]*2+[2]*2+[3]*2+[-1]),origins=origins,forecasts=origins+60,
        label_endpoints=origins[:,None]+np.array([3,24,168])*3600,metadata=dict(data_version='mock'))


def schedule():
    data=store();permutation=np.random.default_rng(7).permutation(eligible_rows(data,'fit'))
    return dict(seed=7,effective_batch=2,fit_origins=5,development_rows=2,updates=3,
        development_updates=[1,3],final_update_origins=1,final_update_valid_cells=int(data['validlabels'][permutation[-1:]].sum()))


def model():torch.manual_seed(11);return MockModel()


def test_valid_cell_weighting_matches_actual_batch_with_invalid_nan(tmp_path):
    data=store();left=model();right=copy.deepcopy(left);rows=np.array([3,4]);scales=np.array([.01,.03,.1])
    evidence=accumulated_backward(left,data,rows,scales,'cpu',Caps(tmp_path,hard=False))
    x,missing,target,valid=batch(data,rows,scales,'cpu')
    losses=mean_variance_loss(*right(x,missing),target,valid);losses['total'].backward()
    assert evidence['valid_cells']==5
    for (name,a),(_,b) in zip(left.named_parameters(),right.named_parameters()):
        if a.requires_grad:torch.testing.assert_close(a.grad,b.grad,rtol=2e-5,atol=2e-7)
    assert torch.isfinite(target).all() and target[1,2]==0


def test_explicit_gradient_families_no_clipping(tmp_path):
    m=model();accumulated_backward(m,store(),np.array([0,1]),np.ones(3),'cpu',Caps(tmp_path,hard=False))
    groups,names=parameter_groups(m);evidence=gradient_evidence(m)
    assert set(names['mean']).isdisjoint(names['variance'])
    assert all(n.startswith('head.variance_head.') for n in names['variance'])
    assert 'encoder.weight' in names['mean'] and 'head.mean_head.weight' in names['mean']
    assert evidence['clipping']==dict(mean=None,variance=None)


def test_full_small_pass_partial_tail_and_point_only_dev(tmp_path):
    m=model();data=store();cfg=schedule()
    result=run_updates(m,data,cfg,{'scope':'mock'},tmp_path,np.ones(3))
    state=result['state'];payload=torch.load(tmp_path/'latest.pt',weights_only=False)
    assert state['updates']==3 and state['examples']==5 and state['microsteps']==5
    assert state['valid_cells_completed']==int(data['validlabels'][eligible_rows(data,'fit')].sum())
    assert state['last_update']['origins']==1 and state['last_update']['valid_cells']==cfg['final_update_valid_cells']
    assert [e['update'] for e in state['dev_events']]==[1,3] and all(e['criterion']=='point' for e in state['dev_events'])
    assert all(g['foreach'] is False and g['weight_decay']==.0001 and g['lr']==.001 for g in result['optimizer'].param_groups)
    assert payload['scheduler'] is None and payload['state']['selection_complete']
    assert not any(n.startswith('backbone.') for n in payload['model'])


def test_pending_dev_resume_exact_next_updates_and_rng(tmp_path):
    data=store();cfg=schedule();identity={'scope':'same'}
    uninterrupted=model();full=run_updates(uninterrupted,data,cfg,identity,tmp_path/'full',np.ones(3))
    interrupted=model()
    def fail_dev(*args):raise IncompleteRun('blocked dev before commit')
    with pytest.raises(IncompleteRun):run_updates(interrupted,data,cfg,identity,tmp_path/'resume',np.ones(3),evaluator=fail_dev)
    checkpoint=torch.load(tmp_path/'resume/latest.pt',weights_only=False)
    assert checkpoint['state']['pending_dev'] and checkpoint['state']['offset']==2
    resumed=model();result=run_updates(resumed,data,cfg,identity,tmp_path/'resume',np.ones(3),resume=tmp_path/'resume/latest.pt')
    for name,value in uninterrupted.state_dict().items():torch.testing.assert_close(value,resumed.state_dict()[name],rtol=0,atol=0)
    assert result['state']['dev_events']==full['state']['dev_events']
    latest=torch.load(tmp_path/'resume/latest.pt',weights_only=False)
    assert latest['state']['budget']['overall_end']==checkpoint['state']['budget']['overall_end']
    assert all(float(s['step'])==3 for s in latest['optimizer']['state'].values())


def test_resume_rejects_sampler_corruption(tmp_path):
    data=store();cfg=schedule()
    run_updates(model(),data,cfg,{'scope':'same'},tmp_path,np.ones(3))
    path=tmp_path/'latest.pt';payload=torch.load(path,weights_only=False);payload['state']['permutation']=payload['state']['permutation'][::-1].copy();torch.save(payload,path)
    with pytest.raises(ValueError,match='permutation'):run_updates(model(),data,cfg,{'scope':'same'},tmp_path,np.ones(3),resume=path)


def test_safety_failure_commits_complete_update_then_stops(tmp_path):
    with pytest.raises(ResourceBlocked):
        run_updates(model(),store(),schedule(),{'scope':'mock'},tmp_path,np.ones(3),after_update=lambda u,o:{'safety_pass':False})
    latest=torch.load(tmp_path/'latest.pt',weights_only=False)
    assert latest['state']['updates']==1 and latest['state']['offset']==2 and latest['state']['pending_dev']
    failure=json.loads((tmp_path/'training-failure.json').read_text())
    assert failure['durable_updates']==1 and failure['candidate_completed_not_durable'] is None
    assert not (tmp_path/'best.pt').exists()


def test_mid_update_oom_preserves_previous_atomic_checkpoint(tmp_path):
    m=model();original=m.forward;counter=[0];preserved=[None]
    def forward(x,missing):
        counter[0]+=1
        if counter[0]==6:raise RuntimeError('CUDA out of memory mock')
        return original(x,missing)
    m.forward=forward
    def progress(event):
        if event['phase']=='development_committed':preserved[0]=hashlib.sha256((tmp_path/'latest.pt').read_bytes()).hexdigest()
    with pytest.raises(RuntimeError,match='out of memory'):run_updates(m,store(),schedule(),{'scope':'mock'},tmp_path,np.ones(3),progress=progress)
    assert hashlib.sha256((tmp_path/'latest.pt').read_bytes()).hexdigest()==preserved[0]
    failure=json.loads((tmp_path/'training-failure.json').read_text())
    assert failure['durable_updates']==1 and failure['candidate_completed_not_durable'] is None


def test_dev_scopes_only_dev_micro1(tmp_path):
    m=model();data=store();data['targets'][0]=np.inf
    result=point_development(m,data,np.ones(3),'cpu',Caps(tmp_path,hard=False))
    assert result['origins']==2 and result['valid_cells']==6
    assert m.calls==[(1,False),(1,False)]
    with pytest.raises(ValueError,match='holdout'):eligible_rows(data,'holdout_availability')


def test_stream_micro1_cpu_exact_float64_truth_and_calibration(tmp_path):
    m=model();data=store();data['targets'][8,0]=.0123456789012345
    caps=Caps(tmp_path,hard=False);path=tmp_path/'calibration.jsonl'
    evidence=stream_predictions(m,data,np.array([8,9]),np.ones(3),'cpu',caps,path,'calibration')
    records=[json.loads(line) for line in path.read_text().splitlines()]
    assert evidence['origins']==2 and evidence['records']==5 and len(records)==5
    assert records[0]['target']==data['targets'][8,0] and records[0]['target']!=float(np.float32(data['targets'][8,0]))
    assert all(n==1 and not grad for n,grad in m.calls)
    assert all('raw_standardized_variance' in r and 'valid_horizons' in r for r in records)
    factors=fit_calibration(path,tmp_path);saved=json.loads((tmp_path/'calibration.json').read_text())
    assert len(factors)==3 and saved['counts']==[2,1,2] and all(v>0 for v in factors)


def test_stream_partial_failure_not_complete_file(tmp_path):
    m=model();original=m.forward;calls=[0]
    def failing(x,missing):
        calls[0]+=1
        if calls[0]>1:raise IncompleteRun('bounded incomplete inference')
        return original(x,missing)
    m.forward=failing;path=tmp_path/'predictions.jsonl'
    with pytest.raises(IncompleteRun):stream_predictions(m,store(),np.array([10,11]),np.ones(3),'cpu',Caps(tmp_path,hard=False),path,'validation')
    assert not path.exists() and path.with_name(path.name+'.partial').exists()


def test_caps_cooperative_phase_and_nonreset_resume(tmp_path):
    now=[0.];caps=Caps(tmp_path,overall=10.,train_dev=3.,clock=lambda:now[0],hard=False)
    now[0]=1.;caps.model_ready();snapshot=caps.snapshot();now[0]=4.
    with pytest.raises(IncompleteRun):caps.check()
    caps.training_complete();caps.check()
    restored=Caps(tmp_path,overall=100.,train_dev=100.,clock=lambda:now[0],hard=False)
    with pytest.raises(IncompleteRun):restored.restore(snapshot)
    assert restored.overall_end==10.


def test_schedule_rejects_implicit_foreach_and_subset(tmp_path):
    source=Path('/home/linde/Desktop/crypto-predictor/runs/ltc-highres/full-data-plan/schedule.json')
    cfg=json.loads(source.read_text());p=tmp_path/'schedule.json';p.write_text(json.dumps(cfg))
    validated_schedule(p)
    cfg['optimizer']['foreach']=None;p.write_text(json.dumps(cfg))
    with pytest.raises(ValueError,match='foreach'):validated_schedule(p)


def test_comparison_missing_api_fails_explicitly(monkeypatch):
    import crypto_predictor.highres_full as full
    monkeypatch.setattr(full.importlib,'import_module',lambda name:SimpleNamespace(canonical_records=lambda *args:[]))
    with pytest.raises(ValueError,match='comparison API missing'):comparison_module()


def test_json_checkpoint_progress_arrays_serializable(tmp_path):
    write_json(tmp_path/'progress.json',{'indices':np.arange(3),'n':np.int64(3)})
    assert json.loads((tmp_path/'progress.json').read_text())=={'indices':[0,1,2],'n':3}


def test_actual_approved_sampler_counts_without_feature_scan():
    root=Path('/home/linde/Desktop/crypto-predictor/data/ltc-history-60d-v1')
    if not root.exists():pytest.skip('approved shared store unavailable')
    parts=np.load(root/'partitions.npy',mmap_mode='r');valid=np.load(root/'validlabels.npy',mmap_mode='r')
    fit=np.flatnonzero((parts==0)&valid.any(axis=1));dev=np.flatnonzero((parts==1)&valid.any(axis=1))
    permutation=np.random.default_rng(7).permutation(fit)
    assert len(fit)==13116 and len(dev)==2205 and len(permutation[-60:])==60
    assert valid[permutation[-60:]].sum()==178 and valid[fit].sum()==39138


def test_nonadditive_vendor_free_used_directly():
    from crypto_predictor.highres_full import sampled_headroom
    mib=1024**2
    sample=dict(total_bytes=12227*mib,used_bytes=11083*mib,free_bytes=200*mib)
    result=sampled_headroom([sample],[])
    assert not result['safety_pass'] and result['sampled_minimum_free_bytes']==200*mib
    assert sample['total_bytes']-sample['used_bytes']>512*mib
    sample['free_bytes']=686*mib
    assert sampled_headroom([sample],[])['safety_pass']
    assert not sampled_headroom([sample],['query failed'])['safety_pass']


def test_hard_caps_stop_blocked_phase_with_failed_manifest(tmp_path):
    import subprocess,sys
    root=Path(__file__).resolve().parents[1]
    code='''import sys,time
from crypto_predictor.highres_full import Caps
caps=Caps(sys.argv[1],overall=.2,train_dev=.1)
caps.model_ready();caps.mark('checkpoint',durable_updates=1)
time.sleep(10)
'''
    result=subprocess.run([sys.executable,'-c',code,str(tmp_path)],cwd=root,capture_output=True,text=True,timeout=3)
    assert result.returncode==124,result.stderr
    receipt=json.loads((tmp_path/'hard-cap.json').read_text())
    assert receipt['status']=='incomplete_time_cap' and receipt['progress']['durable_updates']==1
    assert not receipt['full_comparison_complete'] and json.loads((tmp_path/'manifest.json').read_text())['exit_code']==124


def test_selection_retains_earliest_with_sub_delta_improvement(tmp_path):
    scores=iter([.5,.49995])
    def evaluator(model,store,scales,device,caps):return dict(point=next(scores),origins=2,valid_cells=6)
    result=run_updates(model(),store(),schedule(),{'scope':'mock'},tmp_path,np.ones(3),evaluator=evaluator)
    assert result['state']['best_update']==1 and result['state']['stale']==1
    selected=torch.load(tmp_path/'best.pt',weights_only=False)
    assert selected['selected'] and selected['state']['updates']==1


def test_fixed_qa_oracle_preflight_hash_and_same_model_no_graph(tmp_path,monkeypatch):
    from crypto_predictor.highres_full import load_qa_replay,run_qa_replay
    import crypto_predictor.systems as systems
    main=tmp_path/'main';(main/'tests').mkdir(parents=True)
    path=main/'tests/qa_ltc_full_predictions.py'
    path.write_text('''import json
import torch
from pathlib import Path
def verify_predictions(model,store,scales,selected_checkpoint,calibration_path,validation_path,output_path,caps,device):
    assert not torch.is_grad_enabled()
    assert not model.training and not model.backbone.training
    assert device=="cpu"
    model(torch.ones(1,2),torch.zeros(1,2,dtype=torch.bool))
    receipt={"status":"PASS","same_model":id(model),"same_backbone":id(model.backbone),"microbatch":1}
    Path(output_path).write_text(json.dumps(receipt))
    return receipt
''')
    monkeypatch.setattr(systems,'project_root',lambda:main)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    oracle=load_qa_replay(path,digest);m=model();receipt=tmp_path/'receipt.json'
    evidence=run_qa_replay(oracle,m,store(),np.ones(3),tmp_path/'best.pt',tmp_path/'cal.jsonl',tmp_path/'val.jsonl',receipt,Caps(tmp_path,hard=False),'cpu')
    saved=json.loads(receipt.read_text())
    assert evidence['status']=='PASS' and saved['same_model']==id(m) and saved['same_backbone']==id(m.backbone)
    assert m.calls==[(1,False)]
    assert evidence['source_sha256']==digest and evidence['receipt_sha256']==hashlib.sha256(receipt.read_bytes()).hexdigest()
    with pytest.raises(ValueError,match='SHA256 mismatch'):load_qa_replay(path,'0'*64)
    alternate=tmp_path/'arbitrary.py';alternate.write_bytes(path.read_bytes())
    with pytest.raises(ValueError,match='fixed MAIN'):load_qa_replay(alternate,digest)
    path.write_text(path.read_text()+'\n# changed after preflight\n')
    with pytest.raises(ValueError,match='changed after preflight'):
        run_qa_replay(oracle,m,store(),np.ones(3),None,None,None,receipt,Caps(tmp_path,hard=False),'cpu')


def test_qa_oracle_failure_missing_or_inconsistent_receipt_blocks(tmp_path):
    from crypto_predictor.highres_full import run_qa_replay
    source=tmp_path/'oracle.py';source.write_text('# CPU fake boundary')
    path=tmp_path/'receipt.json';caps=Caps(tmp_path,hard=False)
    oracle=dict(path=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest(),callback=lambda *args:{'status':'FAIL'})
    with pytest.raises(RuntimeError,match='did not PASS'):run_qa_replay(oracle,model(),store(),np.ones(3),None,None,None,path,caps,'cpu')
    oracle['callback']=lambda *args:{'status':'PASS'}
    with pytest.raises(RuntimeError,match='receipt missing'):run_qa_replay(oracle,model(),store(),np.ones(3),None,None,None,path,caps,'cpu')
    path.write_text('{"status":"FAIL"}')
    with pytest.raises(RuntimeError,match='differs'):run_qa_replay(oracle,model(),store(),np.ones(3),None,None,None,path,caps,'cpu')


@pytest.mark.parametrize('partition,rows',[('calibration',[8,9]),('validation',[10,11])])
def test_streamed_fit_and_selection_cutoffs_are_distinct(tmp_path,partition,rows):
    path=tmp_path/(partition+'.jsonl')
    stream_predictions(model(),store(),np.asarray(rows),np.ones(3),'cpu',Caps(tmp_path,hard=False),path,partition)
    records=[json.loads(line) for line in path.read_text().splitlines()]
    assert records
    for record in records:
        assert record['fit_cutoff']==record['training_cutoff']==1719792000
        assert record['selection_cutoff']==1727740800
        assert record['fit_cutoff']<record['selection_cutoff']


def test_reduced_attempt_caps_never_extend_approved_limits():
    from crypto_predictor.highres_full import attempt_limits
    reduced=attempt_limits(6022.,8122.)
    assert reduced['train_dev_seconds']==6022 and reduced['process_hard_seconds']==8112
    assert attempt_limits()['overall_seconds']==8400
    for train,overall in [(-1,8400),(6301,8400),(6300,-1),(6300,8401),(float('nan'),8400),(6300,10)]:
        with pytest.raises(ValueError):attempt_limits(train,overall)
