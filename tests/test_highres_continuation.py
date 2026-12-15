"""CPU-only fixtures for the explicit checkpoint/window staging boundary."""
import copy
import json
import time
from pathlib import Path
import numpy as np
import pytest
import torch

from crypto_predictor import highres_continuation as adapter
from crypto_predictor.highres_full import (Caps,IncompleteRun,constant_contract,identity_record,run_updates,attempt_limits)
from crypto_predictor.highres_memory import GPU_ACCUM_ADAMW_BACKEND,telemetry_contract
from tests.test_highres_constant_adamw import model,config
from tests.test_highres_full import store


def equal_tree(left,right):
    if torch.is_tensor(left):assert torch.equal(left,right)
    elif isinstance(left,np.ndarray):assert np.array_equal(left,right)
    elif isinstance(left,dict):
        assert set(left)==set(right)
        for key in left:equal_tree(left[key],right[key])
    elif isinstance(left,(tuple,list)):
        assert type(left)==type(right) and len(left)==len(right)
        for a,b in zip(left,right):equal_tree(a,b)
    else:assert left==right


@pytest.fixture
def parents(tmp_path):
    data=store();data.update(mean=np.zeros(2),std=np.ones(2))
    cfg=config();path=tmp_path/'old.json';path.write_text(json.dumps(cfg))
    identity=identity_record(data,cfg,np.ones(3),adapter.metadata_proxy({'toy':'metadata'}),{'status':'PASS'},path)
    identity.update(telemetry_contract=telemetry_contract(),attempt_limits=attempt_limits(5960.,8060.),
        qa_replay=dict(path='fixed-toy-oracle.py',sha256='a'*64))
    scores=iter([3.,2.])
    def evaluate(*args):return dict(point=next(scores),origins=2,valid_cells=6)
    def interrupt(event):
        if event.get('candidate_update')==3:raise IncompleteRun('stop at committed update2')
    root=tmp_path/'parents'
    with pytest.raises(IncompleteRun):run_updates(model(),data,cfg,identity,root,np.ones(3),evaluator=evaluate,progress=interrupt)
    latest=torch.load(root/'latest.pt',weights_only=False);best=torch.load(root/'best.pt',weights_only=False)
    assert latest['state']['updates']==2 and best['state']['updates']==1
    return data,cfg,identity,root,latest,best


def derived(parents,tmp_path):
    data,old,identity,root,latest,best=parents
    cfg=copy.deepcopy(old);cfg['memory_backend']=GPU_ACCUM_ADAMW_BACKEND
    path=tmp_path/'new.json';path.write_text(json.dumps(cfg))
    new_identity=adapter.derived_identity(data,cfg,identity,{'status':'PASS'},path,identity['qa_replay'])
    adapter.validate_identity_transition(identity,new_identity,old,cfg)
    window=adapter.execution_window(time.monotonic())
    lineage=dict(version='toy-lineage',parents={'latest':'pinned-latest','best':'pinned-best'},new_window=window,
        backend_transition=dict(first_new_update=3,backend=GPU_ACCUM_ADAMW_BACKEND))
    output=[]
    for role,parent in [('latest',latest),('best',best)]:
        _,source,target=adapter.validate_parent(root/(role+'.pt'),parent,identity,data,old)
        output.append(adapter.derive_payload(parent,new_identity,cfg,window,lineage,source,target))
    return cfg,new_identity,window,output


def test_payload_transport_preserves_weights_moments_rng_scalers_sampler_and_selection(parents,tmp_path):
    data,old,identity,root,latest,best=parents
    originals=copy.deepcopy([latest,best]);cfg,new_identity,window,results=derived(parents,tmp_path)
    for original,parent,new in zip(originals,[latest,best],results):
        equal_tree(parent,original)  # adapter did not mutate its source payload
        for key in ('model','rng','selected','format','scheduler'):equal_tree(new[key],parent[key])
        for key in ('native','timings'):equal_tree(new['optimizer'][key],parent['optimizer'][key])
        for key in parent['state']:
            if key not in ('budget','execution_contract'):equal_tree(new['state'][key],parent['state'][key])
        for key in ('data','mean','std','scales','model','selection','clipping','optimizer','scheduler','qa_replay'):
            equal_tree(new['identity'][key],parent['identity'][key])
        lineage=new['state']['continuation_lineage']
        equal_tree(lineage['parent_budget'],parent['state']['budget'])
        equal_tree(lineage['parent_identity'],parent['identity'])
        equal_tree(lineage['parent_execution_contract'],parent['state']['execution_contract'])
        equal_tree(lineage['prior_cpu_history']['update_events'],parent['state']['update_events'])
        assert new['state']['execution_contract']==constant_contract(cfg)
        assert new['state']['budget']==window and new['state']['budget']['train_end'] is None
    assert results[1]['selected'] and results[1]['state']['best_update']==1
    expected=identity_record(data,cfg,np.ones(3),adapter.metadata_proxy(identity['model']),{'status':'PASS'},tmp_path/'new.json')
    expected.update(telemetry_contract=telemetry_contract(),attempt_limits=attempt_limits(2400.,3600.),qa_replay=identity['qa_replay'])
    assert expected==new_identity


def test_ordinary_resume_retains_old_best_on_tie_and_lineage_through_partial_tail(parents,tmp_path):
    data,old,identity,root,latest,best=parents
    cfg,new_identity,window,results=derived(parents,tmp_path)
    output=tmp_path/'derived';output.mkdir()
    for role,payload in zip(('latest','best'),results):torch.save(payload,output/(role+'.pt'))
    actual_model=model()
    actual=run_updates(actual_model,data,cfg,new_identity,output,np.ones(3),resume=output/'latest.pt',
        evaluator=lambda *args:dict(point=2.,origins=2,valid_cells=6))
    normal_model=model();scores=iter([3.,2.,2.])
    normal=run_updates(normal_model,data,old,identity,tmp_path/'normal',np.ones(3),
        evaluator=lambda *args:dict(point=next(scores),origins=2,valid_cells=6))
    for name,value in normal_model.state_dict().items():torch.testing.assert_close(value,actual_model.state_dict()[name],rtol=0,atol=0)
    equal_tree(actual['optimizer'].state_dict()['native'],normal['optimizer'].state_dict()['native'])
    state=actual['state'];assert state['updates']==3 and state['best_update']==1
    assert [e['update'] for e in state['dev_events']]==[0,1,3] and state['dev_events'][-1]['improved'] is False
    assert state['last_update']['origins']==1 and state['last_update']['valid_cells']==old['final_update_valid_cells']
    saved=torch.load(output/'latest.pt',weights_only=False);selected=torch.load(output/'best.pt',weights_only=False)
    equal_tree(saved['state']['continuation_lineage'],results[0]['state']['continuation_lineage'])
    equal_tree(selected,results[1])  # initial selected parent remains untouched on tie
    assert state['budget']['overall_end']<=window['overall_end']


def test_invalid_transport_identity_or_second_transition_fails_closed(parents,tmp_path):
    data,old,identity,root,parent,_=parents
    cfg,new_identity,window,results=derived(parents,tmp_path)
    for key,value in [('effective_batch',4),('seed',8),('optimizer',{})]:
        altered=copy.deepcopy(cfg);altered[key]=value
        with pytest.raises(ValueError,match='only accumulation'):adapter.validate_schedule_transition(old,altered)
    for key in ('scales','model','selection','qa_replay'):
        altered=copy.deepcopy(new_identity);altered[key]=None
        with pytest.raises(ValueError,match='immutable'):adapter.validate_identity_transition(identity,altered,old,cfg)
    _,source,target=adapter.validate_parent(root/'latest.pt',parent,identity,data,old)
    bad=copy.deepcopy(source);bad['names_shapes']=[]
    with pytest.raises(ValueError,match='source optimizer'):adapter.derive_payload(parent,new_identity,cfg,window,{},bad,target)
    with pytest.raises(ValueError,match='already-derived'):adapter.derive_payload(results[0],new_identity,cfg,window,{},source,target)
    corrupt=copy.deepcopy(parent);corrupt['model']['encoder.weight']=torch.ones(1)
    with pytest.raises(ValueError,match='shape/dtype'):adapter.custom_proxy(corrupt)


def test_new_window_is_one_shot_and_existing_restore_never_extends_it(tmp_path):
    output=tmp_path/'once';adapter.reserve_output(output)
    with pytest.raises(FileExistsError):adapter.reserve_output(output)
    old=dict(started=1.,train_end=2.,overall_end=3.);original=copy.deepcopy(old)
    now=[100.];clock=lambda:now[0];window=adapter.execution_window(clock())
    assert window==dict(started=100.,overall_end=3690.,train_end=None)
    caps=Caps(tmp_path,clock=clock,overall=3590.,train_dev=2400.,hard=False)
    with pytest.raises(IncompleteRun):caps.restore(old)
    assert old==original
    caps=Caps(tmp_path,clock=clock,overall=3590.,train_dev=2400.,hard=False);caps.restore(window);caps.model_ready()
    committed=caps.snapshot();assert committed['train_end']==2500.
    now[0]=200.;later=Caps(tmp_path,clock=clock,overall=3590.,train_dev=2400.,hard=False);later.model_ready();later.restore(committed)
    assert later.snapshot()==committed  # later model_ready cannot renew saved phase or overall caps
    now[0]=3700.
    with pytest.raises(IncompleteRun):later.restore(window)
    for invalid in (float('nan'),float('inf'),-1):
        with pytest.raises(ValueError):adapter.execution_window(invalid)


def test_file_pins_and_exact_core_sources_fail_closed(tmp_path,monkeypatch):
    path=tmp_path/'parent.pt';path.write_bytes(b'fixture')
    record=dict(path=str(path),sha256=adapter.sha256(path))
    assert adapter.checked_file(record)==path
    path.write_bytes(b'changed')
    with pytest.raises(ValueError,match='pinned'):adapter.checked_file(record)
    work=tmp_path/'work';archive=tmp_path/'archive';work.mkdir();archive.mkdir();original={};current={}
    edited={'crypto_predictor/highres_full.py','crypto_predictor/highres_memory.py'}
    names=list(edited)+['component'+str(n)+'.py' for n in range(10)]
    for relative in names:
        target=work/relative;target.parent.mkdir(exist_ok=True);target.write_text('gpu' if relative in edited else 'same')
        old=archive/relative;old.parent.mkdir(exist_ok=True);old.write_text('cpu' if relative in edited else 'same')
        original[relative]=adapter.sha256(old);current[relative]=adapter.sha256(target)
    receipt=tmp_path/'core.json';receipt.write_text(json.dumps(dict(status='PASS',source_hashes=current)))
    plan=dict(current_source_hashes=current,original_sources=str(archive),approved_core_receipt=dict(path=str(receipt)))
    monkeypatch.setattr(adapter,'WORK',work)
    adapter.validate_sources({'source_hashes':original},plan)
    (work/'component0.py').write_text('changed')
    with pytest.raises(ValueError,match='current approved source'):adapter.validate_sources({'source_hashes':original},plan)
    (work/'component0.py').write_text('same');(archive/'crypto_predictor/highres_memory.py').write_text('wrong parent')
    with pytest.raises(ValueError,match='archive'):adapter.validate_sources({'source_hashes':original},plan)


def test_production_config_and_plan_are_fixed_reviewable_data():
    original=json.loads((adapter.MAIN/'runs/ltc-highres/constant-adamw/schedule.json').read_text())
    cfg=json.loads(adapter.CONFIG.read_text());adapter.validate_schedule_transition(original,cfg)
    plan=json.loads(adapter.PLAN.read_text())
    assert plan['config']['sha256']==adapter.sha256(adapter.CONFIG)
    assert plan['limits']==dict(train_dev_seconds=2400,overall_seconds=3600,process_hard_seconds=3590,cleanup_reserve_seconds=10)
    assert plan['remaining']==dict(origins=6204,updates=25,development_updates=[39,52],final_origins=60,final_valid_cells=178)
    assert plan['parents']['latest']['sha256']==adapter.LATEST_SHA and plan['parents']['best']['sha256']==adapter.BEST_SHA


def test_exact_source_bound_approval_and_reviewed_host_are_required(tmp_path,monkeypatch):
    work=tmp_path/'work';evidence=tmp_path/'evidence';work.mkdir();evidence.mkdir()
    monkeypatch.setattr(adapter,'WORK',work);monkeypatch.setattr(adapter,'EVIDENCE',evidence)
    for relative in adapter.OWNED:
        path=work/relative;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('reviewed')
    host=evidence/'approved_training_once.py';host.write_text('reviewed host')
    report=evidence/'report.md';report.write_text('PASS')
    receipt=dict(status='PASS',source_hashes={r:adapter.sha256(work/r) for r in adapter.OWNED},
        report_path=str(report),report_sha256=adapter.sha256(report),host_source_sha256=adapter.sha256(host))
    path=evidence/'code-qa-receipt.json';path.write_text(json.dumps(receipt))
    assert adapter.validate_approval(path)['host_source_sha256']==adapter.sha256(host)
    altered=dict(receipt,permissions='granted');path.write_text(json.dumps(altered))
    with pytest.raises(ValueError,match='schema'):adapter.validate_approval(path)
    path.write_text(json.dumps(receipt));host.write_text('unreviewed host')
    with pytest.raises(ValueError,match='host source'):adapter.validate_approval(path)
    host.write_text('reviewed host');(work/adapter.OWNED[0]).write_text('unreviewed adapter')
    with pytest.raises(ValueError,match='source changed'):adapter.validate_approval(path)
