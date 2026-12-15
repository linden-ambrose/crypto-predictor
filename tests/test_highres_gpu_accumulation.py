"""CPU deterministic transport contract; real CUDA performance is measured separately."""
import copy
import numpy as np
import pytest
import torch
from crypto_predictor.highres_memory import (CPUAdamW,GPUAccumulatedCPUAdamW,
    GPU_ACCUM_ADAMW_BACKEND,transport_only_optimizer_state)
from crypto_predictor.highres_full import Caps,IncompleteRun,accumulated_backward,run_updates
from tests.test_highres_constant_adamw import model,config
from tests.test_highres_full import store


@pytest.mark.parametrize('rows',[[3,4],[4],[0,1,3,4]])
def test_transport_gradients_weights_moments_and_no_second_buffer(tmp_path,rows):
    a=model();b=copy.deepcopy(a);left=CPUAdamW(a);right=GPUAccumulatedCPUAdamW(b)
    frozen=copy.deepcopy(b.backbone.state_dict())
    for _ in range(3):
        left.zero_grad();right.zero_grad()
        e1=accumulated_backward(a,store(),np.array(rows),np.ones(3),'cpu',Caps(tmp_path,hard=False),left)
        e2=accumulated_backward(b,store(),np.array(rows),np.ones(3),'cpu',Caps(tmp_path,hard=False),right)
        assert e1['valid_cells']==e2['valid_cells']
        for n in left.gradients():torch.testing.assert_close(left.gradients()[n],right.gradients()[n],rtol=0,atol=0)
        for key in e1['losses']:assert e1['losses'][key]==pytest.approx(e2['losses'][key],rel=2e-7,abs=1e-8)
        assert all(p.grad is not None for _,p,_ in right.pairs)
        assert right.timings['cpu_accumulation_seconds']==0
        left.step();right.step()
        for n,p in a.named_parameters():torch.testing.assert_close(p,dict(b.named_parameters())[n],rtol=0,atol=0)
        for sa,sb in zip(left.state.values(),right.state.values()):
            for key in sa:torch.testing.assert_close(sa[key],sb[key],rtol=0,atol=0)
        assert all(torch.equal(v,b.backbone.state_dict()[n]) for n,v in frozen.items())
    assert right.timings['microsteps']==3*len(rows)
    assert all(v.device.type=='cpu' for s in right.state.values() for v in s.values())


def test_partial_state_rejected_and_zero_clears_both_devices(tmp_path):
    m=model();opt=GPUAccumulatedCPUAdamW(m)
    loss=sum(p.sum() for p in m.parameters() if p.requires_grad);loss.backward();opt.accumulate_gradients()
    assert all(s.grad is None for _,_,s in opt.pairs)
    with pytest.raises(ValueError,match='uncleared'):opt.state_dict()
    opt.finalize_gradients();identities=[id(s.grad) for _,_,s in opt.pairs]
    opt.finalize_gradients();assert identities==[id(s.grad) for _,_,s in opt.pairs]
    with pytest.raises(RuntimeError,match='finalized'):opt.accumulate_gradients()
    opt.zero_grad();assert all(p.grad is None and s.grad is None for _,p,s in opt.pairs)
    assert all(g is None for g in opt.gradients().values())
    opt.state_dict()


def test_nonfinite_and_missing_gradients_block_before_update():
    m=model();opt=GPUAccumulatedCPUAdamW(m)
    with pytest.raises(RuntimeError,match='missing'):opt.accumulate_gradients()
    for _,p,_ in opt.pairs:p.grad=torch.ones_like(p)
    opt.pairs[-1][1].grad.fill_(float('nan'))
    before=copy.deepcopy(m.state_dict())
    with pytest.raises(RuntimeError,match='nonfinite'):opt.accumulate_gradients()
    assert not opt.state
    assert all(torch.equal(v,m.state_dict()[n]) for n,v in before.items())


def test_explicit_transport_migration_and_strict_resume_metadata(tmp_path):
    a=model();baseline=CPUAdamW(a)
    accumulated_backward(a,store(),np.array([3,4]),np.ones(3),'cpu',Caps(tmp_path,hard=False),baseline)
    baseline.step();baseline.zero_grad();saved=copy.deepcopy(baseline.state_dict())
    b=copy.deepcopy(a);candidate=GPUAccumulatedCPUAdamW(b)
    with pytest.raises(ValueError,match='incompatible'):candidate.load_state_dict(saved)
    migrated=transport_only_optimizer_state(saved,baseline.metadata(),candidate.metadata())
    candidate.load_state_dict(migrated)
    assert saved['memory_backend']==baseline.metadata()
    for corrupt in ['preset','names_shapes']:
        bad=copy.deepcopy(candidate.metadata());bad[corrupt]=None
        with pytest.raises(ValueError):transport_only_optimizer_state(saved,baseline.metadata(),bad)
    for opt,m in [(baseline,a),(candidate,b)]:
        accumulated_backward(m,store(),np.array([4]),np.ones(3),'cpu',Caps(tmp_path,hard=False),opt);opt.step();opt.zero_grad()
    for n,p in a.named_parameters():torch.testing.assert_close(p,dict(b.named_parameters())[n],rtol=0,atol=0)
    resumed=GPUAccumulatedCPUAdamW(b);resumed.load_state_dict(candidate.state_dict())
    assert resumed.metadata()==candidate.metadata()


def test_candidate_checkpoint_resume_timeout_rollback_and_source_gate(tmp_path):
    cfg=config();cfg['memory_backend']=GPU_ACCUM_ADAMW_BACKEND;identity={'sources':'pinned'}
    normal=model();run_updates(normal,store(),cfg,identity,tmp_path/'full',np.ones(3))
    interrupted=model();calls=[0]
    class Interrupt(Caps):
        def check(self):
            super().check()
            if self.runtime_cache.get('stage')=='microstep_complete':
                calls[0]+=1
                if calls[0]==2:raise IncompleteRun('test timeout midwindow')
    caps=Interrupt(tmp_path/'part',hard=False)
    with pytest.raises(IncompleteRun):run_updates(interrupted,store(),cfg,identity,tmp_path/'part',np.ones(3),caps=caps)
    checkpoint=tmp_path/'part/latest.pt';saved=torch.load(checkpoint,weights_only=False)
    assert saved['state']['updates']==0 and saved['state']['offset']==0
    # Runner rolls model and native optimizer back to the last committed update.
    for n,p in interrupted.state_dict().items():
        if not n.startswith('backbone.'):torch.testing.assert_close(p,saved['model'][n],rtol=0,atol=0)
    result=run_updates(interrupted,store(),cfg,identity,tmp_path/'part',np.ones(3),resume=checkpoint)
    assert result['state']['updates']==3
    for n,p in normal.state_dict().items():torch.testing.assert_close(p,interrupted.state_dict()[n],rtol=0,atol=0)
    with pytest.raises(ValueError,match='identity'):run_updates(model(),store(),cfg,{'sources':'changed'},tmp_path/'other',np.ones(3),resume=checkpoint)
    saved['state']['budget']['overall_end']=0;torch.save(saved,checkpoint)
    with pytest.raises(IncompleteRun):run_updates(model(),store(),cfg,identity,tmp_path/'expired',np.ones(3),resume=checkpoint)


def test_variance_objective_stays_isolated_from_encoder_and_mean():
    from crypto_predictor.mean_variance import mean_variance_loss
    m=model();mu,rho=m(torch.randn(1,2),torch.zeros(1,2,dtype=torch.bool))
    losses=mean_variance_loss(mu,rho,torch.randn(1,3),torch.ones(1,3,dtype=torch.bool))
    losses['uncertainty'].backward()
    for name,p in m.named_parameters():
        if name.startswith('head.variance_head.'):assert p.grad is not None and torch.isfinite(p.grad).all()
        else:assert p.grad is None


def test_benchmark_source_and_qa_audits_fail_closed(tmp_path):
    import hashlib,json
    from scripts.benchmark_highres_accumulation import audit_sources,check_budget_record,validate_qa
    archived=tmp_path/'old';current=tmp_path/'new';archived.mkdir();current.mkdir()
    (archived/'file.py').write_text('old');(current/'file.py').write_text('candidate')
    digest=hashlib.sha256(b'old').hexdigest();payload={'identity':{'source_hashes':{'file.py':digest}}}
    assert audit_sources(payload,archived,current)['file.py']['sha256']==digest
    (archived/'file.py').write_text('changed')
    with pytest.raises(ValueError,match='source mismatch'):audit_sources(payload,archived,current)
    record=dict(overall_end=10.,train_end=5.,started=0.)
    assert check_budget_record(record)==record  # expired stays expired; no reset
    for bad in [dict(record,overall_end=float('nan')),dict(record,started=11.)]:
        with pytest.raises(ValueError):check_budget_record(bad)
    qa=tmp_path/'qa.json';qa.write_text(json.dumps({'status':'PASS','source_hashes':{}}))
    with pytest.raises(ValueError,match='stale/incomplete'):validate_qa(qa)
