"""CPU mocks verify probe controls without CUDA or allocating exact encoder."""
import json
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from torch import nn
from crypto_predictor.mean_variance import MeanVarianceHead
from scripts.highres_probe import (validate_budget, target_scales, fit_batch, complete_step,
    checkpoint_roundtrip, batch2_admission, tensor_bytes, failure_record, ENCODER_BYTES)


class MockModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Linear(4,8)
        self.backbone=nn.Linear(8,8)
        for p in self.backbone.parameters(): p.requires_grad_(False)
        self.head=MeanVarianceHead(8)
    def forward(self,x,missing):
        return self.head(self.backbone(self.encoder(x)))


def batch():
    return (torch.randn(2,4),torch.zeros(2,4,dtype=torch.bool),
            torch.tensor([[.1,-.2,.3],[.2,.1,-.1]]),torch.ones(2,3,dtype=torch.bool))


@pytest.mark.parametrize('seconds,steps',[(301,4),(0,4),(float('nan'),4),(300,1),(300,1001)])
def test_budget_rejects(seconds,steps):
    with pytest.raises(ValueError): validate_budget(seconds,steps)


def test_budget_accepts(): validate_budget(300,4)


def test_adam_complete_checkpoint_resume(tmp_path):
    torch.manual_seed(7)
    model=MockModel();optimizer=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=1e-4,foreach=False)
    data=batch();before=[p.clone() for p in model.backbone.parameters()]
    step=complete_step(model,data,optimizer)
    assert step['adam_state_bytes']>0 and step['gradient_bytes']>0
    evidence=checkpoint_roundtrip(model,optimizer,data,tmp_path/'custom.pt',{'synthetic':True},1)
    assert evidence['max_prediction_error']==0
    assert evidence['optimizer_steps_before']==[1] and evidence['optimizer_steps_after']==[2]
    assert all(torch.equal(a,b) for a,b in zip(before,model.backbone.parameters()))
    saved=torch.load(tmp_path/'custom.pt',weights_only=False)
    assert not any(n.startswith('backbone.') for n in saved['custom'])
    assert saved['completed_steps']==1 and saved['metadata']['synthetic']


def store():
    return dict(partitionindices={'fit':np.array([0,1])}, partitions=np.array([0,0,1,-1]),
        targets=np.array([[1.,2.,3.],[3.,4.,5.],[np.nan]*3,[np.inf]*3]),
        validlabels=np.array([[1,1,1],[1,0,1],[1,1,1],[1,1,1]],dtype=bool),
        features=np.zeros((4,880,10),dtype=np.float32),missingness=np.zeros((4,880,10),dtype=bool),metadata={})


def test_scales_fit_only_invalid_excluded():
    data=store();scales,metadata=target_scales(data)
    np.testing.assert_allclose(scales,[np.sqrt(5),2,np.sqrt(17)])
    assert metadata['counts']==[2,1,2]
    data['targets'][1,1]=np.nan
    np.testing.assert_array_equal(target_scales(data)[0],scales)
    values=fit_batch(data,[0],scales,'cpu')
    assert values[0].shape==(1,880,10) and torch.isfinite(values[2]).all()


def test_no_nonfit_batch():
    with pytest.raises(ValueError,match='fit partition'): fit_batch(store(),[2],np.ones(3),'cpu')


def test_scale_metadata_mismatch_blocks():
    data=store();data['metadata']['horizon_scales']=[1,1,1]
    with pytest.raises(ValueError,match='disagree'): target_scales(data)


def test_micro2_actual_memory_gate():
    gib=1024**3
    assert not batch2_admission(12*gib,11*gib,10*gib,10*gib,11*gib,ENCODER_BYTES)['admitted']
    evidence=batch2_admission(12*gib,8*gib,8*gib,8*gib,8*gib,ENCODER_BYTES)
    assert evidence['admitted'] and evidence['incremental_scratch_bytes']>=512*1024**2


def test_failure_oom_breakdown_no_retry():
    result=failure_record(RuntimeError('CUDA out of memory'),'first Adam')
    assert result['status']=='failed' and result['expected_encoder_adam_bytes']==805036032
    assert result['encoder_fp32_bytes']==402518016 and 'no retry' in result['policy']


def test_missing_gradient_blocks():
    model=MockModel();model.encoder.forward=lambda x: torch.zeros(len(x),8)
    optimizer=torch.optim.Adam([p for p in model.parameters() if p.requires_grad])
    with pytest.raises(RuntimeError,match='missing/nonfinite gradient'): complete_step(model,batch(),optimizer)


def test_tensor_bytes(): assert tensor_bytes({'a':torch.ones(3),'b':[torch.ones(2,dtype=torch.float64)]})==28


def test_stop_receipt_requires_observed_host_cleanup():
    from scripts.highres_probe import validate_stop_receipt
    receipt=dict(status='PASS',test='actual_host_existing_launcher_SIGTERM',launcher_pid=123,child_pid=124,
        child_absent=True,lock_reacquired=True,cleanup_seconds=.5,
        started_at='2026-10-14T12:00:00+00:00',finished_at='2026-10-14T12:00:01+00:00')
    validate_stop_receipt(receipt)
    for key,value in [('child_absent',False),('lock_reacquired',False),('test','mock'),('launcher_pid',True),('cleanup_seconds',float('nan'))]:
        bad=dict(receipt);bad[key]=value
        with pytest.raises(ValueError): validate_stop_receipt(bad)


@pytest.mark.parametrize('phase',['microbatch1','checkpoint_resume'])
def test_watchdog_hard_exits_blocking_subprocess_with_durable_receipt(tmp_path,phase):
    import subprocess,sys,time
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    code='''import sys,time
from scripts.highres_probe import DeadlineWatchdog
watchdog=DeadlineWatchdog(sys.argv[1],.15).start()
watchdog.mark(sys.argv[2],1)
time.sleep(10)
raise AssertionError("blocked work returned")
'''
    start=time.monotonic()
    result=subprocess.run([sys.executable,'-c',code,str(tmp_path),phase],cwd=root,capture_output=True,text=True,timeout=3)
    assert result.returncode==124 and time.monotonic()-start<3
    receipt=json.loads((tmp_path/'timeout.json').read_text())
    manifest=json.loads((tmp_path/'manifest.json').read_text())
    assert receipt['status']=='failed' and manifest['status']=='failed'
    assert receipt['exit_code']==124 and receipt['progress']['phase']==phase
    assert receipt['progress']['completed_steps']==1 and receipt['postload_seconds']>=.15
    assert json.loads((tmp_path/'progress.json').read_text())['phase']==phase


def test_watchdog_success_cancels_before_deadline(tmp_path):
    from scripts.highres_probe import DeadlineWatchdog
    watchdog=DeadlineWatchdog(tmp_path,10).start()
    watchdog.mark('complete',2);watchdog.finish()
    assert not watchdog.thread.is_alive() and not (tmp_path/'timeout.json').exists()


def test_import_isolated_preflight_records_failure_no_legacy_dependency(tmp_path,monkeypatch):
    import builtins
    import scripts.highres_probe as probe
    import scripts.gpu_probe as gpu
    real_import=builtins.__import__
    def guarded_import(name,*args,**kwargs):
        if name=='scripts.ltc_gpu_step': raise AssertionError('legacy dependency imported')
        return real_import(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',guarded_import)
    monkeypatch.setattr(gpu,'require_launcher_lock',lambda:'mock-lock-evidence')
    qa=tmp_path/'qa.json';qa.write_text('{"status":"PASS"}')
    stop=tmp_path/'stop.json';stop.write_text(json.dumps(dict(status='PASS',test='actual_host_existing_launcher_SIGTERM',launcher_pid=123,child_pid=124,
        child_absent=True,lock_reacquired=True,cleanup_seconds=.5,
        started_at='2026-10-14T12:00:00+00:00',finished_at='2026-10-14T12:00:01+00:00')))
    output=tmp_path/'run'
    args=SimpleNamespace(output=str(output),seconds=300.,steps=4,mode='synthetic',qa_receipt=str(qa),
                         stop_receipt=str(stop),weights=str(tmp_path/'missing'),prior_verification=str(qa))
    with pytest.raises(FileNotFoundError,match='download-manifest'):
        probe.run(args)
    evidence=json.loads((output/'manifest.json').read_text())
    assert evidence['status']=='failed' and evidence['phase']=='preflight'
    assert evidence['error_type']=='FileNotFoundError'
    assert 'scripts/ltc_gpu_step.py' not in evidence['source_hashes']
    assert len(evidence['source_hashes'])==8


def test_local_official_weight_hash_verification(tmp_path):
    import hashlib
    from scripts.highres_probe import verify_official_weights,REVISION
    names=['config.json','model.safetensors.index.json']+[f'model-{i:05d}-of-00006.safetensors' for i in range(1,7)]
    entries=[]
    for name in names:
        data=('mock:'+name).encode();(tmp_path/name).write_bytes(data)
        entries.append(dict(name=name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
    manifest=dict(repo='microsoft/phi-4',revision=REVISION,files=entries)
    (tmp_path/'download-manifest.json').write_text(json.dumps(manifest))
    prior=tmp_path/'prior.json';prior.write_text('{}')
    evidence=verify_official_weights(tmp_path,prior)
    assert evidence['manifest']==manifest and 'full current SHA256' in evidence['policy']
    (tmp_path/names[-1]).write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='fingerprint mismatch'): verify_official_weights(tmp_path,prior)


def test_watchdog_exit_existing_launcher_cleans_descendant_and_unlocks(tmp_path):
    import fcntl,subprocess,sys,time
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    job=tmp_path/'job.py'
    job.write_text('''import pathlib,subprocess,sys,time
from scripts.highres_probe import DeadlineWatchdog
child=subprocess.Popen([sys.executable,'-c','import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(10)'])
pathlib.Path(sys.argv[1],'descendant.pid').write_text(str(child.pid))
DeadlineWatchdog(sys.argv[1],.2).start().mark('checkpoint_resume',1)
time.sleep(10)
''')
    driver='''import fcntl,sys
from crypto_predictor.systems import run_locked_command
with open(sys.argv[1],'a+') as handle:
    fcntl.flock(handle,fcntl.LOCK_EX)
    result=run_locked_command([sys.executable,sys.argv[2],sys.argv[3]],handle)
raise SystemExit(result)
'''
    lock=tmp_path/'cpu-test.lock'
    env=dict(__import__('os').environ,PYTHONPATH=str(root))
    result=subprocess.run([sys.executable,'-c',driver,str(lock),str(job),str(tmp_path)],cwd=root,env=env,
                          capture_output=True,text=True,timeout=4)
    assert result.returncode==124, result.stderr
    descendant=int((tmp_path/'descendant.pid').read_text())
    for _ in range(20):
        status=Path(f'/proc/{descendant}/stat')
        if not status.exists() or status.read_text().split()[2]=='Z': break
        time.sleep(.02)
    else: pytest.fail('existing launcher left a live descendant after watchdog exit')
    with lock.open('a+') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert json.loads((tmp_path/'timeout.json').read_text())['status']=='failed'
