"""Small CPU numerical and mocked telemetry checks; no CUDA job or large encoder."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from torch import nn

from crypto_predictor.highres_memory import CPUAdam,DeviceGuard,MemoryLimit,allocator_budget,BACKEND,MIB
from crypto_predictor.highres_full import (Caps,accumulated_backward,gradient_evidence,run_updates,
    validated_schedule,parameter_groups)
from crypto_predictor.mean_variance import MeanVarianceHead,mean_variance_loss
from tests.test_highres_full import MockModel,model,store,schedule


def test_native_adam_cpu_accumulation_matches_actual_masked_tail(tmp_path):
    data=store();scales=np.array([.01,.03,.1]);native=model();shadow=copy.deepcopy(native)
    groups,_=parameter_groups(native)
    expected=torch.optim.Adam([{'params':groups['mean']},{'params':groups['variance']}],lr=.001,weight_decay=.0001,foreach=False)
    actual=CPUAdam(shadow);identities=[id(p) for p in shadow.parameters()]
    for rows in (np.array([0,1,2]),np.array([3,4]),np.array([4])):
        expected.zero_grad(set_to_none=True);actual.zero_grad(set_to_none=True)
        left=accumulated_backward(native,data,rows,scales,'cpu',Caps(tmp_path,hard=False))
        right=accumulated_backward(shadow,data,rows,scales,'cpu',Caps(tmp_path,hard=False),optimizer=actual)
        assert left['valid_cells']==right['valid_cells']
        assert all(p.grad is None for p in shadow.parameters())
        gradient_evidence(shadow,actual)
        expected.step();actual.step()
        for name,p in native.named_parameters():torch.testing.assert_close(p,dict(shadow.named_parameters())[name],rtol=0,atol=0)
    assert identities==[id(p) for p in shadow.parameters()]
    assert all(p.device.type=='cpu' and p.dtype==torch.float32 for p in actual.state)
    actual.zero_grad(set_to_none=True);assert actual.state_dict()['memory_backend']['backend']==BACKEND
    assert actual.timings['microsteps']==6


def test_variance_detaches_encoder_with_cpu_capture(tmp_path):
    m=model();optimizer=CPUAdam(m);x=torch.randn(1,2);mu,rho=m(x,torch.zeros_like(x,dtype=torch.bool))
    losses=mean_variance_loss(mu,rho,torch.ones_like(mu),torch.ones_like(mu,dtype=torch.bool))
    losses['uncertainty'].backward()
    assert all(p.grad is None or torch.count_nonzero(p.grad)==0 for p in m.encoder.parameters())
    assert all(p.grad is None for p in m.backbone.parameters())
    # Combined objective supplies every custom gradient; CPU capture preserves separation.
    optimizer.zero_grad();accumulated_backward(m,store(),np.array([3,4]),np.ones(3),'cpu',Caps(tmp_path,hard=False),optimizer=optimizer)
    assert gradient_evidence(m,optimizer)['norms']['head.variance_head.weight']>0


def test_cpu_state_resume_syncs_from_loaded_model_and_rejects_backend(tmp_path):
    m=model();optimizer=CPUAdam(m)
    accumulated_backward(m,store(),np.array([0,1]),np.ones(3),'cpu',Caps(tmp_path,hard=False),optimizer=optimizer)
    with pytest.raises(ValueError,match='uncleared'):optimizer.state_dict()
    optimizer.step();optimizer.zero_grad();saved=copy.deepcopy(optimizer.state_dict());weights=copy.deepcopy(m.state_dict())
    fresh=model();resumed=CPUAdam(fresh)
    with torch.no_grad():
        for p in fresh.parameters():p.add_(10)
    fresh.load_state_dict(weights);resumed.load_state_dict(saved)
    for _,gpu,master in resumed.pairs:torch.testing.assert_close(gpu,master,rtol=0,atol=0)
    for opt,current in ((optimizer,m),(resumed,fresh)):
        accumulated_backward(current,store(),np.array([3,4]),np.ones(3),'cpu',Caps(tmp_path,hard=False),optimizer=opt);opt.step()
    for name,p in m.named_parameters():torch.testing.assert_close(p,dict(fresh.named_parameters())[name],rtol=0,atol=0)
    saved['memory_backend']['backend']='gpu'
    with pytest.raises(ValueError,match='incompatible'):resumed.load_state_dict(saved)


def test_full_cpu_backend_pending_dev_resume_same_updates(tmp_path):
    cfg=schedule();cfg['memory_backend']=BACKEND;identity={'backend':BACKEND}
    normal=model();expected=run_updates(normal,store(),cfg,identity,tmp_path/'normal',np.ones(3))
    def fail(*args):raise RuntimeError('pending dev interruption')
    with pytest.raises(RuntimeError):run_updates(model(),store(),cfg,identity,tmp_path/'resume',np.ones(3),evaluator=fail)
    resumed=model();actual=run_updates(resumed,store(),cfg,identity,tmp_path/'resume',np.ones(3),resume=tmp_path/'resume/latest.pt')
    for name,p in normal.named_parameters():torch.testing.assert_close(p,dict(resumed.named_parameters())[name],rtol=0,atol=0)
    assert actual['state']['dev_events']==expected['state']['dev_events']
    assert actual['state']['last_update']['valid_cells']==cfg['final_update_valid_cells']
    assert actual['state']['first_update']['memory_backend_timings']['microsteps']==2


def sample(total=12227,free=11300,used=467,stamp=0.):
    return dict(total_bytes=total*MIB,free_bytes=free*MIB,used_bytes=used*MIB,monotonic=stamp)


def test_total_minus_actual_free_counts_reserved_nonadditive_gap():
    now=[0.];sampler=SimpleNamespace(samples=[sample(free=1000,used=10700)],errors=[])
    guard=DeviceGuard(sampler,clock=lambda:now[0])
    assert sampler.samples[0]['used_bytes']<11100*MIB
    with pytest.raises(MemoryLimit,match='exceeds'):guard.check()  #12227-1000=11227, not used10700


@pytest.mark.parametrize('case',['missing','stale','error','invalid'])
def test_guard_fail_closed_and_bounded_bootstrap(case):
    now=[0.];sampler=SimpleNamespace(samples=[],errors=[]);guard=DeviceGuard(sampler,clock=lambda:now[0])
    guard.check()
    if case=='missing':now[0]=3.1
    if case=='stale':sampler.samples=[sample()];now[0]=3.1
    if case=='error':sampler.errors=['driver failure']
    if case=='invalid':sampler.samples=[sample()];sampler.samples[0]['free_bytes']=-1
    with pytest.raises(MemoryLimit):guard.check()


def test_allocator_quota_measured_overhead_and_only_tightens():
    initial=allocator_budget(sample(free=11100),torch_reserved=0,cuda_total=11766*MIB)
    assert initial['nonallocator_bytes']==1127*MIB and initial['quota_bytes']<=9845*MIB
    after=allocator_budget(sample(free=2300),torch_reserved=8500*MIB,cuda_total=11766*MIB,previous_fraction=initial['fraction'])
    assert after['fraction']<=initial['fraction']
    tighter=allocator_budget(sample(free=2000),torch_reserved=8500*MIB,cuda_total=11766*MIB,previous_fraction=initial['fraction'])
    assert tighter['fraction']<initial['fraction']
    with pytest.raises(MemoryLimit,match='quota'):allocator_budget(sample(free=0),0,11766*MIB)


def test_memory_schedule_cannot_disable_cap_or_change_optimizer(tmp_path):
    source=Path('/home/linde/Desktop/crypto-predictor/runs/ltc-highres/memory11100/schedule.json')
    cfg=json.loads(source.read_text());path=tmp_path/'schedule.json';path.write_text(json.dumps(cfg));validated_schedule(path)
    del cfg['maximum_total_device_mib'];path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError,match='maximum_total_device'):validated_schedule(path)
    cfg=json.loads(source.read_text());cfg['optimizer']['foreach']=None;path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError,match='foreach'):validated_schedule(path)


def test_cpu_backend_does_not_disable_existing_deadline(tmp_path):
    caps=Caps(tmp_path,overall=.000001,hard=False)
    with pytest.raises(RuntimeError,match='deadline'):accumulated_backward(model(),store(),np.array([0]),np.ones(3),'cpu',caps,optimizer=CPUAdam(model()))


def test_native_checkpoint_cannot_override_fixed_hyperparameters(tmp_path):
    m=model();opt=CPUAdam(m);saved=opt.state_dict()
    saved['native']['param_groups'][0]['lr']=1.
    with pytest.raises(ValueError,match='hyperparameters'):opt.load_state_dict(saved)


def test_memory_guard_watchdog_stops_blocked_phase_without_deadline_reset(tmp_path):
    import subprocess,sys
    root=Path(__file__).resolve().parents[1]
    code='''import sys,time,threading
from types import SimpleNamespace
from crypto_predictor.highres_full import Caps
from crypto_predictor.highres_memory import DeviceGuard,MIB
sampler=SimpleNamespace(samples=[dict(total_bytes=12227*MIB,free_bytes=11300*MIB,monotonic=time.monotonic())],errors=[])
caps=Caps(sys.argv[1],overall=10.,train_dev=10.)
caps.memory_guard=DeviceGuard(sampler);caps.wake.set();caps.mark('blocked_load')
def exceed(): sampler.samples.append(dict(total_bytes=12227*MIB,free_bytes=1000*MIB,monotonic=time.monotonic()))
threading.Timer(.1,exceed).start()
time.sleep(10)
'''
    result=subprocess.run([sys.executable,'-c',code,str(tmp_path)],cwd=root,capture_output=True,text=True,timeout=3)
    assert result.returncode==125,result.stderr
    receipt=json.loads((tmp_path/'memory-cap.json').read_text())
    assert receipt['status']=='incomplete_memory_cap' and not receipt['full_comparison_complete']
    assert receipt['progress']['phase']=='blocked_load'


def test_allocator_cannot_replace_quota_with_zero_or_nan():
    for fraction in (0.,float('nan')):
        with pytest.raises(MemoryLimit,match='invalid previous'):
            allocator_budget(sample(),0,11766*MIB,previous_fraction=fraction)


def test_terminal_transition_rejects_active_gpu_work(tmp_path):
    caps=Caps(tmp_path,hard=False)
    sampler=SimpleNamespace(samples=[sample()],errors=[])
    guard=DeviceGuard(sampler,clock=lambda:0.)
    caps.memory_guard=guard
    with pytest.raises(ValueError,match='during GPU work'):
        caps.terminal_memory_transition(gpu_work_complete=False)
    assert caps.memory_guard is guard and not caps.gpu_terminal


def test_terminal_stopped_snapshot_is_immutable_and_consistent():
    from crypto_predictor.highres_memory import stopped_sample_snapshot
    first=sample(used=1);sampler=SimpleNamespace(samples=[first],errors=[],thread=None)
    snapshot=stopped_sample_snapshot(sampler)
    sampler.samples.append(sample(used=2));first['used_bytes']=99*MIB;sampler.errors.append('later failure')
    assert snapshot['count']==len(snapshot['samples'])==1
    assert snapshot['peak_used_bytes']==max(s['used_bytes'] for s in snapshot['samples'])==MIB
    assert snapshot['errors']==[]


def test_terminal_original_oom_preserved_when_final_telemetry_fails(tmp_path):
    sampler=SimpleNamespace(samples=[sample()],errors=['real telemetry failure'])
    caps=Caps(tmp_path,hard=False);caps.memory_guard=DeviceGuard(sampler)
    transition=caps.terminal_memory_transition(gpu_work_complete=True,original_error='CUDA out of memory')
    assert transition['original_error_preserved'] and transition['final_telemetry']['status']=='FAIL'
    assert caps.memory_guard is None and caps.gpu_terminal
    caps.check();caps.finish()


def test_terminal_success_requires_valid_final_telemetry(tmp_path):
    from crypto_predictor.highres_memory import MemoryLimit
    class InvalidGuard:
        def fresh(self,since):raise MemoryLimit('final device observation invalid')
        def check(self):raise MemoryLimit('final device observation invalid')
    caps=Caps(tmp_path,hard=False);caps.memory_guard=InvalidGuard()
    with pytest.raises(MemoryLimit,match='observation invalid'):
        caps.terminal_memory_transition(gpu_work_complete=True)
    assert caps.gpu_terminal and caps.memory_guard is None


@pytest.mark.parametrize('overall,expected',[(3.,0),(.15,124)])
def test_terminal_slow_sampler_shutdown_keeps_deadline_not_stale_guard(tmp_path,overall,expected):
    import subprocess,sys
    root=Path(__file__).resolve().parents[1]
    code='''import json,sys,time
from types import SimpleNamespace
from crypto_predictor.highres_full import Caps,write_json
from crypto_predictor.highres_memory import DeviceGuard,stopped_sample_snapshot,MIB
sampler=SimpleNamespace(samples=[],errors=[],thread=None)
class FreshGuard(DeviceGuard):
    def fresh(self,since):
        self.sampler.samples.append(dict(total_bytes=12227*MIB,free_bytes=11300*MIB,used_bytes=467*MIB,monotonic=time.monotonic()))
        self.check();return dict(self.sampler.samples[-1])
caps=Caps(sys.argv[1],overall=float(sys.argv[2]),train_dev=3.)
caps.memory_guard=FreshGuard(sampler,max_age=.05);caps.wake.set()
transition=caps.terminal_memory_transition(gpu_work_complete=True)
caps.mark('terminal_sampler_shutdown')
time.sleep(.3)
write_json(caps.root/'terminal.json',dict(transition=transition,physical=stopped_sample_snapshot(sampler)))
caps.finish()
'''
    result=subprocess.run([sys.executable,'-c',code,str(tmp_path),str(overall)],cwd=root,capture_output=True,text=True,timeout=4)
    assert result.returncode==expected,result.stderr
    assert not (tmp_path/'memory-cap.json').exists()
    if expected==0:
        receipt=json.loads((tmp_path/'terminal.json').read_text())
        assert receipt['transition']['final_telemetry']['status']=='PASS'
    else:assert json.loads((tmp_path/'hard-cap.json').read_text())['status']=='incomplete_time_cap'


def test_terminal_check_captures_guard_before_concurrent_clear(tmp_path):
    import threading
    captured=threading.Event();resume=threading.Event();calls=[];failures=[]
    class RacingCaps(Caps):
        def __getattribute__(self,name):
            value=super().__getattribute__(name)
            if name=='memory_guard' and value is not None and not captured.is_set():
                captured.set();assert resume.wait(1.)
            return value
    caps=RacingCaps(tmp_path,hard=False)
    caps.memory_guard=SimpleNamespace(check=lambda:calls.append('checked captured guard'))
    def check():
        try:caps.check()
        except Exception as error:failures.append(error)
    thread=threading.Thread(target=check);thread.start();assert captured.wait(1.)
    caps.memory_guard=None;resume.set();thread.join(timeout=1.)
    assert not thread.is_alive() and failures==[] and calls==['checked captured guard']


def test_telemetry_slow_allowed_query_uses_receipt_age_not_request_time():
    from crypto_predictor.highres_memory import RuntimeSampler
    now=[0.]
    def query(timeout):
        assert timeout==2.;now[0]=1.5
        return SimpleNamespace(returncode=0,stdout='467,12227,11300\n')
    sampler=RuntimeSampler(query=query,clock=lambda:now[0]);sampler.acquire()
    record=sampler.samples[0]
    assert record['requested_monotonic']==0. and record['received_monotonic']==1.5
    assert record['query_seconds']==record['acquisition_uncertainty_seconds']==1.5
    # Former request-time/1s contract rejects an allowed acquisition.
    legacy=SimpleNamespace(samples=[dict(sample(stamp=0.))],errors=[])
    with pytest.raises(MemoryLimit,match='stale'):DeviceGuard(legacy,clock=lambda:now[0],max_age=1.).check()
    guard=DeviceGuard(sampler,clock=lambda:now[0]);guard.check()
    now[0]=4.4;guard.check()
    now[0]=4.6
    with pytest.raises(MemoryLimit,match='stale'):guard.check()


def test_telemetry_timeout_error_and_overcap_fail_closed():
    from crypto_predictor.highres_memory import RuntimeSampler
    import subprocess
    now=[0.]
    def timeout(limit):now[0]=2.;raise subprocess.TimeoutExpired('fixed nvidia query',limit)
    sampler=RuntimeSampler(query=timeout,clock=lambda:now[0]);sampler.acquire()
    details=sampler.diagnostics()
    assert details['last_query']['error_type']=='TimeoutExpired' and details['last_query']['query_seconds']==2.
    with pytest.raises(MemoryLimit,match='query failed'):DeviceGuard(sampler,clock=lambda:now[0]).check()
    over=RuntimeSampler(query=lambda limit:SimpleNamespace(returncode=0,stdout='10700,12227,1000\n'),clock=lambda:0.)
    over.acquire()
    with pytest.raises(MemoryLimit,match='exceeds'):DeviceGuard(over,clock=lambda:0.).check()


def test_telemetry_diagnostics_bound_samples_and_record_inflight():
    from crypto_predictor.highres_memory import RuntimeSampler
    sampler=RuntimeSampler(query=lambda limit:SimpleNamespace(returncode=0,stdout='467,12227,11300\n'),clock=lambda:0.)
    for _ in range(40):sampler.acquire()
    sampler.inflight={'requested_monotonic':1.,'timeout_seconds':2.}
    details=sampler.diagnostics()
    assert len(details['last_samples'])==16 and details['stats']['sample_count']==40
    assert details['query_inflight']['timeout_seconds']==2.
    assert details['stats']['peak_conservative_bytes']==927*MIB


def test_telemetry_hardexit_persists_cached_progress_without_cuda(tmp_path):
    import subprocess,sys
    root=Path(__file__).resolve().parents[1]
    code='''import sys,time
from crypto_predictor.highres_full import Caps
from crypto_predictor.highres_memory import RuntimeSampler,DeviceGuard,MIB
sampler=RuntimeSampler(clock=time.monotonic)
sampler.samples=[dict(monotonic=time.monotonic()-4,received_monotonic=time.monotonic()-4,requested_monotonic=time.monotonic()-4,query_seconds=0.,total_bytes=12227*MIB,free_bytes=11300*MIB,used_bytes=467*MIB)]
# A single exact timestamp avoids fixture rounding in interval validation.
sampler.samples[0]['requested_monotonic']=sampler.samples[0]['received_monotonic']
sampler.inflight={'requested_monotonic':time.monotonic()-1.,'timeout_seconds':2.}
caps=Caps(sys.argv[1],overall=5.,train_dev=5.)
caps.cache_runtime(microstep_in_update=73,completed_microsteps_in_update=72,loss={'total':.2},cpu_transfer_optimizer={'gradient_transfer_seconds':4.})
caps.allocator_cache={'fraction':.8,'quota_bytes':1234}
caps.memory_guard=DeviceGuard(sampler);caps.wake.set()
time.sleep(10)
'''
    result=subprocess.run([sys.executable,'-c',code,str(tmp_path)],cwd=root,capture_output=True,text=True,timeout=3)
    assert result.returncode==125,result.stderr
    record=json.loads((tmp_path/'memory-cap.json').read_text());diagnostics=record['diagnostics']
    assert diagnostics['runtime']['microstep_in_update']==73 and diagnostics['runtime']['completed_microsteps_in_update']==72
    assert diagnostics['runtime']['loss']['total']==.2 and diagnostics['allocator_budget']['fraction']==.8
    assert diagnostics['telemetry']['query_inflight']['timeout_seconds']==2.
    assert len(diagnostics['telemetry']['last_samples'])==1
    assert not (tmp_path/'latest.pt').exists()


def test_telemetry_fresh_requires_query_started_after_gpu_boundary(monkeypatch):
    import crypto_predictor.highres_memory as memory
    now=[2.]
    old=dict(monotonic=2.,received_monotonic=2.,requested_monotonic=.5,query_seconds=1.5,
             total_bytes=12227*MIB,free_bytes=11300*MIB,used_bytes=467*MIB)
    sampler=SimpleNamespace(samples=[old],errors=[])
    guard=DeviceGuard(sampler,clock=lambda:now[0])
    calls=[]
    def advance(seconds):
        calls.append(seconds);now[0]=2.1
        sampler.samples.append(dict(monotonic=2.1,received_monotonic=2.1,requested_monotonic=2.,query_seconds=.1,
             total_bytes=12227*MIB,free_bytes=11300*MIB,used_bytes=467*MIB))
    monkeypatch.setattr(memory.time,'sleep',advance)
    result=guard.fresh(since=1.)
    assert calls and result['requested_monotonic']==2.  # receipt2 alone must not satisfy since1


def test_telemetry_progress_caches_actual_microstep_loss_and_cpu_transfer(tmp_path):
    from crypto_predictor.highres_memory import RuntimeSampler
    caps=Caps(tmp_path,hard=False);sampler=RuntimeSampler(clock=lambda:0.)
    caps.telemetry_sampler=sampler;m=model();optimizer=CPUAdam(m)
    optimizer.progress_callback=lambda values:caps.cache_runtime(**values)
    evidence=accumulated_backward(m,store(),np.array([3,4]),np.ones(3),'cpu',caps,optimizer=optimizer)
    caps.allocator_cache={'fraction':.8,'quota_bytes':1234}
    diagnostics=caps.hard_diagnostics()
    runtime=diagnostics['runtime']
    assert runtime['microstep_in_update']==runtime['completed_microsteps_in_update']==2
    assert runtime['origin_index']==4 and runtime['update_valid_cells']==evidence['valid_cells']==5
    assert runtime['cpu_transfer_optimizer']['microsteps']==2
    assert runtime['cpu_transfer_optimizer']['gradient_transfer_seconds']>=0
    assert set(runtime['loss'])=={'total','point','uncertainty'}
    assert diagnostics['allocator_budget']['quota_bytes']==1234
