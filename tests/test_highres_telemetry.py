"""Process transport failures and CPU workload checks; no CUDA execution."""
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from crypto_predictor.highres_telemetry import ProcessTelemetry,atomic
from crypto_predictor.highres_memory import DeviceGuard,MemoryLimit,MIB,stopped_sample_snapshot


def command(code="print('467,12227,11300')"):
    return (sys.executable,'-c',code)


def wait_samples(sampler,count=1,timeout=4):
    end=time.monotonic()+timeout
    while len(sampler.samples)<count:
        if sampler.errors:raise AssertionError(sampler.errors)
        if time.monotonic()>end:raise AssertionError('sample timeout')
        time.sleep(.01)
    return sampler.samples


def record(sequence=1):
    now=time.monotonic()-.01
    return dict(sequence=sequence,status='received',monotonic=now,requested_monotonic=now-.02,
        received_monotonic=now,publication_started_monotonic=now+.001,query_seconds=.02,
        used_bytes=467*MIB,total_bytes=12227*MIB,free_bytes=11300*MIB)


def test_process_new_queries_fresh_boundary_and_cleanup():
    sampler=ProcessTelemetry(command())
    with sampler:
        wait_samples(sampler,2);guard=DeviceGuard(sampler);guard.check()
        boundary=time.monotonic();sample=guard.fresh(boundary)
        assert sample['requested_monotonic']>=boundary
        assert [s['sequence'] for s in sampler.samples]==list(range(1,len(sampler.samples)+1))
        directory=sampler.directory
    assert sampler.process.poll() is not None and not directory.exists()
    assert not stopped_sample_snapshot(sampler)['errors']


@pytest.mark.parametrize('code,expected',[("import time; time.sleep(3)",'TimeoutExpired'),("raise SystemExit(7)",'query exit 7'),("print('bad')",'ValueError')])
def test_query_timeout_failure_malformed(code,expected):
    with ProcessTelemetry(command(code)) as sampler:
        deadline=time.monotonic()+4
        while not sampler.errors and time.monotonic()<deadline:time.sleep(.02)
        assert expected in str(sampler.errors)
        with pytest.raises(MemoryLimit,match='query failed'):DeviceGuard(sampler).check()


def test_slow_allowed_query_true_completion():
    with ProcessTelemetry(command("import time; time.sleep(.3); print('467,12227,11300')")) as sampler:
        sample=wait_samples(sampler)[0]
        assert .3<=sample['query_seconds']<2
        assert sample['requested_monotonic']<sample['received_monotonic']<=sample['publication_started_monotonic']<=sample['consumer_observed_monotonic']
        DeviceGuard(sampler).check()


def test_crash_and_stalled_publication_fail_closed():
    with ProcessTelemetry(command()) as sampler:
        wait_samples(sampler);sampler.process.kill();sampler.process.wait()
        with pytest.raises(MemoryLimit,match='query failed'):DeviceGuard(sampler).check()
    with ProcessTelemetry(command()) as sampler:
        wait_samples(sampler);os.kill(sampler.process.pid,signal.SIGSTOP)
        try:
            time.sleep(.15)
            with pytest.raises(MemoryLimit,match='stale'):DeviceGuard(sampler,max_age=.1).check()
        finally:os.kill(sampler.process.pid,signal.SIGCONT)


@pytest.mark.parametrize('mutation',['partial','malformed','future','repeat','gap','duration'])
def test_bad_atomic_records_never_refresh(mutation,tmp_path):
    sampler=ProcessTelemetry();sampler.directory=tmp_path
    first=record();atomic(tmp_path/'000000000001.json',first)
    assert len(sampler.samples)==1
    next_record=record(2)
    if mutation=='partial':(tmp_path/'000000000002.tmp').write_text('{');assert len(sampler.samples)==1;return
    if mutation=='malformed':(tmp_path/'000000000002.json').write_text('{')
    else:
        if mutation=='future':next_record['publication_started_monotonic']=time.monotonic()+10
        if mutation=='repeat':next_record['sequence']=1
        if mutation=='gap':next_record['sequence']=3
        if mutation=='duration':next_record['query_seconds']=9
        atomic(tmp_path/'000000000002.json',next_record)
    assert sampler.errors and len(sampler.samples)==1
    assert sampler.samples[-1]['received_monotonic']==first['received_monotonic']


def test_missed_interval_peak_is_preserved(tmp_path):
    sampler=ProcessTelemetry();sampler.directory=tmp_path
    first=record();first['free_bytes']=1000*MIB
    second=record(2);second['requested_monotonic']=first['received_monotonic'];second['received_monotonic']=second['requested_monotonic']+.001
    second['monotonic']=second['received_monotonic'];second['publication_started_monotonic']=second['received_monotonic'];second['query_seconds']=.001
    atomic(tmp_path/'000000000001.json',first);atomic(tmp_path/'000000000002.json',second)
    with pytest.raises(MemoryLimit,match='exceeds'):DeviceGuard(sampler).check()
    assert sampler.stats['peak_conservative_bytes']==11227*MIB


def alive(pid):
    path=Path('/proc')/str(pid)/'stat'
    return path.exists() and path.read_text().split()[2]!='Z'


def test_parent_hard_exit_reaps_worker_and_active_query(tmp_path):
    pidfile=tmp_path/'pids.json'
    code='''import json,os,sys,time
from crypto_predictor.highres_telemetry import ProcessTelemetry
s=ProcessTelemetry((sys.executable,'-c',"import os,time;open(sys.argv[1],'w').write(str(os.getpid()));time.sleep(20)",sys.argv[2]))
# Include sys in the fixed test child, not production command.
s.command=(sys.executable,'-c',"import os,sys,time;open(sys.argv[1],'w').write(str(os.getpid()));time.sleep(20)",sys.argv[2])
s.__enter__()
while not os.path.exists(sys.argv[2]):time.sleep(.01)
open(sys.argv[1],'w').write(json.dumps({'worker':s.process.pid,'directory':str(s.directory)}))
os._exit(125)
'''
    child=tmp_path/'query.pid'
    result=subprocess.run([sys.executable,'-c',code,str(pidfile),str(child)],timeout=4)
    assert result.returncode==125
    worker=json.loads(pidfile.read_text())['worker'];query=int(child.read_text())
    deadline=time.monotonic()+3
    while (alive(worker) or alive(query)) and time.monotonic()<deadline:time.sleep(.02)
    assert not alive(worker) and not alive(query)


def test_cpu_gradient_adamw_checkpoint_workload_and_failure_preserves_checkpoint(tmp_path):
    import torch
    from torch import nn
    from crypto_predictor.highres_memory import GPUAccumulatedCPUAdamW
    class Model(nn.Module):
        def __init__(self):
            super().__init__();self.encoder=nn.Linear(512,512);self.head=nn.Module()
            self.head.mean_head=nn.Linear(512,64);self.head.variance_head=nn.Linear(512,64)
        def forward(self,x):
            x=self.encoder(x);return self.head.mean_head(x).square().mean()+self.head.variance_head(x.detach()).square().mean()
    torch.set_num_threads(1);torch.manual_seed(7);model=Model();optimizer=GPUAccumulatedCPUAdamW(model)
    checkpoint=tmp_path/'latest.pt'
    with ProcessTelemetry(command()) as sampler:
        wait_samples(sampler);guard=DeviceGuard(sampler);start_sequence=sampler.samples[-1]['sequence']
        for update in range(3):
            optimizer.zero_grad()
            for _ in range(32):
                model(torch.randn(8,512)).backward();optimizer.accumulate_gradients();guard.check()
            optimizer.step();optimizer.zero_grad();guard.check()
            temporary=checkpoint.with_suffix('.tmp');torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),updates=update+1),temporary)
            os.replace(temporary,checkpoint)
        wait_samples(sampler,start_sequence+2);guard.check()
        before=checkpoint.read_bytes();sampler.process.kill();sampler.process.wait()
        with pytest.raises(MemoryLimit):guard.check()
        assert checkpoint.read_bytes()==before
        assert torch.load(checkpoint,weights_only=False)['updates']==3


def test_watchdog_exit_during_cpu_backward_preserves_committed_checkpoints(tmp_path):
    code='''import os,signal,sys,time,torch
from pathlib import Path
from torch import nn
from crypto_predictor.highres_full import Caps
from crypto_predictor.highres_telemetry import ProcessTelemetry
from crypto_predictor.highres_memory import DeviceGuard,GPUAccumulatedCPUAdamW
root=Path(sys.argv[1]);torch.set_num_threads(1);torch.manual_seed(7)
m=nn.Module();m.encoder=nn.Linear(512,512);m.head=nn.Module();m.head.mean_head=nn.Linear(512,64);m.head.variance_head=nn.Linear(512,64)
opt=GPUAccumulatedCPUAdamW(m)
s=ProcessTelemetry((sys.executable,'-c',"print('467,12227,11300')"));s.__enter__()
while not s.samples:time.sleep(.01)
caps=Caps(root,overall=20,train_dev=20);caps.telemetry_sampler=s;caps.memory_guard=DeviceGuard(s);caps.wake.set()
for name in ('latest.pt','best.pt'):torch.save({'model':m.state_dict(),'optimizer':opt.state_dict(),'updates':27 if name=='latest.pt' else 26},root/name)
import hashlib,json
(root/'before.json').write_text(json.dumps({name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in ('latest.pt','best.pt')}))
os.kill(s.process.pid,signal.SIGSTOP)
# The watchdog must remain independent of repeated real CPU gradients/AdamW.
while True:
    opt.zero_grad()
    x=m.encoder(torch.randn(8,512));loss=m.head.mean_head(x).square().mean()+m.head.variance_head(x.detach()).square().mean()
    loss.backward();opt.accumulate_gradients();opt.step();opt.zero_grad()
'''
    result=subprocess.run([sys.executable,'-c',code,str(tmp_path)],capture_output=True,text=True,timeout=15)
    assert result.returncode==125,result.stderr
    import hashlib
    expected=json.loads((tmp_path/'before.json').read_text())
    assert all(hashlib.sha256((tmp_path/name).read_bytes()).hexdigest()==value for name,value in expected.items())
    receipt=json.loads((tmp_path/'memory-cap.json').read_text())
    assert receipt['status']=='incomplete_memory_cap' and receipt['error']=='stale whole-device telemetry'


def test_overlapping_guard_checks_do_not_race_sequence_cursor():
    import threading
    sliced=threading.Event();checked=threading.Event();problems=[]
    first=record();first['consumer_observed_monotonic']=time.monotonic()
    class Samples(list):
        def __getitem__(self,key):
            result=super().__getitem__(key)
            if isinstance(key,slice) and threading.current_thread().name=='first-reader':
                sliced.set()
                if not checked.wait(2):raise AssertionError('second reader did not complete')
            return result
    guard=DeviceGuard(SimpleNamespace(samples=Samples([first]),errors=[]))
    def first_reader():
        try:guard.check()
        except Exception as error:problems.append(error)
    thread=threading.Thread(target=first_reader,name='first-reader');thread.start()
    assert sliced.wait(2)
    try:guard.check()
    finally:checked.set();thread.join(timeout=2)
    assert not thread.is_alive() and not problems


def test_delayed_atomic_publication_has_honest_bounds_and_no_freshness_refresh(tmp_path):
    # A slow serialization/rename occurs after the child's publication-start stamp.
    sample=record();start=time.monotonic();sample['publication_started_monotonic']=start
    temporary=tmp_path/'000000000001.tmp';temporary.write_text(json.dumps(sample))
    time.sleep(.05);committed=time.monotonic();os.replace(temporary,tmp_path/'000000000001.json')
    sampler=ProcessTelemetry();sampler.directory=tmp_path
    accepted=sampler.samples[0]
    assert accepted['publication_started_monotonic']<committed<=accepted['consumer_observed_monotonic']
    assert accepted['consumer_observed_monotonic']-accepted['publication_started_monotonic']>=.05
    stamp=accepted['received_monotonic'];observed=accepted['consumer_observed_monotonic']
    assert sampler.samples[0]['received_monotonic']==stamp
    assert sampler.samples[0]['consumer_observed_monotonic']==observed
    with pytest.raises(MemoryLimit,match='stale'):DeviceGuard(sampler,max_age=.01).check()
