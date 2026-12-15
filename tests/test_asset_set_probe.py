"""CPU safety checks for the bounded production asset-set probe."""
import hashlib
import importlib.util
import json
from pathlib import Path
import pytest

SPEC=importlib.util.spec_from_file_location('asset_set_probe',Path(__file__).parents[1]/'scripts/probe_asset_set.py')
probe=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


@pytest.mark.parametrize('seconds',[0,-1,601,float('inf'),float('nan'),True,'600'])
def test_budget_fail_closed(seconds):
    with pytest.raises(ValueError):
        probe.validate_budget(seconds)


def test_600_second_budget_and_no_reset(tmp_path):
    class Guard:
        def check(self): pass
    watch=probe.GuardedWatchdog(tmp_path,600,Guard())
    assert watch.deadline==float('inf')
    watch.arm(123.)
    assert watch.deadline==723.
    with pytest.raises(RuntimeError,match='cannot be reset'):
        watch.arm(999.)


def test_headroom_requires_measurements_and_reserve():
    good=probe.admit_next(2,4,8000*probe.MIB,7800*probe.MIB,500,1.)
    assert good['admitted']
    assert good['projected_bytes']==8768*probe.MIB
    memory=probe.admit_next(2,4,10000*probe.MIB,8000*probe.MIB,500,1.)
    assert not memory['admitted'] and memory['reason']=='memory_headroom'
    deadline=probe.admit_next(2,4,8000*probe.MIB,7800*probe.MIB,50,1.)
    assert not deadline['admitted'] and deadline['reason']=='budget_reserve'
    with pytest.raises(ValueError): probe.admit_next(2,8,0,0,500,1.)
    with pytest.raises(ValueError): probe.admit_next(2,4,float('nan'),0,500,1.)


def test_qa_receipt_rejects_stale_source(tmp_path):
    for name in probe.SOURCES:
        path=tmp_path/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(name)
    hashes={n:hashlib.sha256((tmp_path/n).read_bytes()).hexdigest() for n in probe.SOURCES}
    receipt=tmp_path/'receipt.json';receipt.write_text(json.dumps({'status':'PASS','source_hashes':hashes}))
    assert probe.verify_qa(receipt,tmp_path)==hashes
    (tmp_path/probe.SOURCES[0]).write_text('edited after PASS')
    with pytest.raises(ValueError,match='exact current'):
        probe.verify_qa(receipt,tmp_path)


def test_binary_missing_layout_and_unequal_valid_counts():
    import torch
    a=probe.synthetic_batch(2,'cpu',0);b=probe.synthetic_batch(2,'cpu',1)
    buckets=a[0].reshape(1,2,880,20)
    flags=buckets[...,10:]
    assert torch.all((flags==0)|(flags==1))
    assert torch.count_nonzero(buckets[...,:10][flags.bool()])==0
    assert a[4].sum()==6 and b[4].sum()==5
    assert torch.equal(a[0],probe.synthetic_batch(2,'cpu',0)[0])
    assert a[2].all() and b[2].all()


def test_guard_failure_hard_stops_and_retains_receipt(tmp_path,monkeypatch):
    class Guard:
        def check(self): raise RuntimeError('telemetry stale')
    watch=probe.GuardedWatchdog(tmp_path,600,Guard())
    watch.cancel.wait=lambda _:False
    def stop(code):
        raise SystemExit(code)
    monkeypatch.setattr(probe.os,'_exit',stop)
    with pytest.raises(SystemExit) as stopped:
        watch._wait()
    assert stopped.value.code==125
    receipt=json.loads((tmp_path/'guard-failure.json').read_text())
    assert receipt['status']=='failed' and receipt['error']=='telemetry stale'
    assert receipt['policy']=='terminal guard stop; no retry'


def test_deadline_dispatches_existing_hard_exit(tmp_path,monkeypatch):
    class Guard:
        def check(self): pass
    watch=probe.GuardedWatchdog(tmp_path,600,Guard())
    watch.deadline=0
    watch.cancel.wait=lambda _:False
    def stop(code): raise SystemExit(code)
    monkeypatch.setattr(probe.os,'_exit',stop)
    with pytest.raises(SystemExit) as stopped: watch._wait()
    assert stopped.value.code==124
    assert json.loads((tmp_path/'timeout.json').read_text())['status']=='failed'


@pytest.mark.parametrize('name,group',[('encoder.x','encoder'),('asset_embedding.weight','identity'),('token_norm.bias','token_norm'),('head.mean_head.weight','mean'),('head.variance_head.bias','variance'),('attention.adapters.0.q_A','Q'),('attention.adapters.39.k_B','K')])
def test_groups_are_independently_named(name,group):
    assert probe.family(name)==group


def test_complete_optimizer_and_checkpoint_cpu(tmp_path):
    """Exercise candidate real APIs with installed tiny Phi3, never CUDA/weights."""
    import subprocess
    root=Path('/home/linde/Desktop/crypto-predictor')
    code=r'''
import sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import crypto_predictor
crypto_predictor.__path__.insert(0,str(Path(sys.argv[2])/'crypto_predictor'))
import torch
from transformers import Phi3Config,Phi3Model
from crypto_predictor.asset_set_model import AssetRegistry,AssetSetConfig,AssetSetPhi4Model
from crypto_predictor.asset_set_optim import SetGPUAccumulatedCPUAdamW
import importlib.util
spec=importlib.util.spec_from_file_location('probe',Path(sys.argv[1])/'scripts/probe_asset_set.py')
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
torch.cuda.synchronize=lambda:None
torch.set_num_threads(1);torch.manual_seed(7)
c=Phi3Config(hidden_size=16,intermediate_size=32,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,vocab_size=32,max_position_embeddings=32,original_max_position_embeddings=32,pad_token_id=0,attention_dropout=0.,resid_pdrop=0.,embd_pdrop=0.)
m=AssetSetPhi4Model(Phi3Model(c),AssetRegistry(('synthetic:A','synthetic:B')),AssetSetConfig(input_size=8,hidden_size=16,adapter_rank=8),encoder=torch.nn.Linear(8,16),test_only=True).eval()
o=SetGPUAccumulatedCPUAdamW(m)
b=(torch.randn(1,2,8),torch.arange(2).unsqueeze(0),torch.ones(1,2,dtype=torch.bool),torch.randn(1,2,3),torch.ones(1,2,3,dtype=torch.bool))
b2=list(b);b2[-1]=b[-1].clone();b2[-1][0,1,2]=False
r=p.complete_update(m,o,[b,b2],lambda:None,allow_zero_a=True)
assert r['valid_cells']==[6,5]
a=r['accounting_after_step']
assert set(a['adapter_layers'])=={'0','1'}
assert a['adapter_layers']['0']['elements']==448
assert a['trainable_families']['Q']['elements']==512
assert a['trainable_families']['K']['elements']==384
assert a['cpu_optimizer_state']['logical_tensor_bytes']>0
assert set(r['gradient_group_norm_sums'])=={'encoder','identity','token_norm','mean','variance','Q','K'}
p.complete_update(m,o,[b,b2],lambda:None)
r=p.checkpoint_roundtrip(m,o,b,Path(sys.argv[3])/'checkpoint.pt',lambda:None)
assert r['reload_max_abs']==[0.,0.] and r['cpu_masters_exact']
print('tiny Phi3 CPU complete update and checkpoint/resume PASS')
'''
    result=subprocess.run([str(root/'.venv-backbone/bin/python'),'-c',code,
        str(Path(__file__).parents[1]),str(root if (root/'crypto_predictor/asset_set_model.py').exists() else root/'.worktrees/model'),str(tmp_path)],
        text=True,capture_output=True,timeout=60)
    assert result.returncode==0,result.stdout+result.stderr


@pytest.mark.parametrize('terminal',['guard','timeout'])
def test_hard_stop_preserves_committed_results_and_cached_evidence(tmp_path,monkeypatch,terminal):
    class Guard:
        def check(self):
            if terminal=='guard': raise RuntimeError('stale')
    watch=probe.GuardedWatchdog(tmp_path,600,Guard())
    committed={'status':'running','configurations':[{'rank':0,'assets':2}],
               'allocator_quotas':[{'quota_bytes':123}]}
    probe.durable_json(tmp_path/'manifest.json',committed)
    cached={'phase':'first_backward','allocator_snapshot':{'allocated_bytes':77},
            'accounting':{'trainable_parameters':{'logical_tensor_bytes':16}},
            'last_telemetry':{'total_bytes':111,'free_bytes':22},'allocator_quota':{'quota_bytes':123}}
    watch.cache(cached);cached['phase']='mutated caller'
    watch.cancel.wait=lambda _:False
    if terminal=='timeout': watch.deadline=0
    def stop(code): raise SystemExit(code)
    monkeypatch.setattr(probe.os,'_exit',stop)
    with pytest.raises(SystemExit): watch._wait()
    assert json.loads((tmp_path/'manifest.json').read_text())==committed
    receipt=json.loads((tmp_path/('guard-failure.json' if terminal=='guard' else 'timeout.json')).read_text())
    assert receipt['status']=='failed'
    assert receipt['cached_diagnostics']['phase']=='first_backward'
    assert receipt['cached_diagnostics']['allocator_snapshot']['allocated_bytes']==77
    assert receipt['cached_diagnostics']['allocator_quota']['quota_bytes']==123


def test_normal_oom_diagnostic_errors_do_not_replace_primary():
    class CUDA:
        def memory_allocated(self): return 10
        def memory_reserved(self): raise RuntimeError('allocator unavailable')
        def max_memory_allocated(self): return 20
        def max_memory_reserved(self): raise RuntimeError('driver unavailable')
        def memory_stats(self): return {'active_bytes.all.current':8}
    class Torch: cuda=CUDA()
    primary=MemoryError('original OOM')
    try:
        raise primary
    except MemoryError as error:
        result=probe.failure_diagnostics(Torch(),{'last_telemetry':{'free_bytes':4}})
        assert error is primary and str(error)=='original OOM'
    assert result['live_allocator']['memory_allocated']==10
    assert result['live_allocator']['max_memory_allocated']==20
    assert set(result['diagnostic_errors'])=={'memory_reserved','max_memory_reserved'}
    assert result['cached']['last_telemetry']['free_bytes']==4


def test_exact_logical_unique_quant_and_cpu_state_accounting():
    import torch
    from types import SimpleNamespace
    class Fixture(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder=torch.nn.Linear(2,2,bias=False)  #4 FP32 elements=16bytes
            self.frozen=torch.nn.Parameter(torch.ones(6,dtype=torch.uint8),requires_grad=False)
            code=torch.ones(4,dtype=torch.float32)
            self.frozen.quant_state=SimpleNamespace(absmax=torch.ones(2),code=code,
                state2=SimpleNamespace(code=code,absmax=torch.ones(1)),offset=torch.ones(()))
            self.register_buffer('quant_code_alias',code)
    model=Fixture()
    model.encoder.weight.grad=torch.ones_like(model.encoder.weight)
    master=torch.nn.Parameter(torch.ones(2,2));master.grad=torch.ones_like(master)
    optimizer=SimpleNamespace(pairs=[('encoder.weight',model.encoder.weight,master)],
        state={0:{'step':torch.tensor(1.),'exp_avg':torch.ones(2,2),'exp_avg_sq':torch.ones(2,2)}})
    result=probe.parameter_accounting(model,optimizer)
    assert result['trainable_families']['encoder']['elements']==4
    assert result['trainable_parameters']['logical_tensor_bytes']==16
    # Quant tensor logical total:8+16+16+4+4=48; shared code storage counted once.
    assert result['quantization_metadata']['logical_tensor_bytes']==48
    assert result['quantization_metadata']['unique_storage_bytes']==32
    assert result['frozen_with_quantization']['logical_tensor_bytes']==6+16+48
    assert result['frozen_with_quantization']['unique_storage_bytes']==6+32
    assert result['native_gradients']['unique_storage_bytes']==16
    assert result['cpu_masters']['unique_storage_bytes']==16
    assert result['cpu_master_gradients']['unique_storage_bytes']==16
    assert result['cpu_optimizer_state']['logical_tensor_bytes']==36
    assert result['all_observed_unique_storage']['unique_storage_bytes']==138


def test_inventory_views_deduplicate_physical_storage():
    import torch
    full=torch.ones(8)
    result=probe._tensor_inventory([('full',full),('slice',full[:2])])
    assert result['elements']==10
    assert result['logical_tensor_bytes']==40
    assert result['unique_storage_bytes']==32


def test_loading_snapshot_retains_measurement_clock_and_explicit_unknowns(tmp_path,monkeypatch):
    class Guard:
        def check(self): pass
    watch=probe.GuardedWatchdog(tmp_path,600,Guard())
    unknown=watch._loading_snapshot()
    assert unknown['last_valid_telemetry']=='unknown'
    assert unknown['telemetry_receipt_age_seconds']=='unknown'
    assert unknown['observed_conservative_bytes']=='unknown'
    assert unknown['stop_reason']=='unknown'
    assert unknown['allocator_quota']['status']=='unknown'
    sample={'sequence':7,'received_monotonic':100.,'total_bytes':12000*probe.MIB,
            'free_bytes':4000*probe.MIB,'used_bytes':8000*probe.MIB}
    watch.loading_quota_observed({'fraction':.75},sample,status='applied')
    monkeypatch.setattr(probe.time,'monotonic',lambda:100.5)
    fresh=watch._loading_snapshot()
    monkeypatch.setattr(probe.time,'monotonic',lambda:104.)
    stale=watch._loading_snapshot()
    assert fresh['telemetry_receipt_age_seconds']==.5 and fresh['telemetry_status']=='fresh'
    assert stale['telemetry_receipt_age_seconds']==4 and stale['telemetry_status']=='stale'
    assert stale['last_valid_telemetry']['received_monotonic']==100.
    assert stale['last_valid_telemetry']['sequence']==7
    assert stale['allocator_quota']['measurement_monotonic']==100.
    assert stale['allocator_quota']['measurement_age_seconds']==4.
    assert stale['observed_conservative_bytes']==8000*probe.MIB
    assert stale['maximum_total_device_mib']==11100


def _loading_run_child(tmp_path,mode):
    """Actual run()/watchdog/DeviceGuard; mock only I/O/device/loader boundaries."""
    import subprocess
    root=Path('/home/linde/Desktop/crypto-predictor')
    code=r'''
import sys,time,os,signal,threading,json,importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
root=Path(sys.argv[1]);candidate=Path(sys.argv[2]);scratch=Path(sys.argv[3]);mode=sys.argv[4]
sys.path.insert(0,str(root))
import torch,transformers
import crypto_predictor.highres_telemetry as telemetry
import crypto_predictor.highres_memory as memory
import scripts.gpu_probe as launcher
spec=importlib.util.spec_from_file_location('candidate',candidate);p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
class FakeTelemetry:
    instance=None
    def __init__(self):
        FakeTelemetry.instance=self;self._samples=[];self._errors=[];self.entered=None;self.added=False;self.over=False
    def __enter__(self):
        self.append(1);return self
    def append(self,seq,over=False):
        now=time.monotonic();total=12000*p.MIB;used=(11200 if over else 1000)*p.MIB
        self._samples.append(dict(sequence=seq,monotonic=now,requested_monotonic=now-.01,received_monotonic=now,
             query_seconds=.01,publication_started_monotonic=now,consumer_observed_monotonic=now,
             total_bytes=total,free_bytes=total-used,used_bytes=used))
    @property
    def samples(self):
        if self.entered:
            elapsed=time.monotonic()-self.entered
            if elapsed>.3 and not self.added:self.append(2);self.added=True
            if mode in ('guard','writefail') and elapsed>.9 and not self.over:self.append(3,True);self.over=True
        return self._samples
    @property
    def errors(self):return self._errors
    def __exit__(self,*args):pass
original_write=p.durable_json

def during_load(*args,**kwargs):
    out=scratch/'output'
    before=json.loads((out/'loading-snapshot.json').read_text())
    assert before['phase']=='loading'
    assert before['allocator_quota']['status']=='applied'
    assert before['last_valid_telemetry']['sequence']==1
    assert before['observed_conservative_bytes']==1000*p.MIB
    assert json.loads((out/'manifest.json').read_text())['allocator_quotas']
    FakeTelemetry.instance.entered=time.monotonic()
    if mode=='writefail':
        def fail(path,value):
            if Path(path).name in ('loading-snapshot.json','guard-failure.json'):
                raise OSError('injected diagnostic disk failure')
            return original_write(path,value)
        p.durable_json=fail
    if mode=='kill':
        time.sleep(1.2);os.kill(os.getpid(),signal.SIGKILL)
    # The genuine watchdog/DeviceGuard thread must hard-exit during blocked loader.
    time.sleep(6)
    raise AssertionError('guard did not stop blocked loader')

def main_only(value):
    def invoke(*args,**kwargs):
        assert threading.current_thread() is threading.main_thread(),'CUDA query from watchdog'
        return value
    return invoke
(scratch/'stop.json').write_text('{}')
a=SimpleNamespace(seconds=600,output=scratch/'output',qa_receipt=scratch/'unused',stop_receipt=scratch/'stop.json',weights=scratch/'no-weights',prior_verification=scratch/'unused')
with patch.object(p,'verify_qa',return_value={}),patch.object(p,'validate_stop_receipt'),patch.object(p,'verify_official_weights',return_value={}),patch.object(launcher,'require_launcher_lock',return_value='mocked'),patch.object(telemetry,'ProcessTelemetry',FakeTelemetry),patch.object(memory.DeviceGuard,'fresh',lambda self,since:self.sampler.samples[-1]),patch.object(transformers.Phi3Model,'from_pretrained',side_effect=during_load),patch.object(torch.cuda,'is_available',side_effect=main_only(True)),patch.object(torch.cuda,'is_bf16_supported',side_effect=main_only(True)),patch.object(torch.cuda,'synchronize',side_effect=main_only(None)),patch.object(torch.cuda,'memory_reserved',side_effect=main_only(0)),patch.object(torch.cuda,'get_device_properties',side_effect=main_only(SimpleNamespace(total_memory=12000*p.MIB))),patch.object(torch.cuda,'set_per_process_memory_fraction',side_effect=main_only(None)),patch.object(torch.cuda,'is_initialized',side_effect=main_only(False)):
    p.run(a)
'''
    return subprocess.run([str(root/'.venv-backbone/bin/python'),'-c',code,str(root),
        str(Path(__file__).parents[1]/'scripts/probe_asset_set.py'),str(tmp_path),mode],
        text=True,capture_output=True,timeout=20)


def test_run_guard_hard_exit_during_loader_persists_current_measurements(tmp_path):
    result=_loading_run_child(tmp_path,'guard')
    assert result.returncode==125,result.stdout+result.stderr
    out=tmp_path/'output'
    snapshot=json.loads((out/'loading-snapshot.json').read_text())
    receipt=json.loads((out/'guard-failure.json').read_text())
    assert snapshot['phase']=='loading'
    assert snapshot['last_valid_telemetry']['sequence']==3
    assert snapshot['observed_conservative_bytes']==11200*probe.MIB
    assert snapshot['telemetry_receipt_age_seconds']<3
    assert '11100MiB cap' in snapshot['stop_reason']
    assert receipt['cached_diagnostics']['loading_snapshot']==snapshot
    assert snapshot['allocator_quota']['sample_sequence']==1
    assert snapshot['allocator_quota']['measurement_monotonic']<snapshot['last_valid_telemetry']['received_monotonic']
    manifest=json.loads((out/'manifest.json').read_text())
    assert manifest['status']=='running' and manifest['allocator_quotas']


def test_abrupt_kill_during_loader_retains_last_readable_atomic_snapshot(tmp_path):
    result=_loading_run_child(tmp_path,'kill')
    assert result.returncode==-9,result.stdout+result.stderr
    snapshot=json.loads((tmp_path/'output/loading-snapshot.json').read_text())
    assert snapshot['phase']=='loading'
    assert snapshot['last_valid_telemetry']['sequence']==2
    assert snapshot['stop_reason']=='unknown'
    assert snapshot['allocator_quota']['status']=='applied'
    assert snapshot['snapshot_monotonic']>=snapshot['last_valid_telemetry']['received_monotonic']


def test_diagnostic_write_failure_cannot_prevent_real_guard_hard_exit(tmp_path):
    result=_loading_run_child(tmp_path,'writefail')
    assert result.returncode==125,result.stdout+result.stderr
    # All later diagnostic writes fail, but the pre-loader atomic snapshot survives.
    snapshot=json.loads((tmp_path/'output/loading-snapshot.json').read_text())
    assert snapshot['phase']=='loading' and snapshot['last_valid_telemetry']['sequence']==1
    assert snapshot['allocator_quota']['status']=='applied'
    assert not (tmp_path/'output/guard-failure.json').exists()
