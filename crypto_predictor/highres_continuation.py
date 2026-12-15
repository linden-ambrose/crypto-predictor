"""One authorized CPU staging transition, then the unchanged strict GPU runner.

No GPU work happens in the adapter. Its entry point requires the inherited shared
GPU lock and a source-bound independent approval. Existing outputs are never
resumed or overwritten here; the separate host bridge admits exactly one attempt.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

MAIN=Path('/home/linde/Desktop/crypto-predictor')
WORK=MAIN/'.worktrees/systems'
EVIDENCE=MAIN/'runs/ltc-highres/gpu-continuation'
PLAN=WORK/'configs/ltc_gpu_continuation_plan.json'
CONFIG=WORK/'configs/ltc_gpu_continuation.json'
OUTPUT=WORK/'runs/ltc-highres-gpu-continuation/training'
LATEST_SHA='44000843118204ce0ce798d5992e9bb788a5df0c7dcab38630ae63548d0dd6d6'
BEST_SHA='bf327b39b53d306b28267cebb22d78991e51f7fc07b13f4df3cb1434ab6bd3b6'
OWNED=('crypto_predictor/highres_continuation.py','configs/ltc_gpu_continuation.json',
       'configs/ltc_gpu_continuation_plan.json','tests/test_highres_continuation.py',
       'docs/experiments/LTC_GPU_CONTINUATION.md')


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024**2),b''):digest.update(chunk)
    return digest.hexdigest()


def read_json(path):return json.loads(Path(path).read_text())


def checked_file(record):
    path=Path(record['path'])
    if path.is_symlink() or not path.is_file() or sha256(path)!=record['sha256']:
        raise ValueError('pinned file differs: '+str(path))
    return path


def validate_schedule_transition(original,candidate):
    from .highres_memory import ADAMW_BACKEND,GPU_ACCUM_ADAMW_BACKEND
    if original.get('memory_backend')!=ADAMW_BACKEND:raise ValueError('CPU AdamW parent required')
    expected=copy.deepcopy(original);expected['memory_backend']=GPU_ACCUM_ADAMW_BACKEND
    if candidate!=expected:raise ValueError('only accumulation backend may change in schedule')


def execution_window(started):
    from .highres_full import attempt_limits
    if not isinstance(started,(float,int)) or not math.isfinite(started) or started<0:
        raise ValueError('finite nonnegative monotonic start required')
    limits=attempt_limits(2400.,3600.)
    return dict(started=started,overall_end=started+limits['process_hard_seconds'],train_end=None)


def reserve_output(path):
    # Atomic directory creation is the single-use barrier, even after failure.
    root=Path(path);root.mkdir(parents=True,exist_ok=False)
    return root


def validate_approval(path):
    if Path(path)!=EVIDENCE/'code-qa-receipt.json' or Path(path).is_symlink():raise ValueError('fixed continuation approval receipt required')
    receipt=read_json(path)
    allowed={'status','source_hashes','report_path','report_sha256','host_source_sha256'}
    if set(receipt)!=allowed:raise ValueError('continuation approval receipt schema differs')
    if receipt.get('status')!='PASS' or set(receipt.get('source_hashes',{}))!=set(OWNED):
        raise ValueError('independent exact-scope continuation code PASS required')
    for relative in OWNED:
        if receipt['source_hashes'][relative]!=sha256(WORK/relative):raise ValueError('reviewed continuation source changed: '+relative)
    checked_file(dict(path=receipt['report_path'],sha256=receipt['report_sha256']))
    if receipt['host_source_sha256']!=sha256(EVIDENCE/'approved_training_once.py'):
        raise ValueError('reviewed fixed host source changed')
    return dict(path=str(path),sha256=sha256(path),report_path=receipt['report_path'],report_sha256=receipt['report_sha256'],
        host_source_sha256=receipt['host_source_sha256'])


def validate_plan(path):
    """Plan is reviewable data, not arbitrary command/path or budget authority."""
    from .highres_full import validated_schedule
    if Path(path)!=PLAN or Path(__file__).resolve()!=WORK/'crypto_predictor/highres_continuation.py':
        raise ValueError('fixed systems worktree and continuation plan required')
    plan=read_json(path)
    fixed=dict(original_schedule=MAIN/'runs/ltc-highres/constant-adamw/schedule.json',config=CONFIG,
        authorization=EVIDENCE/'authorization.json',approved_core_receipt=MAIN/'runs/ltc-highres/gpu-accumulation/code-qa-receipt.json',
        alignment=MAIN/'runs/ltc-highres/full-data-plan/targets/alignment.json',qa_replay=MAIN/'tests/qa_ltc_full_predictions.py')
    for key,expected in fixed.items():
        if Path(plan[key]['path'])!=expected:raise ValueError('fixed plan path differs: '+key)
        checked_file(plan[key])
    paths=dict(store=MAIN/'data/ltc-history-60d-v1',weights=MAIN/'weights/phi4',output=OUTPUT,
        original_sources=MAIN/'runs/ltc-highres/gpu-accumulation/baseline-source',approval_receipt=EVIDENCE/'code-qa-receipt.json')
    if plan.get('version')!='ltc-explicit-gpu-continuation-v1':raise ValueError('unknown continuation plan')
    for key,expected in paths.items():
        if Path(plan[key])!=expected:raise ValueError('fixed plan path differs: '+key)
    parents=plan['parents']
    for role,filename,digest,update in (('latest','latest.pt',LATEST_SHA,27),('best','best.pt',BEST_SHA,26)):
        expected=WORK/'runs/ltc-highres-constant-adamw/training'/filename
        if parents[role]!=dict(path=str(expected),sha256=digest,update=update):raise ValueError('fixed original parent differs: '+role)
        checked_file(parents[role])
    if plan['limits']!=dict(train_dev_seconds=2400,overall_seconds=3600,process_hard_seconds=3590,cleanup_reserve_seconds=10):
        raise ValueError('explicit new execution limits differ')
    if plan['remaining']!=dict(origins=6204,updates=25,development_updates=[39,52],final_origins=60,final_valid_cells=178):
        raise ValueError('remaining execution plan differs')
    authorization=read_json(plan['authorization']['path'])
    required=dict(kind='explicit_new_execution_windows',train_dev_seconds=2400,overall_seconds=3600,
        parent_latest_update=27,parent_latest_sha256=LATEST_SHA,parent_best_update=26,parent_best_sha256=BEST_SHA,
        remaining_origins=6204,remaining_updates=25,seed=7,microbatch=1,effective_batch=256,
        development_updates_remaining=[39,52],no_retry=True,no_automatic_extension=True,memory_cap_mib=11100)
    if any(authorization.get(key)!=value for key,value in required.items()):raise ValueError('authorization scope differs')
    originals=validated_schedule(plan['original_schedule']['path']);candidate=validated_schedule(plan['config']['path'])
    validate_schedule_transition(originals,candidate)
    if plan['data']!={key:originals[key] for key in ('data_version','layout_hash','preprocessing_hash')}:
        raise ValueError('plan/data identities differ')
    expected_baselines=[MAIN/p for p in ('runs/ltc-resume/baselines/baseline-predictions.jsonl',
        'runs/ltc-first-real/small/predictions.jsonl','runs/phi4-bounded/training/predictions.jsonl')]
    if [Path(r['path']) for r in plan['baseline_predictions']]!=expected_baselines:raise ValueError('canonical baseline paths differ')
    for record in plan['baseline_predictions']:checked_file(record)
    return plan,originals,candidate


def validate_sources(original_identity,plan):
    original=original_identity['source_hashes'];approved=plan['current_source_hashes']
    if len(original)!=12 or set(original)!=set(approved):raise ValueError('full twelve-source scope required')
    receipt=read_json(plan['approved_core_receipt']['path'])
    if receipt.get('status')!='PASS':raise ValueError('approved GPU core PASS required')
    edited={'crypto_predictor/highres_full.py','crypto_predictor/highres_memory.py'}
    for relative,digest in original.items():
        if Path(relative).is_absolute() or '..' in Path(relative).parts:raise ValueError('unsafe source path')
        if relative in edited:
            archived=Path(plan['original_sources'])/relative
            if sha256(archived)!=digest:raise ValueError('original CPU source archive differs: '+relative)
            if approved[relative]!=receipt['source_hashes'].get(relative):raise ValueError('unapproved GPU core: '+relative)
        elif approved[relative]!=digest:raise ValueError('non-transport core source changed: '+relative)
        if sha256(WORK/relative)!=approved[relative]:raise ValueError('current approved source differs: '+relative)


def metadata_proxy(metadata):
    return SimpleNamespace(checkpoint_metadata=lambda:copy.deepcopy(metadata))


def derived_identity(store,schedule,parent_identity,alignment,schedule_path,qa_replay):
    from .highres_full import identity_record,attempt_limits
    from .highres_memory import telemetry_contract
    identity=identity_record(store,schedule,parent_identity['scales'],metadata_proxy(parent_identity['model']),alignment,schedule_path)
    identity.update(telemetry_contract=telemetry_contract(),attempt_limits=attempt_limits(2400.,3600.),qa_replay=copy.deepcopy(qa_replay))
    return identity


def validate_identity_transition(parent,derived,original_schedule,new_schedule):
    """Even a pinned plan cannot change data, scales, model, selection or oracle."""
    validate_schedule_transition(original_schedule,new_schedule)
    mutable={'schedule','schedule_sha256','source_hashes','memory_backend','memory_rounding','attempt_limits'}
    if set(parent)!=set(derived):raise ValueError('identity fields differ')
    for key in set(parent)-mutable:
        if parent[key]!=derived[key]:raise ValueError('non-transport immutable identity changed: '+key)
    if parent['schedule']!=original_schedule or derived['schedule']!=new_schedule:raise ValueError('identity/schedule differs')


def custom_proxy(payload):
    """CPU-only parameter shell for existing strict checkpoint validation."""
    import torch
    from torch import nn
    root=nn.Module();root.backbone=nn.Module()
    names=payload['optimizer']['memory_backend']['names_shapes']
    if len(names)!=len({n for n,_ in names}) or set(payload['model'])!={n for n,_ in names}:
        raise ValueError('custom parameter names/state differ')
    for name,shape in names:
        value=payload['model'][name]
        if name.startswith('backbone.') or value.device.type!='cpu' or value.dtype!=torch.float32 or list(value.shape)!=shape:
            raise ValueError('custom parameter shape/dtype differs: '+name)
        current=root;parts=name.split('.')
        for part in parts[:-1]:
            if not hasattr(current,part):current.add_module(part,nn.Module())
            current=getattr(current,part)
        current.register_parameter(parts[-1],nn.Parameter(value,requires_grad=True))
    return root


def validate_parent(path,payload,identity,store,schedule):
    from .highres_full import restore_checkpoint,eligible_rows
    from .highres_memory import CPUAdamW,GPUAccumulatedCPUAdamW,finite_chunks
    model=custom_proxy(payload);source=CPUAdamW(model)
    if any(not finite_chunks(p) for p in model.parameters()):raise ValueError('nonfinite custom parent weights')
    # Reuse complete sampler/history/selection/native-preset/RNG validation. CPU
    # restore deliberately does not apply the historical deadline to the new run.
    state=restore_checkpoint(model,source,path,identity,eligible_rows(store,'fit'),schedule['seed'],'cpu',schedule,store)
    if any(not finite_chunks(v) for s in source.state.values() for v in s.values() if hasattr(v,'numel')):
        raise ValueError('nonfinite parent AdamW state')
    target=GPUAccumulatedCPUAdamW(model).metadata()
    return copy.deepcopy(state),source.metadata(),target


def derive_payload(parent,identity,schedule,window,lineage,source_metadata,target_metadata):
    """Copy a validated parent; transport and the explicit new window only."""
    from .highres_memory import transport_only_optimizer_state
    from .highres_full import constant_contract
    if parent['state'].get('continuation_lineage') is not None:raise ValueError('already-derived parent cannot receive another window')
    result=copy.deepcopy(parent)
    result['identity']=copy.deepcopy(identity)
    result['optimizer']=transport_only_optimizer_state(parent['optimizer'],source_metadata,target_metadata)
    result['state']['execution_contract']=constant_contract(schedule)
    result['state']['budget']=copy.deepcopy(window)
    result['state']['continuation_lineage']=dict(copy.deepcopy(lineage),
        parent_identity=copy.deepcopy(parent['identity']),parent_budget=copy.deepcopy(parent['state']['budget']),
        parent_execution_contract=copy.deepcopy(parent['state']['execution_contract']),
        prior_cpu_history=dict(backend=source_metadata['backend'],through_update=parent['state']['updates'],
            update_events=copy.deepcopy(parent['state']['update_events'])))
    return result


def stage(plan,original_schedule,schedule,window,approval,caps):
    import torch
    from .highres_features import load_store
    from .highres_full import (FORMAT,identity_record,eligible_rows,constant_contract,write_json)
    from .highres_memory import telemetry_contract
    from .phi4_schedule import atomic_save
    store=load_store(plan['store']);alignment=read_json(plan['alignment']['path']);caps.check()
    if alignment.get('status')!='PASS':raise ValueError('independent target alignment must PASS')
    lineage=dict(version='ltc-explicit-continuation-lineage-v1',
        authorization=copy.deepcopy(plan['authorization']),plan=dict(path=str(PLAN),sha256=sha256(PLAN)),
        adapter=dict(path=str(Path(__file__).resolve()),sha256=sha256(__file__)),code_qa=approval,
        parents=copy.deepcopy(plan['parents']),new_window=copy.deepcopy(window),limits=copy.deepcopy(plan['limits']),
        previous_windows_accounting='Original exhausted budgets retained verbatim; 1941s unused historical time expired; no inherited training budget',
        backend_transition=dict(first_new_update=28,backend=schedule['memory_backend']),
        policy='one new authorized attempt; no retry, automatic extension or benchmark-scratch inputs')
    identity=None;latest_summary=None
    for role,update,selected in (('latest',27,False),('best',26,True)):
        caps.check();record=plan['parents'][role];checked_file(record)
        parent=torch.load(record['path'],map_location='cpu',weights_only=False)
        if parent.get('format')!=FORMAT or parent.get('scheduler') is not None or parent.get('selected') is not selected:
            raise ValueError('original parent format/selection differs: '+role)
        old=parent['identity'];validate_sources(old,plan)
        if old['schedule_sha256']!=plan['original_schedule']['sha256']:raise ValueError('original schedule hash differs')
        expected=identity_record(store,original_schedule,old['scales'],metadata_proxy(old['model']),alignment,plan['original_schedule']['path'])
        for key,value in expected.items():
            if key!='source_hashes' and old.get(key)!=value:raise ValueError('original immutable identity differs: '+key)
        if old.get('telemetry_contract')!=telemetry_contract() or old.get('qa_replay')!=plan['qa_replay']:
            raise ValueError('original telemetry/oracle identity differs')
        if parent['rng'].get('cuda') is None:raise ValueError('original CUDA RNG missing')
        state,source_metadata,target_metadata=validate_parent(record['path'],parent,old,store,original_schedule)
        if state['updates']!=update or state['pending_dev'] or state['selection_complete'] or state['best_update']!=26:
            raise ValueError('fixed parent progress/selection differs: '+role)
        if [event['update'] for event in state['dev_events']]!=[0,13,26]:raise ValueError('inherited DEV history differs')
        if state['execution_contract']!=constant_contract(original_schedule):raise ValueError('original execution contract differs')
        if role=='latest':
            if state['offset']!=6912 or len(eligible_rows(store,'fit'))-state['offset']!=6204:raise ValueError('remaining origin count differs')
            latest_summary=dict(identity=copy.deepcopy(old),best_score=state['best_score'],dev_events=copy.deepcopy(state['dev_events']))
        elif (old!=latest_summary['identity'] or state['best_score']!=latest_summary['best_score'] or state['dev_events']!=latest_summary['dev_events']):
            raise ValueError('best26 does not preserve latest27 selection/history')
        current=derived_identity(store,schedule,old,alignment,plan['config']['path'],plan['qa_replay'])
        validate_identity_transition(old,current,original_schedule,schedule)
        if identity is not None and identity!=current:raise ValueError('derived parent identities differ')
        identity=current
        derived=derive_payload(parent,current,schedule,window,dict(lineage,parent_role=role),source_metadata,target_metadata)
        caps.check();atomic_save(derived,OUTPUT/(role+'.pt'));caps.check()
        del parent,derived,state
    write_json(OUTPUT/'continuation-window.json',dict(status='staged',lineage=lineage,new_identity=identity,
        source_selection=latest_summary,staged_latest_sha256=sha256(OUTPUT/'latest.pt'),staged_best_sha256=sha256(OUTPUT/'best.pt')))
    return identity


def run(plan_path,approval_path):
    started=time.monotonic()
    from scripts.gpu_probe import require_launcher_lock
    require_launcher_lock()
    root=reserve_output(OUTPUT)
    from .highres_full import Caps,full_run,write_json
    window=execution_window(started);watch=root/'execution-window-watchdog';watch.mkdir()
    caps=Caps(watch,overall=3590.,train_dev=2400.);caps.restore(window)
    try:
        write_json(root/'continuation-window-start.json',dict(status='staging',budget=window,policy='single-use output; no retry'))
        approval=validate_approval(approval_path);plan,old,schedule=validate_plan(plan_path);caps.check()
        stage(plan,old,schedule,window,approval,caps)
        caps.mark('delegated_unchanged_full_run');caps.check()
        args=SimpleNamespace(store=plan['store'],weights=plan['weights'],schedule=plan['config']['path'],
            alignment_report=plan['alignment']['path'],output=str(root),resume=str(root/'latest.pt'),
            baseline_predictions=[r['path'] for r in plan['baseline_predictions']],
            qa_replay_script=plan['qa_replay']['path'],qa_replay_sha256=plan['qa_replay']['sha256'],
            train_dev_cap_seconds=2400.,overall_cap_seconds=3600.)
        return full_run(args)
    except Exception as error:
        write_json(root/'continuation-failure.json',dict(status='incomplete',error_type=type(error).__name__,error=str(error),
            new_window=window,policy='single attempt ended; output cannot be restaged; no automatic retry or extension'))
        raise
    finally:caps.finish()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',required=True);parser.add_argument('--approval-receipt',required=True)
    args=parser.parse_args();result=run(args.plan,args.approval_receipt)
    print(json.dumps(dict(status=result['status'],output=str(OUTPUT))))


if __name__=='__main__':main()
