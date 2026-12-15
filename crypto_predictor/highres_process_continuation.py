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
EVIDENCE=MAIN/'runs/ltc-highres/process-continuation'
PLAN=WORK/'configs/ltc_process_continuation_plan.json'
CONFIG=WORK/'configs/ltc_process_continuation.json'
OUTPUT=WORK/'runs/ltc-highres-process-continuation/training'
LATEST_SHA='44000843118204ce0ce798d5992e9bb788a5df0c7dcab38630ae63548d0dd6d6'
BEST_SHA='bf327b39b53d306b28267cebb22d78991e51f7fc07b13f4df3cb1434ab6bd3b6'
OWNED=('crypto_predictor/highres_process_continuation.py','configs/ltc_process_continuation.json',
       'configs/ltc_process_continuation_plan.json','tests/test_highres_process_continuation.py',
       'docs/experiments/LTC_PROCESS_CONTINUATION.md')


LEGACY_ADAPTER_SHA='dbb23006b17f70705f4bfdb557795797f2379832bde073c7c4e5972553a0ee6d'
legacy_path=WORK/'crypto_predictor/highres_continuation.py'
if legacy_path.is_symlink() or hashlib.sha256(legacy_path.read_bytes()).hexdigest()!=LEGACY_ADAPTER_SHA:
    raise ValueError('approved prior adapter source changed')
from . import highres_continuation as legacy
CORE_PATHS=('crypto_predictor/highres_full.py', 'crypto_predictor/highres_model.py', 'crypto_predictor/highres_features.py', 'crypto_predictor/highres_contracts.py', 'crypto_predictor/mean_variance.py', 'crypto_predictor/phi4_schedule.py', 'crypto_predictor/ltc_target_comparison.py', 'crypto_predictor/highres_memory.py', 'scripts/highres_probe.py', 'scripts/phi4_probe.py', 'scripts/gpu_probe.py', 'crypto_predictor/systems.py')
TELEMETRY_PATH='crypto_predictor/highres_telemetry.py'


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


validate_schedule_transition=legacy.validate_schedule_transition


execution_window=legacy.execution_window


reserve_output=legacy.reserve_output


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
    if Path(path)!=PLAN or Path(__file__).resolve()!=WORK/'crypto_predictor/highres_process_continuation.py':
        raise ValueError('fixed systems worktree and continuation plan required')
    plan=read_json(path)
    fixed=dict(original_schedule=MAIN/'runs/ltc-highres/constant-adamw/schedule.json',config=CONFIG,
        authorization=EVIDENCE/'authorization.json',approved_core_receipt=MAIN/'runs/ltc-highres/gpu-accumulation/code-qa-receipt.json',
        approved_monitoring_receipt=MAIN/'runs/ltc-highres/telemetry-process/code-qa-receipt.json',
        approved_adapter_receipt=MAIN/'runs/ltc-highres/gpu-continuation/code-qa-receipt.json',
        parent_telemetry_source=MAIN/'runs/ltc-highres/telemetry-process/approved-source/highres_memory.py',
        alignment=MAIN/'runs/ltc-highres/full-data-plan/targets/alignment.json',qa_replay=MAIN/'tests/qa_ltc_full_predictions.py')
    for key,expected in fixed.items():
        if Path(plan[key]['path'])!=expected:raise ValueError('fixed plan path differs: '+key)
        checked_file(plan[key])
    paths=dict(store=MAIN/'data/ltc-history-60d-v1',weights=MAIN/'weights/phi4',output=OUTPUT,
        original_sources=MAIN/'runs/ltc-highres/gpu-accumulation/baseline-source',approval_receipt=EVIDENCE/'code-qa-receipt.json')
    if plan.get('version')!='ltc-explicit-process-continuation-v1':raise ValueError('unknown continuation plan')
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
    if authorization.get('attempt_id')!='ltc-process-continuation-production-1':raise ValueError('new authorized attempt identity differs')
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


def approved_receipt(record):
    checked_file(record);receipt=read_json(record['path'])
    if receipt.get('status')!='PASS':raise ValueError('approved dependency receipt must PASS')
    checked_file(dict(path=receipt['report_path'],sha256=receipt['report_sha256']))
    return receipt


def contract_from_source(path):
    """Read only literal contract syntax from hash-verified code, never execute it."""
    import ast
    tree=ast.parse(Path(path).read_text());constants={}
    for node in tree.body:
        if isinstance(node,ast.Assign) and isinstance(node.value,ast.Constant):
            for target in node.targets:
                if isinstance(target,ast.Name):constants[target.id]=node.value.value
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='telemetry_contract')
    if len(function.body)!=1 or not isinstance(function.body[0],ast.Return):raise ValueError('contract syntax differs')
    call=function.body[0].value
    if not isinstance(call,ast.Call) or not isinstance(call.func,ast.Name) or call.func.id!='dict' or call.args:
        raise ValueError('literal contract dictionary required')
    result={}
    for item in call.keywords:
        if item.arg is None or item.arg in result:raise ValueError('invalid contract key')
        if isinstance(item.value,ast.Constant):value=item.value.value
        elif isinstance(item.value,ast.Name) and item.value.id in constants:value=constants[item.value.id]
        else:raise ValueError('nonliteral contract value')
        result[item.arg]=value
    return result


def trusted_contracts(plan):
    from .highres_memory import telemetry_contract
    old=approved_receipt(plan['approved_core_receipt'])
    monitoring=approved_receipt(plan['approved_monitoring_receipt'])
    archived=plan['parent_telemetry_source'];checked_file(archived)
    if archived['sha256']!=old['source_hashes']['crypto_predictor/highres_memory.py']:
        raise ValueError('parent telemetry source lacks old approval')
    parent=contract_from_source(archived['path'])
    current_path=WORK/'crypto_predictor/highres_memory.py'
    checked_file(dict(path=str(current_path),sha256=monitoring['source_hashes']['crypto_predictor/highres_memory.py']))
    current=contract_from_source(current_path)
    if parent.get('version')!='runner_received_telemetry_v1' or current.get('version')!='independent_query_process_v2':
        raise ValueError('fixed telemetry contract versions required')
    if dict(parent,version=current['version'])!=current or telemetry_contract()!=current:
        raise ValueError('only approved telemetry version may change')
    return parent,current


def validate_sources(original_identity,plan):
    original=original_identity['source_hashes'];approved=plan['current_source_hashes']
    if set(original)!=set(CORE_PATHS) or set(approved)!=set(CORE_PATHS)|{TELEMETRY_PATH}:
        raise ValueError('exact twelve-source identity plus process module required')
    core=approved_receipt(plan['approved_core_receipt'])
    monitoring=approved_receipt(plan['approved_monitoring_receipt'])
    prior_adapter=approved_receipt(plan['approved_adapter_receipt'])
    if prior_adapter['source_hashes'].get('crypto_predictor/highres_continuation.py')!=LEGACY_ADAPTER_SHA or sha256(legacy_path)!=LEGACY_ADAPTER_SHA:
        raise ValueError('prior approved adapter binding differs')
    for relative,digest in original.items():
        if relative in {'crypto_predictor/highres_full.py','crypto_predictor/highres_memory.py'}:
            archived=Path(plan['original_sources'])/relative
            if archived.is_symlink() or sha256(archived)!=digest:raise ValueError('original CPU source archive differs: '+relative)
            receipt=core if relative.endswith('highres_full.py') else monitoring
            if approved[relative]!=receipt['source_hashes'].get(relative):raise ValueError('unapproved current source: '+relative)
        elif approved[relative]!=digest:raise ValueError('non-transport core source changed: '+relative)
        checked_file(dict(path=str(WORK/relative),sha256=approved[relative]))
    if approved[TELEMETRY_PATH]!=monitoring['source_hashes'].get(TELEMETRY_PATH):
        raise ValueError('unapproved process dependency')
    checked_file(dict(path=str(WORK/TELEMETRY_PATH),sha256=approved[TELEMETRY_PATH]))
    trusted_contracts(plan)


metadata_proxy=legacy.metadata_proxy


derived_identity=legacy.derived_identity


def validate_identity_transition(parent,derived,original_schedule,new_schedule,plan):
    """Only approved backend/source/contract and explicit new window fields differ."""
    validate_schedule_transition(original_schedule,new_schedule)
    old_contract,new_contract=trusted_contracts(plan)
    if parent.get('telemetry_contract')!=old_contract or derived.get('telemetry_contract')!=new_contract:
        raise ValueError('trusted parent/current telemetry contract differs')
    mutable={'schedule','schedule_sha256','source_hashes','memory_backend','memory_rounding','attempt_limits','telemetry_contract'}
    if set(parent)!=set(derived):raise ValueError('identity fields differ')
    for key in set(parent)-mutable:
        if parent[key]!=derived[key]:raise ValueError('non-transport immutable identity changed: '+key)
    if parent['schedule']!=original_schedule or derived['schedule']!=new_schedule:raise ValueError('identity/schedule differs')
    if derived['source_hashes']!={name:plan['current_source_hashes'][name] for name in CORE_PATHS}:
        raise ValueError('derived twelve-source identity differs')


custom_proxy=legacy.custom_proxy


validate_parent=legacy.validate_parent


derive_payload=legacy.derive_payload


def stage(plan,original_schedule,schedule,window,approval,caps):
    import torch
    from .highres_features import load_store
    from .highres_full import (FORMAT,identity_record,eligible_rows,constant_contract,write_json)
    from .highres_memory import telemetry_contract
    from .phi4_schedule import atomic_save
    store=load_store(plan['store']);alignment=read_json(plan['alignment']['path']);caps.check()
    if alignment.get('status')!='PASS':raise ValueError('independent target alignment must PASS')
    lineage=dict(version='ltc-explicit-process-continuation-lineage-v1',
        authorization=copy.deepcopy(plan['authorization']),plan=dict(path=str(PLAN),sha256=sha256(PLAN)),
        adapter=dict(path=str(Path(__file__).resolve()),sha256=sha256(__file__)),code_qa=approval,
        parents=copy.deepcopy(plan['parents']),
        approved_dependency_closure=copy.deepcopy(plan['current_source_hashes']),
        dependency_receipts={key:copy.deepcopy(plan[key]) for key in ('approved_core_receipt','approved_monitoring_receipt','approved_adapter_receipt','parent_telemetry_source')},new_window=copy.deepcopy(window),limits=copy.deepcopy(plan['limits']),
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
        if old.get('telemetry_contract')!=trusted_contracts(plan)[0] or old.get('qa_replay')!=plan['qa_replay']:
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
        validate_identity_transition(old,current,original_schedule,schedule,plan)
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
