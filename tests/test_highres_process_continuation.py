"""Focused fixed-profile binding fixtures; reuse approved numerical/restore helpers."""
import copy
import json
from pathlib import Path

import pytest
import torch

from crypto_predictor import highres_process_continuation as profile
from crypto_predictor.highres_memory import GPU_ACCUM_ADAMW_BACKEND,telemetry_contract
from tests.test_highres_continuation import parents,equal_tree


@pytest.fixture
def plan():
    return profile.read_json(profile.PLAN)


def test_real_contracts_bound_to_old_approval_and_current_monitoring(plan):
    old,new=profile.trusted_contracts(plan)
    assert old['version']=='runner_received_telemetry_v1'
    assert new==telemetry_contract() and dict(old,version=new['version'])==new
    bad=copy.deepcopy(plan);bad['parent_telemetry_source']['sha256']='0'*64
    with pytest.raises(ValueError,match='pinned'):profile.trusted_contracts(bad)


def test_exact_production_plan_and_all_thirteen_dependency_pins(plan):
    original=profile.read_json(plan['original_schedule']['path']);candidate=profile.read_json(profile.CONFIG)
    profile.validate_schedule_transition(original,candidate)
    assert set(plan['current_source_hashes'])==set(profile.CORE_PATHS)|{profile.TELEMETRY_PATH}
    for name,digest in plan['current_source_hashes'].items():assert profile.sha256(profile.WORK/name)==digest
    assert plan['parents']['latest']['sha256']==profile.LATEST_SHA
    assert plan['parents']['best']['sha256']==profile.BEST_SHA
    assert plan['remaining']==dict(origins=6204,updates=25,development_updates=[39,52],final_origins=60,final_valid_cells=178)
    assert plan['limits']==dict(train_dev_seconds=2400,overall_seconds=3600,process_hard_seconds=3590,cleanup_reserve_seconds=10)
    assert plan['output']==str(profile.OUTPUT) and not profile.OUTPUT.exists()
    assert plan['config']['sha256']==profile.sha256(profile.CONFIG)
    # Pure helpers are the exact old independently approved implementations.
    for name in ('validate_parent','derive_payload','execution_window','reserve_output','custom_proxy'):
        assert getattr(profile,name) is getattr(profile.legacy,name)


@pytest.fixture
def source_fixture(tmp_path,monkeypatch,plan):
    work=tmp_path/'work';archive=tmp_path/'archive';work.mkdir();archive.mkdir()
    original={};current={}
    for relative in profile.CORE_PATHS:
        old=archive/relative;new=work/relative;old.parent.mkdir(parents=True,exist_ok=True);new.parent.mkdir(parents=True,exist_ok=True)
        old.write_text('cpu-original-'+relative)
        changed=relative in {'crypto_predictor/highres_full.py','crypto_predictor/highres_memory.py'}
        new.write_text('approved-current-'+relative if changed else old.read_text())
        original[relative]=profile.sha256(old);current[relative]=profile.sha256(new)
    extra=work/profile.TELEMETRY_PATH;extra.write_text('approved-process');current[profile.TELEMETRY_PATH]=profile.sha256(extra)
    report=tmp_path/'report.md';report.write_text('PASS')
    def receipt(name,sources):
        p=tmp_path/name;p.write_text(json.dumps(dict(status='PASS',source_hashes=sources,report_path=str(report),report_sha256=profile.sha256(report))))
        return dict(path=str(p),sha256=profile.sha256(p))
    fixture=dict(current_source_hashes=current,original_sources=str(archive),
        approved_core_receipt=receipt('core.json',{'crypto_predictor/highres_full.py':current['crypto_predictor/highres_full.py']}),
        approved_monitoring_receipt=receipt('monitoring.json',{k:current[k] for k in ('crypto_predictor/highres_memory.py',profile.TELEMETRY_PATH)}),
        approved_adapter_receipt=receipt('adapter.json',{'crypto_predictor/highres_continuation.py':profile.LEGACY_ADAPTER_SHA}))
    monkeypatch.setattr(profile,'WORK',work)
    # Contract provenance has an independent real-source test; isolate source closure here.
    monkeypatch.setattr(profile,'trusted_contracts',lambda value:('old','current'))
    return original,fixture,work,archive


def test_source_closure_rejects_unknown_missing_and_changed_modules(source_fixture):
    original,plan,work,archive=source_fixture
    profile.validate_sources({'source_hashes':original},plan)
    for kind in ('extra','missing','process_hash','core_hash','parent_archive','unexpected_original'):
        changed=copy.deepcopy(plan);parent=copy.deepcopy(original)
        if kind=='extra':changed['current_source_hashes']['unknown.py']='0'*64
        if kind=='missing':del changed['current_source_hashes'][profile.TELEMETRY_PATH]
        if kind=='process_hash':changed['current_source_hashes'][profile.TELEMETRY_PATH]='0'*64
        if kind=='core_hash':changed['current_source_hashes']['crypto_predictor/highres_full.py']='0'*64
        if kind=='parent_archive':parent['crypto_predictor/highres_memory.py']='0'*64
        if kind=='unexpected_original':parent['unknown.py']='0'*64
        with pytest.raises(ValueError):profile.validate_sources({'source_hashes':parent},changed)
    (work/profile.TELEMETRY_PATH).write_text('unapproved-module')
    with pytest.raises(ValueError,match='pinned'):profile.validate_sources({'source_hashes':original},plan)


def test_trusted_identity_transition_and_wrong_contract_rejection(parents,tmp_path,plan,monkeypatch):
    data,old,identity,root,latest,best=parents
    parent_contract,current_contract=profile.trusted_contracts(plan)
    identity=copy.deepcopy(identity);identity['telemetry_contract']=parent_contract
    new=copy.deepcopy(old);new['memory_backend']=GPU_ACCUM_ADAMW_BACKEND
    schedule_path=tmp_path/'new.json';schedule_path.write_text(json.dumps(new))
    derived=profile.derived_identity(data,new,identity,{'status':'PASS'},schedule_path,identity['qa_replay'])
    fixture_plan=copy.deepcopy(plan);fixture_plan['current_source_hashes'].update(derived['source_hashes'])
    profile.validate_identity_transition(identity,derived,old,new,fixture_plan)
    for side in ('parent','current'):
        wrong_parent=copy.deepcopy(identity);wrong_current=copy.deepcopy(derived)
        target=wrong_parent if side=='parent' else wrong_current
        target['telemetry_contract']['maximum_receipt_age_seconds']=30
        with pytest.raises(ValueError,match='trusted'):profile.validate_identity_transition(wrong_parent,wrong_current,old,new,fixture_plan)
    for field in ('data','model','selection','qa_replay'):
        bad=copy.deepcopy(derived);bad[field]=None
        with pytest.raises(ValueError,match='immutable'):profile.validate_identity_transition(identity,bad,old,new,fixture_plan)


def test_cpu_restored_state_preserved_new_window_one_shot_and_no_scratch_parent(parents,tmp_path,plan):
    data,old,identity,root,latest,best=parents
    old_contract,_=profile.trusted_contracts(plan);identity['telemetry_contract']=old_contract
    cfg=copy.deepcopy(old);cfg['memory_backend']=GPU_ACCUM_ADAMW_BACKEND
    path=tmp_path/'new.json';path.write_text(json.dumps(cfg))
    derived=profile.derived_identity(data,cfg,identity,{'status':'PASS'},path,identity['qa_replay'])
    window=profile.execution_window(100.)
    assert window==dict(started=100.,overall_end=3690.,train_end=None)
    for role,parent in (('latest',latest),('best',best)):
        parent['identity']=copy.deepcopy(identity);torch.save(parent,root/(role+'.pt'))
        _,source,target=profile.validate_parent(root/(role+'.pt'),parent,identity,data,old)
        result=profile.derive_payload(parent,derived,cfg,window,{'approved_dependency_closure':plan['current_source_hashes']},source,target)
        for field in ('model','rng','selected'):equal_tree(result[field],parent[field])
        for field in ('native','timings'):equal_tree(result['optimizer'][field],parent['optimizer'][field])
        for field,value in parent['state'].items():
            if field not in ('budget','execution_contract'):equal_tree(result['state'][field],value)
        equal_tree(result['state']['continuation_lineage']['parent_budget'],parent['state']['budget'])
        assert result['state']['budget']==window
        with pytest.raises(ValueError,match='already-derived'):profile.derive_payload(result,derived,cfg,window,{},source,target)
    output=tmp_path/'once';profile.reserve_output(output)
    with pytest.raises(FileExistsError):profile.reserve_output(output)
    # Fixed original parent hashes are distinct from scratch/derived checkpoints.
    assert profile.sha256(root/'latest.pt')!=profile.LATEST_SHA
    assert profile.sha256(root/'best.pt')!=profile.BEST_SHA


def test_contract_parser_never_executes_code(tmp_path):
    marker=tmp_path/'executed';source=tmp_path/'source.py'
    source.write_text("raise RuntimeError('must not execute')\nVALUE=2.\ndef telemetry_contract():\n return dict(value=VALUE)\n")
    assert profile.contract_from_source(source)=={'value':2.}
    source.write_text("def telemetry_contract():\n return dict(value=__import__('os').system('false'))\n")
    with pytest.raises(ValueError,match='nonliteral'):profile.contract_from_source(source)


def test_fixed_plan_rejects_scratch_wrong_parent_and_old_consumed_profile(plan,monkeypatch):
    original_read=profile.read_json;candidate=copy.deepcopy(plan)
    monkeypatch.setattr(profile,'read_json',lambda path:candidate if Path(path)==profile.PLAN else original_read(path))
    # These fixtures exercise fixed-path/schema admission; large CP hashes and
    # strict restore are already validated at their existing boundaries.
    monkeypatch.setattr(profile,'checked_file',lambda record:Path(record['path']))
    accepted,_,_=profile.validate_plan(profile.PLAN)
    assert accepted==plan
    for mutation in ('scratch_parent','wrong_digest','wrong_update','old_output','old_version','wrong_limits'):
        candidate.clear();candidate.update(copy.deepcopy(plan))
        if mutation=='scratch_parent':candidate['parents']['latest']['path']=str(profile.WORK/'runs/ltc-highres-telemetry-process/verification/telemetry-scratch.pt')
        if mutation=='wrong_digest':candidate['parents']['latest']['sha256']='0'*64
        if mutation=='wrong_update':candidate['parents']['latest']['update']=30
        if mutation=='old_output':candidate['output']=str(profile.legacy.OUTPUT)
        if mutation=='old_version':candidate['version']='ltc-explicit-gpu-continuation-v1'
        if mutation=='wrong_limits':candidate['limits']['train_dev_seconds']=2401
        with pytest.raises(ValueError):profile.validate_plan(profile.PLAN)
