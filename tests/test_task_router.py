"""Independent CLI/lifecycle integration with real temporary Git worktrees."""
import copy
import fcntl
import json
from pathlib import Path
import subprocess
import pytest
from crypto_predictor.routing_contracts import RouteBlocked,ContractError,Decision
from crypto_predictor.routing_policy import load_config
from crypto_predictor.task_router import Router,revision_snapshot,runtime_observation
from test_routing_contracts import task_record,decision_record


@pytest.fixture
def project(tmp_path):
    root=tmp_path/'project';root.mkdir()
    def git(*args):
        return subprocess.run(['git',*args],cwd=root,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    git('init','-q');git('config','user.name','QA Fixture');git('config','user.email','qa@example.invalid')
    (root/'seed.txt').write_text('seed')
    git('add','seed.txt');git('commit','-qm','fixture')
    for name in ('model','qa','other'):
        git('worktree','add','-q','-b',name,str(root/'.worktrees'/name))
    return root


@pytest.fixture
def router(project):
    config=load_config(Path(__file__).resolve().parents[1]/'config/task_router.json')
    return Router(root=project,config=config,model_inventory={m:['low','medium','high'] for m in config['models']})


def record(router,**changes):
    return task_record(worktree=str(router.root/'.worktrees/model'),**changes)


def test_prepare_actual_git_worktree_and_no_automatic_spawn(router,monkeypatch):
    monkeypatch.delenv('FASTINO_API_KEY',raising=False)
    result=router.prepare(record(router))
    assert result['source']=='fallback:no_key'
    assert result['provider_metadata']['attempts']==0
    assert result['actual_model'] is None and result['actual_invocation'] is None
    assert result['handoff']['fork_turns']=='none'
    assert result['handoff']['model']==result['approved_route']['model']
    assert set(result['handoff'])=={'fork_turns','model','reasoning_effort','task_name','message'}
    assert router.status('docs-fix')['status']=='prepared'
    assert result['approved_route']['permissions']=='unchanged'


def test_present_key_without_consent_zero_network(router,monkeypatch):
    from crypto_predictor.routing_provider import FastinoProvider
    monkeypatch.setenv('FASTINO_API_KEY','qa-test-secret')
    def forbidden(*a,**k):raise AssertionError('No provider requests permitted')
    monkeypatch.setattr(FastinoProvider,'recommend',forbidden)
    result=router.prepare(record(router))
    assert result['source']=='fallback:live_disabled'
    assert result['provider_metadata']['attempts']==0


def test_unregistered_directory_cannot_be_used_as_worktree(router):
    unregistered=router.root/'.worktrees/not-registered';unregistered.mkdir()
    value=record(router);value['worktree']=str(unregistered)
    with pytest.raises(RouteBlocked):router.prepare(value)


def test_reservations_prevent_overlapping_second_assignment(router):
    router.prepare(record(router))
    value=record(router,task_id='other');value['worktree']=str(router.root/'.worktrees/other')
    with pytest.raises(RouteBlocked):router.prepare(value)


def test_actual_shared_gpu_lock_state_observed(router):
    with (router.root/'.gpu.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with router._transaction() as state:
            task=router._task(record(router,owner='systems',gpu=True),state)
            assert router._context(state,task)['gpu_busy'] is True
    with router._transaction() as state:
        assert router._context(state,task)['gpu_busy'] is False


def test_invocation_requested_identity_does_not_become_observed(router):
    router.prepare(record(router));result=router.record_invocation('docs-fix','/root/worker')
    assert result['requested_model']
    assert result['actual_model'] is None and result['actual_reasoning_effort'] is None
    assert not router.status('docs-fix')['independently_approved']


def test_material_active_change_rejected(router):
    router.prepare(record(router))
    with pytest.raises(RouteBlocked):router.prepare(record(router,objective='Different objective'))


def test_state_tamper_detected(router):
    router.prepare(record(router))
    state=router.state_dir/'state.json';body=json.loads(state.read_text())
    body['payload']['tasks']['docs-fix']['status']='verified';state.write_text(json.dumps(body))
    with pytest.raises(RouteBlocked):router.status('docs-fix')


def test_live_success_with_mock_provider_can_cache(router,monkeypatch):
    from crypto_predictor.routing_provider import CHOICES,PROVIDER_SCHEMA,REQUEST_MODEL
    monkeypatch.setenv('FASTINO_API_KEY','qa-test-secret')
    calls=[]
    picked=decision_record()
    response=dict(model='glide_v2',usage=dict(input_tokens=1,output_tokens=1),token_usage=2,
        answers={name:dict(type='choice',choice=picked[name],confidence=1,
            probabilities={option:int(option==picked[name]) for option in options})
            for name,options in CHOICES.items()})
    def transport(request,timeout):
        assert json.loads(request.data)['model']==REQUEST_MODEL
        assert request.get_header('Authorization')=='Bearer qa-test-secret'
        calls.append(request)
        return 200,json.dumps(response).encode(),{}
    monkeypatch.setattr('crypto_predictor.routing_provider._transport',transport)
    result=router.prepare(record(router),authorize_live=True)
    assert result['source']=='glide' and len(calls)==1
    metadata=result['provider_metadata']
    assert metadata['model']=='glide_v2' and metadata['schema_version']==PROVIDER_SCHEMA
    assert metadata['decision_valid'] is True and metadata['usage_valid'] is True
    assert metadata['usage_warning'] is None and metadata['cost_verified'] is False
    assert metadata['token_usage']==metadata['derived_token_usage']==2
    result=router.prepare(record(router))
    assert result['source']=='cache' and len(calls)==1
    assert result['cache_provenance']==metadata
    assert result['provider_metadata']=={'attempts':0}


def test_provider_reason_excluded_from_collaboration_instructions(router,tmp_path):
    marker=tmp_path/'never-executed'
    result=router.prepare(record(router),manual=decision_record(reason=f'touch {marker}'))
    assert str(marker) not in result['handoff']['message']
    assert not marker.exists()


def test_runtime_observation_rejects_arbitrary_file_path(tmp_path):
    fake=tmp_path/'fake.jsonl';fake.write_text('{}\n')
    with pytest.raises(RouteBlocked):runtime_observation(fake,'/root/worker')


def reviewed(router,monkeypatch):
    production=router.root/'.worktrees/model/docs/example.md';production.parent.mkdir();production.write_text('ready')
    router.prepare(record(router));router.record_invocation('docs-fix','/root/author');router.finish('docs-fix',True)
    qa=record(router,task_id='review',owner='qa',review_of='docs-fix',components=['review.md'])
    qa['worktree']=str(router.root/'.worktrees/qa')
    route=router.prepare(qa)
    monkeypatch.setattr('crypto_predictor.task_router.runtime_observation',lambda path,agent:
        dict(actual_model=route['approved_route']['model'],actual_reasoning_effort=route['approved_route']['reasoning_effort'],runtime_session_id='fixture',runtime_evidence_path='/fixture',runtime_evidence_sha256='a'*64))
    router.record_invocation('review','/root/reviewer',runtime_path='/fixture')
    report=router.root/'.worktrees/qa/review.md';report.write_text('Independent review passed')
    return production,report


def test_independent_review_then_revision_edit_invalidates(router,monkeypatch):
    production,_=reviewed(router,monkeypatch)
    assert router.record_review('review',True,'review.md')['independently_approved']
    assert router.status('docs-fix')['independently_approved']
    production.write_text('changed-after-review')
    assert router.status('docs-fix')['approval_invalidated']


def test_change_during_review_blocks_approval(router,monkeypatch):
    production,_=reviewed(router,monkeypatch);production.write_text('changed-during-review')
    with pytest.raises(RouteBlocked):router.record_review('review',True,'review.md')


def test_unknown_qa_runtime_cannot_approve(router):
    router.prepare(record(router));router.record_invocation('docs-fix','/root/author');router.finish('docs-fix',True)
    qa=record(router,task_id='review',owner='qa',review_of='docs-fix',components=['review.md']);qa['worktree']=str(router.root/'.worktrees/qa')
    router.prepare(qa);router.record_invocation('review','/root/reviewer')
    (router.root/'.worktrees/qa/review.md').write_text('review')
    with pytest.raises(RouteBlocked):router.record_review('review',True,'review.md')


def test_same_author_reviewer_cannot_approve(router,monkeypatch):
    reviewed(router,monkeypatch)
    with router._transaction() as state:state['tasks']['review']['invocation']['agent_id']='/root/author'
    with pytest.raises(RouteBlocked):router.record_review('review',True,'review.md')


def test_review_report_edit_invalidates_producer_approval(router,monkeypatch):
    _,report=reviewed(router,monkeypatch);router.record_review('review',True,'review.md')
    report.write_text('This review was withdrawn')
    assert not router.status('docs-fix')['independently_approved']


def test_policy_version_change_invalidates_approval(router,monkeypatch):
    reviewed(router,monkeypatch);router.record_review('review',True,'review.md')
    router.config['policy_version']='next'
    assert not router.status('docs-fix')['independently_approved']


def test_config_mapping_edit_without_version_bump_invalidates_approval(router,monkeypatch):
    reviewed(router,monkeypatch);router.record_review('review',True,'review.md')
    router.config['tiers']['economical']['reasoning_effort']='high'
    assert not router.status('docs-fix')['independently_approved']


def test_handoff_task_name_is_valid_for_collaboration_tool(router):
    import re
    result=router.prepare(record(router,task_id='Docs.Fix'))
    assert re.fullmatch('[a-z0-9_]+',result['handoff']['task_name'])


def test_invocation_metadata_cannot_expose_credentials(router,monkeypatch):
    router.prepare(record(router))
    monkeypatch.setenv('FASTINO_API_KEY','unique-agent-secret-value')
    with pytest.raises((ContractError,RouteBlocked)):
        router.record_invocation('docs-fix','unique-agent-secret-value')
    assert 'unique-agent-secret-value' not in (router.state_dir/'events.jsonl').read_text()


def test_cached_recommendation_still_enforces_critical_floor(router):
    from crypto_predictor.routing_provider import DecisionCache
    from crypto_predictor.routing_contracts import Task,fingerprint,normalized_task
    value=record(router,risk='critical')
    key=fingerprint(normalized_task(Task.parse(value),router.config['policy_version'],router.config['model_map_version']))
    DecisionCache(router.state_dir/'cache').put(key,Decision.parse(decision_record()),{'source':'manual'})
    result=router.prepare(value)
    assert result['source']=='cache'
    assert result['approved_route']['effective_execution_tier']=='standard'
    assert result['approved_route']['minimum_qa_tier']=='advanced'


def test_actual_failed_task_budget_cannot_be_reset_in_request(router):
    value=record(router)
    router.prepare(value);router.record_invocation('docs-fix','/root/author');router.finish('docs-fix',False,'failure one')
    value['failure']=dict(attempts=0,evidence=['new diagnosed root cause'],new_evidence=True,ambiguous=False)
    router.prepare(value);router.record_invocation('docs-fix','/root/author2');router.finish('docs-fix',False,'failure two')
    value['failure']=dict(attempts=0,evidence=['try again'],new_evidence=True,ambiguous=False)
    with pytest.raises(RouteBlocked):router.prepare(value)


def test_qa_handoff_contains_frozen_readonly_producer_scope(router):
    router.prepare(record(router));router.record_invocation('docs-fix','/root/author');router.finish('docs-fix',True)
    qa=record(router,task_id='review',owner='qa',review_of='docs-fix',components=['review.md'])
    qa['worktree']=str(router.root/'.worktrees/qa')
    result=router.prepare(qa)
    brief=json.loads(result['handoff']['message'])
    assert brief['ownership']==['review.md']
    assert brief['review_scope']['review_of']=='docs-fix'
    assert brief['review_scope']['producer_worktree']==str(router.root/'.worktrees/model')
    assert brief['review_scope']['readonly_components']==['docs/example.md']
    assert 'frozen_snapshot' in brief['review_scope']


def test_review_rechecks_current_model_mapping_against_observed_identity(router,monkeypatch):
    reviewed(router,monkeypatch)
    router.config['tiers']['economical']['model']='gpt-6-astra'
    with pytest.raises(RouteBlocked):router.record_review('review',True,'review.md')


def test_review_cannot_bypass_qa_worktree_file_ownership(router,monkeypatch):
    reviewed(router,monkeypatch)
    (router.root/'.worktrees/qa/unowned.py').write_text('unowned modification')
    with pytest.raises(RouteBlocked):router.record_review('review',True,'review.md')


def test_finish_rejects_output_outside_assignment(router):
    router.prepare(record(router));router.record_invocation('docs-fix','/root/author')
    (router.root/'.worktrees/model/unowned.py').write_text('not assigned')
    with pytest.raises(RouteBlocked):router.finish('docs-fix',True)


def test_cli_live_smoke_without_flag_refuses_before_transport(router,monkeypatch,capsys):
    import crypto_predictor.task_router as cli
    from crypto_predictor.routing_provider import FastinoProvider
    monkeypatch.setattr(cli,'Router',lambda *args,**kwargs:router)
    monkeypatch.setattr('sys.argv',['task-router','live-smoke','--task','does-not-exist.json'])
    monkeypatch.setattr(FastinoProvider,'recommend',lambda *a,**k:pytest.fail('Unexpected provider call'))
    assert cli.main()==2
    assert json.loads(capsys.readouterr().out)['blocked']


def test_cli_prepare_emits_reviewable_handoff(router,monkeypatch,capsys,tmp_path):
    import crypto_predictor.task_router as cli
    taskfile=tmp_path/'task.json';taskfile.write_text(json.dumps(record(router)))
    monkeypatch.delenv('FASTINO_API_KEY',raising=False)
    monkeypatch.setattr(cli,'Router',lambda *args,**kwargs:router)
    monkeypatch.setattr('sys.argv',['task-router','prepare','--task',str(taskfile)])
    assert cli.main()==0
    output=json.loads(capsys.readouterr().out)
    assert output['handoff']['fork_turns']=='none'
    assert output['actual_model'] is None


def test_cli_diagnostic_truthfully_reports_no_interception(router,monkeypatch,capsys):
    import crypto_predictor.task_router as cli
    monkeypatch.setattr(cli,'Router',lambda *args,**kwargs:router)
    monkeypatch.setattr(cli,'inventory',lambda:router.model_inventory)
    monkeypatch.setattr('sys.argv',['task-router','diagnostic'])
    assert cli.main()==0
    output=json.loads(capsys.readouterr().out)
    assert output['automatic_spawn_interception'] is False
    assert output['live_verified'] is False


@pytest.fixture
def inventory_fixture(tmp_path,monkeypatch):
    import crypto_predictor.task_router as cli
    from datetime import datetime,timezone
    now=1800000000.0
    home=tmp_path/'home';sessions=home/'.codex/sessions';sessions.mkdir(parents=True)
    monkeypatch.setattr(Path,'home',classmethod(lambda cls:home))
    monkeypatch.setattr(cli.time,'time',lambda:now)
    import crypto_predictor.runtime_capabilities as capabilities
    monkeypatch.setattr(capabilities,'client_version',lambda:'0.162.1')
    stamp=datetime.fromtimestamp(now,timezone.utc).isoformat()
    cache=home/'.codex/models_cache.json'
    data=dict(client_version='0.162.1',fetched_at=stamp,models=[
        dict(slug='gpt-6-astra',visibility='list',supported_reasoning_levels=[dict(effort='high')]),
        dict(slug='hidden-model',visibility='hide',supported_reasoning_levels=[dict(effort='low')])])
    cache.write_text(json.dumps(data))
    runtime=sessions/'runtime.jsonl'
    rows=[dict(timestamp=stamp,type='session_meta',payload=dict(id='session-fixture',agent_path='/root/qa',cli_version='0.162.1')),
          dict(timestamp=stamp,type='turn_context',payload=dict(model='gpt-6-astra',effort='high'))]
    runtime.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    proof=dict(cli_version='0.162.1',observed_at=stamp,metadata_file=str(runtime),canonical_task='/root/qa',
        session_id='session-fixture',model='gpt-6-astra',effort='high')
    observed=tmp_path/'observed.json';observed.write_text(json.dumps(dict(client_version='0.162.1',proofs=[proof])))
    return cli,cache,data,observed,proof,runtime,rows


def test_inventory_accepts_fresh_matching_client_cache(inventory_fixture):
    cli,cache,*_=inventory_fixture
    assert cli.inventory(path=cache)=={'gpt-6-astra':['high']}


@pytest.mark.parametrize('field,value',[('client_version','0.151.0'),('fetched_at','2000-01-01T00:00:00+00:00'),
    ('fetched_at','2099-01-01T00:00:00+00:00')])
def test_inventory_rejects_wrong_client_stale_or_future_explicit_cache(inventory_fixture,field,value):
    cli,cache,data,*_=inventory_fixture;data[field]=value;cache.write_text(json.dumps(data))
    with pytest.raises(RouteBlocked):cli.inventory(path=cache)


def test_inventory_fallback_uses_only_rechecked_observed_pair(inventory_fixture):
    cli,cache,data,observed,*_=inventory_fixture
    data['client_version']='0.151.0';cache.write_text(json.dumps(data))
    assert cli.inventory(observed_path=observed)=={'gpt-6-astra':['high']}


@pytest.mark.parametrize('field,value',[('observed_at','2027-01-15T08:00:01+00:00'),
    ('observed_at','2000-01-01T00:00:00+00:00'),('model','gpt-6-luna'),
    ('effort','low'),('session_id','forged'),('canonical_task','/root/other'),
    ('cli_version','0.151.0')])
def test_inventory_forged_stale_or_mismatched_proof_rejected(inventory_fixture,field,value):
    cli,cache,data,observed,proof,*_=inventory_fixture
    data['client_version']='0.151.0';cache.write_text(json.dumps(data))
    proof[field]=value;observed.write_text(json.dumps(dict(client_version='0.162.1',proofs=[proof])))
    with pytest.raises(RouteBlocked):cli.inventory(observed_path=observed)


def test_inventory_runtime_model_change_invalidates_proof(inventory_fixture):
    cli,cache,data,observed,proof,runtime,rows=inventory_fixture
    data['client_version']='0.151.0';cache.write_text(json.dumps(data))
    rows[-1]['payload']['model']='gpt-6-luna'
    runtime.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    with pytest.raises(RouteBlocked):cli.inventory(observed_path=observed)


def test_inventory_proof_cannot_forge_runtime_client_version(inventory_fixture):
    cli,cache,data,observed,proof,runtime,rows=inventory_fixture
    data['client_version']='0.151.0';cache.write_text(json.dumps(data))
    rows[0]['payload']['cli_version']='0.151.0'
    runtime.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    with pytest.raises(RouteBlocked):cli.inventory(observed_path=observed)


def failed_once(router,risk='low',complexity='simple'):
    value=record(router,risk=risk,complexity=complexity)
    first=router.prepare(value)
    router.record_invocation('docs-fix','/root/author')
    router.finish('docs-fix',False,'First bounded attempt failed')
    return value,first


def test_failed_economical_task_can_make_actual_tier_upgrade(router):
    value,first=failed_once(router)
    retry=router.prepare(value)
    assert first['approved_route']['effective_execution_tier']=='economical'
    assert retry['approved_route']['effective_execution_tier']=='standard'
    assert retry['approved_route']['escalation']=='upgrade_model'


def test_failed_advanced_task_cannot_blind_retry_under_upgrade_label(router):
    value,first=failed_once(router,risk='critical',complexity='complex')
    assert first['approved_route']['effective_execution_tier']=='advanced'
    with pytest.raises(RouteBlocked):router.prepare(value)


def test_failed_advanced_task_can_retry_with_new_evidence(router):
    value,first=failed_once(router,risk='critical',complexity='complex')
    value['failure']=dict(attempts=0,evidence=['New isolated cause and correction'],new_evidence=True,ambiguous=False)
    retry=router.prepare(value)
    assert retry['approved_route']['effective_execution_tier']=='advanced'
    assert retry['approved_route']['escalation']=='retry_new_evidence'
