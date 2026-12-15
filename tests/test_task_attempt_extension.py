"""Signed once-only retry budget; CPU fixtures, no provider requests."""
import copy
import hashlib
import json
import pytest
import subprocess
from pathlib import Path
from crypto_predictor.routing_policy import load_config
from crypto_predictor.routing_contracts import Decision, RouteBlocked, Task, fingerprint
from crypto_predictor.task_router import Router


@pytest.fixture
def router(tmp_path):
    root=tmp_path/'project';root.mkdir()
    def git(*args):
        subprocess.run(['git',*args],cwd=root,check=True,capture_output=True)
    git('init','-q');git('config','user.name','Fixture');git('config','user.email','fixture@example.invalid')
    (root/'seed').write_text('seed');git('add','seed');git('commit','-qm','seed')
    for name in ('model','qa','other'):git('worktree','add','-q','-b',name,str(root/'.worktrees'/name))
    config=dict(policy_version='7',model_map_version='test',max_workers=4,max_task_attempts=2,
                cache_ttl_seconds=3600,provider_timeout_seconds=1,provider_max_attempts=1,
                tiers={tier:{'model':tier+'-model','reasoning_effort':'medium'} for tier in ('economical','standard','advanced')},
                models={tier+'-model':{'available':True,'efforts':['low','medium','high'],
                       'availability_source':'offline fixture'} for tier in ('economical','standard','advanced')})
    return Router(root,config,model_inventory={m:['low','medium','high'] for m in config['models']})


def record(router):
    return dict(task_id='docs-fix',task_type='documentation',objective='Fix spelling',
                acceptance=['Spelling fixed'],components=['docs/example.md'],owner='model',
                worktree=str(router.root/'.worktrees/model'),risk='low',hazards=[],
                complexity='simple',testability='mechanical')


def fail(router, task):
    route=router.prepare(task)
    router.record_invocation(task['task_id'],'/root/worker')
    # Trusted runtime fixture only; production must use genuine runtime metadata.
    with router._transaction() as state:
        e=state['tasks'][task['task_id']]
        e['invocation'].update(actual_model=route['approved_route']['model'],
                               actual_reasoning_effort=route['approved_route']['reasoning_effort'])
    router.finish(task['task_id'],False,'bounded failure')
    return route


def exhausted(router):
    task=record(router)
    fail(router,task)
    task['failure']={'attempts':1,'evidence':['new evidence'], 'new_evidence':True,'ambiguous':False}
    fail(router,task)
    return task


def authorization(router,task):
    with router._transaction() as state:
        e=state['tasks'][task['task_id']]
        a={'version':1,'task_id':task['task_id'],
           'task_binding':router._attempt_binding(Task.parse(e['task'])),
           'config_digest':fingerprint(router.config),'failure_count':2,
           'failures_digest':fingerprint(e['failures']),
           'prior_invocation_digest':fingerprint(e['invocation']),
           'additional_attempts':1,'explicit_consent':True,'justification':'Explicit operator consent for one retry'}
    path=router.root/'runs/consent.json';path.write_text(json.dumps(a));return path


def grant(router,task):
    return router.grant_attempt_extension(task['task_id'],authorization(router,task))


def test_default_two_then_same_id_third_failure_exhausts(router):
    task=exhausted(router)
    with pytest.raises(RouteBlocked,match='budget exhausted'):router.prepare(task)
    original=grant(router,task)
    third=fail(router,task)
    assert third['provider_decisions']['escalation']=='retry_new_evidence'
    assert third['approved_route']['permissions']=='unchanged'
    assert router.config['max_task_attempts']==2
    with router._transaction() as state:
        e=state['tasks'][task['task_id']]
        assert len(e['failures'])==3 and e['attempt_extension']==original
    with pytest.raises(RouteBlocked,match='budget exhausted'):router.prepare(task)
    with pytest.raises(RouteBlocked):grant(router,task)


def test_duplicate_and_nonexhausted_grants_rejected(router):
    task=record(router);fail(router,task)
    with pytest.raises(RouteBlocked):grant(router,task)
    task['failure']={'attempts':1,'evidence':['new'],'new_evidence':True,'ambiguous':False};fail(router,task)
    grant(router,task)
    with pytest.raises(RouteBlocked):grant(router,task)


@pytest.mark.parametrize('change',[{'explicit_consent':False},{'additional_attempts':2},
    {'task_id':'other'},{'prior_invocation_digest':'x'},{'extra':True}])
def test_authorization_requires_exact_bounded_consent(router,change):
    task=exhausted(router);path=authorization(router,task);a=json.loads(path.read_text());a.update(change);path.write_text(json.dumps(a))
    with pytest.raises(RouteBlocked):router.grant_attempt_extension(task['task_id'],path)


@pytest.mark.parametrize('field,value',[('owner','systems'),('objective','Changed scope'),('worktree','other')])
def test_task_substitution_rejected(router,field,value):
    task=exhausted(router);grant(router,task)
    changed=copy.deepcopy(task);changed[field]=str(router.root/'.worktrees/other') if field=='worktree' else value
    with pytest.raises(RouteBlocked):router.prepare(changed)


def test_config_and_artifact_changes_reject_invocation(router):
    task=exhausted(router);g=grant(router,task);router.prepare(task)
    path=router.root/'runs/consent.json';path.write_text(path.read_text()+' ')
    with pytest.raises(RouteBlocked):router.record_invocation(task['task_id'],'/root/third')
    path.write_text(json.dumps(g['authorization']))
    router.config=copy.deepcopy(router.config);router.config['policy_version']+='changed'
    with pytest.raises(RouteBlocked):router.prepare(task)


@pytest.mark.parametrize('source',['manual','cache','live'])
def test_all_route_sources_check_grant_before_source(router,monkeypatch,source):
    task=exhausted(router);grant(router,task)
    (router.root/'runs/consent.json').write_text('{}')
    from crypto_predictor.routing_provider import FastinoProvider,DecisionCache
    def forbidden(*a,**kw):raise AssertionError('Invalid grant must block before cache/provider')
    monkeypatch.setattr(FastinoProvider,'recommend',forbidden);monkeypatch.setattr(DecisionCache,'get',forbidden)
    monkeypatch.setenv('FASTINO_API_KEY','fixture-key-unique-893478')
    with pytest.raises(RouteBlocked):router.prepare(task,manual=Decision('advanced','model','single','retry_new_evidence','test') if source=='manual' else None,authorize_live=source=='live')


def test_unsigned_state_tamper_fails(router):
    task=exhausted(router);grant(router,task)
    p=router.state_dir/'state.json';e=json.loads(p.read_text());e['payload']['tasks'][task['task_id']]['attempt_extension']['additional_attempts']=2;p.write_text(json.dumps(e))
    with pytest.raises(RouteBlocked,match='integrity'):router.prepare(task)


def test_failure_history_and_malformed_signed_grant_fail_closed(router):
    task=exhausted(router);grant(router,task)
    with router._transaction() as state:state['tasks'][task['task_id']]['failures'][0]['evidence']='replaced'
    with pytest.raises(RouteBlocked):router.prepare(task)


def test_cache_key_changes_with_grant_and_retry_requires_new_evidence(router):
    task=exhausted(router);g=grant(router,task)
    task['failure']['new_evidence']=False
    with pytest.raises(RouteBlocked):router.prepare(task,manual=Decision('advanced','model','single','retry_new_evidence','test'))
    task['failure']['new_evidence']=True
    route=router.prepare(task)
    assert route['task_key']
    assert route['approved_route']['minimum_qa_tier']=='economical'


@pytest.mark.parametrize('mutation',['unknown_field','boolean_allowance','missing_identity'])
def test_malformed_trusted_grant_still_rejected(router,mutation):
    task=exhausted(router);grant(router,task)
    with router._transaction() as state:
        g=state['tasks'][task['task_id']]['attempt_extension']
        if mutation=='unknown_field':g['extra']=True
        elif mutation=='boolean_allowance':g['additional_attempts']=True
        else:g['prior_invocation']['actual_model']=None
    with pytest.raises(RouteBlocked):router.prepare(task)


def test_same_authorization_cannot_grant_different_task(router):
    task=exhausted(router);path=authorization(router,task)
    other=copy.deepcopy(task);other['task_id']='other'
    with router._transaction() as state:
        state['tasks']['other']=copy.deepcopy(state['tasks'][task['task_id']])
        state['tasks']['other']['task']['task_id']='other'
    with pytest.raises(RouteBlocked):router.grant_attempt_extension('other',path)


def test_allowance_is_in_versioned_cache_material(router):
    from crypto_predictor.routing_contracts import normalized_task
    task=exhausted(router);grant(router,task)
    result=router.prepare(task)
    with router._transaction() as state:
        t=router._task(task,state);e=state['tasks'][task['task_id']]
        material=normalized_task(t,router.config['policy_version'],router.config['model_map_version'])
        prior=e['approved_route']
        material['prior_execution']={k:prior.get(k) for k in ('effective_execution_tier','model')}
        assert result['task_key']!=fingerprint(material)
        material['attempt_allowance_v1']={'limit':3,'grant':fingerprint(e['attempt_extension'])}
        assert result['task_key']==fingerprint(material)
