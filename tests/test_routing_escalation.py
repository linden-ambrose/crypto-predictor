"""Conditional escalation admission; every transport is mocked, no GPU jobs."""
import json
import pytest

from crypto_predictor.routing_contracts import (Decision, Task, RouteBlocked,
    ESCALATIONS, SCHEMA_VERSION, fingerprint, normalized_task)
from crypto_predictor.routing_policy import fallback
from crypto_predictor.routing_provider import (DecisionCache, FastinoProvider,
    PROVIDER_SCHEMA, CACHE_VERSION, REQUEST_MODEL, ESCALATION_CRITERIA)
from test_routing_contracts import decision_record, task_record
from test_routing_policy import config, context, route
from test_routing_provider import response_body
from test_task_router import project, router, record, failed_once


def test_ready_fallback_is_none_and_versions_invalidate_old_semantics(config,context):
    task=Task.parse(task_record(worktree=context['registered_worktrees'][0]))
    decision=fallback(task)
    assert decision.escalation=='none'
    assert route(config,context)['escalation']=='none'
    assert ESCALATIONS==('none','retry_new_evidence','upgrade_model','clarify','stop')
    assert SCHEMA_VERSION=='2' and CACHE_VERSION=='2' and config['policy_version']=='7'
    assert config['model_map_version']=='1'


def test_request_has_four_questions_and_five_conditional_escalations(monkeypatch):
    monkeypatch.setenv('FASTINO_API_KEY','test-credential')
    calls=[]
    def transport(request,timeout):
        calls.append(request)
        return 200,json.dumps(response_body()).encode(),{}
    decision,_=FastinoProvider(transport=transport).recommend(Task.parse(task_record()),authorized=True)
    assert decision.escalation=='none'
    sent=json.loads(calls[0].data)
    assert sent['model']==REQUEST_MODEL=='fastino/GLiDE'
    assert set(sent['questions'])=={'model','specialist','execution','escalation'}
    escalation=sent['questions']['escalation']
    assert escalation['criteria']==ESCALATION_CRITERIA
    assert set(escalation['criteria'])==set(ESCALATIONS)
    assert 'no prior failure' in escalation['criteria']['none']
    assert 'prior attempt failed' in escalation['criteria']['retry_new_evidence']
    assert 'higher tier and different model' in escalation['criteria']['upgrade_model']


@pytest.mark.parametrize('failure',[
    dict(attempts=1,evidence=[],new_evidence=False,ambiguous=False),
    dict(attempts=0,evidence=['Unresolved failure'],new_evidence=False,ambiguous=False),
    dict(attempts=0,evidence=[],new_evidence=True,ambiguous=False),
    dict(attempts=0,evidence=[],new_evidence=False,ambiguous=True),
    dict(attempts=1,evidence=['Correction evidence'],new_evidence=True,ambiguous=False),
])
def test_none_cannot_hide_unresolved_failure(config,context,failure):
    with pytest.raises(RouteBlocked,match='Unresolved failure'):
        route(config,context,dict(failure=failure),dict(escalation='none'))


@pytest.mark.parametrize('attempts,evidence,new_evidence,admitted',[
    (0,['New observation'],True,False),(1,[],True,False),
    (1,['Old observation'],False,False),(1,['New cause and correction'],True,True),
])
def test_retry_requires_prior_attempt_and_genuinely_new_evidence(config,context,attempts,evidence,new_evidence,admitted):
    failure=dict(attempts=attempts,evidence=evidence,new_evidence=new_evidence,ambiguous=False)
    if admitted:
        assert route(config,context,dict(failure=failure),dict(escalation='retry_new_evidence'))['escalation']=='retry_new_evidence'
    else:
        with pytest.raises(RouteBlocked,match='prior failure'):
            route(config,context,dict(failure=failure),dict(escalation='retry_new_evidence'))


def test_upgrade_is_not_an_action_for_an_unfailed_task(config,context):
    with pytest.raises(RouteBlocked,match='prior failed attempt'):
        route(config,context,decision_changes=dict(escalation='upgrade_model',model='advanced'))


def test_upgrade_still_requires_actual_higher_tier_and_different_model(router):
    value,first=failed_once(router,risk='medium')
    assert first['approved_route']['escalation']=='none'
    with pytest.raises(RouteBlocked,match='higher effective tier'):
        router.prepare(value,manual=decision_record(model='standard',escalation='upgrade_model'))
    upgraded=router.prepare(value,manual=decision_record(model='advanced',escalation='upgrade_model'))
    assert upgraded['approved_route']['effective_execution_tier']=='advanced'
    assert upgraded['approved_route']['model']!=first['approved_route']['model']


def prepare_source(router,monkeypatch,source,escalation):
    decision=Decision.parse(decision_record(escalation=escalation))
    value=record(router)
    if source=='manual':return router.prepare(value,manual=decision)
    if source=='cache':
        task=Task.parse(value)
        key=fingerprint(normalized_task(task,router.config['policy_version'],router.config['model_map_version']))
        DecisionCache(router.state_dir/'cache',ttl_seconds=router.config['cache_ttl_seconds']).put(key,decision,{'source':'manual'})
        return router.prepare(value)
    if source=='glide':
        monkeypatch.setenv('FASTINO_API_KEY','test-credential')
        body=response_body()
        answer=body['answers']['escalation']
        answer['choice']=escalation
        answer['probabilities']={choice:int(choice==escalation) for choice in ESCALATIONS}
        monkeypatch.setattr('crypto_predictor.routing_provider._transport',lambda req,t:(200,json.dumps(body).encode(),{}))
        return router.prepare(value,authorize_live=True)
    monkeypatch.delenv('FASTINO_API_KEY',raising=False)
    return router.prepare(value)


@pytest.mark.parametrize('source',['manual','cache','glide','fallback'])
def test_ready_none_admitted_from_every_recommendation_source(router,monkeypatch,source):
    result=prepare_source(router,monkeypatch,source,'none')
    assert result['approved_route']['escalation']=='none'
    assert result['source']==('fallback:no_key' if source=='fallback' else source)
    assert result['approved_route']['permissions']=='unchanged'


@pytest.mark.parametrize('source',['manual','cache','glide'])
@pytest.mark.parametrize('escalation',['stop','clarify'])
def test_stop_and_clarify_are_never_coerced_to_none(router,monkeypatch,source,escalation):
    with pytest.raises(RouteBlocked,match='requires '+escalation):
        prepare_source(router,monkeypatch,source,escalation)


def test_missing_live_authorization_never_calls_provider(router,monkeypatch):
    monkeypatch.setenv('FASTINO_API_KEY','test-credential')
    monkeypatch.setattr('crypto_predictor.routing_provider._transport',lambda *a:pytest.fail('Unauthorized request'))
    result=router.prepare(record(router))
    assert result['source']=='fallback:live_disabled'
    assert result['provider_metadata']['attempts']==0
    assert result['approved_route']['escalation']=='none'
    assert result['approved_route']['permissions']=='unchanged'


def test_gpu_authorization_block_precedes_provider_call(router,monkeypatch):
    monkeypatch.setenv('FASTINO_API_KEY','test-credential')
    monkeypatch.setattr('crypto_predictor.routing_provider._transport',lambda *a:pytest.fail('Blocked GPU request'))
    with pytest.raises(RouteBlocked,match='GPU requires approval'):
        router.prepare(record(router,owner='systems',gpu=True),authorize_live=True)


def test_unmet_dependency_blocks_none_before_provider_call(router,monkeypatch):
    monkeypatch.setenv('FASTINO_API_KEY','test-credential')
    monkeypatch.setattr('crypto_predictor.routing_provider._transport',lambda *a:pytest.fail('Blocked dependency request'))
    with pytest.raises(RouteBlocked,match='Dependency incomplete'):
        router.prepare(record(router,dependencies=['unapproved-task']),manual=decision_record(escalation='none'),authorize_live=True)


def test_none_does_not_waive_attempt_budget_or_independent_qa(config,context):
    with pytest.raises(RouteBlocked,match='budget exhausted'):
        route(config,context,dict(failure=dict(attempts=2,evidence=['Failure'],new_evidence=True,ambiguous=False)))
    context['available_models']=['gpt-6-luna','gpt-6.1-sol']
    with pytest.raises(RouteBlocked,match='Required model tier unavailable'):
        route(config,context,dict(risk='critical'))


def test_old_policy_key_cache_is_a_miss_not_a_decision_rewrite(router,monkeypatch):
    task=Task.parse(record(router))
    key=fingerprint(normalized_task(task,'6',router.config['model_map_version']))
    old=Decision.parse(decision_record(escalation='stop'))
    cache=DecisionCache(router.state_dir/'cache',ttl_seconds=router.config['cache_ttl_seconds'])
    cache.put(key,old,{'source':'manual'})
    monkeypatch.delenv('FASTINO_API_KEY',raising=False)
    result=router.prepare(record(router))
    assert result['source']=='fallback:no_key' and result['approved_route']['escalation']=='none'
    assert cache.get(key)[0].escalation=='stop'
