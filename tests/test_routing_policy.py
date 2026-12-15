"""Independent tests of local routing floors and assignment safety."""
import copy
from pathlib import Path
import pytest
from crypto_predictor.routing_contracts import Task, Decision, RouteBlocked, HAZARDS
from crypto_predictor.routing_policy import enforce, fallback, load_config
from test_routing_contracts import task_record, decision_record

ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture
def config(): return load_config(ROOT/'config/task_router.json')

@pytest.fixture
def context(tmp_path):
    worktree=tmp_path/'.worktrees/model'
    worktree.mkdir(parents=True)
    return dict(project_root=str(tmp_path),registered_worktrees=[str(worktree)],
        active_assignments=[],completed_tasks=[],available_models=['gpt-6-luna','gpt-6.1-sol','gpt-6-astra'],
        available_model_efforts={m:['low','medium','high','xhigh','max','ultra'] for m in ['gpt-6-luna','gpt-6.1-sol','gpt-6-astra']},
        max_workers=4,gpu_busy=False,gpu_launcher_approved=True)


def route(config,context,task_changes=None,decision_changes=None):
    return enforce(Task.parse(task_record(worktree=context['registered_worktrees'][0],**(task_changes or {}))),
        Decision.parse(decision_record(**(decision_changes or {}))),config,context)


@pytest.mark.parametrize('risk,execution_floor,qa_floor', [
    ('low','economical','economical'),('medium','standard','standard'),
    ('high','standard','standard'),('critical','standard','advanced')])
def test_risk_floors(config,context,risk,execution_floor,qa_floor):
    result=route(config,context,dict(risk=risk))
    tiers=['economical','standard','advanced']
    assert tiers.index(result['effective_execution_tier'])>=tiers.index(execution_floor)
    assert tiers.index(result['minimum_qa_tier'])>=tiers.index(qa_floor)
    assert result['permissions']=='unchanged'


@pytest.mark.parametrize('hazard',HAZARDS)
def test_explicit_hazard_raises_tiny_lowrisk_task(config,context,hazard):
    result=route(config,context,dict(hazards=[hazard]))
    assert result['risk'] in (('medium',) if hazard in ('missingness','provenance') else ('high','critical'))
    assert result['minimum_qa_tier']==('standard' if hazard in ('missingness','provenance') else 'advanced')


@pytest.mark.parametrize('objective',[
    'Change one line in final holdout evaluation', 'Fix a typo in GPU lock handling',
    'Adjust label availability timestamp boundary', 'Repair missing gradients through frozen backbone',
    'Change portfolio accounting fee sign', 'Move API credentials into a config file'])
def test_critical_consequence_cannot_hide_in_small_diff(config,context,objective):
    result=route(config,context,dict(objective=objective))
    assert result['risk'] in ('high','critical')
    assert result['minimum_qa_tier']=='advanced'


def test_manual_qa_cannot_lower_floor(config,context):
    result=route(config,context,dict(owner='qa',review_of='prior-task',risk='critical'),dict(specialist='qa'))
    assert result['effective_qa_tier']=='advanced'
    assert result['model']=='gpt-6-astra'


def test_missing_advanced_model_blocks_critical(config,context):
    context['available_models']=['gpt-6-luna','gpt-6.1-sol']
    with pytest.raises(RouteBlocked):route(config,context,dict(risk='critical'))


def test_unavailable_config_model_blocks(config,context):
    config['models']['gpt-6-astra']['available']=False
    with pytest.raises(RouteBlocked):route(config,context,dict(risk='critical'))


def test_unavailable_effort_blocks(config,context):
    config['models']['gpt-6-astra']['efforts']=['low']
    with pytest.raises((RouteBlocked,ValueError)):route(config,context,dict(risk='critical'))


def test_dependency_blocks(config,context):
    with pytest.raises(RouteBlocked):route(config,context,dict(dependencies=['not-done']))


def add_active(context,task_id,components):
    tree=Path(context['project_root'])/'.worktrees'/task_id
    tree.mkdir()
    context['registered_worktrees'].append(str(tree))
    context['active_assignments'].append(dict(task_id=task_id,owner='data',worktree=str(tree),components=components,gpu=False))


def test_same_file_assignment_blocks(config,context):
    add_active(context,'other',['docs/example.md'])
    with pytest.raises(RouteBlocked):route(config,context)


def test_ancestor_ownership_blocks(config,context):
    add_active(context,'other',['docs'])
    with pytest.raises(RouteBlocked):route(config,context)


def test_unregistered_worktree_blocks(config,context):
    context['registered_worktrees']=[]
    with pytest.raises(RouteBlocked):
        enforce(Task.parse(task_record()),Decision.parse(decision_record()),config,context)


def test_capacity_blocks(config,context):
    for i in range(4):add_active(context,f'other-{i}',[f'test{i}.py'])
    with pytest.raises(RouteBlocked):route(config,context)


def test_non_systems_gpu_blocked(config,context):
    with pytest.raises(RouteBlocked):route(config,context,dict(gpu=True))


def test_busy_gpu_blocked(config,context):
    context['gpu_busy']=True
    with pytest.raises(RouteBlocked):route(config,context,dict(gpu=True,owner='systems'),dict(specialist='systems'))


def test_missing_launcher_approval_blocked(config,context):
    context['gpu_launcher_approved']=False
    with pytest.raises(RouteBlocked):route(config,context,dict(gpu=True,owner='systems'),dict(specialist='systems'))


def test_attempt_budget_stops(config,context):
    with pytest.raises(RouteBlocked):
        route(config,context,dict(failure=dict(attempts=2,evidence=['Failure'],new_evidence=False,ambiguous=False)))


def test_blind_retry_forbidden(config,context):
    with pytest.raises(RouteBlocked):
        route(config,context,dict(failure=dict(attempts=1,evidence=['Failure'],new_evidence=False,ambiguous=False)),dict(escalation='retry_new_evidence'))


def test_subtask_overlap_cannot_parallelize(config,context):
    subs=[dict(task_id='one',owner='data',files=['shared.py'],dependencies=[],gpu=False),
          dict(task_id='two',owner='model',files=['shared.py'],dependencies=[],gpu=False)]
    try:result=route(config,context,dict(subtasks=subs,components=['one.py','two.py','shared.py']),dict(execution='parallel'))
    except RouteBlocked:return
    assert result['execution']!='parallel'


def test_subtask_dependency_cannot_parallelize(config,context):
    subs=[dict(task_id='one',owner='data',files=['one.py'],dependencies=[],gpu=False),
          dict(task_id='two',owner='model',files=['two.py'],dependencies=['one'],gpu=False)]
    try:result=route(config,context,dict(subtasks=subs,components=['one.py','two.py','shared.py']),dict(execution='parallel'))
    except RouteBlocked:return
    assert result['execution']=='sequential'


def test_parallel_budget_counts_proposed_subtasks(config,context):
    for i in range(3):add_active(context,f'active-{i}',[f'active{i}.py'])
    subs=[dict(task_id='one',owner='data',files=['one.py'],dependencies=[],gpu=False),
          dict(task_id='two',owner='model',files=['two.py'],dependencies=[],gpu=False)]
    try:result=route(config,context,dict(subtasks=subs,components=['one.py','two.py','shared.py']),dict(execution='parallel'))
    except RouteBlocked:return
    assert result['execution']!='parallel'


def test_self_qa_blocked(config,context):
    with pytest.raises(RouteBlocked):route(config,context,dict(owner='qa',review_of='docs-fix'),dict(specialist='qa'))


@pytest.mark.parametrize('changes',[dict(complexity='complex'),dict(complexity='ambiguous'),
    dict(failure=dict(attempts=1,evidence=['Incorrect result'],new_evidence=True,ambiguous=False))])
def test_highrisk_hard_cases_require_advanced_qa(config,context,changes):
    decision_changes=dict(escalation='retry_new_evidence') if 'failure' in changes else None
    result=route(config,context,dict(risk='high',**changes),decision_changes)
    assert result['minimum_qa_tier']=='advanced'


def test_suggested_specialist_cannot_change_owner(config,context):
    result=route(config,context,decision_changes=dict(specialist='systems'))
    assert result['specialist']=='model'
    assert result['override_reasons']


def test_direct_dataclass_construction_does_not_bypass_validation(config,context):
    from dataclasses import replace
    task=replace(Task.parse(task_record(worktree=context['registered_worktrees'][0])),risk='invalid')
    with pytest.raises(RouteBlocked):enforce(task,Decision.parse(decision_record()),config,context)
    with pytest.raises(RouteBlocked):
        enforce(Task.parse(task_record(worktree=context['registered_worktrees'][0])),
            Decision('economical','model','single','execute'),config,context)


def test_assignment_symlink_escape_blocked(config,context,tmp_path):
    outside=tmp_path/'outside';outside.mkdir()
    (Path(context['registered_worktrees'][0])/'alias').symlink_to(outside,target_is_directory=True)
    with pytest.raises(RouteBlocked):route(config,context,dict(components=['alias/file.py']))


def test_worktree_symlink_alias_blocked(config,context,tmp_path):
    alias=tmp_path/'.worktrees/alias'
    alias.symlink_to(context['registered_worktrees'][0],target_is_directory=True)
    context['registered_worktrees'].append(str(alias))
    with pytest.raises(RouteBlocked):route(config,context)


def test_same_worktree_two_workers_blocked(config,context):
    context['active_assignments']=[dict(task_id='other',owner='data',worktree=context['registered_worktrees'][0],components=['other.py'],gpu=False)]
    with pytest.raises(RouteBlocked):route(config,context)


def test_active_task_cannot_change_ownership(config,context):
    context['active_assignments']=[dict(task_id='docs-fix',owner='data',worktree=context['registered_worktrees'][0],components=['docs/example.md'],gpu=False)]
    with pytest.raises(RouteBlocked):route(config,context)


def test_parallel_independent_owned_tasks_permitted(config,context):
    subs=[dict(task_id='one',owner='data',files=['one.py'],dependencies=[],gpu=False),
          dict(task_id='two',owner='model',files=['two.py'],dependencies=[],gpu=False)]
    result=route(config,context,dict(subtasks=subs,components=['one.py','two.py']),dict(execution='parallel'))
    assert result['execution']=='parallel'


def test_multiple_gpu_children_sequential(config,context):
    subs=[dict(task_id='one',owner='systems',files=['one.py'],dependencies=[],gpu=True),
          dict(task_id='two',owner='systems',files=['two.py'],dependencies=[],gpu=True)]
    result=route(config,context,dict(subtasks=subs,components=['one.py','two.py']),dict(execution='parallel'))
    assert result['execution']=='sequential'
    assert result['gpu_lock']==str(Path(context['project_root'])/'.gpu.lock')


def test_same_evidence_zeroattempt_retry_blocks(config,context):
    with pytest.raises(RouteBlocked):route(config,context,decision_changes=dict(escalation='retry_new_evidence'))


def test_account_effort_absent_blocks_even_if_config_allows(config,context):
    context['available_model_efforts']['gpt-6-astra']=['low']
    with pytest.raises(RouteBlocked):route(config,context,dict(risk='critical'))


@pytest.mark.parametrize('component',['crypto_predictor/routing_policy.py',
    'crypto_predictor/task_router.py','crypto_predictor/routing_provider.py','config/task_router.json','AGENTS.md'])
def test_router_authority_changes_receive_consequence_floor(config,context,component):
    result=route(config,context,dict(components=[component],objective='Change one conditional'))
    assert result['risk'] in ('high','critical')
    assert result['minimum_qa_tier']=='advanced'
