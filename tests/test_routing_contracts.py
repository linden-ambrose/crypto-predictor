"""Independent adversarial contract checks; no network or GPU calls."""
import copy
import pytest
from crypto_predictor.routing_contracts import (Task, Decision, ContractError,
    normalized_task, fingerprint, redact)


def task_record(**changes):
    record = dict(task_id='docs-fix', task_type='documentation', objective='Fix spelling',
        acceptance=['Spelling fixed'], components=['docs/example.md'], owner='model',
        worktree='.worktrees/model', risk='low', hazards=[], complexity='simple',
        testability='mechanical')
    record.update(changes)
    return record


def decision_record(**changes):
    record = dict(model='economical', specialist='model', execution='single', escalation='none')
    record.update(changes)
    return record


@pytest.mark.parametrize('field,value', [('risk','ultralow'), ('owner','overseer'),
    ('complexity','unknown'), ('testability','easy'), ('gpu',1), ('hazards',['arbitrary']),
    ('hazards',['credentials','credentials']), ('acceptance',[]), ('task_id','../oops')])
def test_task_rejects_invalid_fields(field, value):
    with pytest.raises(ContractError):
        Task.parse(task_record(**{field:value}))


@pytest.mark.parametrize('path', ['/tmp/pwn', '../escape.py', 'a/../escape.py',
    './a.py', 'data/raw.json', 'weights/model.bin', 'runs/result.json', '.git/config',
    '.env', '.venv/bin/python', 'a/*.py'])
def test_protected_noncanonical_paths_rejected(path):
    with pytest.raises(ContractError): Task.parse(task_record(components=[path]))


def test_unknown_fields_rejected():
    with pytest.raises(ContractError): Task.parse(task_record(command='touch /tmp/pwn'))
    with pytest.raises(ContractError): Decision.parse(decision_record(command='touch /tmp/pwn'))


@pytest.mark.parametrize('changes', [dict(owner='qa'), dict(review_of='another')])
def test_qa_requires_separate_linked_role(changes):
    with pytest.raises(ContractError): Task.parse(task_record(**changes))


@pytest.mark.parametrize('changes', [dict(model='gpt-6-astra'), dict(specialist='shell'),
    dict(execution='execute'), dict(escalation='retry'),
    dict(confidence=dict(model=float('nan'),specialist=1,execution=1,escalation=1)),
    dict(confidence=dict(model=True,specialist=1,execution=1,escalation=1))])
def test_decision_schema_rejects_untrusted_instructions(changes):
    with pytest.raises(ContractError): Decision.parse(decision_record(**changes))


def test_cache_fingerprint_captures_material_failure_and_policy_context():
    task=Task.parse(task_record())
    base=fingerprint(normalized_task(task,'1','1'))
    for changes in [dict(risk='critical'),dict(hazards=['gradient_path']),
        dict(failure=dict(attempts=1,evidence=['fresh evidence'],new_evidence=True,ambiguous=False)),
        dict(dependencies=['ready']),dict(acceptance=['Other acceptance'])]:
        assert fingerprint(normalized_task(Task.parse(task_record(**changes)),'1','1')) != base
    assert fingerprint(normalized_task(task,'2','1')) != base
    assert fingerprint(normalized_task(task,'1','2')) != base
    assert fingerprint(normalized_task(Task.parse(task_record(task_id='another',worktree='another')),'1','1')) == base


def test_secrets_never_appear_in_diagnostics(monkeypatch):
    secret='unique-test-provider-value'
    monkeypatch.setenv('FASTINO_API_KEY',secret)
    for text in [secret, 'Bearer '+secret, 'api_key='+secret, 'password=abc']:
        with pytest.raises(ContractError) as exc: Task.parse(task_record(objective=text))
        assert secret not in str(exc.value)
        assert secret not in redact(text)
    assert 'abc' not in redact('password=abc')


def test_commandlike_text_remains_plain_data(tmp_path):
    marker=tmp_path/'must-not-exist'
    t=Task.parse(task_record(objective=f'touch {marker}; $(touch {marker})'))
    d=Decision.parse(decision_record(reason=f'touch {marker}'))
    assert str(marker) in t.objective and str(marker) in d.reason
    assert not marker.exists()


@pytest.mark.parametrize('failure',[
    dict(attempts=True,evidence=[],new_evidence=False,ambiguous=False),
    dict(attempts=-1,evidence=[],new_evidence=False,ambiguous=False),
    dict(attempts=21,evidence=[],new_evidence=False,ambiguous=False),
    dict(attempts=1,evidence=[],new_evidence=1,ambiguous=False),
    dict(attempts=1,evidence=['x'*241],new_evidence=False,ambiguous=False)])
def test_failure_records_strictly_bounded(failure):
    with pytest.raises(ContractError):Task.parse(task_record(failure=failure))


def test_roundtrip_preserves_task_constraints():
    original=Task.parse(task_record(hazards=['temporal_leakage'],risk='critical',
        failure=dict(attempts=1,evidence=['first failure'],new_evidence=True,ambiguous=False)))
    assert Task.parse(original.to_dict())==original
