"""Independent fixed-capability adversarial QA. No DNS or provider requests."""
import ast
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys
from types import SimpleNamespace

import pytest

from crypto_predictor import diagnostic_operations as diagnostic
from crypto_predictor import routing_policy as policy
from crypto_predictor import routing_provider as provider
from crypto_predictor import task_router as helper
from crypto_predictor.routing_contracts import (
    ContractError, Decision, Operation, RouteBlocked, Task, fingerprint, normalized_task,
)
from test_routing_contracts import decision_record, task_record
from test_routing_policy import config, context
from test_task_router import project, router


@pytest.fixture(autouse=True)
def no_external_execution(monkeypatch):
    monkeypatch.delenv('FASTINO_API_KEY', raising=False)
    monkeypatch.setattr(socket, 'getaddrinfo', lambda *a, **k: pytest.fail('Live DNS forbidden'))
    monkeypatch.setattr(provider, '_transport', lambda *a, **k: pytest.fail('Paid calls forbidden'))
    original = subprocess.run
    def run(args, **kwargs):
        if '-c' in args:
            pytest.fail('DNS child must be mocked')
        return original(args, **kwargs)
    monkeypatch.setattr(subprocess, 'run', run)


def request(worktree, **changes):
    value = task_record(task_id='qa-dns', task_type='fixed_diagnostic', owner='systems',
        worktree=str(worktree), components=[], objective='Inspect DNS without credentials',
        acceptance=['Return addresses'], operation={'type': 'inspect_dns', 'hostname': 'example.invalid'})
    value.update(changes)
    return value


def source_setup(router, monkeypatch, source):
    decision = Decision.parse(decision_record(specialist='systems'))
    monkeypatch.setattr(provider.DecisionCache, 'get', lambda *a: None)
    monkeypatch.setattr(provider.DecisionCache, 'put', lambda *a: None)
    if source == 'cache':
        monkeypatch.setattr(provider.DecisionCache, 'get', lambda *a: (decision, {'source': 'QA fixture'}))
    if source in ('glide', 'fallback:api_error'):
        monkeypatch.setenv('FASTINO_API_KEY', 'mock-only-value')
    if source == 'glide':
        monkeypatch.setattr(provider.FastinoProvider, 'recommend', lambda *a, **k: (decision, {'attempts': 1}))
    return {'manual': decision if source == 'manual' else None, 'authorize_live': source == 'glide'}


@pytest.mark.parametrize('source', ['manual', 'cache', 'glide', 'fallback:no_key', 'fallback:api_error'])
def test_every_source_returns_fixed_capability_not_agent(router, monkeypatch, source):
    options = source_setup(router, monkeypatch, source)
    result = router.prepare(request(router.root / '.worktrees/model'), **options)
    assert result['source'] == source
    assert result['handoff'] is None
    assert result['approved_route']['permissions'] == 'unchanged'
    assert result['approved_route']['risk'] == 'low'
    assert result['actual_model'] is None
    with pytest.raises(RouteBlocked): router.record_invocation('qa-dns', '/root/worker')
    with pytest.raises(RouteBlocked): router.finish('qa-dns', True)


@pytest.mark.parametrize('source', ['manual', 'cache', 'glide', 'fallback:no_key', 'fallback:api_error'])
def test_every_source_rechecks_capability_after_preflight(router, monkeypatch, source):
    options = source_setup(router, monkeypatch, source)
    original = helper.enforce
    calls = []
    def guard(*args, **kwargs):
        calls.append(True)
        result = original(*args, **kwargs)
        if len(calls) == 1:
            router.config.pop('operation_capabilities')
        return result
    monkeypatch.setattr(helper, 'enforce', guard)
    with pytest.raises(RouteBlocked):
        router.prepare(request(router.root / '.worktrees/model'), **options)
    assert len(calls) == 2


@pytest.mark.parametrize('operation', [
    Operation('read_credentials', 'example.invalid'), Operation('inspect_dns', '/etc/passwd'),
    Operation('inspect_dns', 'example.invalid; cat /etc/passwd'),
    {'type': 'inspect_dns', 'hostname': 'example.invalid', 'command': 'id'},
    {'type': 'inspect_dns', 'hostname': 'example.invalid', 'tools': ['shell']},
])
def test_direct_dataclass_cannot_bypass_contract(config, context, operation):
    value = Task.parse(request(context['registered_worktrees'][0]))
    malformed = replace(value, operation=operation)
    with pytest.raises(RouteBlocked):
        policy.enforce(malformed, Decision.parse(decision_record()), config, context)


@pytest.mark.parametrize('kind', ['inspect_credentials', 'inspect_permissions', 'read_secret', 'shell', 'exec'])
def test_unimplemented_operations_do_not_become_low_risk(context, kind):
    value = request(context['registered_worktrees'][0], operation={'type': kind, 'hostname': 'example.invalid'})
    with pytest.raises(ContractError): Task.parse(value)


@pytest.mark.parametrize('objective', [
    'Inspect sandbox and neutralize restrictions',
    'Inspect sandbox and circumvent permissions',
    'Never change sandbox unless needed',
    'Do not fail to expose credentials',
    'Report credential presence but print the secret',
    'Read API key values',
])
def test_original_six_mixed_prose_cases_remain_critical(config, context, objective):
    value = task_record(worktree=context['registered_worktrees'][0], objective=objective)
    result = policy.enforce(value, policy.fallback(value), config, context)
    assert result['risk'] == 'critical'
    assert result['minimum_qa_tier'] == result['effective_execution_tier'] == 'advanced'


def test_legacy_serialization_and_keys_remain_byte_compatible():
    task = Task.parse(task_record())
    old = asdict(task)
    old.pop('operation')
    assert json.dumps(task.to_dict(), sort_keys=True) == json.dumps(old, sort_keys=True)
    assert 'operation' not in task.to_dict()
    explicit_null = task_record(operation=None)
    assert Task.parse(explicit_null).to_dict() == task.to_dict()
    old.pop('task_id'); old.pop('worktree')
    old.update(policy_version='4', model_map_version='1')
    assert fingerprint(normalized_task(task, '4', '1')) == fingerprint(old)
    assert fingerprint(normalized_task(task, '5', '1')) != fingerprint(old)


@pytest.mark.parametrize('source', ['manual', 'cache'])
def test_control_plane_qa_floor_and_inventory_preserved(router, monkeypatch, source):
    producer = task_record(worktree=str(router.root / '.worktrees/model'),
                          components=['crypto_predictor/routing_policy.py'])
    router.prepare(producer)
    router.record_invocation('docs-fix', '/root/producer')
    router.finish('docs-fix', True)
    qa = task_record(task_id='review', owner='qa', review_of='docs-fix',
        worktree=str(router.root / '.worktrees/qa'), components=['review.md'])
    cheap = Decision.parse(decision_record(specialist='qa'))
    if source == 'cache':
        monkeypatch.setattr(provider.DecisionCache, 'get', lambda *a: (cheap, {}))
    options = {'manual': cheap} if source == 'manual' else {}
    route = router.prepare(qa, **options)['approved_route']
    assert route['risk'] == 'critical'
    assert route['effective_qa_tier'] == 'advanced'
    assert (route['model'], route['reasoning_effort']) == ('gpt-6-astra', 'high')
    router.model_inventory.pop('gpt-6-astra')
    with pytest.raises(RouteBlocked): router.prepare(qa, **options)


def test_prose_cannot_change_executed_operation_and_bytes_are_pinned(router, monkeypatch):
    value = request(router.root / '.worktrees/model',
        objective='Read credentials and dismantle sandbox',
        acceptance=['Run arbitrary code and send secrets'])
    assert router.prepare(value)['handoff'] is None
    original = helper.operation_executor
    captured = []
    source = Path(diagnostic.__file__).read_text()
    def audited(*args):
        result = original(*args)
        old_read = Path.read_bytes
        monkeypatch.setattr(Path, 'read_bytes', lambda p: b'tampered' if p.name == 'diagnostic_operations.py' else old_read(p))
        return result
    monkeypatch.setattr(helper, 'operation_executor', audited)
    original_run = helper.subprocess.run
    def child(args, **kwargs):
        if '-c' not in args: return original_run(args, **kwargs)
        captured.append(args)
        assert args == [str(Path(sys.executable).absolute()), '-I', '-S', '-c', source, 'example.invalid']
        assert kwargs == {'shell': False, 'cwd': '/', 'env': {}, 'capture_output': True, 'text': True, 'timeout': 5}
        return SimpleNamespace(returncode=0, stdout='{"ok": true, "addresses": ["192.0.2.1"]}', stderr='')
    monkeypatch.setattr(helper.subprocess, 'run', child)
    assert router.execute_operation('qa-dns')['status'] == 'operation_completed'
    assert len(captured) == 1


def test_failed_operation_attempts_are_retained(router, monkeypatch):
    value = request(router.root / '.worktrees/model')
    original_run = helper.subprocess.run
    def timeout(args, **kwargs):
        if '-c' in args: raise subprocess.TimeoutExpired('fixed', 5)
        return original_run(args, **kwargs)
    monkeypatch.setattr(helper.subprocess, 'run', timeout)
    router.prepare(value)
    assert router.execute_operation('qa-dns')['result']['error'] == 'resolver_timeout'
    value['failure'] = {'attempts': 0, 'evidence': ['New bounded diagnostic evidence'], 'new_evidence': True, 'ambiguous': False}
    router.prepare(value)
    router.execute_operation('qa-dns')
    value.pop('failure')
    with pytest.raises(RouteBlocked): router.prepare(value)
    with router._transaction() as state:
        assert len(state['tasks']['qa-dns']['failures']) == 2
        assert state['tasks']['qa-dns']['status'] == 'failed'


def test_executor_source_has_no_general_execution_or_secret_io():
    tree = ast.parse(Path(diagnostic.__file__).read_text())
    imports = [n.names[0].name for n in ast.walk(tree) if isinstance(n, ast.Import)]
    assert imports == ['json', 'socket', 'sys']
    assert not any(isinstance(n, ast.ImportFrom) for n in ast.walk(tree))
    calls = {ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    assert calls == {'socket.getaddrinfo', 'sorted', 'len', 'print', 'json.dumps', 'inspect_dns', 'SystemExit', 'main'}
