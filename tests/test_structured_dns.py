"""Fixed-operation checks use mocked resolvers only; no live DNS or provider calls."""
import copy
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
from crypto_predictor import task_router as helper
from crypto_predictor.routing_contracts import ContractError, Task, Decision, RouteBlocked
from crypto_predictor.routing_policy import enforce, fallback
from test_routing_contracts import task_record, decision_record
from test_routing_policy import config, context
from test_task_router import project, router


@pytest.fixture(autouse=True)
def no_live_network(monkeypatch):
    monkeypatch.setattr(socket, 'getaddrinfo', lambda *a, **k: pytest.fail('Unmocked DNS forbidden'))
    monkeypatch.delenv('FASTINO_API_KEY', raising=False)


def enable(config):
    digest = hashlib.sha256(Path(diagnostic.__file__).read_bytes()).hexdigest()
    config['operation_capabilities'] = {'inspect_dns': {'sha256': digest}}
    return config


def dns_task(worktree, **changes):
    return task_record(task_id='dns-check', owner='systems', components=[], worktree=worktree,
                       objective='Inspect DNS without credentials or authorization changes',
                       operation={'type': 'inspect_dns', 'hostname': 'example.invalid'}, **changes)


def admit(config, context, **changes):
    task = Task.parse(dns_task(context['registered_worktrees'][0], **changes))
    return enforce(task, fallback(task), enable(config), context)


def test_operation_has_economical_execution_and_separate_qa_floor(config, context):
    route = admit(config, context)
    assert route['risk'] == 'low' and route['hazards'] == []
    assert route['effective_execution_tier'] == route['minimum_qa_tier'] == 'economical'
    assert route['effective_qa_tier'] is None


def test_text_only_prose_retains_conservative_policy(config, context):
    data = dns_task(context['registered_worktrees'][0]); data.pop('operation')
    route = enforce(data, fallback(data), config, context)
    assert route['risk'] == 'critical' and route['minimum_qa_tier'] == 'advanced'


@pytest.mark.parametrize('changes', [dict(risk='critical'), dict(hazards=['credentials']),
                                   dict(hazards=['authorization'])])
def test_declarations_cannot_be_lowered(config, context, changes):
    route = admit(config, context, **changes)
    assert route['risk'] == 'critical' and route['minimum_qa_tier'] == 'advanced'


def test_complexity_retained_separately_from_qa(config, context):
    route = admit(config, context, complexity='complex')
    assert route['effective_execution_tier'] == 'advanced'
    assert route['minimum_qa_tier'] == 'economical'


@pytest.mark.parametrize('change', [dict(owner='model'), dict(components=['report.md']), dict(gpu=True),
    dict(subtasks=[dict(task_id='child', owner='systems', files=[], dependencies=[], gpu=False)]),
    dict(owner='qa', review_of='producer')])
def test_mixed_operation_metadata_blocks(config, context, change):
    data = dns_task(context['registered_worktrees'][0]); data.update(change)
    with pytest.raises((ContractError, RouteBlocked)):
        enforce(data, Decision.parse(decision_record()), enable(config), context)


@pytest.mark.parametrize('operation', [dict(type='read_credentials', hostname='example.invalid'),
    dict(type='inspect_dns', hostname='example.invalid', code='print(1)'),
    dict(type='inspect_dns', hostname='example.invalid', tools=['shell']),
    dict(type='inspect_dns', hostname='example.invalid', actions=['write']),
    dict(type='inspect_dns'), ['inspect_dns'], 'inspect_dns'])
def test_unsupported_operation_schema_rejected(context, operation):
    data = dns_task(context['registered_worktrees'][0]); data['operation'] = operation
    with pytest.raises(ContractError): Task.parse(data)


@pytest.mark.parametrize('host', ['127.0.0.1', '::1', 'https://example.invalid', '/tmp/a',
    '../example.invalid', 'example.invalid;id', '-example.invalid', 'example..invalid',
    'example.invalid\n', 'example.invalid.', 'a' * 64 + '.invalid', '*.example.invalid'])
def test_host_is_data_not_code(context, host):
    data = dns_task(context['registered_worktrees'][0]); data['operation']['hostname'] = host
    with pytest.raises(ContractError): Task.parse(data)


@pytest.mark.parametrize('capability', [None, {}, {'inspect_dns': {'sha256': '0' * 64}}])
def test_absent_or_wrong_digest_blocks(config, context, capability):
    config.pop('operation_capabilities', None)
    if capability is not None: config['operation_capabilities'] = capability
    task = dns_task(context['registered_worktrees'][0])
    with pytest.raises(RouteBlocked): enforce(task, fallback(task), config, context)


@pytest.mark.parametrize('capability', [{'inspect_dns': {'sha256': 'abc'}},
    {'read_credentials': {'sha256': '0' * 64}}, {'inspect_dns': {'sha256': '0' * 64, 'tools': []}}])
def test_capability_configuration_exact(config, capability):
    config['operation_capabilities'] = capability
    with pytest.raises(ContractError): policy.validate_config(config)


def test_model_availability_still_blocks(config, context):
    context['available_models'] = []
    with pytest.raises(RouteBlocked): admit(config, context)


def prepared(router):
    enable(router.config)
    return router.prepare(dns_task(str(router.root / '.worktrees/model')))


def test_operation_has_no_agent_handoff_or_invocation(router):
    record = prepared(router)
    assert record['handoff'] is None
    assert record['operation_execution'] == {'command': 'execute-operation', 'task_id': 'dns-check'}
    with pytest.raises(RouteBlocked): router.record_invocation('dns-check', '/root/worker')
    with pytest.raises(RouteBlocked): router.finish('dns-check', True)


def fake_child(**changes):
    data = dict(returncode=0, stdout=json.dumps({'ok': True, 'addresses': ['192.0.2.1']}), stderr='')
    data.update(changes)
    return SimpleNamespace(**data)


def patch_child(monkeypatch, action):
    original = helper.subprocess.run
    def run(args, **kwargs):
        if '-c' in args:
            return action(args, **kwargs)
        return original(args, **kwargs)
    monkeypatch.setattr(helper.subprocess, 'run', run)


def test_execution_only_uses_signed_host_and_audited_bytes(router, monkeypatch):
    prepared(router)
    expected = Path(diagnostic.__file__).read_text()
    calls = []
    def child(args, **kwargs):
        calls.append(args)
        assert args == [str(Path(sys.executable).absolute()), '-I', '-S', '-c', expected, 'example.invalid']
        assert kwargs == dict(shell=False, cwd='/', env={}, capture_output=True, text=True, timeout=5)
        return fake_child()
    patch_child(monkeypatch, child)
    result = router.execute_operation('dns-check')
    assert result['result']['ok'] and result['status'] == 'operation_completed'
    assert result['independently_approved'] is False
    assert router.status('dns-check')['invocation'] is None
    with pytest.raises(RouteBlocked): router.execute_operation('dns-check')
    assert len(calls) == 1


@pytest.mark.parametrize('mutation', ['digest', 'version', 'config', 'inventory', 'state'])
def test_execution_rechecks_current_guards(router, monkeypatch, mutation):
    prepared(router)
    patch_child(monkeypatch, lambda *a, **k: pytest.fail('Blocked operation executed'))
    if mutation == 'digest': router.config['operation_capabilities']['inspect_dns']['sha256'] = '0' * 64
    if mutation == 'version': router.config['policy_version'] += '-changed'
    if mutation == 'config': router.config['cache_ttl_seconds'] += 1
    if mutation == 'inventory': router.model_inventory = {}
    if mutation == 'state':
        path = router.state_dir / 'state.json'; data = json.loads(path.read_text())
        data['payload']['tasks']['dns-check']['task']['operation']['hostname'] = 'changed.invalid'
        path.write_text(json.dumps(data))
    with pytest.raises(RouteBlocked): router.execute_operation('dns-check')


def test_executor_edit_blocks_even_when_config_unchanged(router, monkeypatch):
    prepared(router)
    original = Path.read_bytes
    monkeypatch.setattr(Path, 'read_bytes', lambda path: b'changed' if path.name == 'diagnostic_operations.py' else original(path))
    patch_child(monkeypatch, lambda *a, **k: pytest.fail('Changed executor executed'))
    with pytest.raises(RouteBlocked): router.execute_operation('dns-check')


def test_hashed_source_stays_bound_across_file_change(router, monkeypatch):
    prepared(router)
    source = Path(diagnostic.__file__).read_text()
    original = policy.operation_executor
    monkeypatch.setattr(helper, 'operation_executor', lambda *args: original(*args))
    def child(args, **kwargs):
        # Runtime receives source bytes already validated, never reopens their file.
        assert args[-2] == source and '-c' in args
        return fake_child()
    patch_child(monkeypatch, child)
    assert router.execute_operation('dns-check')['result']['ok']


@pytest.mark.parametrize('error, expected', [(subprocess.TimeoutExpired('fixed', 5), 'resolver_timeout'),
                                           (OSError(13, 'blocked'), 'resolver_launch_failed')])
def test_execution_errors_truthful(router, monkeypatch, error, expected):
    prepared(router)
    def child(*args, **kwargs): raise error
    patch_child(monkeypatch, child)
    result = router.execute_operation('dns-check')
    assert result['result']['error'] == expected and result['status'] == 'failed'


@pytest.mark.parametrize('child', [fake_child(stdout='bad'), fake_child(returncode=1),
    fake_child(stderr='private detail'), fake_child(stdout='x' * 65537),
    fake_child(stdout=json.dumps({'ok': True, 'addresses': ['/tmp/a']})),
    fake_child(stdout=json.dumps({'ok': False, 'error': 'secret', 'errno': None})),
    fake_child(stdout=json.dumps({'ok': True, 'addresses': [], 'extra': 'bad'}))])
def test_bad_child_output_rejected(child):
    assert helper._operation_result(child) == {'ok': False, 'error': 'invalid_resolver_result', 'errno': None}


def test_child_resolver_success(monkeypatch):
    calls = []
    def resolver(*args, **kwargs):
        calls.append((args, kwargs))
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, '', ('192.0.2.1', 0))] * 2
    monkeypatch.setattr(socket, 'getaddrinfo', resolver)
    assert diagnostic.inspect_dns('example.invalid') == {'ok': True, 'addresses': ['192.0.2.1']}
    assert calls == [(('example.invalid', None), {'type': socket.SOCK_STREAM})]


@pytest.mark.parametrize('error, expected', [(socket.gaierror(-2, 'unknown'), 'dns_resolution_failed'),
                                            (OSError(13, 'blocked'), 'resolver_os_error')])
def test_child_resolver_error(monkeypatch, error, expected):
    def resolver(*args, **kwargs): raise error
    monkeypatch.setattr(socket, 'getaddrinfo', resolver)
    assert diagnostic.inspect_dns('example.invalid') == {'ok': False, 'error': expected, 'errno': error.errno}


def test_cli_operation_takes_only_task_id(router, monkeypatch, capsys):
    prepared(router)
    monkeypatch.setattr(helper, 'Router', lambda *a, **k: router)
    monkeypatch.setattr(sys, 'argv', ['task-router', 'execute-operation', '--task-id', 'dns-check'])
    patch_child(monkeypatch, lambda *a, **k: fake_child())
    assert helper.main() == 0
    assert json.loads(capsys.readouterr().out)['result']['ok']


@pytest.mark.parametrize('objective', ['Place live orders', 'Launch GPU training'])
def test_protected_prose_rules_still_block(config, context, objective):
    data = dns_task(context['registered_worktrees'][0]); data['objective'] = objective
    with pytest.raises(RouteBlocked): enforce(data, fallback(data), enable(config), context)


def test_manual_route_cannot_bypass_capability(router):
    router.config.pop('operation_capabilities', None)
    data = dns_task(str(router.root / '.worktrees/model'))
    with pytest.raises(RouteBlocked):
        router.prepare(data, manual=decision_record(specialist='systems'))


def test_cache_recommendation_rechecked_against_digest(router):
    from crypto_predictor.routing_provider import DecisionCache
    record = prepared(router)
    cache = DecisionCache(router.state_dir / 'cache', ttl_seconds=router.config['cache_ttl_seconds'])
    cache.put(record['task_key'], Decision.parse(record['provider_decisions']), {'attempts': 0})
    data = dns_task(str(router.root / '.worktrees/model'))
    assert router.prepare(data)['source'] == 'cache'
    router.config['operation_capabilities']['inspect_dns']['sha256'] = '0' * 64
    with pytest.raises(RouteBlocked): router.prepare(data)


def test_cli_rejects_caller_hostname_or_code(router, monkeypatch):
    monkeypatch.setattr(helper, 'Router', lambda *a, **k: pytest.fail('Unexpected Router construction'))
    monkeypatch.setattr(sys, 'argv', ['task-router', 'execute-operation', '--task-id', 'dns-check', '--hostname', 'other.invalid'])
    with pytest.raises(SystemExit) as error: helper.main()
    assert error.value.code == 2
