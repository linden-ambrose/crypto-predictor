"""Inventory integration with real runtime-version evidence and no child client."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path

import pytest

from crypto_predictor import runtime_capabilities, task_router
from crypto_predictor.routing_contracts import RouteBlocked


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    now = datetime(2026, 10, 12, 12, tzinfo=timezone.utc)
    session_id = '11111111-1111-1111-1111-111111111111'
    home = tmp_path / 'home'
    sessions = home / '.codex/sessions'
    selected = sessions / '2026/10/12' / f'rollout-selected-{session_id}.jsonl'
    selected.parent.mkdir(parents=True)
    selected.write_text(json.dumps({
        'type': 'session_meta',
        'payload': {'id': session_id, 'cli_version': '0.162.1'},
    }) + '\n')
    os.utime(selected, (now.timestamp(), now.timestamp()))
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: home))
    monkeypatch.setenv('CODEX_THREAD_ID', session_id)
    monkeypatch.setenv('CODEX_SESSION_ID', '22222222-2222-2222-2222-222222222222')

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    now = Clock.fromtimestamp(now.timestamp(), timezone.utc)
    monkeypatch.setattr(runtime_capabilities, 'datetime', Clock)
    monkeypatch.setattr(task_router.time, 'time', lambda: now.timestamp())

    def forbidden(*args, **kwargs):
        pytest.fail('Inventory attempted a subprocess instead of runtime evidence')

    for name in ('check_output', 'run', 'Popen'):
        monkeypatch.setattr(task_router.subprocess, name, forbidden)
    cache = home / '.codex/models_cache.json'
    cache_data = {
        'client_version': '0.162.1', 'fetched_at': now.isoformat(),
        'models': [
            {'slug': 'gpt-6-astra', 'visibility': 'list',
             'supported_reasoning_levels': [{'effort': 'high'}]},
            {'slug': 'hidden-model', 'visibility': 'hide',
             'supported_reasoning_levels': [{'effort': 'low'}]},
        ],
    }
    cache.write_text(json.dumps(cache_data))
    runtime = sessions / 'observed.jsonl'
    rows = [
        {'type': 'session_meta', 'payload': {
            'id': 'observed-session', 'agent_path': '/root/qa', 'cli_version': '0.162.1'}},
        {'type': 'turn_context', 'timestamp': now.isoformat(),
         'payload': {'model': 'gpt-6-astra', 'effort': 'high'}},
    ]
    runtime.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    proof = {
        'cli_version': '0.162.1', 'observed_at': now.isoformat(),
        'metadata_file': str(runtime), 'canonical_task': '/root/qa',
        'session_id': 'observed-session', 'model': 'gpt-6-astra', 'effort': 'high',
    }
    observed = tmp_path / 'observed.json'
    observed.write_text(json.dumps({'client_version': '0.162.1', 'proofs': [proof]}))
    return dict(cache=cache, cache_data=cache_data, selected=selected,
                observed=observed, proof=proof, runtime=runtime, rows=rows, now=now)


@pytest.mark.parametrize('explicit', [False, True])
def test_matching_runtime_client_cache_without_subprocess(evidence, explicit):
    kwargs = {'path': evidence['cache']} if explicit else {}
    assert task_router.inventory(**kwargs) == {'gpt-6-astra': ['high']}


@pytest.mark.parametrize('mutation', ['wrong-client', 'stale', 'future', 'malformed'])
def test_explicit_invalid_cache_is_visible_and_blocks(evidence, mutation):
    data = evidence['cache_data']
    if mutation == 'malformed':
        evidence['cache'].write_text('{broken')
    else:
        if mutation == 'wrong-client':
            data['client_version'] = '0.151.0'
        else:
            data['fetched_at'] = ('2000-01-01T00:00:00+00:00' if mutation == 'stale'
                                  else '2099-01-01T00:00:00+00:00')
        evidence['cache'].write_text(json.dumps(data))
    with pytest.raises(RouteBlocked, match='Account model inventory unavailable'):
        task_router.inventory(path=evidence['cache'], observed_path=evidence['observed'])


@pytest.mark.parametrize('mutation, message', [
    ('missing', 'missing or ambiguous'),
    ('malformed', 'unavailable or malformed'),
    ('wrong-version', 'Invalid runtime client version'),
    ('wrong-id', 'session ID mismatch'),
    ('stale', 'stale or future dated'),
    ('invalid-thread', 'Invalid current runtime session ID'),
])
def test_selected_runtime_failure_is_visible_despite_valid_cache(evidence, monkeypatch, mutation, message):
    selected = evidence['selected']
    if mutation == 'missing':
        selected.unlink()
    elif mutation == 'malformed':
        selected.write_text('{broken')
    elif mutation == 'stale':
        stamp = evidence['now'].timestamp() - 86401
        os.utime(selected, (stamp, stamp))
    elif mutation == 'invalid-thread':
        monkeypatch.setenv('CODEX_THREAD_ID', 'invalid-thread')
    else:
        data = json.loads(selected.read_text())
        data['payload']['cli_version' if mutation == 'wrong-version' else 'id'] = 'invalid'
        selected.write_text(json.dumps(data) + '\n')
    if mutation not in ('missing', 'stale', 'invalid-thread'):
        stamp = evidence['now'].timestamp()
        os.utime(selected, (stamp, stamp))
    with pytest.raises(RouteBlocked, match=message):
        task_router.inventory(observed_path=evidence['observed'])


def _use_observed(evidence):
    evidence['cache'].write_text('{broken')


def test_invalid_default_cache_uses_rechecked_observed_pair(evidence):
    _use_observed(evidence)
    assert task_router.inventory(observed_path=evidence['observed']) == {'gpt-6-astra': ['high']}


@pytest.mark.parametrize('field, value', [
    ('model', 'gpt-6-luna'), ('effort', 'low'), ('cli_version', '0.151.0'),
    ('session_id', 'forged-session'), ('canonical_task', '/root/other'),
    ('observed_at', '2000-01-01T00:00:00+00:00'),
    ('observed_at', '2099-01-01T00:00:00+00:00'),
    ('observed_at', '2026-10-12T11:59:59+00:00'),
])
def test_observed_proof_mismatch_blocks(evidence, field, value):
    _use_observed(evidence)
    evidence['proof'][field] = value
    evidence['observed'].write_text(json.dumps({
        'client_version': '0.162.1', 'proofs': [evidence['proof']]}))
    with pytest.raises(RouteBlocked):
        task_router.inventory(observed_path=evidence['observed'])


@pytest.mark.parametrize('row, field, value', [
    (0, 'cli_version', '0.151.0'), (0, 'id', 'different-session'),
    (0, 'agent_path', '/root/other'), (1, 'model', 'gpt-6-luna'), (1, 'effort', 'low'),
    (1, 'timestamp', '2026-10-12T11:59:59+00:00'),
])
def test_observed_metadata_is_rechecked_after_proof_capture(evidence, row, field, value):
    _use_observed(evidence)
    assert task_router.inventory(observed_path=evidence['observed']) == {'gpt-6-astra': ['high']}
    target = evidence['rows'][row]
    if field == 'timestamp':
        target[field] = value
    else:
        target['payload'][field] = value
    evidence['runtime'].write_text(''.join(json.dumps(item) + '\n' for item in evidence['rows']))
    with pytest.raises(RouteBlocked):
        task_router.inventory(observed_path=evidence['observed'])
