"""Claude transcript validator with synthetic, redacted fixtures (fake HOME)."""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pytest

from crypto_predictor import claude_runtime as cr
from crypto_predictor.routing_contracts import ContractError, RouteBlocked
from crypto_predictor.routing_policy import load_config

SESSION = '25ad281b-2dda-4199-b3ea-938ea03e1196'
CANARY = 'CANARY-MESSAGE-CONTENT-DO-NOT-LEAK'


def agent_id(n=1):
    return 'a' + f'{n:016x}'


def make_transcript(home, root, session=SESSION, agent=None, model='claude-sonnet-5-5', effort='medium',
                    wire_model=None, version='2.1.310', extra=(), main=True, mode=0o600):
    agent = agent or agent_id()
    sub, mainpath = cr.expected_path(root, session, agent, home)
    sub.parent.mkdir(parents=True, exist_ok=True)
    if main:
        mainpath.write_text('{}\n')
        mainpath.chmod(0o600)
    base = {'sessionId': session, 'agentId': agent, 'isSidechain': True, 'version': version}
    params = {'model': wire_model or model}
    if effort is not None:
        params['output_config'] = {'effort': effort}
    rows = [{**base, 'type': 'api-request', 'params': params},
            {**base, 'type': 'assistant', 'timestamp': datetime.now(timezone.utc).isoformat(),
             'message': {'model': model, 'content': CANARY}}, *extra]
    sub.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    sub.chmod(mode)
    return sub


@pytest.fixture
def env(tmp_path):
    root = tmp_path / 'project'
    root.mkdir()
    home = tmp_path / 'home'
    home.mkdir()
    return root, home


def actor(n=1):
    return cr.actor_id(SESSION, agent_id(n))


def test_observe_returns_metadata_only(env):
    root, home = env
    path = make_transcript(home, root)
    obs = cr.observe(root, actor(), home=home)
    assert obs['actual_model'] == 'claude-sonnet-5-5' and obs['actual_reasoning_effort'] == 'medium'
    assert obs['effort_provenance'] == 'client_request_params'
    assert obs['model_provenance'] == 'api_response_message_model'
    assert obs['client'] == 'claude_code' and obs['runtime_client_version'] == '2.1.310'
    assert obs['runtime_evidence_path'] == str(path) and len(obs['runtime_evidence_sha256']) == 64
    assert CANARY not in json.dumps(obs)


def test_unobserved_effort_stays_none(env):
    root, home = env
    make_transcript(home, root, effort=None)
    obs = cr.observe(root, actor(), home=home)
    assert obs['actual_reasoning_effort'] is None and obs['effort_provenance'] == 'unobserved'


def test_actor_forms_are_strict():
    assert cr.parse_actor(actor()) == (SESSION, agent_id())
    for bad in ('/root/worker', f'claude-code:{SESSION}/agent-xyz', f'claude-code:{SESSION}/agent-{agent_id()}/x',
                f'claude-code:nope/agent-{agent_id()}', f'claude-code:{SESSION}/agent-A{agent_id()[1:].upper()}'):
        with pytest.raises(RouteBlocked):
            cr.parse_actor(bad)


def test_symlinked_transcript_rejected(env):
    root, home = env
    real = make_transcript(home, root, agent=agent_id(2))
    sub, _ = cr.expected_path(root, SESSION, agent_id(1), home)
    sub.symlink_to(real)
    with pytest.raises(RouteBlocked, match='Symlink'):
        cr.observe(root, actor(1), home=home)


def test_symlinked_directory_component_rejected(env):
    root, home = env
    make_transcript(home, root)
    sub, _ = cr.expected_path(root, SESSION, agent_id(), home)
    moved = sub.parent.parent.with_name('moved')
    sub.parent.parent.rename(moved)
    sub.parent.parent.symlink_to(moved)
    with pytest.raises(RouteBlocked, match='Symlink'):
        cr.observe(root, actor(), home=home)


def test_wrong_owner_rejected(env):
    root, home = env
    make_transcript(home, root)
    with pytest.raises(RouteBlocked, match='owner'):
        cr.observe(root, actor(), home=home, uid=os.getuid() + 1)


@pytest.mark.parametrize('mode', [0o660, 0o606, 0o666])
def test_writable_by_others_rejected(env, mode):
    root, home = env
    make_transcript(home, root, mode=mode)
    with pytest.raises(RouteBlocked, match='writable'):
        cr.observe(root, actor(), home=home)


def test_oversize_rejected(env, monkeypatch):
    root, home = env
    make_transcript(home, root)
    monkeypatch.setattr(cr, 'MAX_BYTES', 10)
    with pytest.raises(RouteBlocked, match='size'):
        cr.observe(root, actor(), home=home)


def test_stale_and_future_mtime_rejected(env):
    root, home = env
    path = make_transcript(home, root)
    now = path.stat().st_mtime
    with pytest.raises(RouteBlocked, match='stale'):
        cr.observe(root, actor(), home=home, now=now + cr.MAX_AGE + 5)
    with pytest.raises(RouteBlocked, match='stale'):
        cr.observe(root, actor(), home=home, now=now - 5)


def test_missing_sibling_session_transcript_rejected(env):
    root, home = env
    make_transcript(home, root, main=False)
    with pytest.raises(RouteBlocked, match='missing'):
        cr.observe(root, actor(), home=home)


def test_missing_transcript_and_no_prefix_widening(env):
    root, home = env
    make_transcript(home, root, agent=agent_id(2))
    with pytest.raises(RouteBlocked):
        cr.observe(root, actor(1), home=home)  # a sibling agent's file is never accepted


@pytest.mark.parametrize('field,value', [('sessionId', '11111111-1111-1111-1111-111111111111'), ('agentId', agent_id(9))])
def test_record_identity_mismatch_rejected(env, field, value):
    root, home = env
    make_transcript(home, root, extra=[{'type': 'user', field: value}])
    with pytest.raises(RouteBlocked, match='mismatch'):
        cr.observe(root, actor(), home=home)


def test_not_sidechain_rejected(env):
    root, home = env
    make_transcript(home, root, extra=[{'type': 'user', 'isSidechain': False}])
    with pytest.raises(RouteBlocked):
        cr.observe(root, actor(), home=home)


def test_ambiguous_model_effort_version_rejected(env):
    root, home = env
    base = {'sessionId': SESSION, 'agentId': agent_id()}
    cases = [
        [{**base, 'type': 'assistant', 'message': {'model': 'claude-opus-5-5'}}],
        [{**base, 'type': 'api-request', 'params': {'model': 'claude-opus-5-5', 'output_config': {'effort': 'medium'}}}],
        [{**base, 'type': 'api-request', 'params': {'model': 'claude-sonnet-5-5', 'output_config': {'effort': 'high'}}}],
        [{**base, 'type': 'api-request', 'params': {'model': 'claude-sonnet-5-5'}}],  # mixed present/absent effort
        [{**base, 'type': 'user', 'version': '2.1.311'}],
    ]
    for extra in cases:
        make_transcript(home, root, extra=extra)
        with pytest.raises(RouteBlocked):
            cr.observe(root, actor(), home=home)


def test_malformed_json_rejected(env):
    root, home = env
    path = make_transcript(home, root)
    with path.open('a') as f:
        f.write('{not json\n')
    with pytest.raises(RouteBlocked, match='malformed'):
        cr.observe(root, actor(), home=home)


def test_detect_client_uses_only_permitted_variables():
    ok = {'CLAUDECODE': '1', 'CLAUDE_CODE_SESSION_ID': SESSION, 'CLAUDE_CODE_MESSAGING_TOKEN': 'x', 'FASTINO_API_KEY': 'y'}
    assert cr.detect_client(ok) == ('claude_code', SESSION)
    assert cr.detect_client({'CODEX_THREAD_ID': 't'}) == ('codex', None)
    assert cr.detect_client({'CODEX_SESSION_ID': 't'}) == ('codex', None)
    for bad in ({}, {'CLAUDECODE': '1'}, {'CLAUDECODE': '1', 'CLAUDE_CODE_SESSION_ID': 'bad'},
                {**ok, 'CODEX_THREAD_ID': 't'}):
        with pytest.raises(RouteBlocked):
            cr.detect_client(bad)


def test_shipped_claude_config_merges_without_overriding_base_policy():
    repo = Path(__file__).resolve().parents[1]
    base = load_config(repo / 'config/task_router.json')
    overlay = cr.load_overlay(repo / 'config/task_router_claude.json')
    merged = cr.merge_config(base, overlay)
    assert merged['model_map_version'] == 'claude-1'
    assert {t: (v['model'], v['reasoning_effort']) for t, v in merged['tiers'].items()} == {
        'economical': ('claude-haiku-5-5', 'low'), 'standard': ('claude-sonnet-5-5', 'medium'),
        'advanced': ('claude-opus-5-5', 'high')}
    assert merged['models']['claude-haiku-5-5']['available'] is False
    assert merged['models']['claude-sonnet-5-5']['available'] and merged['models']['claude-opus-5-5']['available']
    assert not any('fable' in m.lower() for m in merged['models'])
    for key in ('policy_version', 'max_workers', 'max_task_attempts', 'cache_ttl_seconds',
                'provider_timeout_seconds', 'provider_max_attempts', 'operation_capabilities'):
        assert merged[key] == base[key]
    for key in ('policy_version', 'max_workers', 'max_task_attempts'):
        with pytest.raises(ContractError):
            cr.merge_config(base, {**overlay, key: 1})
    with pytest.raises(ContractError):
        cr.merge_config(base, {**overlay, 'client': 'codex'})
    assert base['model_map_version'] == '1'  # base config object untouched


def test_symlinked_claude_dir_or_projects_rejected(env, tmp_path):
    root, home = env
    make_transcript(home, root)
    real = tmp_path / 'real-claude'
    (home / '.claude').rename(real)
    (home / '.claude').symlink_to(real)
    with pytest.raises(RouteBlocked, match='Symlink'):
        cr.observe(root, actor(), home=home)
    (home / '.claude').unlink(); real.rename(home / '.claude')
    projects = home / '.claude/projects'
    moved = home / '.claude/moved'
    projects.rename(moved); projects.symlink_to(moved)
    with pytest.raises(RouteBlocked, match='Symlink'):
        cr.observe(root, actor(), home=home)


def test_open_uses_nofollow_and_fstat_descriptor(env, monkeypatch):
    root, home = env
    make_transcript(home, root)
    flags = []
    real_open = os.open
    monkeypatch.setattr(cr.os, 'open', lambda p, f, *a, **k: (flags.append(f), real_open(p, f, *a, **k))[1])
    cr.observe(root, actor(), home=home)
    assert flags and all(f & os.O_NOFOLLOW for f in flags)


def test_deeply_nested_json_is_routeblocked(env):
    root, home = env
    path = make_transcript(home, root)
    with path.open('a') as f:
        f.write('[' * 100000 + ']' * 100000 + '\n')
    with pytest.raises(RouteBlocked, match='malformed'):
        cr.observe(root, actor(), home=home)


@pytest.mark.parametrize('stamp', ['not-a-time', '2026-10-25T12:00:00', '2026-10-25T12:00:00+02:00', None, 5])
def test_invalid_assistant_timestamp_rejected(env, stamp):
    root, home = env
    base = {'sessionId': SESSION, 'agentId': agent_id(), 'isSidechain': True, 'version': '2.1.310'}
    make_transcript(home, root, extra=[{**base, 'type': 'assistant', 'timestamp': stamp, 'message': {'model': 'claude-sonnet-5-5'}}])
    with pytest.raises(RouteBlocked, match='timestamp'):
        cr.observe(root, actor(), home=home)


def test_observed_at_is_validated_utc_and_fresh(env):
    root, home = env
    path = make_transcript(home, root)
    obs = cr.observe(root, actor(), home=home)
    assert datetime.fromisoformat(obs['runtime_observed_at']).utcoffset().total_seconds() == 0
    # mtime fresh but newest assistant record old: observation is stale
    base = {'sessionId': SESSION, 'agentId': agent_id(), 'isSidechain': True, 'version': '2.1.310'}
    make_transcript(home, root, extra=[])
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    for r in rows:
        if r.get('type') == 'assistant':
            r['timestamp'] = '2020-01-01T00:00:00+00:00'
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    with pytest.raises(RouteBlocked, match='stale'):
        cr.observe(root, actor(), home=home)


def test_bind_session_requires_valid_uuid_or_claude_environment():
    assert cr.bind_session(SESSION) == SESSION
    with pytest.raises(RouteBlocked):
        cr.bind_session('nope')
    assert cr.bind_session(None, {'CLAUDECODE': '1', 'CLAUDE_CODE_SESSION_ID': SESSION}) == SESSION
    with pytest.raises(RouteBlocked):
        cr.bind_session(None, {'CODEX_THREAD_ID': 't'})
    with pytest.raises(RouteBlocked):
        cr.bind_session(None, {})


def _now():
    return datetime.now(timezone.utc).isoformat()


def test_synthetic_api_error_turn_is_excluded_and_counted(env):
    root, home = env
    base = {'sessionId': SESSION, 'agentId': agent_id(), 'isSidechain': True}
    error = {**base, 'type': 'assistant', 'timestamp': _now(), 'isApiErrorMessage': True,
             'message': {'model': '<synthetic>', 'content': CANARY}}
    make_transcript(home, root, extra=[error])
    obs = cr.observe(root, actor(), home=home)
    assert obs['actual_model'] == 'claude-sonnet-5-5' and obs['api_error_records'] == 1
    assert CANARY not in json.dumps(obs)


@pytest.mark.parametrize('model,flag', [('<synthetic>', None), ('<synthetic>', False), ('claude-opus-5-5', True)])
def test_only_flagged_synthetic_errors_are_excluded(env, model, flag):
    root, home = env
    record = {'sessionId': SESSION, 'agentId': agent_id(), 'type': 'assistant', 'timestamp': _now(),
              'message': {'model': model}}
    if flag is not None:
        record['isApiErrorMessage'] = flag
    make_transcript(home, root, extra=[record])
    with pytest.raises(RouteBlocked):
        cr.observe(root, actor(), home=home)


def test_only_api_error_turns_give_no_model_evidence(env):
    root, home = env
    sub = make_transcript(home, root)
    rows = [json.loads(line) for line in sub.read_text().splitlines()]
    rows[1].update(isApiErrorMessage=True, message={'model': '<synthetic>'})
    sub.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    with pytest.raises(RouteBlocked):
        cr.observe(root, actor(), home=home)
