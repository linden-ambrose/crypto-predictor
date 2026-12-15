"""Offline version-evidence checks. Never launch a Codex process."""
from datetime import datetime, timedelta, timezone
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from crypto_predictor.runtime_capabilities import client_version

NOW = datetime(2026, 10, 12, 12, tzinfo=timezone.utc)
SID = '12345678-1234-1234-1234-123456789abc'
OTHER = '87654321-1234-1234-1234-123456789abc'


@pytest.fixture(autouse=True)
def clear_session(monkeypatch):
    for name in ('CODEX_SESSION_ID', 'CODEX_THREAD_ID'):
        monkeypatch.delenv(name, raising=False)


def session(tmp_path, payload=None):
    home = tmp_path/'sessions'
    path = home/'2026/10/12'/f'rollout-2026-10-12T12-00-00-{SID}.jsonl'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({'type': 'session_meta', 'payload': payload or {'id': SID, 'cli_version': '0.162.1'}})+'\n')
    os.utime(path, (NOW.timestamp(), NOW.timestamp()))
    return home, path


def host(tmp_path, **changes):
    data = {'schema_version': 1, 'client_version': '0.162.1', 'captured_at_utc': NOW.isoformat()}
    data.update(changes)
    path = tmp_path/'host.json'
    path.write_text(json.dumps(data))
    return path


def test_current_metadata_is_authoritative(tmp_path, monkeypatch):
    home, _ = session(tmp_path)
    monkeypatch.setenv('CODEX_THREAD_ID', SID)
    # A different installed-host capture must not replace session metadata.
    host(tmp_path, client_version='0.151.0')
    assert client_version(session_home=home, now=NOW) == '0.162.1'


@pytest.mark.parametrize('payload', [{'id': OTHER, 'cli_version': '0.162.1'}, {'id': SID, 'cli_version': 'nonsense'}, {'id': SID}])
def test_bad_metadata_fails_closed(tmp_path, payload):
    home, _ = session(tmp_path, payload)
    with pytest.raises(ValueError):
        client_version(SID, home, host(tmp_path), NOW)


@pytest.mark.parametrize('age', [timedelta(hours=24, seconds=1), timedelta(seconds=-1)])
def test_stale_or_future_session_fails_closed(tmp_path, age):
    home, path = session(tmp_path)
    stamp = (NOW-age).timestamp()
    os.utime(path, (stamp, stamp))
    with pytest.raises(ValueError):
        client_version(SID, home, host(tmp_path), NOW)


@pytest.mark.parametrize('content', ['not-json\n', '{}\n', '{"type":"event_msg"}\n', 'x'*65537])
def test_malformed_or_large_session(tmp_path, content):
    home, path = session(tmp_path)
    path.write_text(content)
    os.utime(path, (NOW.timestamp(), NOW.timestamp()))
    with pytest.raises(ValueError):
        client_version(SID, home, now=NOW)


def test_missing_selected_runtime_never_uses_host(tmp_path):
    with pytest.raises(ValueError):
        client_version(SID, tmp_path/'sessions', host(tmp_path), NOW)


def test_ambiguous_session(tmp_path):
    home, path = session(tmp_path)
    path.with_name('rollout-other-'+SID+'.jsonl').write_text(path.read_text())
    with pytest.raises(ValueError):
        client_version(SID, home, now=NOW)


def test_symlink_outside_sessions(tmp_path):
    home, path = session(tmp_path)
    outside = tmp_path/'outside.jsonl'
    path.rename(outside)
    path.symlink_to(outside)
    with pytest.raises(ValueError):
        client_version(SID, home, now=NOW)


def test_host_only_without_selector(tmp_path):
    assert client_version(host_evidence=host(tmp_path), now=NOW) == '0.162.1'


@pytest.mark.parametrize('changes', [
    {'schema_version': True}, {'schema_version': 2}, {'extra': 'ignored'},
    {'client_version': 'codex-cli 0.162.1'}, {'captured_at_utc': 'bad'},
    {'captured_at_utc': '2026-10-12T12:00:00'},
    {'captured_at_utc': '2026-10-12T12:00:00+01:00'},
    {'captured_at_utc': (NOW-timedelta(hours=25)).isoformat()},
    {'captured_at_utc': (NOW+timedelta(seconds=1)).isoformat()},
])
def test_invalid_host_capture(tmp_path, changes):
    with pytest.raises(ValueError):
        client_version(host_evidence=host(tmp_path, **changes), now=NOW)


def test_requested_host_requires_fresh_match(tmp_path):
    home, _ = session(tmp_path)
    assert client_version(SID, home, host(tmp_path), NOW) == '0.162.1'
    with pytest.raises(ValueError, match='differ'):
        client_version(SID, home, host(tmp_path, client_version='0.151.0'), NOW)
    with pytest.raises(ValueError, match='stale'):
        client_version(SID, home, host(tmp_path, captured_at_utc=(NOW-timedelta(days=2)).isoformat()), NOW)


@pytest.mark.parametrize('selector', ['', '../bad', 'not-a-uuid'])
def test_invalid_selector_cannot_downgrade(tmp_path, monkeypatch, selector):
    monkeypatch.setenv('CODEX_SESSION_ID', selector)
    with pytest.raises(ValueError):
        client_version(host_evidence=host(tmp_path), now=NOW)


def test_current_thread_precedes_inherited_parent_selector(tmp_path, monkeypatch):
    home, _ = session(tmp_path)
    monkeypatch.setenv('CODEX_SESSION_ID', OTHER)
    monkeypatch.setenv('CODEX_THREAD_ID', SID)
    assert client_version(session_home=home, now=NOW) == '0.162.1'


def test_invalid_thread_never_falls_back_to_parent(tmp_path, monkeypatch):
    home, _ = session(tmp_path)
    monkeypatch.setenv('CODEX_SESSION_ID', SID)
    monkeypatch.setenv('CODEX_THREAD_ID', OTHER)
    with pytest.raises(ValueError):
        client_version(session_home=home, host_evidence=host(tmp_path), now=NOW)


def capture_module():
    spec = importlib.util.spec_from_file_location('capture', Path(__file__).resolve().parents[1]/'scripts/capture_codex_capabilities.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_capture_calls_version_once_and_inherits_stderr(tmp_path, monkeypatch):
    module = capture_module()
    calls = []
    def run(args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(stdout='codex-cli 0.162.1\n')
    monkeypatch.setattr(module.subprocess, 'run', run)
    output = tmp_path/'capture.json'
    assert module.main(['--output', str(output)]) == 0
    assert len(calls) == 1 and calls[0][0] == ['codex', '--version']
    assert 'stderr' not in calls[0][1]
    assert set(json.loads(output.read_text())) == {'schema_version', 'client_version', 'captured_at_utc'}


@pytest.mark.parametrize('name', ['CODEX_SESSION_ID', 'CODEX_THREAD_ID'])
def test_capture_refuses_runtime_even_empty_selector(tmp_path, monkeypatch, name):
    module = capture_module()
    monkeypatch.setenv(name, '')
    monkeypatch.setattr(module.subprocess, 'run', lambda *a, **k: pytest.fail('must not launch Codex'))
    with pytest.raises(SystemExit):
        module.main(['--output', str(tmp_path/'capture.json')])


def test_capture_invalid_output_does_not_write(tmp_path, monkeypatch):
    module = capture_module()
    monkeypatch.setattr(module.subprocess, 'run', lambda *a, **k: SimpleNamespace(stdout='0.162.1\n'))
    path = tmp_path/'capture.json'
    assert module.main(['--output', str(path)]) == 1
    assert not path.exists()


def test_capture_atomic_failure_preserves_previous_artifact(tmp_path, monkeypatch):
    module = capture_module()
    monkeypatch.setattr(module.subprocess, 'run', lambda *a, **k: SimpleNamespace(stdout='codex-cli 0.162.1\n'))
    path = tmp_path/'capture.json'
    path.write_text('previous evidence')
    def fail_replace(*args):
        raise OSError('injected atomic replacement failure')
    monkeypatch.setattr(module.os, 'replace', fail_replace)
    with pytest.raises(OSError):
        module.main(['--output', str(path)])
    assert path.read_text() == 'previous evidence'
    assert list(tmp_path.iterdir()) == [path]


def test_capture_refuses_symlink_output(tmp_path, monkeypatch):
    module = capture_module()
    monkeypatch.setattr(module.subprocess, 'run', lambda *a, **k: SimpleNamespace(stdout='codex-cli 0.162.1\n'))
    target = tmp_path/'previous.json'
    target.write_text('previous')
    path = tmp_path/'capture.json'
    path.symlink_to(target)
    assert module.main(['--output', str(path)]) == 1
    assert target.read_text() == 'previous'
