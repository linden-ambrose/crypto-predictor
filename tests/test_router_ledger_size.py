"""Mutable reservation size is distinct from the generic JSON input budget."""
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from crypto_predictor import task_router as module
from crypto_predictor.routing_contracts import ContractError, RouteBlocked
from test_task_router import project, router, record, reviewed


@pytest.fixture
def large_router(router, monkeypatch):
    monkeypatch.delenv('FASTINO_API_KEY', raising=False)
    # Real file fingerprints make a representative snapshot-heavy state without
    # hundreds of otherwise tiny assignments or synthetic signed records.
    worktree = router.root / '.worktrees/model'
    for index in range(128):
        (worktree / f'snapshot-evidence-{index:03d}.txt').write_text('fixture')
    # Real prepare/finish transitions, signed with this disposable router's key.
    path = router.state_dir / 'state.json'
    for index in range(150):
        task_id = f'archive-{index}'
        router.prepare(record(router, task_id=task_id))
        router.finish(task_id, True)
        if path.stat().st_size > 1048576:
            break
    assert 1048576 < path.stat().st_size < module.STATE_MAX_BYTES
    return router


def test_signed_many_task_state_exceeds_generic_budget(large_router):
    path = large_router.state_dir / 'state.json'
    with pytest.raises(ContractError, match='exceeds budget'):
        module._load(path)
    assert large_router.status('archive-0')['status'] == 'implemented'
    large_router.prepare(record(large_router))
    large_router.record_invocation('docs-fix', '/root/worker')
    assert large_router.finish('docs-fix', True)['status'] == 'implemented'
    envelope = module._load(path, maximum=module.STATE_MAX_BYTES)
    assert envelope['hmac'] == large_router._mac(envelope['payload'])
    # Event lines still use the generic reader budget, not the state limit.
    for line in (large_router.state_dir / 'events.jsonl').read_bytes().splitlines():
        event = module._load('unused', raw=line)
        assert event['hmac'] == large_router._mac(event['payload'])


def test_large_state_preserves_failure_attempt_budget(large_router):
    value = record(large_router)
    for index in range(2):
        large_router.prepare(value)
        large_router.record_invocation('docs-fix', f'/root/worker{index}')
        large_router.finish('docs-fix', False, 'bounded failure')
        value['failure'] = dict(attempts=0, evidence=['New isolated cause'],
                                new_evidence=True, ambiguous=False)
    with pytest.raises(RouteBlocked):
        large_router.prepare(value)


def test_large_state_preserves_revision_bound_approval(large_router, monkeypatch):
    production, _ = reviewed(large_router, monkeypatch)
    assert large_router.record_review('review', True, 'review.md')['independently_approved']
    production.write_text('changed after review')
    assert large_router.status('docs-fix')['approval_invalidated']


def test_state_limit_rejected_by_stat_before_open_or_parse(router, monkeypatch):
    path = router.state_dir / 'state.json'
    with path.open('wb') as stream:
        stream.truncate(module.STATE_MAX_BYTES + 1)
    def forbidden(*args, **kwargs):
        raise AssertionError('Oversized state must not be opened or parsed')
    original_open = Path.open
    def guarded_open(self, *args, **kwargs):
        if self == path:
            return forbidden()
        return original_open(self, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', guarded_open)
    monkeypatch.setattr(module.json, 'loads', forbidden)
    with pytest.raises(ContractError, match='exceeds budget'):
        with router._transaction():
            pytest.fail('Oversized state admitted')


def test_fstat_rechecks_replaced_file(tmp_path, monkeypatch):
    path = tmp_path / 'input.json'
    path.write_text('{}')
    monkeypatch.setattr(module.os, 'fstat', lambda fd: SimpleNamespace(st_size=33))
    monkeypatch.setattr(module.json, 'loads', lambda *a, **k: pytest.fail('Must not parse'))
    with pytest.raises(ContractError, match='exceeds budget'):
        module._load(path, maximum=32)


def test_growth_after_fstat_has_bounded_read_before_parse(tmp_path, monkeypatch):
    path = tmp_path / 'input.json'
    path.write_text('{}')
    reads = []
    class GrowingFile(io.BytesIO):
        def fileno(self):
            return 123
        def read(self, size=-1):
            reads.append(size)
            assert size == 33
            return super().read(size)
    monkeypatch.setattr(Path, 'open', lambda *a, **k: GrowingFile(b' ' * 1000))
    monkeypatch.setattr(module.os, 'fstat', lambda fd: SimpleNamespace(st_size=2))
    monkeypatch.setattr(module.json, 'loads', lambda *a, **k: pytest.fail('Must not parse'))
    with pytest.raises(ContractError, match='exceeds budget'):
        module._load(path, maximum=32)
    assert reads == [33]


def test_raw_argument_remains_bounded_before_parse(monkeypatch):
    monkeypatch.setattr(module.json, 'loads', lambda *a, **k: pytest.fail('Must not parse'))
    with pytest.raises(ContractError, match='exceeds budget'):
        module._load('unused', raw=b' ' * 1048577)


@pytest.mark.parametrize('raw', [b'{', b'{"a":1,"a":2}', b'{"a":NaN}',
                               b'{"a":Infinity}', b'{"a":-Infinity}'])
def test_invalid_json_guards_preserved(tmp_path, raw):
    path = tmp_path / 'input.json'
    path.write_bytes(raw)
    with pytest.raises(ContractError):
        module._load(path, maximum=module.STATE_MAX_BYTES)


def test_large_state_hmac_tamper_rejected(large_router):
    path = large_router.state_dir / 'state.json'
    envelope = module._load(path, maximum=module.STATE_MAX_BYTES)
    envelope['payload']['tasks']['archive-0']['status'] = 'verified'
    path.write_text(json.dumps(envelope))
    with pytest.raises(RouteBlocked, match='integrity failed'):
        large_router.status('archive-0')


def test_envelope_schema_guard_preserved(router):
    payload = dict(version=1, tasks={})
    (router.state_dir / 'state.json').write_text(json.dumps(
        dict(payload=payload, hmac=router._mac(payload), unexpected=True)))
    with pytest.raises(RouteBlocked, match='integrity failed'):
        with router._transaction():
            pytest.fail('Unknown envelope field admitted')


def test_oversized_write_preserves_previous_state_and_cleans_temp(router, monkeypatch):
    with router._transaction():
        pass
    path = router.state_dir / 'state.json'
    original = path.read_bytes()
    monkeypatch.setattr(module, 'STATE_MAX_BYTES', len(original) + 30)
    with pytest.raises(ContractError, match='exceeds budget'):
        with router._transaction() as state:
            state['tasks']['too-large'] = 'x' * 1000
    assert path.read_bytes() == original
    assert list(router.state_dir.glob('state.json.*')) == []
    with router._transaction() as state:
        assert state == dict(version=1, tasks={})


def test_state_writer_counts_exact_serialized_bytes_and_newline(tmp_path):
    path = tmp_path / 'state.json'
    payload = dict(value='é')
    expected = json.dumps(payload, sort_keys=True, allow_nan=False).encode() + b'\n'
    module._write(path, payload, maximum=len(expected))
    assert path.read_bytes() == expected
    with pytest.raises(ContractError, match='exceeds budget'):
        module._write(path, payload, maximum=len(expected)-1)
    assert path.read_bytes() == expected
