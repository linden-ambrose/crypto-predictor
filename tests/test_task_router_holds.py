"""Signed hold list: fail-closed gating of mutating router calls (throwaway key, temp project)."""
import json
import os
from pathlib import Path
import subprocess
import pytest
from crypto_predictor.routing_contracts import RouteBlocked
from crypto_predictor.routing_policy import load_config
from crypto_predictor.task_router import Router, _write
from test_routing_contracts import task_record


@pytest.fixture
def project(tmp_path):
    root = tmp_path / 'project'; root.mkdir()
    def git(*args):
        subprocess.run(['git', *args], cwd=root, check=True, capture_output=True, text=True)
    git('init', '-q'); git('config', 'user.name', 'QA Fixture'); git('config', 'user.email', 'qa@example.invalid')
    (root / 'seed.txt').write_text('seed'); git('add', 'seed.txt'); git('commit', '-qm', 'fixture')
    for name in ('model', 'qa', 'qa2', 'other'):
        git('worktree', 'add', '-q', '-b', name, str(root / '.worktrees' / name))
    return root


@pytest.fixture
def router(project):
    config = load_config(Path(__file__).resolve().parents[1] / 'config/task_router.json')
    return Router(root=project, config=config, model_inventory={m: ['low', 'medium', 'high'] for m in config['models']})


def holds(router, *ids, payload=None, mac=None):
    payload = payload if payload is not None else {'version': 1, 'holds': [{'task_id': i, 'reason': 'held for recovery'} for i in ids]}
    _write(router.state_dir / 'holds.json', {'payload': payload, 'hmac': mac or router._mac(payload)})


def record(router, tree='model', **changes):
    return task_record(worktree=str(router.root / '.worktrees' / tree), **changes)


def qa_record(router, task_id='review', review_of='docs-fix', tree='qa'):
    return record(router, tree, task_id=task_id, owner='qa', review_of=review_of, components=['review.md'])


def fake_runtime(monkeypatch, route):
    monkeypatch.setattr('crypto_predictor.task_router.runtime_observation', lambda path, agent: dict(
        actual_model=route['approved_route']['model'], actual_reasoning_effort=route['approved_route']['reasoning_effort'],
        runtime_session_id='fixture', runtime_evidence_path='/fixture', runtime_evidence_sha256='a' * 64))


def produced(router):
    out = router.root / '.worktrees/model/docs/example.md'; out.parent.mkdir(exist_ok=True); out.write_text('ready')
    router.prepare(record(router)); router.record_invocation('docs-fix', '/root/author'); router.finish('docs-fix', True)


def invoked_qa(router, monkeypatch):
    route = router.prepare(qa_record(router)); fake_runtime(monkeypatch, route)
    router.record_invocation('review', '/root/reviewer', runtime_path='/fixture')
    (router.root / '.worktrees/qa/review.md').write_text('Independent review passed')


HOLD = 'hold list'


def test_unheld_lifecycle_still_works(router, monkeypatch):
    holds(router)
    produced(router); invoked_qa(router, monkeypatch)
    assert router.record_review('review', True, 'review.md')['independently_approved']
    assert router.status('docs-fix')['independently_approved']


@pytest.mark.parametrize('variant', ['missing', 'bad_mac', 'schema', 'version', 'duplicate', 'symlink', 'extra_key'])
def test_mutating_calls_fail_closed_without_valid_signed_holds(router, variant, tmp_path):
    p = router.state_dir / 'holds.json'
    if variant == 'bad_mac':holds(router, mac='0' * 64)
    elif variant == 'schema':holds(router, payload={'version': 1, 'holds': [{'task_id': 'x'}]})
    elif variant == 'version':holds(router, payload={'version': 2, 'holds': []})
    elif variant == 'duplicate':holds(router, 'x', 'x')
    elif variant == 'extra_key':holds(router, payload={'version': 1, 'holds': [], 'note': 'x'})
    elif variant == 'symlink':
        other = tmp_path / 'h.json'; holds(router); os.replace(p, other); p.symlink_to(other)
    before = p.read_bytes() if p.exists() and not p.is_symlink() else None
    with pytest.raises(RouteBlocked, match=HOLD):router.prepare(record(router))
    assert not (router.state_dir / 'state.json').exists()  # blocked before any state write
    assert (p.read_bytes() if p.exists() and not p.is_symlink() else None) == before
    if variant == 'missing':assert not p.exists()  # never created by the router


def test_wrong_key_signature_rejected(router):
    payload = {'version': 1, 'holds': []}
    import hmac as _h, hashlib
    holds(router, payload=payload, mac=_h.new(b'k' * 32, json.dumps(payload, sort_keys=True, separators=(',', ':')).encode(), hashlib.sha256).hexdigest())
    with pytest.raises(RouteBlocked, match=HOLD):router.prepare(record(router))


def test_all_mutating_paths_blocked_when_holds_removed(router, monkeypatch):
    holds(router); produced(router); invoked_qa(router, monkeypatch)
    (router.state_dir / 'holds.json').unlink()
    state = (router.state_dir / 'state.json').read_bytes()
    calls = [lambda: router.prepare(record(router, 'other', task_id='new')),
             lambda: router.record_invocation('review', '/root/x'),
             lambda: router.observe('review', '/fixture'),
             lambda: router.finish('review', True),
             lambda: router.record_review('review', True, 'review.md'),
             lambda: router.record_review_exception('review', 'justification text'),
             lambda: router.grant_attempt_extension('docs-fix', str(router.root / 'auth.json')),
             lambda: router.execute_operation('docs-fix'),
             lambda: router.rebind_client('review')]
    for call in calls:
        with pytest.raises(RouteBlocked, match=HOLD):call()
    assert (router.state_dir / 'state.json').read_bytes() == state
    assert not (router.state_dir / 'holds.json').exists()
    assert router.status('docs-fix')['independently_approved'] is False  # read path: fails closed, no hold file created
    assert not (router.state_dir / 'holds.json').exists()


def test_held_task_cannot_be_prepared_or_reprepared(router):
    holds(router, 'docs-fix')
    with pytest.raises(RouteBlocked, match=HOLD):router.prepare(record(router))
    holds(router); produced(router); holds(router, 'docs-fix')
    with pytest.raises(RouteBlocked, match=HOLD):router.prepare(record(router))  # would drop snapshot
    assert router.status('docs-fix')['status'] == 'implemented'


def test_held_active_task_cannot_invoke_or_finish(router):
    holds(router); router.prepare(record(router)); holds(router, 'docs-fix')
    with pytest.raises(RouteBlocked, match=HOLD):router.record_invocation('docs-fix', '/root/author')
    holds(router); router.record_invocation('docs-fix', '/root/author'); holds(router, 'docs-fix')
    with pytest.raises(RouteBlocked, match=HOLD):router.finish('docs-fix', True)
    with pytest.raises(RouteBlocked, match=HOLD):router.observe('docs-fix', '/fixture')


def test_held_producer_cannot_get_new_qa(router):
    holds(router); produced(router); holds(router, 'docs-fix')
    with pytest.raises(RouteBlocked, match=HOLD):router.prepare(qa_record(router))


@pytest.mark.parametrize('held', ['review', 'docs-fix'])
def test_held_qa_or_its_producer_blocks_review_and_exception(router, monkeypatch, held):
    holds(router); produced(router); invoked_qa(router, monkeypatch); holds(router, held)
    with pytest.raises(RouteBlocked, match=HOLD):router.record_review('review', True, 'review.md')
    with pytest.raises(RouteBlocked, match=HOLD):router.record_review_exception('review', 'justification text')
    with pytest.raises(RouteBlocked, match=HOLD):router.finish('review', True)


def test_held_approval_does_not_count_or_satisfy_dependencies(router, monkeypatch):
    holds(router); produced(router); invoked_qa(router, monkeypatch); router.record_review('review', True, 'review.md')
    assert router.status('docs-fix')['independently_approved']
    holds(router, 'docs-fix')
    s = router.status('docs-fix'); assert s['independently_approved'] is False and s['approval_invalidated']
    with pytest.raises(RouteBlocked, match='Dependency incomplete'):
        router.prepare(record(router, 'other', task_id='next', dependencies=['docs-fix']))
    holds(router)
    router.prepare(record(router, 'other', task_id='next', dependencies=['docs-fix']))  # unheld: dependency satisfied


def test_qa_of_held_producer_does_not_count_or_satisfy_dependencies(router, monkeypatch):
    holds(router); produced(router); invoked_qa(router, monkeypatch); router.record_review('review', True, 'review.md')
    assert router.status('review')['independently_approved']
    holds(router, 'docs-fix')
    assert router.status('review')['independently_approved'] is False
    with pytest.raises(RouteBlocked, match='Dependency incomplete'):
        router.prepare(record(router, 'other', task_id='next', dependencies=['review']))
    holds(router)
    router.prepare(record(router, 'other', task_id='next', dependencies=['review']))


@pytest.mark.parametrize('entry', [{}, {'task': {}}, {'task': None}, {'task': 'x'}])
def test_malformed_entry_not_approved_without_raising(router, entry):
    holds(router)
    with router._transaction():
        assert router._approved(entry) is False


def test_qa_cannot_review_a_qa_task(router, monkeypatch):
    holds(router); produced(router); invoked_qa(router, monkeypatch); router.finish('review', True)
    with pytest.raises(RouteBlocked, match='QA cannot review a QA task'):
        router.prepare(qa_record(router, task_id='meta-review', review_of='review', tree='qa2'))


def test_reserved_unregistered_id_blocked(router):
    holds(router, 'never-registered')
    with pytest.raises(RouteBlocked, match=HOLD):router.prepare(record(router, task_id='never-registered'))
