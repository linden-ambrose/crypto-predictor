"""Router behaviour under the Claude Code client. Offline; fakes and temporary state only."""
import copy
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest

from crypto_predictor import claude_runtime as cr
from crypto_predictor.routing_contracts import ContractError, Decision, RouteBlocked, Task, fingerprint, normalized_task
from crypto_predictor.routing_policy import load_config
from crypto_predictor.routing_provider import DecisionCache, FastinoProvider
import crypto_predictor.task_router as cli
from crypto_predictor.task_router import Router
from test_claude_runtime import SESSION, actor, agent_id, make_transcript
from test_routing_contracts import decision_record, task_record
from test_task_attempt_extension import exhausted, grant, router as legacy_router  # noqa: F401  (fixture)

REPO = Path(__file__).resolve().parents[1]
CLAUDE_INV = {'claude-haiku-5-5': ['low'], 'claude-sonnet-5-5': ['medium'], 'claude-opus-5-5': ['high']}


def make_project(tmp_path):
    root = tmp_path / 'project'
    root.mkdir()
    def git(*args):
        subprocess.run(['git', *args], cwd=root, check=True, capture_output=True)
    git('init', '-q'); git('config', 'user.name', 'Fixture'); git('config', 'user.email', 'f@example.invalid')
    (root / 'seed').write_text('seed'); git('add', 'seed'); git('commit', '-qm', 'seed')
    for name in ('model', 'qa', 'other'):
        git('worktree', 'add', '-q', '-b', name, str(root / '.worktrees' / name))
    return root


@pytest.fixture
def project(tmp_path):
    return make_project(tmp_path)


@pytest.fixture
def home(tmp_path):
    h = tmp_path / 'home'
    h.mkdir()
    return h


def claude_router(root, home, **kw):
    base = load_config(REPO / 'config/task_router.json')
    overlay = cr.load_overlay(REPO / 'config/task_router_claude.json')
    kw.setdefault('model_inventory', CLAUDE_INV)
    return Router(root, base, client='claude_code', session_id=SESSION, home=home, claude_config=overlay, **kw)


def codex_router(root):
    base = load_config(REPO / 'config/task_router.json')
    return Router(root, base, model_inventory={m: ['low', 'medium', 'high'] for m in base['models']})


@pytest.fixture
def crouter(project, home):
    return claude_router(project, home)


def rec(router, **changes):
    return task_record(worktree=str(router.root / '.worktrees/model'), **changes)


_counter = [0]


def invoke(router, task_id, route, effort='route', model='route', n=None):
    _counter[0] += 1
    n = n or _counter[0]
    make_transcript(router.home, router.root, agent=agent_id(n),
                    model=route['approved_route']['model'] if model == 'route' else model,
                    effort=route['approved_route']['reasoning_effort'] if effort == 'route' else effort)
    return router.record_invocation(task_id, actor(n))


# ---- model map, admission, provenance -------------------------------------------------

def test_unavailable_haiku_upgrades_explicitly_never_downgrades(crouter):
    route = crouter.prepare(rec(crouter))
    assert route['approved_route']['model'] == 'claude-sonnet-5-5'
    assert route['approved_route']['reasoning_effort'] == 'medium'
    assert route['client'] == 'claude_code' and route['model_map_version'] == 'claude-1'
    assert route['handoff']['client'] == 'claude_code' and route['handoff']['model'] == 'claude-sonnet-5-5'
    a = route['approved_route']
    assert a['suggested_execution_tier'] == 'economical' and a['effective_execution_tier'] == 'standard'
    assert a['override_reasons'] == ['Requested tier unavailable; explicit upgrade to standard']
    assert 'claude-haiku' not in json.dumps(route)


def test_critical_work_requires_opus_high(project, home):
    r = claude_router(project, home)
    route = r.prepare(rec(r, risk='critical', complexity='complex'))
    assert (route['approved_route']['model'], route['approved_route']['reasoning_effort']) == ('claude-opus-5-5', 'high')


def test_unsupported_effort_for_unobserved_pair_blocks(project, home):
    r = claude_router(project, home, model_inventory={'claude-sonnet-5-5': ['low']})
    with pytest.raises(RouteBlocked):
        r.prepare(rec(r))


def test_missing_required_model_blocks_rather_than_downgrade(project, home):
    r = claude_router(project, home, model_inventory={'claude-haiku-5-5': ['low']})
    with pytest.raises(RouteBlocked):
        r.prepare(rec(r))


# ---- evidence separation ------------------------------------------------------------

def test_invocation_records_observed_identity_and_provenance(crouter):
    route = crouter.prepare(rec(crouter))
    ev = invoke(crouter, 'docs-fix', route)
    assert ev['client'] == 'claude_code' and ev['actor_id'].startswith('claude-code:')
    assert ev['actual_model'] == ev['requested_model'] and ev['effort_provenance'] == 'client_request_params'
    assert ev['model_provenance'] == 'api_response_message_model'
    assert json.dumps(ev).find('CANARY') < 0
    assert crouter.status('docs-fix')['status'] == 'invoked'


def test_requested_vs_observed_model_mismatch_blocks(crouter):
    route = crouter.prepare(rec(crouter))
    with pytest.raises(RouteBlocked, match='differs'):
        invoke(crouter, 'docs-fix', route, model='claude-opus-5-5')
    assert crouter.status('docs-fix')['status'] == 'prepared'


def test_effort_mismatch_blocks(crouter):
    route = crouter.prepare(rec(crouter))
    with pytest.raises(RouteBlocked, match='differs'):
        invoke(crouter, 'docs-fix', route, effort='high')


def test_codex_actor_and_runtime_rejected_under_claude(crouter):
    crouter.prepare(rec(crouter))
    with pytest.raises((RouteBlocked, ContractError)):
        crouter.record_invocation('docs-fix', '/root/worker', runtime_path='/anything')


def test_claude_actor_rejected_under_codex_client(project):
    r = codex_router(project)
    r.prepare(rec(r))
    with pytest.raises((RouteBlocked, ContractError)):
        r.record_invocation('docs-fix', actor(1))


def test_wrong_session_actor_rejected(crouter):
    route = crouter.prepare(rec(crouter))
    other = '11111111-1111-1111-1111-111111111111'
    make_transcript(crouter.home, crouter.root, session=other, agent=agent_id(5), model=route['approved_route']['model'],
                    effort=route['approved_route']['reasoning_effort'])
    with pytest.raises(RouteBlocked, match='session'):
        crouter.record_invocation('docs-fix', cr.actor_id(other, agent_id(5)))


def test_caller_supplied_path_must_be_the_expected_path(crouter, tmp_path):
    route = crouter.prepare(rec(crouter))
    make_transcript(crouter.home, crouter.root, agent=agent_id(6), model=route['approved_route']['model'],
                    effort=route['approved_route']['reasoning_effort'])
    with pytest.raises(RouteBlocked, match='expected transcript'):
        crouter.record_invocation('docs-fix', actor(6), runtime_path=str(tmp_path / 'elsewhere.jsonl'))
    sub, _ = cr.expected_path(crouter.root, SESSION, agent_id(6), crouter.home)
    assert crouter.record_invocation('docs-fix', actor(6), runtime_path=str(sub))['actual_model']


def test_symlinked_and_stale_transcripts_block_invocation(crouter):
    route = crouter.prepare(rec(crouter))
    sub = make_transcript(crouter.home, crouter.root, agent=agent_id(7), model=route['approved_route']['model'],
                          effort=route['approved_route']['reasoning_effort'])
    real = sub.with_name('real.jsonl'); sub.rename(real); sub.symlink_to(real)
    with pytest.raises(RouteBlocked):
        crouter.record_invocation('docs-fix', actor(7))
    sub.unlink(); real.rename(sub)
    import os, time
    old = time.time() - 3 * 86400
    os.utime(sub, (old, old))
    with pytest.raises(RouteBlocked, match='stale'):
        crouter.record_invocation('docs-fix', actor(7))


def test_agent_cannot_own_two_active_tasks_and_one_worker_per_task(crouter):
    route = crouter.prepare(rec(crouter))
    invoke(crouter, 'docs-fix', route, n=11)
    value = rec(crouter, task_id='other-task'); value['worktree'] = str(crouter.root / '.worktrees/other')
    value['components'] = ['docs/other.md']
    r2 = crouter.prepare(value)
    make_transcript(crouter.home, crouter.root, agent=agent_id(11), model=r2['approved_route']['model'],
                    effort=r2['approved_route']['reasoning_effort'])
    with pytest.raises(RouteBlocked):
        crouter.record_invocation('other-task', actor(11))


# ---- QA floors, identities, invalidation ---------------------------------------------------

def producer_and_qa(r, qa_effort='route', producer_n=21, reviewer_n=22):
    (r.root / '.worktrees/model/docs').mkdir(exist_ok=True)
    (r.root / '.worktrees/model/docs/example.md').write_text('ready')
    route = r.prepare(rec(r))
    invoke(r, 'docs-fix', route, n=producer_n)
    r.finish('docs-fix', True)
    qa = rec(r, task_id='review', owner='qa', review_of='docs-fix', components=['review.md'])
    qa['worktree'] = str(r.root / '.worktrees/qa')
    qroute = r.prepare(qa)
    invoke(r, 'review', qroute, effort=qa_effort, n=reviewer_n)
    (r.root / '.worktrees/qa/review.md').write_text('Independent review passed')
    return route, qroute


def test_distinct_identities_pass_and_producer_edit_invalidates(crouter):
    producer_and_qa(crouter)
    assert crouter.record_review('review', True, 'review.md')['independently_approved']
    st = crouter.status('docs-fix')
    assert st['independently_approved']
    with crouter._transaction() as s:
        assert s['tasks']['docs-fix']['approval']['client'] == 'claude_code'
    (crouter.root / '.worktrees/model/docs/example.md').write_text('edited after PASS')
    assert crouter.status('docs-fix')['approval_invalidated']


def test_same_actor_cannot_review_own_work(crouter):
    producer_and_qa(crouter, producer_n=31, reviewer_n=32)
    with crouter._transaction() as s:
        s['tasks']['review']['invocation']['agent_id'] = s['tasks']['docs-fix']['invocation']['agent_id']
    with pytest.raises(RouteBlocked, match='distinct'):
        crouter.record_review('review', True, 'review.md')


def test_unobserved_effort_cannot_satisfy_review_floor(crouter):
    _, qroute = producer_and_qa(crouter, qa_effort=None)
    with crouter._transaction() as s:
        inv = s['tasks']['review']['invocation']
        assert inv['actual_reasoning_effort'] is None and inv['effort_provenance'] == 'unobserved'
    with pytest.raises(RouteBlocked, match='not been confirmed'):
        crouter.record_review('review', True, 'review.md')


def test_qa_floor_not_weakened_by_manual_route(crouter):
    (crouter.root / '.worktrees/model/docs').mkdir(exist_ok=True)
    route = crouter.prepare(rec(crouter, risk='critical', complexity='complex'))
    assert route['approved_route']['model'] == 'claude-opus-5-5'
    invoke(crouter, 'docs-fix', route, n=41)
    crouter.finish('docs-fix', True)
    qa = rec(crouter, task_id='review', owner='qa', review_of='docs-fix', components=['review.md'])
    qa['worktree'] = str(crouter.root / '.worktrees/qa')
    weak = Decision.parse(decision_record(model='economical', specialist='qa'))
    qroute = crouter.prepare(qa, manual=weak)
    assert qroute['approved_route']['model'] == 'claude-opus-5-5'  # inherited critical floor


# ---- digest separation / legacy records ---------------------------------------------------

def test_cache_key_separates_client_and_map_version(crouter):
    task = Task.parse(rec(crouter))
    decision = Decision.parse(decision_record(model='standard', specialist='model'))
    cache = DecisionCache(crouter.state_dir / 'cache', ttl_seconds=3600)
    codex_key = fingerprint(normalized_task(task, '7', '1'))
    cache.put(codex_key, decision, {'source': 'fixture'})
    assert crouter.prepare(rec(crouter))['source'] != 'cache'
    crouter2_material = normalized_task(task, '7', 'claude-1')
    assert fingerprint(crouter2_material) != codex_key
    cache.put(fingerprint({**crouter2_material, 'client': 'claude_code'}), decision, {'source': 'fixture'})
    # new reservation id is irrelevant to the key; a fresh state would hit the cache
    assert cache.get(fingerprint({**crouter2_material, 'client': 'claude_code'})) is not None
    assert cache.get(fingerprint(crouter2_material)) is None


def test_cached_claude_route_is_labelled_and_reguarded(project, home):
    r = claude_router(project, home)
    task = Task.parse(rec(r))
    decision = Decision.parse(decision_record(model='economical', specialist='model'))
    DecisionCache(r.state_dir / 'cache', ttl_seconds=3600).put(
        fingerprint({**normalized_task(task, r.config['policy_version'], 'claude-1'), 'client': 'claude_code'}), decision, {'source': 'fixture'})
    route = r.prepare(rec(r))
    assert route['source'] == 'cache' and route['client'] == 'claude_code'
    assert route['approved_route']['model'] == 'claude-sonnet-5-5'  # unavailable haiku still upgraded


def test_legacy_approval_still_approved_and_unrewritten_under_claude(project, home, monkeypatch):
    c = codex_router(project)
    (project / '.worktrees/model/docs').mkdir(exist_ok=True)
    (project / '.worktrees/model/docs/example.md').write_text('ready')
    c.prepare(rec(c)); c.record_invocation('docs-fix', '/root/author'); c.finish('docs-fix', True)
    qa = rec(c, task_id='review', owner='qa', review_of='docs-fix', components=['review.md'])
    qa['worktree'] = str(project / '.worktrees/qa')
    qroute = c.prepare(qa)
    monkeypatch.setattr('crypto_predictor.task_router.runtime_observation', lambda path, agent: dict(
        actual_model=qroute['approved_route']['model'], actual_reasoning_effort=qroute['approved_route']['reasoning_effort'],
        runtime_session_id='fixture', runtime_evidence_path='/fixture', runtime_evidence_sha256='a' * 64))
    c.record_invocation('review', '/root/reviewer', runtime_path='/fixture')
    (project / '.worktrees/qa/review.md').write_text('ok')
    c.record_review('review', True, 'review.md')
    with c._transaction() as s:
        before = copy.deepcopy(s['tasks']['docs-fix'])
    assert 'client' not in before['approval']
    r = claude_router(project, home)
    assert r.status('docs-fix')['independently_approved']
    with r._transaction() as s:
        assert s['tasks']['docs-fix'] == before


def test_legacy_attempt_extension_still_valid_under_claude(legacy_router, home, tmp_path):
    task = exhausted(legacy_router)
    original = grant(legacy_router, task)
    assert 'client' not in original
    base_cfg = copy.deepcopy(legacy_router.config)
    overlay = cr.load_overlay(REPO / 'config/task_router_claude.json')
    r = Router(legacy_router.root, base_cfg, client='claude_code', session_id=SESSION, home=home,
               claude_config=overlay, model_inventory=CLAUDE_INV)
    assert r.config['model_map_version'] == 'claude-1'
    with r._transaction() as s:
        assert r._attempt_limit(s, Task.parse(s['tasks']['docs-fix']['task'])) == 3
        assert s['tasks']['docs-fix']['attempt_extension'] == original


def test_new_extension_grant_records_client_and_its_digest(project, home, crouter):
    # Failure history through Claude flows; attempts stay bounded at two.
    task = rec(crouter)
    r1 = crouter.prepare(task); invoke(crouter, 'docs-fix', r1); crouter.finish('docs-fix', False, 'bounded failure one')
    task['failure'] = {'attempts': 1, 'evidence': ['new evidence'], 'new_evidence': True, 'ambiguous': False}
    r2 = crouter.prepare(task); invoke(crouter, 'docs-fix', r2); crouter.finish('docs-fix', False, 'bounded failure two')
    with pytest.raises(RouteBlocked, match='budget exhausted'):
        crouter.prepare(task)
    with crouter._transaction() as s:
        e = s['tasks']['docs-fix']
        a = {'version': 1, 'task_id': 'docs-fix', 'task_binding': crouter._attempt_binding(Task.parse(e['task'])),
             'config_digest': fingerprint(crouter.config), 'failure_count': 2, 'failures_digest': fingerprint(e['failures']),
             'prior_invocation_digest': fingerprint(e['invocation']), 'additional_attempts': 1,
             'explicit_consent': True, 'justification': 'Explicit operator consent for one retry'}
    path = crouter.root / 'runs/consent.json'; path.write_text(json.dumps(a))
    g = crouter.grant_attempt_extension('docs-fix', path)
    assert g['client'] == 'claude_code'
    # The grant is bound to its client digest: retry is admitted, and relabelling it fails.
    third = crouter.prepare(task)
    assert third['client'] == 'claude_code'
    with crouter._transaction() as s:
        task_obj = Task.parse(s['tasks']['docs-fix']['task'])
        assert crouter._attempt_limit(s, task_obj) == 3
        s['tasks']['docs-fix']['attempt_extension']['client'] = 'codex'
        with pytest.raises(RouteBlocked, match='no longer matches'):
            crouter._attempt_limit(s, task_obj)
        del s['tasks']['docs-fix']['attempt_extension']['client']
        with pytest.raises(RouteBlocked, match='no longer matches'):
            crouter._attempt_limit(s, task_obj)
        s['tasks']['docs-fix']['attempt_extension']['client'] = 'claude_code'  # restore


# ---- live / consent / fallback provenance -----------------------------------------------------

def write_consent(r, **changes):
    payload = {'schema_version': 1, 'authorized': True, 'revoked': False, 'service': 'Fastino GLiDE',
               'authorization_source': 'fixture', 'scope': 'fixture', 'recorded_at_utc': '2026-10-13T00:00:00+00:00'}
    payload.update(changes)
    (r.state_dir / 'glide-consent.json').write_text(json.dumps({'payload': payload, 'hmac': r._mac(payload)}))


def no_network(monkeypatch):
    monkeypatch.setattr(FastinoProvider, 'recommend', lambda *a, **k: pytest.fail('unexpected provider call'))


def test_no_key_falls_back_even_with_live(crouter, monkeypatch):
    monkeypatch.delenv('FASTINO_API_KEY', raising=False); no_network(monkeypatch)
    write_consent(crouter)
    route = crouter.prepare(rec(crouter), live=True)
    assert route['source'] == 'fallback:no_key'


def test_key_without_live_flag_is_live_disabled(crouter, monkeypatch):
    monkeypatch.setenv('FASTINO_API_KEY', 'mock-only'); no_network(monkeypatch)
    write_consent(crouter)
    assert crouter.prepare(rec(crouter))['source'] == 'fallback:live_disabled'


@pytest.mark.parametrize('mode', ['missing', 'forged', 'revoked', 'unauthorized', 'tampered'])
def test_invalid_consent_stays_live_disabled(crouter, monkeypatch, mode):
    monkeypatch.setenv('FASTINO_API_KEY', 'mock-only'); no_network(monkeypatch)
    if mode == 'forged':
        (crouter.state_dir / 'glide-consent.json').write_text(json.dumps({'payload': {'authorized': True, 'revoked': False, 'schema_version': 1}, 'hmac': 'f' * 64}))
    elif mode == 'revoked':
        write_consent(crouter, revoked=True)
    elif mode == 'unauthorized':
        write_consent(crouter, authorized=False)
    elif mode == 'tampered':
        write_consent(crouter)
        p = crouter.state_dir / 'glide-consent.json'; d = json.loads(p.read_text()); d['payload']['scope'] = 'widened'; p.write_text(json.dumps(d))
    route = crouter.prepare(rec(crouter), live=True)
    assert route['source'] == 'fallback:live_disabled'
    assert route['rejection_reason'] == ('consent_revoked' if mode == 'revoked' else 'consent_invalid')
    assert 'mock-only' not in json.dumps(route)


def test_valid_signed_consent_allows_the_existing_provider_only(crouter, monkeypatch):
    monkeypatch.setenv('FASTINO_API_KEY', 'mock-only')
    calls = []
    decision = Decision.parse(decision_record(model='standard', specialist='model'))
    monkeypatch.setattr(FastinoProvider, 'recommend', lambda self, task, authorized=False: (calls.append(authorized), (decision, {'attempts': 1}))[1])
    write_consent(crouter)
    route = crouter.prepare(rec(crouter), live=True)
    assert route['source'] == 'glide' and calls == [True]
    assert route['approved_route']['model'] == 'claude-sonnet-5-5'


# ---- inventory ---------------------------------------------------------------------------------

def write_inventory(r, proofs):
    p = r.root / 'runs/task-routing-bootstrap/claude-model-inventory.json'
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({'proofs': proofs}))
    return p


def proof(n, model='claude-sonnet-5-5', effort='medium'):
    return {'cli_version': '2.1.310', 'observed_at': datetime.now(timezone.utc).isoformat(),
            'canonical_task': actor(n), 'session_id': SESSION, 'model': model, 'effort': effort}


def test_inventory_from_reverified_proofs_and_signed_distinct_snapshot(project, home):
    r = claude_router(project, home, model_inventory=None)
    make_transcript(home, project, agent=agent_id(51)); make_transcript(home, project, agent=agent_id(52), model='claude-opus-5-5', effort='high')
    write_inventory(r, [proof(51), proof(52, 'claude-opus-5-5', 'high')])
    ev = r.claude_inventory_evidence()
    assert ev['source'] == 'partial_observed_pairs' and ev['client'] == 'claude_code' and ev['quota'] == 'unknown'
    assert ev['models'] == {'claude-sonnet-5-5': ['medium'], 'claude-opus-5-5': ['high']}
    route = r.prepare(rec(r))
    assert route['approved_route']['model'] == 'claude-sonnet-5-5'
    snaps = list(r.state_dir.glob('claude-inventory-*.json'))
    assert len(snaps) == 1 and not list(r.state_dir.glob('inventory-*.json'))
    snaps[0].write_text(snaps[0].read_text().replace('claude-sonnet-5-5', 'claude-haiku-5-5', 1))
    with pytest.raises(RouteBlocked):
        r.prepare(rec(r, task_id='docs-fix'))


@pytest.mark.parametrize('change', [{'effort': 'high'}, {'model': 'claude-opus-5-5'}, {'cli_version': '9.9.9'}, {'effort': None}])
def test_forged_or_unobserved_inventory_proof_rejected(project, home, change):
    r = claude_router(project, home, model_inventory=None)
    make_transcript(home, project, agent=agent_id(53))
    write_inventory(r, [{**proof(53), **change}])
    with pytest.raises(RouteBlocked):
        r.claude_inventory_evidence()


# ---- attempt limits unchanged ------------------------------------------------------------------

def test_attempt_limit_unchanged_under_claude(crouter):
    task = rec(crouter)
    r1 = crouter.prepare(task); invoke(crouter, 'docs-fix', r1); crouter.finish('docs-fix', False, 'one')
    task['failure'] = {'attempts': 1, 'evidence': ['new evidence'], 'new_evidence': True, 'ambiguous': False}
    r2 = crouter.prepare(task); invoke(crouter, 'docs-fix', r2); crouter.finish('docs-fix', False, 'two')
    with pytest.raises(RouteBlocked, match='budget exhausted'):
        crouter.prepare(task)


# ---- rebind-client -----------------------------------------------------------------------------

def events(r):
    return [json.loads(line)['payload'] for line in (r.state_dir / 'events.jsonl').read_text().splitlines()]


def test_rebind_prepared_legacy_codex_reservation(project, home):
    c = codex_router(project)
    old = c.prepare(rec(c))
    with c._transaction() as s:
        before = copy.deepcopy(s['tasks']['docs-fix'])
    r = claude_router(project, home)
    new = r.rebind_client('docs-fix')
    assert new['client'] == 'claude_code' and new['model_map_version'] == 'claude-1'
    assert new['approved_route']['model'] == 'claude-sonnet-5-5'
    with r._transaction() as s:
        e = s['tasks']['docs-fix']
        assert e['superseded_routes'] == [old] and e['route_record'] == new and e['status'] == 'prepared'
        assert e['baseline'] == before['baseline'] and e['failures'] == before['failures'] and e['invocation'] is None
    ev = [x for x in events(r) if x['event'] == 'client_rebind']
    assert len(ev) == 1 and (ev[0]['old_client'], ev[0]['new_client']) == ('codex', 'claude_code')
    assert ev[0]['old_model_map_version'] == old['model_map_version'] and ev[0]['new_model_map_version'] == 'claude-1'
    # Invocation now works under Claude; the old Codex route would have been refused.
    assert invoke(r, 'docs-fix', new)['client'] == 'claude_code'


def test_rebind_keeps_failures_attempts_and_meets_floor(project, home):
    c = codex_router(project)
    task = rec(c)
    c.prepare(task); c.record_invocation('docs-fix', '/root/author'); c.finish('docs-fix', False, 'bounded failure')
    old = c.prepare(task)  # no new evidence: actual upgrade to the standard tier
    assert old['approved_route']['effective_execution_tier'] == 'standard'
    with c._transaction() as s:
        failures = copy.deepcopy(s['tasks']['docs-fix']['failures'])
        attempts = s['tasks']['docs-fix']['task']['failure']['attempts']
    r = claude_router(project, home)
    new = r.rebind_client('docs-fix')
    # Prior tier was standard, so the upgrade floor still demands a higher concrete tier.
    assert new['approved_route']['model'] == 'claude-opus-5-5'
    with r._transaction() as s:
        e = s['tasks']['docs-fix']
        assert e['failures'] == failures and len(e['failures']) == 1
        assert e['task']['failure']['attempts'] == attempts
        assert e['superseded_routes'][0]['model_map_version'] == old['model_map_version']


def test_rebind_refusals(project, home):
    c = codex_router(project)
    c.prepare(rec(c))
    with pytest.raises(RouteBlocked, match='current client'):
        c.rebind_client('docs-fix')  # same client
    r = claude_router(project, home)
    with pytest.raises(RouteBlocked):
        r.rebind_client('missing')
    for status in ('verified', 'failed', 'implemented', 'invoked'):
        with c._transaction() as s:
            s['tasks']['docs-fix']['status'] = status
        with pytest.raises(RouteBlocked, match='prepared'):
            r.rebind_client('docs-fix')
    with c._transaction() as s:
        s['tasks']['docs-fix']['status'] = 'prepared'
        s['tasks']['docs-fix']['invocation'] = {'agent_id': '/root/x'}
    with pytest.raises(RouteBlocked, match='never-invoked'):
        r.rebind_client('docs-fix')


def test_rebind_refuses_real_invoked_and_failed_tasks(project, home):
    c = codex_router(project)
    c.prepare(rec(c)); c.record_invocation('docs-fix', '/root/author')
    r = claude_router(project, home)
    with pytest.raises(RouteBlocked):
        r.rebind_client('docs-fix')
    c.finish('docs-fix', False, 'failed')
    with pytest.raises(RouteBlocked):
        r.rebind_client('docs-fix')


def test_legacy_codex_router_behaviour_has_no_client_fields(project):
    c = codex_router(project)
    route = c.prepare(rec(c))
    assert 'client' not in route and 'client' not in route['handoff']
    assert set(route['handoff']) == {'fork_turns', 'model', 'reasoning_effort', 'task_name', 'message'}


# ---- B1: session binding ----------------------------------------------------------------------

def test_explicit_client_without_session_or_env_blocks(project, home, monkeypatch):
    for name in ('CLAUDECODE', 'CLAUDE_CODE_SESSION_ID', 'CODEX_THREAD_ID', 'CODEX_SESSION_ID'):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RouteBlocked):
        Router(project, load_config(REPO / 'config/task_router.json'), client='claude_code', home=home,
               claude_config=cr.load_overlay(REPO / 'config/task_router_claude.json'), model_inventory=CLAUDE_INV)
    with pytest.raises(RouteBlocked):
        Router(project, load_config(REPO / 'config/task_router.json'), client='claude_code', session_id='not-a-uuid', home=home,
               claude_config=cr.load_overlay(REPO / 'config/task_router_claude.json'), model_inventory=CLAUDE_INV)


def test_explicit_client_binds_environment_session_and_rejects_foreign_actor(project, home, monkeypatch):
    monkeypatch.setenv('CLAUDECODE', '1'); monkeypatch.setenv('CLAUDE_CODE_SESSION_ID', SESSION)
    monkeypatch.delenv('CODEX_THREAD_ID', raising=False); monkeypatch.delenv('CODEX_SESSION_ID', raising=False)
    r = Router(project, load_config(REPO / 'config/task_router.json'), client='claude_code', home=home,
               claude_config=cr.load_overlay(REPO / 'config/task_router_claude.json'), model_inventory=CLAUDE_INV)
    assert r.session_id == SESSION
    route = r.prepare(rec(r))
    other = '11111111-1111-1111-1111-111111111111'
    make_transcript(home, project, session=other, agent=agent_id(61), model=route['approved_route']['model'],
                    effort=route['approved_route']['reasoning_effort'])
    with pytest.raises(RouteBlocked, match='session'):
        r.record_invocation('docs-fix', cr.actor_id(other, agent_id(61)))


def test_missing_router_session_never_skips_the_check(crouter):
    route = crouter.prepare(rec(crouter))
    make_transcript(crouter.home, crouter.root, agent=agent_id(62), model=route['approved_route']['model'],
                    effort=route['approved_route']['reasoning_effort'])
    crouter.session_id = None
    with pytest.raises(RouteBlocked, match='bound'):
        crouter.record_invocation('docs-fix', actor(62))


def cli_run(monkeypatch, capsys, project, *argv):
    monkeypatch.setattr('sys.argv', ['task-router', '--root', str(project), '--config', str(REPO / 'config/task_router.json'), *argv])
    code = cli.main()
    return code, json.loads(capsys.readouterr().out)


def test_cli_explicit_claude_client_binds_session_and_observes(project, home, tmp_path, monkeypatch, capsys):
    (project / 'config').mkdir()
    (project / 'config/task_router_claude.json').write_text((REPO / 'config/task_router_claude.json').read_text())
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setenv('CLAUDECODE', '1'); monkeypatch.setenv('CLAUDE_CODE_SESSION_ID', SESSION)
    monkeypatch.delenv('CODEX_THREAD_ID', raising=False); monkeypatch.delenv('CODEX_SESSION_ID', raising=False)
    monkeypatch.delenv('FASTINO_API_KEY', raising=False)
    make_transcript(home, project, agent=agent_id(70))
    make_transcript(home, project, agent=agent_id(71), model='claude-opus-5-5', effort='high')
    r0 = claude_router(project, home)
    write_inventory(r0, [proof(70), proof(71, 'claude-opus-5-5', 'high')])
    taskfile = tmp_path / 'task.json'; taskfile.write_text(json.dumps(rec(r0)))
    code, out = cli_run(monkeypatch, capsys, project, '--client', 'claude_code', 'prepare', '--task', str(taskfile))
    assert code == 0 and out['client'] == 'claude_code' and out['approved_route']['model'] == 'claude-sonnet-5-5'
    foreign = '11111111-1111-1111-1111-111111111111'
    make_transcript(home, project, session=foreign, agent=agent_id(72))
    code, out = cli_run(monkeypatch, capsys, project, '--client', 'claude_code', 'invocation', '--task-id', 'docs-fix',
                        '--agent-id', cr.actor_id(foreign, agent_id(72)))
    assert code == 2 and out['blocked']
    code, out = cli_run(monkeypatch, capsys, project, '--client', 'claude_code', 'invocation', '--task-id', 'docs-fix',
                        '--agent-id', actor(70))
    assert code == 0 and out['client'] == 'claude_code' and out['actual_model'] == 'claude-sonnet-5-5'
    code, out = cli_run(monkeypatch, capsys, project, '--client', 'claude_code', 'observe', '--task-id', 'docs-fix',
                        '--runtime-path', str(cr.expected_path(project, SESSION, agent_id(70), home)[0]))
    assert code == 0 and out['effort_provenance'] == 'client_request_params'
    code, out = cli_run(monkeypatch, capsys, project, '--client', 'claude_code', 'diagnostic')
    assert code == 0 and out['client'] == 'claude_code' and 'claude-sonnet-5-5' in out['available_models']
    # explicit client without any Claude environment blocks instead of running unbound
    monkeypatch.delenv('CLAUDECODE'); monkeypatch.delenv('CLAUDE_CODE_SESSION_ID')
    code, out = cli_run(monkeypatch, capsys, project, '--client', 'claude_code', 'status', '--task-id', 'docs-fix')
    assert code == 2 and out['blocked']


def test_cli_auto_with_no_client_environment_blocks(project, monkeypatch, capsys):
    for name in ('CLAUDECODE', 'CLAUDE_CODE_SESSION_ID', 'CODEX_THREAD_ID', 'CODEX_SESSION_ID'):
        monkeypatch.delenv(name, raising=False)
    code, out = cli_run(monkeypatch, capsys, project, 'status', '--task-id', 'x')
    assert code == 2 and out['blocked']


# ---- observe / provenance -------------------------------------------------------------------------

def test_unobserved_effort_is_labelled_in_invocation_output(crouter):
    route = crouter.prepare(rec(crouter))
    ev = invoke(crouter, 'docs-fix', route, effort=None)
    assert ev['actual_reasoning_effort'] is None and ev['effort_provenance'] == 'unobserved'


def test_router_observe_under_claude(crouter):
    route = crouter.prepare(rec(crouter))
    invoke(crouter, 'docs-fix', route, n=81)
    obs = crouter.observe('docs-fix', None)
    assert obs['client'] == 'claude_code' and obs['actual_model'] == 'claude-sonnet-5-5'
    sub, _ = cr.expected_path(crouter.root, SESSION, agent_id(81), crouter.home)
    make_transcript(crouter.home, crouter.root, agent=agent_id(81), model='claude-opus-5-5', effort='high')
    with pytest.raises(RouteBlocked, match='differs'):
        crouter.observe('docs-fix', str(sub))


def test_codex_actor_form_rejected_by_observe_under_claude(crouter):
    route = crouter.prepare(rec(crouter))
    invoke(crouter, 'docs-fix', route, n=82)
    with crouter._transaction() as s:
        s['tasks']['docs-fix']['invocation']['agent_id'] = '/root/worker'
    with pytest.raises(RouteBlocked):
        crouter.observe('docs-fix', None)


# ---- explicit client='codex' ----------------------------------------------------------------------------

def test_explicit_codex_client_records_and_legacy_cache_key(project):
    base = load_config(REPO / 'config/task_router.json')
    inv = {m: ['low', 'medium', 'high'] for m in base['models']}
    explicit = Router(project, base, model_inventory=inv, client='codex')
    route = explicit.prepare(rec(explicit))
    assert route['client'] == 'codex' and route['handoff']['client'] == 'codex'
    legacy_key = fingerprint(normalized_task(Task.parse(rec(explicit)), base['policy_version'], base['model_map_version']))
    assert route['task_key'] == legacy_key  # Codex cache keys stay legacy-identical
    explicit.record_invocation('docs-fix', '/root/author')
    with explicit._transaction() as s:
        assert s['tasks']['docs-fix']['invocation']['client'] == 'codex'
    with pytest.raises((RouteBlocked, ContractError)):
        explicit.record_invocation('docs-fix', actor(1))


# ---- cross-client review --------------------------------------------------------------------------------

def codex_producer(project, risk='low', complexity='simple'):
    c = codex_router(project)
    (project / '.worktrees/model/docs').mkdir(exist_ok=True)
    (project / '.worktrees/model/docs/example.md').write_text('ready')
    c.prepare(rec(c, risk=risk, complexity=complexity)); c.record_invocation('docs-fix', '/root/author'); c.finish('docs-fix', True)
    return c


@pytest.mark.parametrize('risk,complexity,model', [('low', 'simple', 'claude-sonnet-5-5'), ('critical', 'complex', 'claude-opus-5-5')])
def test_codex_producer_claude_reviewer_only_through_floors(project, home, risk, complexity, model):
    codex_producer(project, risk, complexity)
    r = claude_router(project, home)
    qa = rec(r, task_id='review', owner='qa', review_of='docs-fix', components=['review.md'])
    qa['worktree'] = str(project / '.worktrees/qa')
    qroute = r.prepare(qa)
    assert qroute['approved_route']['model'] == model  # inherited risk drives the Claude floor
    with pytest.raises(RouteBlocked):
        r.record_invocation('review', '/root/reviewer')  # Codex actor form is not a Claude reviewer
    wrong = 'claude-opus-5-5' if model == 'claude-sonnet-5-5' else 'claude-sonnet-5-5'
    with pytest.raises(RouteBlocked, match='differs'):
        invoke(r, 'review', qroute, model=wrong, effort=CLAUDE_INV[wrong][0])
    invoke(r, 'review', qroute)
    (project / '.worktrees/qa/review.md').write_text('Independent review passed')
    assert r.record_review('review', True, 'review.md')['independently_approved']
    with r._transaction() as s:
        assert s['tasks']['docs-fix']['approval']['client'] == 'claude_code'


def test_cross_client_same_actor_string_rejected(project, home):
    codex_producer(project)
    r = claude_router(project, home)
    qa = rec(r, task_id='review', owner='qa', review_of='docs-fix', components=['review.md'])
    qa['worktree'] = str(project / '.worktrees/qa')
    qroute = r.prepare(qa)
    invoke(r, 'review', qroute)
    (project / '.worktrees/qa/review.md').write_text('review')
    with r._transaction() as s:
        s['tasks']['review']['invocation']['agent_id'] = s['tasks']['docs-fix']['invocation']['agent_id']
    with pytest.raises(RouteBlocked, match='distinct'):
        r.record_review('review', True, 'review.md')


# ---- hardening: L5 / L8 ------------------------------------------------------------------------------------

def test_consent_schema_version_bool_rejected(crouter, monkeypatch):
    monkeypatch.setenv('FASTINO_API_KEY', 'mock-only'); no_network(monkeypatch)
    write_consent(crouter, schema_version=True)
    assert crouter.prepare(rec(crouter), live=True)['rejection_reason'] == 'consent_invalid'


def test_snapshot_reuse_rechecks_current_transcript_evidence(project, home):
    r = claude_router(project, home, model_inventory=None)
    make_transcript(home, project, agent=agent_id(91))
    write_inventory(r, [proof(91)])
    r.prepare(rec(r))
    make_transcript(home, project, agent=agent_id(91), version='9.9.9')  # client version drift
    with pytest.raises(RouteBlocked):
        r._task_inventory_claude('docs-fix')
