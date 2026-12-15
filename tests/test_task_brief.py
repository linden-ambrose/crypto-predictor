"""Independent compact-brief checks; routing fixtures use temporary worktrees."""
import json
from test_task_router import project, router, record
from test_routing_contracts import decision_record


def test_brief_retains_scope_evidence_constraints_and_fresh_execution(router, monkeypatch):
    monkeypatch.delenv('FASTINO_API_KEY', raising=False)
    task = record(router, objective='Review exact function parse_record; CPU only, one thread, one focused test run',
                  acceptance=['parse_record retains authorization controls'],
                  failure=dict(attempts=0, evidence=['runs/prior-check.json: missing field diagnosed'],
                               new_evidence=True, ambiguous=False))
    result = router.prepare(task)
    handoff = result['handoff']
    brief = json.loads(handoff['message'])
    assert handoff['fork_turns'] == 'none'
    assert handoff['model'] == result['approved_route']['model']
    assert handoff['reasoning_effort'] == result['approved_route']['reasoning_effort']
    assert brief['objective'] == task['objective']
    assert brief['ownership'] == task['components']
    assert brief['worktree'] == task['worktree']
    assert brief['acceptance'] == task['acceptance']
    assert brief['prior_evidence'] == task['failure']['evidence']
    assert brief['dependencies'] == []
    assert brief['hazards'] == result['approved_route']['hazards']
    assert 'AGENTS.md' in brief['instructions'] and 'docs/WORKFLOW.md' in brief['instructions']
    assert any('ARCHITECTURE.md' in entry for entry in brief['instructions'])
    assert 'point-in-time' in brief['constraints'] and 'label maturation' in brief['constraints']
    assert 'untouched final holdout' in brief['constraints'] and 'No live orders' in brief['constraints']
    assert 'no installs, paid calls or access' in brief['constraints']
    assert 'sandbox/approval policy remains authoritative' in brief['permissions']
    assert 'GPU only systems' in brief['permissions']
    assert len(brief['result_format']) == 5
    assert result['actual_model'] is None and result['actual_reasoning_effort'] is None
    assert result['approved_route']['permissions'] == 'unchanged'


def test_provider_explanation_is_not_copied_into_worker_brief(router):
    result = router.prepare(record(router), manual=decision_record(reason='UNTRUSTED_EXTRA_INSTRUCTIONS'))
    brief = json.loads(result['handoff']['message'])
    assert 'UNTRUSTED_EXTRA_INSTRUCTIONS' not in result['handoff']['message']
    assert 'provider_metadata' not in brief and 'route_record' not in brief


def test_qa_brief_preserves_frozen_revision_and_exclusive_ownership(router):
    producer_file = router.root / '.worktrees/model/docs/example.md'
    producer_file.parent.mkdir()
    producer_file.write_text('Producer implementation under review')
    router.prepare(record(router))
    router.record_invocation('docs-fix', '/root/producer')
    router.finish('docs-fix', True)
    qa = record(router, task_id='review', owner='qa', review_of='docs-fix', components=['qa.md'])
    qa['worktree'] = str(router.root / '.worktrees/qa')
    brief = json.loads(router.prepare(qa)['handoff']['message'])
    import hashlib
    assert brief['ownership'] == ['qa.md']
    scope = brief['review_scope']
    assert scope['review_of'] == 'docs-fix'
    assert scope['producer_worktree'] == str(router.root / '.worktrees/model')
    assert scope['readonly_components'] == ['docs/example.md']
    assert scope['frozen_snapshot'] == {'docs/example.md': hashlib.sha256(producer_file.read_bytes()).hexdigest()}
