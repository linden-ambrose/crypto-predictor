"""Task-local evidence stays bounded and signed without weakening admission."""
import hashlib
import json
from pathlib import Path

import pytest

from crypto_predictor.routing_contracts import RouteBlocked
from test_task_router import inventory_fixture, project, router, record, reviewed


def snapshot(router, monkeypatch, evidence):
    router.model_inventory=None
    monkeypatch.setattr('crypto_predictor.task_router.inventory_evidence',lambda:evidence)
    router._task_inventory('pinned')
    return router.state_dir/('inventory-'+hashlib.sha256(b'pinned').hexdigest()+'.json')


def test_cache_overwrite_and_new_router_keep_fresh_pin(router,inventory_fixture,monkeypatch):
    cli,cache,data,*_=inventory_fixture
    evidence=cli.inventory_evidence(path=cache)
    path=snapshot(router,monkeypatch,evidence)
    data['client_version']='0.151.0';cache.write_text(json.dumps(data))
    monkeypatch.setattr(cli,'inventory_evidence',lambda:pytest.fail('must use pinned evidence'))
    reopened=cli.Router(root=router.root,config=router.config,state_dir=router.state_dir)
    assert reopened._task_inventory('pinned')=={'gpt-6-astra':['high']}
    assert json.loads(path.read_text())['payload']['quota']=='unknown'


@pytest.mark.parametrize('change', ['client','task','stale','schema','empty','timestamp','source','pairs','quota'])
def test_signed_but_invalid_snapshot_blocks(router,inventory_fixture,monkeypatch,change):
    cli,cache,*_=inventory_fixture
    path=snapshot(router,monkeypatch,cli.inventory_evidence(path=cache))
    data=json.loads(path.read_text())['payload']
    if change=='client':data['client_version']='0.151.0'
    elif change=='task':data['task_id']='foreign'
    elif change=='stale':data['source_timestamps']=['2000-01-01T00:00:00+00:00']
    elif change=='schema':data['schema_version']=True
    elif change=='empty':data['models']={}
    elif change=='timestamp':data['source_timestamps']=[]
    elif change=='source':data['source']='host_client_version'
    elif change=='pairs':data['models']={'gpt-6-astra':[]}
    elif change=='quota':data['quota']='exhausted'
    cli._write(path,{'payload':data,'hmac':router._mac(data)})
    with pytest.raises(RouteBlocked):router._task_inventory('pinned')


def test_unsigned_tamper_and_symlink_block(router,inventory_fixture,monkeypatch):
    cli,cache,*_=inventory_fixture
    path=snapshot(router,monkeypatch,cli.inventory_evidence(path=cache))
    data=json.loads(path.read_text());data['payload']['models']['gpt-6-astra']=['low']
    path.write_text(json.dumps(data))
    with pytest.raises(RouteBlocked):router._task_inventory('pinned')
    target=path.with_suffix('.foreign');path.rename(target);path.symlink_to(target)
    with pytest.raises(RouteBlocked):router._task_inventory('pinned')


def test_partial_runtime_proof_survives_continuation(router,inventory_fixture,monkeypatch):
    cli,cache,data,observed,proof,runtime,rows=inventory_fixture
    data['client_version']='0.151.0';cache.write_text(json.dumps(data))
    rows.append({'type':'turn_context','timestamp':'2027-01-15T08:00:01+00:00','payload':{'model':'gpt-6-luna','effort':'medium'}})
    runtime.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    evidence=cli.inventory_evidence(observed_path=observed)
    assert evidence['source']=='partial_observed_pairs' and evidence['models']=={'gpt-6-astra':['high']}
    snapshot(router,monkeypatch,evidence)
    assert router._task_inventory('pinned')=={'gpt-6-astra':['high']}


def test_client_only_artifact_cannot_be_inventory(inventory_fixture):
    cli,cache,data,observed,*_=inventory_fixture
    data['client_version']='0.151.0';cache.write_text(json.dumps(data))
    observed.write_text(json.dumps({'schema_version':1,'client_version':'0.162.1','captured_at_utc':data['fetched_at']}))
    with pytest.raises(RouteBlocked):cli.inventory_evidence(observed_path=observed)


def test_invocation_and_observation_sync_route_record(router,monkeypatch):
    route=router.prepare(record(router));router.record_invocation('docs-fix','/root/worker')
    with router._transaction() as state:
        assert state['tasks']['docs-fix']['route_record']['actual_invocation']['requested_model']==route['approved_route']['model']
    monkeypatch.setattr('crypto_predictor.task_router.runtime_observation',lambda *a:dict(actual_model=route['approved_route']['model'],actual_reasoning_effort=route['approved_route']['reasoning_effort']))
    router.observe('docs-fix','/fixture')
    with router._transaction() as state:
        entry=state['tasks']['docs-fix']
        assert entry['route_record']['actual_model']==entry['invocation']['actual_model']
        assert entry['route_record']['actual_reasoning_effort']==entry['invocation']['actual_reasoning_effort']


def test_exception_bookkeeping_is_linked_and_does_not_change_policy(router,monkeypatch):
    production,_=reviewed(router,monkeypatch)
    config=json.dumps(router.config,sort_keys=True)
    note=router.record_review_exception('review','Explicit overseer scoped exception')
    assert note['producer_task_id']=='docs-fix' and note['qa_task_id']=='review'
    assert note['enforcement']=='unchanged' and note['producer_snapshot']
    assert note['reviewer_identity']['actual_model'] and note['producer_identity']['requested_model']
    assert config==json.dumps(router.config,sort_keys=True)
    production.write_text('changed')
    with pytest.raises(RouteBlocked):router.record_review_exception('review','obsolete scope')


def test_compact_handoff_has_route_status_and_qa_fields(router):
    route=router.prepare(record(router));brief=json.loads(route['handoff']['message'])
    assert brief['route_summary']['model']==route['handoff']['model']
    assert brief['current_status_pointer'].endswith('(current milestone only)')
    assert brief['ownership']==record(router)['components']
    assert brief['qa_fields']['independent_review_required']
