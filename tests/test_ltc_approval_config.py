"""Scoped config consumption uses real signed ledgers; no fitting or GPU work."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from crypto_predictor import ltc_mean_variance as runner
from crypto_predictor.routing_contracts import RouteBlocked, fingerprint
from crypto_predictor.routing_policy import load_config
from crypto_predictor.task_router import Router, revision_snapshot


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def signed_scope(tmp_path, monkeypatch):
    # Hermetic project root; Router, its key, ledger HMAC, and approval checks
    # remain real. This fixture seeds an already reviewed producer's state.
    monkeypatch.setattr('crypto_predictor.task_router.project_root', lambda root=None: tmp_path)
    config = load_config(Path(runner.__file__).parents[1] / 'config/task_router.json')
    (tmp_path / 'config').mkdir()
    (tmp_path / 'config/task_router.json').write_text(json.dumps(config))
    scoped = dict(config, cache_ttl_seconds=config['cache_ttl_seconds'] + 1)
    config_path = tmp_path / 'scoped-config.json'
    config_path.write_text(json.dumps(scoped))
    baseline = tmp_path / 'baselines.jsonl'
    baseline.write_text('{"fixture": "approval-consumption-only"}\n')
    data = {'data_version': 'fixture-dataset-v1'}
    sources = {name: sha(Path(runner.__file__).with_name(name)) for name in
               ('coinbase.py', 'real_features.py', 'real_baselines.py', 'ltc_pilot.py')}
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps(dict(data_version=data['data_version'], source_sha256=sources)))
    evidence = tmp_path / 'evidence.md'
    evidence.write_text(f"Dataset {data['data_version']}\nBaseline {sha(baseline)}\n")
    source = tmp_path / 'reviewed-source.py'
    source.write_text('# reviewed source fixture\n')
    report = tmp_path / 'review.md'
    report.write_text('PASS scoped independent review fixture\n')
    state_dir = tmp_path / 'runs/task-router'
    router = Router(config=scoped, state_dir=state_dir)
    task_id = 'fixture-reviewed-data'
    components = ['evidence.md', 'reviewed-source.py']
    with router._transaction() as state:
        state['tasks'][task_id] = {
            'status': 'verified',
            'task': {'owner': 'data', 'worktree': str(tmp_path), 'components': components},
            'invocation': {'agent_id': 'producer-fixture'},
            'approval': {
                'reviewer_task': 'independent-fixture', 'reviewer_agent': 'reviewer-fixture',
                'snapshot': revision_snapshot(tmp_path, components),
                'report_path': str(report), 'report_sha256': sha(report),
                'policy_config_digest': fingerprint(scoped),
                'policy_version': scoped['policy_version'],
                'model_map_version': scoped['model_map_version'],
            },
        }
    return SimpleNamespace(router=router, config=config_path, state_dir=state_dir,
                           task_id=task_id, data=data, baseline=baseline, manifest=manifest,
                           evidence=evidence, source=source, report=report)


def consume(scope, config):
    return runner.require_data_approval(scope.data, scope.baseline, scope.task_id,
                                        scope.state_dir, config)


def test_matching_scoped_config_accepts_signed_approval(signed_scope):
    result = consume(signed_scope, signed_scope.config)
    assert result == dict(task_id=signed_scope.task_id, status='verified',
                         independently_approved=True, data_version=signed_scope.data['data_version'],
                         baseline_sha256=sha(signed_scope.baseline))


def test_omitted_config_preserves_global_approval(signed_scope):
    default = load_config(signed_scope.config.parent / 'config/task_router.json')
    with signed_scope.router._transaction() as state:
        state['tasks'][signed_scope.task_id]['approval']['policy_config_digest'] = fingerprint(default)
    assert consume(signed_scope, None)['independently_approved'] is True


@pytest.mark.parametrize('selected', ['default', 'wrong'])
def test_default_or_wrong_config_rejects_scoped_approval(signed_scope, selected):
    wrong = signed_scope.config.with_name('wrong-config.json')
    config = json.loads(signed_scope.config.read_text())
    config['cache_ttl_seconds'] += 1
    wrong.write_text(json.dumps(config))
    with pytest.raises(RuntimeError, match='Independent data audit approval'):
        consume(signed_scope, None if selected == 'default' else wrong)


def test_matching_config_without_approval_still_rejects(signed_scope):
    with signed_scope.router._transaction() as state:
        state['tasks'][signed_scope.task_id].pop('approval')
    with pytest.raises(RuntimeError, match='Independent data audit approval'):
        consume(signed_scope, signed_scope.config)


@pytest.mark.parametrize('artifact', ['source', 'report', 'evidence'])
def test_reviewed_artifact_tamper_still_invalidates(signed_scope, artifact):
    getattr(signed_scope, artifact).write_text('tampered\n')
    with pytest.raises(RuntimeError, match='Independent data audit approval'):
        consume(signed_scope, signed_scope.config)


def test_unsigned_ledger_tamper_rejected(signed_scope):
    ledger = signed_scope.state_dir / 'state.json'
    envelope = json.loads(ledger.read_text())
    envelope['payload']['tasks'][signed_scope.task_id]['status'] = 'implemented'
    ledger.write_text(json.dumps(envelope))
    with pytest.raises(RouteBlocked, match='integrity'):
        consume(signed_scope, signed_scope.config)


def test_baseline_content_tamper_rejected(signed_scope):
    signed_scope.baseline.write_text('changed\n')
    with pytest.raises(RuntimeError, match='fingerprints'):
        consume(signed_scope, signed_scope.config)


@pytest.mark.parametrize('mutation', ['dataset', 'source'])
def test_provenance_mismatch_rejected(signed_scope, mutation):
    manifest = json.loads(signed_scope.manifest.read_text())
    if mutation == 'dataset':
        manifest['data_version'] = 'different-dataset'
    else:
        manifest['source_sha256']['coinbase.py'] = '0' * 64
    signed_scope.manifest.write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match='dataset mismatch|source changed'):
        consume(signed_scope, signed_scope.config)


def test_run_propagates_router_config_before_fit(tmp_path):
    baseline = tmp_path / 'baseline.jsonl'
    baseline.write_text('{}\n')
    config = tmp_path / 'scoped.json'
    with patch.object(runner, 'load_verified', return_value=(SimpleNamespace(data_version='v1'), {})), \
         patch.object(runner, 'compare_records', return_value={}), \
         patch.object(runner, 'require_data_approval', side_effect=RuntimeError('stop before fit')) as gate:
        with pytest.raises(RuntimeError, match='stop before fit'):
            runner.run('cache', tmp_path / 'output', baseline, data_task_id='reviewed',
                       router_state_dir='state', router_config=config)
    gate.assert_called_once_with({'data_version': 'v1'}, baseline, 'reviewed', 'state', config)


@pytest.mark.parametrize('config', [None, '/fixture/scoped.json'])
def test_cli_router_config_plumbing(config, monkeypatch, capsys):
    argv = ['ltc_mean_variance', '--cache', 'cache', '--output', 'output',
            '--baseline-predictions', 'baseline', '--data-task-id', 'reviewed',
            '--router-state-dir', 'state']
    if config is not None:
        argv += ['--router-config', config]
    monkeypatch.setattr('sys.argv', argv)
    with patch.object(runner, 'run', return_value={'variant': 'small', 'training': {'budget_status': 'fixture'}}) as run:
        runner.main()
    run.assert_called_once_with('cache', 'output', 'baseline', 'small', None, False,
                                'reviewed', 'state', config)
    assert json.loads(capsys.readouterr().out)['budget_status'] == 'fixture'
