"""Durable sequential acquisition supervisor; no training or order execution.

A single cache lock covers acquisition, complete-store validation, and terminal
receipt publication. The transport alone retries; a failed window is never
refreshed again within this invocation.
"""
import argparse
from contextlib import contextmanager, redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import resource
import time
import tempfile
import uuid

from . import multiasset_ingestion as ingestion
from . import coinbase_highres as transport
from . import multiasset_contracts as contracts


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _file(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


@contextmanager
def supervisor_lock(cache_root):
    """One stable inode for all plans/invocations sharing a cache."""
    path = Path(cache_root).resolve() / 'acquisition-supervisor.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('Another acquisition supervisor owns this cache') from error
        try:
            yield path
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def _validate_plan(cache, plan_path, approval_path, products):
    plan = json.loads(Path(plan_path).read_text())
    unsigned = {k:v for k,v in plan.items() if k != 'plan_sha256'}
    if ingestion._digest(unsigned) != plan['plan_sha256']:
        raise ValueError('Acquisition plan hash mismatch')
    approval = json.loads(Path(approval_path).read_text())
    if approval.get('approved') is not True or approval.get('plan_sha256') != plan['plan_sha256']:
        raise ValueError('Explicit matching overseer estimate approval required')
    if plan['minimum_total_attempts'] > contracts.HTTP_ATTEMPT_LIMIT:
        raise ValueError('Acquisition estimate exceeds attempt cap')
    if _file(cache/'registry.json')['sha256'] != plan['registry_sha256']:
        raise ValueError('Registry changed after plan')
    planned = [p['product_id'] for p in plan['products']]
    if len(planned) != len(set(planned)):
        raise ValueError('Duplicate planned products')
    if not products or len(products) != len(set(products)):
        raise ValueError('Require distinct requested products')
    for product in products:
        contracts.product_identity(product)
        if product not in planned: raise ValueError('Requested product missing from plan')
    return plan


def source_hashes():
    names = ('multiasset_acquisition','multiasset_ingestion','coinbase_highres',
             'multiasset_store','multiasset_contracts','highres_features',
             'highres_contracts','coinbase','contracts','pilot_contracts')
    return {'crypto_predictor/'+name+'.py':_file(importlib.import_module('.'+name, __package__).__file__)['sha256']
            for name in names}


def _validate_store_source(store, grid):
    metadata = store['metadata']
    if (metadata['data_version'] != grid.data_version
            or metadata['source_metadata']['provenance'] != grid.metadata['provenance']):
        raise ValueError('Feature store does not match verified source manifest')


def supervise(cache_root, store_root, plan_path, approval_path, run_root,
              products=contracts.PRODUCTS, chunk_size=32,
              producer_task_id='multiasset-reliability-v1', artifact_index=None, source_freeze=None):
    """Return an immutable terminal receipt; partial/failed results are explicit.

    Store code loads lazily so transport-only tooling need not import builders.
    Existing partial or corrupt stores fail closed and are preserved for recovery.
    """
    from . import multiasset_store as stores
    cache, output = Path(cache_root).resolve(), Path(store_root).resolve()
    plan_path, approval_path = Path(plan_path).resolve(), Path(approval_path).resolve()
    products = tuple(products)
    if chunk_size < 1: raise ValueError('Positive chunk size required')
    with supervisor_lock(cache) as lock_path:
        plan = _validate_plan(cache, plan_path, approval_path, products)
        actual_sources = source_hashes()
        if source_freeze is None or json.loads(Path(source_freeze).read_text()) != actual_sources:
            raise ValueError('Reviewed source freeze mismatch; no dispatch or build permitted')
        if artifact_index is not None and set(products) != set(contracts.PRODUCTS):
            raise ValueError('Artifact index requires every canonical product')
        if artifact_index is not None and Path(artifact_index).exists():
            raise FileExistsError('Artifact index already exists; immutable publication required')
        invocation = str(uuid.uuid4())
        directory = Path(run_root).resolve() / invocation
        directory.mkdir(parents=True, exist_ok=False)
        receipt_path = directory/'receipt.json'
        status_path = directory/'status.json'
        started, cpu = time.monotonic(), time.process_time()
        source_map = actual_sources
        record = dict(schema='multiasset-acquisition-receipt-v1',
                      invocation_id=invocation, producer_task_id=producer_task_id,
                      plan_sha256=plan['plan_sha256'], registry_sha256=plan['registry_sha256'],
                      plan=_file(plan_path), approval=_file(approval_path), source_freeze=_file(source_freeze),
                      cache_root=str(cache), store_root=str(output), lock_path=str(lock_path),
                      started_at_utc=_utc(), finished_at_utc=None, outcome='running',
                      requested_products=list(products), products=[dict(product_id=p,status='unattempted') for p in products],
                      dataset_version=contracts.VERSION, partitions=[list(p) for p in contracts.PARTITIONS],
                      source_end_exclusive=contracts.SOURCE_END,
                      authoritative_budget_path=str(cache/'http-budget.json'),
                      budget=dict(before=None, after=None, limit=contracts.HTTP_ATTEMPT_LIMIT),
                      source_sha256=source_map, layout_hash=contracts.LAYOUT_HASH,
                      evidence_paths=[str(status_path), str(receipt_path)])
        ingestion._atomic(status_path, record)
        budget = ingestion.AttemptBudget(cache)
        interruption = None
        try:
            record['budget']['before'] = budget.read()['attempts']
            for item in record['products']:
                product = item['product_id']
                item['status'] = 'running'
                log_path = directory/(product+'.log')
                record['evidence_paths'].append(str(log_path))
                ingestion._atomic(status_path, record)
                with log_path.open('x') as log, redirect_stdout(log), redirect_stderr(log):
                    print(json.dumps(dict(event='asset_started', product_id=product, at=_utc())), flush=True)
                    try:
                        grid = ingestion.acquire(cache, plan_path, approval_path, product)
                    except ingestion.AcquisitionWindowError as error:
                        item.update(status='window_failed', failure=error.failure)
                        print(json.dumps(item), flush=True)
                        # Only exhaustion of a classified temporary window allows continuation.
                        if not error.failure['exhausted']: raise
                        ingestion._atomic(status_path, record)
                        continue
                    item['source_manifest'] = _file(cache/product/'manifest.json')
                    destination = output/product
                    if destination.exists() and any(destination.iterdir()):
                        store = stores.load_asset_store(destination, product)
                    else:
                        store = stores.build_asset_store(grid, destination, product, chunk_size=chunk_size)
                    if store['metadata'].get('complete') is not True:
                        item.update(status='insufficient_history', store_metadata=_file(destination/'metadata.json'),
                                    reason=store['metadata'].get('status'))
                        print(json.dumps(item), flush=True)
                        del store, grid
                        ingestion._atomic(status_path, record)
                        continue
                    _validate_store_source(store, grid)
                    item.update(status='complete', store_metadata=_file(destination/'metadata.json'),
                                data_version=grid.data_version,
                                preprocessing_hash=store['metadata']['preprocessing_hash'],
                                payloads=store['metadata']['payloads'],
                                metrics=store['metadata'].get('metrics', {}))
                    print(json.dumps(dict(event='asset_complete',product_id=product,at=_utc())), flush=True)
                    del store, grid
                ingestion._atomic(status_path, record)
            record['outcome'] = 'complete' if all(p['status']=='complete' for p in record['products']) else 'partial'
        except BaseException as error:
            if not isinstance(error, Exception): interruption = error
            record.update(outcome='failed', failure=dict(error_type=type(error).__name__, error=str(error)))
            for item in record['products']:
                if item['status']=='running':
                    item.update(status='failed', failure=record['failure'])
        finally:
            try:
                record['budget']['after'] = budget.read()['attempts']
            except Exception as error:
                record.update(outcome='failed', ledger_failure=dict(error_type=type(error).__name__,error=str(error)))
            record.update(finished_at_utc=_utc(), resources=dict(
                wall_seconds=time.monotonic()-started, cpu_seconds=time.process_time()-cpu,
                process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
            ingestion._immutable(receipt_path, record)
            ingestion._atomic(status_path, record)
        if interruption is not None: raise interruption
        if artifact_index is not None and record['outcome']=='complete':
            # Dataset completion is a separate producer boundary, never a partial index.
            if set(products) != set(contracts.PRODUCTS):
                raise ValueError('Artifact index requires every canonical product complete')
            index = dict(schema='multiasset-artifact-index-v1', producer_task_id=producer_task_id,
                         scope='dataset-only; no H2 target materialization or scoring',
                         dataset_version=contracts.VERSION, cache_root=str(cache), store_root=str(output),
                         requested_products=list(products), partitions=[list(p) for p in contracts.PARTITIONS],
                         source_end_exclusive=contracts.SOURCE_END,
                         receipt=_file(receipt_path), plan=record['plan'],
                         plan_sha256=record['plan_sha256'], registry=_file(cache/'registry.json'),
                         registry_sha256=record['registry_sha256'],
                         layout_hash=record['layout_hash'], source_sha256=source_map,
                         products=record['products'])
            destination = Path(artifact_index)
            destination.parent.mkdir(parents=True, exist_ok=True)
            # Atomic link publishes fully fsynced bytes without replacing any index.
            fd, temporary = tempfile.mkstemp(prefix='.pending-index-', dir=destination.parent)
            try:
                with os.fdopen(fd, 'w') as stream:
                    json.dump(index, stream, sort_keys=True, indent=2, allow_nan=False)
                    stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
                os.link(temporary, destination)
                dirfd = os.open(destination.parent, os.O_DIRECTORY)
                try: os.fsync(dirfd)
                finally: os.close(dirfd)
            finally:
                os.unlink(temporary)
        return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cache-root','store-root','plan','approval','run-root','source-freeze'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--products', nargs='+', choices=contracts.PRODUCTS, default=contracts.PRODUCTS)
    parser.add_argument('--chunk-size', type=int, default=32)
    parser.add_argument('--producer-task-id', required=True)
    parser.add_argument('--artifact-index', type=Path)
    args = parser.parse_args()
    result = supervise(args.cache_root,args.store_root,args.plan,args.approval,args.run_root,
                       args.products,args.chunk_size,args.producer_task_id,args.artifact_index,args.source_freeze)
    print(json.dumps(result, sort_keys=True))
    return 0 if result['outcome']=='complete' else 2


if __name__ == '__main__':
    raise SystemExit(main())
