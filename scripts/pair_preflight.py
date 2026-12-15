#!/usr/bin/env python3
"""One fixed, reviewed BTC/ETH synchronized-set GPU profiling preflight; never a training run.

  copy-evidence                          CPU only: durable byte-for-byte copy of the reused
                                         allocation manifest plus provenance (once)
  dry-run --report PATH [--with-double]  CPU only; CUDA_VISIBLE_DEVICES must be empty
  launch                                 host wrapper, at most once: validates receipts, route
                                         and invocation BEFORE the lock, then
                                         scripts/gpu_job.py --nonblocking -- this script run
  run                                    GPU child; only under gpu_job.py (inherited lock FD);
                                         rechecks mutable conditions under the lock

Every artifact is a profiling update of effective batch 32, not a pilot update.
No hyperparameter, path or budget override exists; everything is fixed in
crypto_predictor/pair_preflight.py and bound by digest. Outputs are scratch under
runs/pair-preflight-v1/actual-preflight and are never promoted. A dry-run JSON alone
is not execution authorization.
"""
import argparse
from datetime import datetime, timezone
import gc
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from crypto_predictor import pair_preflight as P
from scripts.highres_probe import durable_json

DATA = ROOT   # shared data/evidence root; launch/run require ROOT to be the main checkout
RUN = ROOT / P.RUN_DIR
OUTPUT = RUN / P.OUTPUT_NAME
QA_RECEIPT = RUN / 'code-qa-receipt-v2.json'
AUTHORIZATION = RUN / 'gpu-authorization-v2.json'
DRY_RUN = RUN / 'dry-run-v2.json'
GPU_TASK = RUN / 'gpu.task.json'
OPERATOR = RUN / 'gpu-operator.json'
ROUTE = RUN / 'gpu.route.json'
IDENTITY = RUN / 'gpu.identity.json'
LAUNCH = RUN / 'gpu-launch.json'
PROCESS = RUN / 'gpu-process.json'
EXECUTION = RUN / 'gpu.execution.json'
LOG = RUN / 'gpu-job.log'
CLEANUP = RUN / 'cleanup-receipt.json'
PRECHECK_FAILURE = RUN / 'child-precheck-failure.json'
LAUNCH_EVIDENCE = ('ROUTE', 'IDENTITY', 'LAUNCH', 'PROCESS', 'EXECUTION', 'LOG', 'CLEANUP', 'PRECHECK_FAILURE', 'OUTPUT')
WEIGHTS = 'weights/phi4'
PRIOR_VERIFICATION = 'runs/phi4-nf4-feasibility/manifest.json'
STOP_RECEIPT = 'runs/ltc-highres/stop-receipt.json'
ROUTER_STATE = 'runs/task-router'
PYTHON = ROOT / '.venv-backbone/bin/python'
EXIT_PASSED, EXIT_STOPPED = 0, 4
clock = time.monotonic


class HostTermination(Exception):
    """SIGTERM forwarded by gpu_job when the host overall deadline is reached."""


def now():
    return datetime.now(timezone.utc).isoformat()


def shared_root(repo=ROOT):
    """Checkout holding ignored data/runs: this repo or the main checkout of a .worktrees/ child."""
    if (repo / 'data').is_dir() or repo.parent.name != '.worktrees':
        return repo
    return repo.parents[1]


def require_project_root():
    from crypto_predictor.systems import project_root
    if project_root(ROOT) != ROOT:
        raise RuntimeError('launch/run only from the main checkout (shared data, runs and .gpu.lock)')


def evidence_paths():
    return [globals()[name] for name in LAUNCH_EVIDENCE]


def _load(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError('regular evidence file required: ' + str(path))
    return json.loads(path.read_text())


def _fsync_dir(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def exclusive_bytes(path, data):
    """Atomic and exclusive: complete bytes appear at `path` or nothing does; never overwrites."""
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data); stream.flush(); os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        os.unlink(temporary)
    _fsync_dir(path.parent)


def exclusive_json(path, value):
    exclusive_bytes(path, (json.dumps(value, indent=2, allow_nan=False) + '\n').encode())


def open_sets(root=None):
    return P.open_pair((DATA if root is None else root) / P.STORE, ROOT / P.INDEX)


# ---------------------------------------------------------------- static bindings

def expected_authorization(dry_sha, dry, qa_sha):
    return dict(task_id=P.GPU_TASK_ID, kind=P.UPDATE_KIND, label=P.PROFILE_LABEL,
                config_sha256=P.digest(P.preflight_config()), plan_sha256=dry['plan_sha256'],
                dry_run_sha256=dry_sha, qa_receipt_sha256=qa_sha, reference_sha256=P.REFERENCE_SHA256,
                host_boundary_sha256=P.HOST_BOUNDARY[1], scoped_router_config_sha256=P.SCOPED_ROUTER_CONFIG[1],
                post_load_seconds=P.POSTLOAD_SECONDS, overall_seconds=P.OVERALL_SECONDS,
                maximum_total_device_mib=P.MAXIMUM_TOTAL_DEVICE_MIB, freshness_seconds=P.FRESHNESS_SECONDS,
                reserves=dict(host_shutdown=P.HOST_SHUTDOWN_RESERVE, host_receipt=P.HOST_RECEIPT_RESERVE,
                              child_exit=P.CHILD_EXIT_RESERVE, finalization=P.FINALIZATION_RESERVE),
                microbatch_origins=P.MICROBATCH_ORIGINS, profile_microsteps=P.PROFILE_MICROSTEPS,
                effective_batch=P.EFFECTIVE_BATCH, pilot_updates=0, updates_per_arm=P.UPDATES_PER_ARM,
                arms=[n for n, _, _ in P.ARMS], spare_mib=P.SPARE_MIB,
                admission_version='original_v1 unchanged; arm_v2 added', development_scoring=False,
                scratch_only=True, promotion=False, no_retry=True, launches=1, host_approval=P.HOST_APPROVAL)


def verify_qa(root=ROOT):
    """Exact-scope independent PASS with no open conditions (router identity checked separately)."""
    receipt = _load(QA_RECEIPT)
    if (receipt.get('status') != 'PASS' or receipt.get('open_conditions') != []
            or receipt.get('task_id') != P.REVISION_TASK_ID or receipt.get('qa_task_id') != P.REVISION_QA_TASK_ID
            or not isinstance(receipt.get('reviewer_actor'), str)
            or set(receipt.get('source_hashes', {})) != set(P.SOURCES)):
        raise ValueError('independent PASS receipt must bind the exact reviewed task, reviewer and source scope')
    if receipt['source_hashes'] != P.source_hashes(root):
        raise ValueError('reviewed source changed after PASS')
    report = Path(receipt['report_path'])
    if report.is_symlink() or not report.is_file() or P.sha256_file(report) != receipt['report_sha256']:
        raise ValueError('reviewed QA report changed')
    return receipt


def verify_dry_run(sets, sources):
    """Reject forged or stale dry-runs: every field is recomputed from current code and stores."""
    if DRY_RUN.is_symlink() or not DRY_RUN.is_file():
        raise ValueError('regular dry-run report required')
    sha = P.sha256_file(DRY_RUN)
    dry = json.loads(DRY_RUN.read_text())
    config = P.preflight_config()
    if (dry.get('status') != 'passed' or dry.get('mode') != 'cpu_dry_run' or dry.get('cuda_initialized') is not False
            or dry.get('config') != config or dry.get('config_sha256') != P.digest(config)
            or not isinstance(dry.get('plan'), dict) or dry.get('plan_sha256') != P.digest(dry['plan'])):
        raise ValueError('passing CPU dry-run bound to the current config required')
    if dry.get('sources') != sources:
        raise ValueError('dry-run was not produced from the reviewed sources (stale)')
    if dry.get('code_root') != str(ROOT) or dry.get('data_root') != str(DATA):
        raise ValueError('dry-run must come from the main checkout')
    reference = dry.get('reference') or {}
    if reference.get('durable') is not True or reference.get('sha256') != P.REFERENCE_SHA256:
        raise ValueError('dry-run must use the durable reference copy')
    if (dry.get('full_verify') or {}).get('sha256') != P.FULL_VERIFY[1]:
        raise ValueError('dry-run full-verify binding differs')
    if (dry.get('stop_receipt') or {}).get('sha256') != P.sha256_file(DATA / STOP_RECEIPT):
        raise ValueError('dry-run stop-receipt binding differs')
    double = dry.get('double') or {}
    if double.get('status') != 'passed' or double.get('completed_arms') != [n for n, _, _ in P.ARMS]:
        raise ValueError('dry-run must include the passing CPU double of every configuration')
    P.check_plan(sets, dry['plan'])          # forged plan -> rejected here, before any lock
    if P.validate_batches(sets, dry['plan']) != dry.get('batch_validation'):
        raise ValueError('dry-run batch validation differs')
    return dry, sha


def verify_authorization(dry_sha, dry, qa_sha):
    auth = _load(AUTHORIZATION)
    for key, value in expected_authorization(dry_sha, dry, qa_sha).items():
        if auth.get(key) != value:
            raise ValueError('GPU authorization differs: ' + key)
    from crypto_predictor.claude_runtime import parse_actor
    parse_actor(auth.get('operator_agent_id'))
    return auth


def verify_host_boundary():
    path = DATA / P.HOST_BOUNDARY[0]
    if path.is_symlink() or not path.is_file() or P.sha256_file(path) != P.HOST_BOUNDARY[1]:
        raise ValueError('existing approved host boundary changed')
    return path


def static_bindings(sets):
    """Content checks that need no router: identical before the lock and again under it."""
    receipt = verify_qa()
    sources = receipt['source_hashes']
    dry, dry_sha = verify_dry_run(sets, sources)
    qa_sha = P.sha256_file(QA_RECEIPT)
    auth = verify_authorization(dry_sha, dry, qa_sha)
    verify_host_boundary()
    scoped_config()
    from scripts.highres_probe import validate_stop_receipt
    validate_stop_receipt(_load(DATA / STOP_RECEIPT))
    bound = dict(sources=sources, qa_receipt=dict(path=str(QA_RECEIPT), sha256=qa_sha),
                 reviewer_actor=receipt['reviewer_actor'],
                 dry_run=dict(path=str(DRY_RUN), sha256=dry_sha),
                 authorization=dict(path=str(AUTHORIZATION), sha256=P.sha256_file(AUTHORIZATION)),
                 operator_agent_id=auth['operator_agent_id'],
                 reference=P.validate_reference(DATA, require_durable=True),
                 full_verify=P.validate_full_verify(DATA / P.FULL_VERIFY[0]),
                 stop_receipt=dict(path=str(DATA / STOP_RECEIPT), sha256=P.sha256_file(DATA / STOP_RECEIPT)),
                 host_boundary=dict(path=P.HOST_BOUNDARY[0], sha256=P.HOST_BOUNDARY[1]),
                 scoped_router_config=dict(path=P.SCOPED_ROUTER_CONFIG[0], sha256=P.SCOPED_ROUTER_CONFIG[1]),
                 config_sha256=dry['config_sha256'], plan_sha256=dry['plan_sha256'],
                 data=P.preprocessing_record(sets))
    return dry, bound


# ---------------------------------------------------------------- router bindings

def scoped_config():
    """The scoped LTC config approved_probe_once.py passes to its routers.

    The bytes are read once; the sha256 check and the parse use those same bytes
    (load_config semantics: UTF-8, 64 KiB budget, unique keys, validate_config).
    """
    from crypto_predictor.routing_policy import _unique_object, validate_config
    path = DATA / P.SCOPED_ROUTER_CONFIG[0]
    if path.is_symlink() or not path.is_file():
        raise ValueError('scoped router config changed')
    data = path.read_bytes()
    import hashlib
    if hashlib.sha256(data).hexdigest() != P.SCOPED_ROUTER_CONFIG[1]:
        raise ValueError('scoped router config changed')
    text = data.decode('utf-8')
    if len(text) > 65536:
        raise ValueError('scoped router config exceeds size budget')
    return validate_config(json.loads(text, object_pairs_hook=_unique_object))


def status_router():
    """Scoped config for every approval, reviewer and invocation check, as approved_probe_once.py."""
    from crypto_predictor.task_router import Router
    return Router(root=ROOT, config=scoped_config(), state_dir=ROOT / ROUTER_STATE)


def _host_router_class():
    path = verify_host_boundary()
    spec = importlib.util.spec_from_file_location('existing_approved_gpu_boundary', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module.ApprovedHostRouter


def host_router():
    """The existing trusted ApprovedHostRouter with the scoped config, as approved_probe_once.py uses it."""
    return _host_router_class()(root=ROOT, config=scoped_config(), state_dir=ROOT / ROUTER_STATE, client='claude_code')


def verify_approvals(router, reviewer_actor):
    """Formal router approvals, root bytes == approved worktree bytes, distinct reviewer identity."""
    record = {}
    for task in sorted(set(P.BYTE_BOUND_APPROVALS) | set(P.STATUS_APPROVALS)):
        status = router.status(task)
        if status.get('independently_approved') is not True:
            raise RuntimeError('required formal approval missing or invalidated: ' + task)
        record[task] = dict(status=status['status'], independently_approved=True,
                            agent_id=(status.get('invocation') or {}).get('agent_id'))
    for task, (worktree, files) in P.BYTE_BOUND_APPROVALS.items():
        for name in files:
            approved, current = ROOT / worktree / name, ROOT / name
            if approved.is_symlink() or current.is_symlink() or approved.read_bytes() != current.read_bytes():
                raise RuntimeError('root source differs from the router-approved worktree bytes: ' + name)
    qa = router.status(P.REVISION_QA_TASK_ID)
    producer = record[P.REVISION_TASK_ID]['agent_id']
    reviewer = (qa.get('invocation') or {}).get('agent_id')
    if qa.get('status') != 'verified' or not reviewer or not producer or reviewer == producer:
        raise RuntimeError('distinct verified reviewer invocation required')
    if reviewer != reviewer_actor:
        raise RuntimeError('QA receipt reviewer differs from the router-recorded reviewer')
    record[P.REVISION_QA_TASK_ID] = dict(status=qa['status'], agent_id=reviewer)
    return record


def validate_gpu_task(task):
    if (not isinstance(task, dict) or task.get('task_id') != P.GPU_TASK_ID or task.get('owner') != 'systems'
            or task.get('gpu') is not True
            or not {P.REVISION_TASK_ID, 'multiasset-pair-preflight-code-v1'} <= set(task.get('dependencies') or ())):
        raise ValueError('GPU task contract must be the systems-owned preflight with reviewed dependencies')
    return task


def route_and_invoke(router, operator):
    """Existing trusted mechanism: approved-host route, then actual invocation identity."""
    route = router.prepare(validate_gpu_task(_load(GPU_TASK)), live=True)
    approved = route['approved_route']
    if approved.get('task_id') != P.GPU_TASK_ID or approved.get('specialist') != 'systems':
        raise RuntimeError('approved route is not the systems preflight route')
    exclusive_json(ROUTE, route)
    identity = router.record_invocation(P.GPU_TASK_ID, operator['agent_id'], operator.get('runtime_path'))
    exclusive_json(IDENTITY, identity)
    if identity.get('agent_id') != operator['agent_id'] or identity.get('actual_model') != approved['model']:
        raise RuntimeError('operator runtime does not match the effective route; do not launch')
    if identity.get('actual_reasoning_effort') not in (None, approved['reasoning_effort']):
        raise RuntimeError('operator effort differs from the effective route; do not launch')
    return route, identity


def verify_invoked(router, operator_agent_id):
    status = router.status(P.GPU_TASK_ID)
    if status.get('status') != 'invoked' or (status.get('invocation') or {}).get('agent_id') != operator_agent_id:
        raise RuntimeError('GPU task is not the recorded invocation of the authorized operator')
    return dict(status=status['status'], agent_id=operator_agent_id)


# ---------------------------------------------------------------- durable evidence copy

def copy_evidence(root=None, copier='scripts/pair_preflight.py copy-evidence'):
    """Byte-for-byte durable copy of the reused manifest; the source and old receipts are untouched."""
    root = Path(DATA if root is None else root)
    source, copy, provenance = root / P.REFERENCE_SOURCE, root / P.REFERENCE_COPY, root / P.REFERENCE_PROVENANCE
    if copy.exists() or copy.is_symlink() or provenance.exists() or provenance.is_symlink():
        raise FileExistsError('durable reference copy exists; never overwritten')
    if source.is_symlink() or not source.is_file():
        raise ValueError('reference source missing or symlinked')
    data = source.read_bytes()
    import hashlib
    if hashlib.sha256(data).hexdigest() != P.REFERENCE_SHA256:
        raise ValueError('reference source differs from the reviewed digest')
    copy.parent.mkdir(parents=True, exist_ok=True)
    exclusive_bytes(copy, data)
    exclusive_json(provenance, P.reference_provenance(now(), copier))
    result = P.validate_reference(root, require_durable=True)
    print(json.dumps(dict(status='copied', copy=str(copy), sha256=result['sha256'], provenance=str(provenance))))
    return result


# ---------------------------------------------------------------- CPU dry run

def dry_run(report_path, with_double=False):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise SystemExit('dry-run requires CUDA_VISIBLE_DEVICES= (empty); it never touches a GPU')
    data = shared_root()
    report_path = Path(report_path).resolve()
    output = (data / P.RUN_DIR / P.OUTPUT_NAME).resolve()
    if report_path == output or output in report_path.parents:
        raise ValueError('dry-run report must not be inside the GPU output directory')
    if report_path.exists():
        raise FileExistsError('dry-run report exists; never overwritten')
    started = time.monotonic()
    from scripts.highres_probe import validate_stop_receipt
    config = P.preflight_config()
    report = dict(status='running', mode='cpu_dry_run', kind=P.UPDATE_KIND, label=P.PROFILE_LABEL,
                  created_at=now(), code_root=str(ROOT), data_root=str(data),
                  config=config, config_sha256=P.digest(config), sources=P.source_hashes(ROOT),
                  authorization_note='a dry-run report alone is not execution authorization')
    report['full_verify'] = P.validate_full_verify(data / P.FULL_VERIFY[0])
    report['reference'] = P.validate_reference(data, require_durable=False)
    stop = data / STOP_RECEIPT
    validate_stop_receipt(json.loads(stop.read_text()))
    report['stop_receipt'] = dict(path=str(stop), sha256=P.sha256_file(stop))
    manifest = json.loads((data / WEIGHTS / 'download-manifest.json').read_text())
    if manifest.get('revision') != P.REVISION:
        raise ValueError('pinned Phi-4 revision required')
    report['weights'] = dict(revision=P.REVISION, full_sha256_verification='deferred to the GPU run (pre-load)')
    if output.exists():
        raise FileExistsError('GPU output directory already exists; launch would be refused')
    report['gpu_output_absent'] = True
    stores, sets = open_sets(data)
    report['stores'] = {p: stores[p]['verification'] for p in P.PAIR}
    plan = P.build_plan(sets)
    report['plan'] = plan
    report['plan_sha256'] = P.digest(plan)
    report['batch_validation'] = P.validate_batches(sets, plan)
    import torch
    if with_double:
        from crypto_predictor.asset_set_optim import SetGPUAccumulatedCPUAdamW
        torch.set_num_threads(1)
        out = report_path.parent / (report_path.stem + '-double')
        out.mkdir(parents=False, exist_ok=False)
        double = {}
        P.run_arms(sets=sets, plan=plan, build_model=P.tiny_double, build_optimizer=SetGPUAccumulatedCPUAdamW,
                   release=gc.collect, output=out, report=double, commit=lambda: None,
                   memory_window=lambda: (lambda: dict(sampled_peak_conservative_bytes=0,
                                                       note='CPU double: no device memory is measured')))
        report['double'] = dict(status=double['status'], completed_arms=double['completed_arms'],
                                configuration_order=double['configuration_order'],
                                microsteps={a['name']: a['update']['microsteps'] for a in double['arms']},
                                valid_cells={a['name']: a['update']['valid_cells'] for a in double['arms']},
                                asset_presentations={a['name']: a['update']['asset_presentations'] for a in double['arms']},
                                model_sequences={a['name']: a['update']['model_sequences'] for a in double['arms']},
                                initial_shared_trainables_identical=double['initial_shared_trainables_identical'],
                                initial_forecast_parity={a['name']: a.get('initial_forecast_parity_max_abs') for a in double['arms']},
                                output=str(out),
                                note='lightweight CPU double on real inputs; exercises the code path only; '
                                     'timings are not throughput evidence')
    report['cuda_initialized'] = torch.cuda.is_initialized()
    if report['cuda_initialized']:
        raise RuntimeError('CUDA was initialized during the dry run')
    report['status'] = 'passed'
    report['seconds'] = time.monotonic() - started
    with report_path.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps(dict(status='passed', report=str(report_path), config_sha256=report['config_sha256'],
                          plan_sha256=report['plan_sha256'], dry_run_sha256=P.sha256_file(report_path))))
    return report


# ---------------------------------------------------------------- GPU child

def telemetry_summary(samples):
    stamps = [s.get('received_monotonic', s.get('monotonic')) for s in samples]
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    return dict(samples=len(samples), max_gap_seconds=max(gaps) if gaps else None,
                gaps_over_freshness=sum(g > P.FRESHNESS_SECONDS for g in gaps),
                max_query_seconds=max((s.get('query_seconds', 0) for s in samples), default=None),
                sampled_peak_conservative_bytes=max((s['total_bytes'] - s['free_bytes'] for s in samples), default=None))


def child_precheck():
    """Under the inherited lock: recheck every mutable condition before any output or CUDA."""
    launch = _load(LAUNCH)
    schedule = P.validate_schedule(launch.get('schedule'))
    P.require_system_monotonic()
    if clock() >= schedule['child_deadline_monotonic']:
        raise TimeoutError('overall budget exhausted before the child started')
    for path, key in ((ROUTE, 'route_sha256'), (IDENTITY, 'identity_sha256')):
        if path.is_symlink() or not path.is_file() or P.sha256_file(path) != launch.get(key):
            raise RuntimeError('route/identity evidence changed after launch validation')
    stores, sets = open_sets()
    dry, bound = static_bindings(sets)
    if P.digest(bound) != launch.get('bindings_sha256'):
        raise RuntimeError('bindings changed between pre-lock validation and lock acquisition')
    router = status_router()
    approvals = verify_approvals(router, bound['reviewer_actor'])
    invoked = verify_invoked(router, bound['operator_agent_id'])
    return dict(launch=launch, schedule=schedule, sets=sets, plan=dry['plan'], bindings=bound,
                approvals=approvals, invoked=invoked)


def run():
    require_project_root()
    from scripts.gpu_probe import require_launcher_lock
    lock = require_launcher_lock()        # without the inherited lock: refuse, write nothing
    try:
        checked = child_precheck()
    except Exception as error:
        exclusive_json(PRECHECK_FAILURE, dict(status='failed', stage='child_precheck_under_lock', at=now(),
                                              error_type=type(error).__name__, error=str(error),
                                              traceback=traceback.format_exc(), cuda_initialized=False,
                                              model_loaded=False, promotion=False, no_retry=True))
        raise
    schedule, sets, plan = checked['schedule'], checked['sets'], checked['plan']
    child_deadline = schedule['child_deadline_monotonic']
    OUTPUT.mkdir(parents=False, exist_ok=False)
    report = dict(status='running', mode='real_fit_profiling_preflight', kind=P.UPDATE_KIND, label=P.PROFILE_LABEL,
                  created_at=now(), pid=os.getpid(), scratch_only=True, promotion=False, performance_claim=False,
                  pilot_updates=0, development_scoring=False, arms=[], stop_reasons=[], lock=lock,
                  schedule=schedule, bindings=checked['bindings'], approvals=checked['approvals'],
                  invocation=checked['invoked'], launch_receipt=dict(path=str(LAUNCH), sha256=P.sha256_file(LAUNCH)),
                  configuration_order=[n for n, _, _ in P.ARMS])
    def commit():
        durable_json(OUTPUT / 'manifest.json', report)
    def terminate(signum, frame):
        raise HostTermination('host SIGTERM at the overall deadline (signal %d)' % signum)
    signal.signal(signal.SIGTERM, terminate)
    watchdog = sampler = backbone = loaded = None
    cached = {}
    commit()
    try:
        from scripts.highres_probe import verify_official_weights, device_snapshot
        from scripts.probe_asset_set import GuardedWatchdog, failure_diagnostics, parameter_accounting
        t = clock()
        report['weights_verification'] = verify_official_weights(DATA / WEIGHTS, DATA / PRIOR_VERIFICATION)
        report['weights_verification_seconds'] = clock() - t
        commit()
        if child_deadline - clock() < P.FIRST_ARM_MIN_SECONDS + P.FINALIZATION_RESERVE:
            report['stop_reasons'].append('insufficient_overall_budget_before_load')
            report.update(completed_arms=[], unmeasured_arms=[n for n, _, _ in P.ARMS],
                          status='stopped_unmeasured_configurations', estimates=P.estimates(report))
            return EXIT_STOPPED
        import torch, bitsandbytes, transformers
        from types import SimpleNamespace
        from transformers import Phi3Model, BitsAndBytesConfig
        from crypto_predictor.asset_set_model import AssetRegistry, AssetSetConfig
        from crypto_predictor.asset_set_checkpointed import CheckpointedAssetSetPhi4Model
        from crypto_predictor.asset_set_optim import SetGPUAccumulatedCPUAdamW
        from crypto_predictor.asset_set_checkpoint import frozen_base_fingerprint
        from crypto_predictor.highres_model import ENCODER_PARAMETERS
        from crypto_predictor.highres_memory import DeviceGuard, allocator_budget
        from crypto_predictor.highres_telemetry import ProcessTelemetry
        torch.set_num_threads(1)
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('CUDA and BF16 required')
        report['environment'] = dict(torch=torch.__version__, transformers=transformers.__version__,
                                     bitsandbytes=bitsandbytes.__version__)
        sampler = ProcessTelemetry(); sampler.__enter__()
        report['telemetry_worker_pid'] = sampler.process.pid
        guard = DeviceGuard(sampler, maximum_mib=P.MAXIMUM_TOTAL_DEVICE_MIB, max_age=P.FRESHNESS_SECONDS)
        watchdog = GuardedWatchdog(OUTPUT, P.POSTLOAD_SECONDS, guard).start()
        allocation = None
        def check():
            guard.check()
            cached['phase'] = dict(watchdog.progress); cached['allocator_quota'] = allocation
            if sampler.samples:
                cached['last_telemetry'] = dict(sampler.samples[-1])
            watchdog.cache(cached)
            if clock() >= min(watchdog.deadline, child_deadline):
                raise TimeoutError('post-load or overall budget exhausted')
        def snapshot():
            check(); torch.cuda.synchronize(); sample = guard.fresh(time.monotonic())
            result = dict(**device_snapshot(torch), conservative_total_bytes=sample['total_bytes'] - sample['free_bytes'])
            cached['allocator_snapshot'] = result; watchdog.cache(cached)
            return result
        def tighten():
            nonlocal allocation
            torch.cuda.synchronize(); sample = guard.fresh(time.monotonic())
            allocation = allocator_budget(sample, torch.cuda.memory_reserved(), torch.cuda.get_device_properties(0).total_memory,
                                          previous_fraction=None if allocation is None else allocation['fraction'])
            watchdog.loading_quota_observed(allocation, sample, status='computed_not_applied')
            torch.cuda.set_per_process_memory_fraction(allocation['fraction'], 0)
            watchdog.loading_quota_observed(allocation, sample, status='applied')
            report.setdefault('allocator_quotas', []).append(allocation)
        tighten(); started = clock()
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=torch.bfloat16)
        commit(); watchdog.begin_loading()
        backbone = Phi3Model.from_pretrained(DATA / WEIGHTS, local_files_only=True, quantization_config=quant,
                                             device_map={'': 0}, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
                                             attn_implementation='sdpa')
        torch.cuda.synchronize(); loaded = clock(); watchdog.arm(loaded)
        for parameter in backbone.parameters():
            parameter.requires_grad_(False)
        report['load_seconds'] = loaded - started
        report['seconds_to_child_deadline_after_load'] = child_deadline - loaded
        quantized = []
        for name, module in backbone.named_modules():
            if isinstance(module, bitsandbytes.nn.Linear4bit):
                state = module.weight.quant_state
                if (state.quant_type != 'nf4' or not state.nested or module.compute_dtype != torch.bfloat16
                        or module.weight.dtype != torch.uint8 or module.weight.device.type != 'cuda'):
                    raise ValueError('unapproved quantization ' + name)
                quantized.append(name)
        if len(quantized) != 160:
            raise ValueError('exact160 quantized modules required')
        report['quantized_modules'] = len(quantized); report['load_memory'] = snapshot()
        report['loaded_base_accounting'] = parameter_accounting(backbone)
        t = clock(); frozen_before = frozen_base_fingerprint(SimpleNamespace(backbone=backbone))
        report['frozen_fingerprint_seconds'] = clock() - t
        commit()
        def build_model(rank):
            check(); torch.manual_seed(P.SEED)
            model = CheckpointedAssetSetPhi4Model(backbone, AssetRegistry(P.PAIR_REGISTRY), AssetSetConfig(adapter_rank=rank),
                                                  activation_checkpointing=True)
            for child in (model.encoder, model.asset_embedding, model.token_norm, model.head, model.attention.adapters):
                child.to('cuda'); check()
            model.eval()
            if (sum(p.numel() for p in model.encoder.parameters()) != ENCODER_PARAMETERS
                    or any(p.dtype != torch.float32 for p in model.parameters() if p.requires_grad)):
                raise ValueError('exact full FP32 encoder/custom parameters required')
            audit = model.attention.audit
            if len(audit) != 40 or any(a['q'] != (0, 5120) or a['k'] != (5120, 6400) or a['v'] != (6400, 7680) for a in audit):
                raise ValueError('actual Phi4 per-layer fused-slice audit differs')
            return model
        def release():
            gc.collect(); torch.cuda.empty_cache(); tighten()
        def memory_window():
            start = len(sampler.samples); torch.cuda.reset_peak_memory_stats(); opened = clock()
            def stop():
                torch.cuda.synchronize(); sample = guard.fresh(time.monotonic())
                summary = telemetry_summary(sampler.samples[start:])
                summary.update(end_conservative_bytes=sample['total_bytes'] - sample['free_bytes'],
                               torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                               torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                               window_seconds=clock() - opened,
                               limit='whole-device telemetry sampled every 0.1 s; brief spikes can be missed')
                return summary
            return stop
        deadline = P.work_deadline(watchdog.deadline, child_deadline)
        report['work_deadline_monotonic'] = deadline
        P.run_arms(sets=sets, plan=plan, build_model=build_model, build_optimizer=SetGPUAccumulatedCPUAdamW,
                   release=release, output=OUTPUT, report=report, commit=commit, device='cuda', check=check,
                   synchronize=torch.cuda.synchronize, clock=clock, deadline=deadline,
                   memory_window=memory_window, frozen_fingerprint=frozen_before)
        check(); frozen_after = frozen_base_fingerprint(SimpleNamespace(backbone=backbone)); check()
        report['frozen_base'] = dict(before=frozen_before, after=frozen_after, unchanged=frozen_before == frozen_after,
                                     per_checkpoint='each checkpoint fingerprint compared with before')
        if frozen_before != frozen_after:
            raise RuntimeError('frozen base changed')
        report['final_memory'] = snapshot(); report['device_guard'] = guard.summary()
    except Exception as error:
        if watchdog is not None:
            watchdog._persist_loading(force=True, stop_reason=type(error).__name__ + ': ' + str(error))
        report.update(status='failed', error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
        try:
            report['failure_diagnostics'] = failure_diagnostics(sys.modules.get('torch'), cached)
        except Exception as diagnostic_error:
            report['failure_diagnostics'] = dict(error=str(diagnostic_error))
        report['stop_reasons'].append('terminal_failure_no_retry')
        for arm in report['arms']:
            if arm.get('status') != 'completed':
                arm['promoted'] = False
        raise
    finally:
        backbone = None; gc.collect()
        torch = sys.modules.get('torch')
        try:
            if torch is not None and torch.cuda.is_initialized():
                torch.cuda.empty_cache()
        except Exception as cleanup_error:
            report.setdefault('cleanup_errors', []).append(str(cleanup_error))
        if loaded is not None:
            report['postload_seconds'] = clock() - loaded
        report['host_memory'] = dict(max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                     mem_available_line=next((s for s in Path('/proc/meminfo').read_text().splitlines()
                                                              if s.startswith('MemAvailable:')), None))
        if sampler is not None:
            try:
                sampler.__exit__(None, None, None)
                from crypto_predictor.highres_memory import stopped_sample_snapshot
                report['telemetry'] = stopped_sample_snapshot(sampler)
                report['telemetry_summary'] = telemetry_summary(report['telemetry']['samples'])
            except Exception as cleanup_error:
                report.setdefault('cleanup_errors', []).append(str(cleanup_error))
        if report.get('cleanup_errors') and report['status'] != 'failed':
            report.update(status='failed', error_type='CleanupError', error='; '.join(report['cleanup_errors']))
        finished = clock()
        report.update(finished_at=now(), finished_monotonic=finished,
                      seconds_before_child_deadline=child_deadline - finished,
                      seconds_before_host_terminate=schedule['terminate_at_monotonic'] - finished)
        commit()
        if watchdog is not None:
            watchdog.finish()
    return EXIT_PASSED if report['status'] == 'passed' else EXIT_STOPPED


# ---------------------------------------------------------------- host launch

def _process_absent(pid):
    if type(pid) is not int or pid <= 0:
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return False


def _lock_reacquired():
    from crypto_predictor.systems import gpu_lock
    try:
        with gpu_lock(blocking=False):
            return True
    except BlockingIOError:
        return False


def _query(command, timeout):
    if timeout < .5:
        return dict(skipped='overall budget exhausted; not queried')
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
        return dict(exit_code=result.returncode, stdout=result.stdout.strip(), timeout_seconds=timeout)
    except subprocess.TimeoutExpired:
        return dict(timed_out=True, timeout_seconds=timeout)


def cleanup_receipt(launcher_pid, schedule):
    """Read-only host checks after exit, bounded by what remains of the overall budget."""
    manifest_path = OUTPUT / 'manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    processes = dict(launcher=_process_absent(launcher_pid), preflight=_process_absent(manifest.get('pid')),
                     telemetry=_process_absent(manifest.get('telemetry_worker_pid')))
    reacquired = _lock_reacquired()
    def budget():
        return min(P.NVIDIA_SMI_TIMEOUT, (schedule['overall_deadline_monotonic'] - clock() - 1.) / 2)
    query = _query(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader'], budget())
    memory = _query(['nvidia-smi', '--query-gpu=memory.used,memory.total,memory.free',
                     '--format=csv,noheader,nounits'], budget())
    absent = all(v is not False for v in processes.values())
    finished = clock()
    return dict(status='PASS' if absent and reacquired else 'FAIL', checked_at=now(),
                processes_absent=processes, lock_reacquired_nonblocking=reacquired,
                compute_apps=query, device_memory=memory,
                manifest_status=manifest.get('status'), completed_arms=manifest.get('completed_arms'),
                unmeasured_arms=manifest.get('unmeasured_arms'),
                manifest_sha256=P.sha256_file(manifest_path) if manifest_path.is_file() else None,
                checkpoints={a['name']: a['checkpoint']['sha256'] for a in manifest.get('arms', []) if a.get('checkpoint')},
                overall_wall_seconds=finished - schedule['opened_monotonic'],
                within_overall_cap=finished <= schedule['overall_deadline_monotonic'],
                promotion=False, note='host-side read-only checks after exit; nvidia-smi only, no CUDA context')


def launch():
    opened = clock()
    schedule = P.schedule(opened)
    P.require_system_monotonic()
    require_project_root()
    prior = [str(p) for p in evidence_paths() if p.exists() or p.is_symlink()]
    if prior:
        raise RuntimeError('prior launch evidence exists; no automatic retry: ' + ', '.join(prior))
    # ---- everything below runs BEFORE the GPU lock; a forged/stale artifact stops here.
    stores, sets = open_sets()
    dry, bound = static_bindings(sets)
    approvals = verify_approvals(status_router(), bound['reviewer_actor'])
    operator = _load(OPERATOR)
    if operator.get('agent_id') != bound['operator_agent_id']:
        raise RuntimeError('operator differs from the authorized operator')
    route, identity = route_and_invoke(host_router(), operator)
    if schedule['child_deadline_monotonic'] - clock() < P.FIRST_ARM_MIN_SECONDS + P.FINALIZATION_RESERVE:
        raise TimeoutError('pre-lock validation consumed the overall budget; not launched')
    command = [str(PYTHON), str(ROOT / 'scripts/gpu_job.py'), '--nonblocking', '--',
               str(PYTHON), str(ROOT / 'scripts/pair_preflight.py'), 'run']
    exclusive_json(LAUNCH, dict(
        schema='pair_preflight_launch_v2', kind=P.UPDATE_KIND, label=P.PROFILE_LABEL, created_at=now(),
        command=command, output=str(OUTPUT), schedule=schedule, bindings=bound, bindings_sha256=P.digest(bound),
        approvals=approvals, operator_agent_id=operator['agent_id'],
        route=dict(path=str(ROUTE), source=route.get('source'), approved_route=route['approved_route']),
        route_sha256=P.sha256_file(ROUTE), identity_sha256=P.sha256_file(IDENTITY),
        actual_model=identity.get('actual_model'), actual_reasoning_effort=identity.get('actual_reasoning_effort'),
        configuration_order=[n for n, _, _ in P.ARMS], host_approval=P.HOST_APPROVAL,
        scratch_only=True, promotion=False, no_retry=True))
    environment = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    started = now()
    terminated = cleanup_unconfirmed = False
    with LOG.open('x') as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=environment,
                                   start_new_session=True)
        exclusive_json(PROCESS, dict(pid=process.pid, started_at=started, started_monotonic=clock()))
        try:
            process.wait(timeout=max(0., schedule['terminate_at_monotonic'] - clock()))
        except subprocess.TimeoutExpired:
            terminated = True
            process.send_signal(signal.SIGTERM)   # gpu_job forwards to the job group, then SIGKILLs it
            try:
                process.wait(timeout=P.HOST_SHUTDOWN_RESERVE)
            except subprocess.TimeoutExpired:
                cleanup_unconfirmed = True
    code = process.returncode
    exclusive_json(EXECUTION, dict(exit_code=code, started_at=started, finished_at=now(),
                                   wall_seconds=clock() - opened, terminated_by_host_deadline=terminated,
                                   schedule=schedule, cleanup_unconfirmed=cleanup_unconfirmed, command=command,
                                   scratch_only=True, promotion=False, no_retry=True))
    if cleanup_unconfirmed:
        raise RuntimeError('host cleanup unconfirmed; inspect launch evidence; do not relaunch')
    receipt = cleanup_receipt(process.pid, schedule)
    exclusive_json(CLEANUP, receipt)
    print(json.dumps(dict(exit_code=code, cleanup=receipt['status'], output=str(OUTPUT),
                          within_overall_cap=receipt['within_overall_cap'])))
    return code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='mode', required=True)
    dry = sub.add_parser('dry-run')
    dry.add_argument('--report', required=True)
    dry.add_argument('--with-double', action='store_true')
    sub.add_parser('copy-evidence'); sub.add_parser('launch'); sub.add_parser('run')
    args = parser.parse_args(argv)
    if args.mode == 'dry-run':
        dry_run(args.report, args.with_double); return 0
    if args.mode == 'copy-evidence':
        require_project_root(); copy_evidence(); return 0
    if args.mode == 'launch':
        return launch()
    return run()


if __name__ == '__main__':
    raise SystemExit(main())
