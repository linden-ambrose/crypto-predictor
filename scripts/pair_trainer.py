#!/usr/bin/env python3
"""One fixed, reviewed BTC/ETH pair-trainer GPU verification (spec part 6); never pilot training.

  dry-run --report PATH [--with-double]  CPU only; CUDA_VISIBLE_DEVICES must be empty
  launch                                 host wrapper, at most once: validates receipts, approvals,
                                         route and invocation BEFORE the lock, then
                                         scripts/gpu_job.py --nonblocking -- this script run
  run                                    GPU child; only under gpu_job.py (inherited lock FD);
                                         rechecks every mutable condition under the lock

The child runs exactly two scratch 256-set updates of arm d_joint_qk_lora8 with a complete
checkpoint, destroy/reconstruct of trainable/optimizer/sampler state around the same frozen
backbone and a strict reload between them, then bounded development forward timing on a
predetermined 256-origin dev slice (timing only, no scores). Nothing is configurable:
config, plan, budgets and paths are fixed in crypto_predictor/pair_trainer.py and bound by
digest. Outputs are scratch under runs/pair-trainer-v1/actual-verification, never promoted,
never pilot progress and never a pilot initialization. A dry-run JSON alone is not
execution authorization. Lifecycle helpers are the reviewed scripts/pair_preflight.py ones.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from crypto_predictor import pair_preflight as P
from crypto_predictor import pair_trainer as T
from scripts import pair_preflight as S      # reviewed lifecycle/router helpers, reused unchanged
from scripts.highres_probe import durable_json

DATA = ROOT   # shared data/evidence root; launch/run require ROOT to be the main checkout
RUN = ROOT / T.RUN_DIR
OUTPUT = RUN / T.OUTPUT_NAME
QA_RECEIPT = RUN / 'code-qa-receipt.json'
AUTHORIZATION = RUN / 'gpu-authorization.json'
DRY_RUN = RUN / 'dry-run.json'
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
WEIGHTS = S.WEIGHTS
PRIOR_VERIFICATION = S.PRIOR_VERIFICATION
STOP_RECEIPT = S.STOP_RECEIPT
PYTHON = ROOT / '.venv-backbone/bin/python'
EXIT_PASSED, EXIT_STOPPED = 0, 4
CODE_TASK_ID = 'pair-trainer-code-v1'
QA_TASK_ID = 'pair-trainer-code-v1-qa2'
GPU_TASK_ID = 'pair-trainer-gpu-verify-v1'
WORKTREE = '.worktrees/pair-trainer'
# Router approvals are snapshots of producer worktrees; root CODE bytes must equal them. Docs are not
# bound: the pilot proposal is revised by design after approval (spec part 7) and is not executed.
BYTE_BOUND_APPROVALS = dict({task: (worktree, tuple(f for f in files if not f.startswith('docs/')))
                             for task, (worktree, files) in P.BYTE_BOUND_APPROVALS.items()},
                            **{CODE_TASK_ID: (WORKTREE, T.TRAINER_SOURCES)})
SECRET_MARKERS = ('KEY', 'TOKEN', 'SECRET', 'PASSWORD', 'CREDENTIAL')
STATUS_APPROVALS = P.STATUS_APPROVALS
# Measured memory basis: the executed pair preflight (arm d sampled peak), bound by digest.
PREFLIGHT_MANIFEST = ('runs/pair-preflight-v1/actual-preflight/manifest.json',
                      'd664eee3beac5c196fc7b95da410d46bd6efdd38ee42df2d2f9d03429f8a535d')
LOAD_ESTIMATE_SECONDS = T.CONTINGENCY * 89.1
clock = time.monotonic


def evidence_paths():
    return [globals()[name] for name in LAUNCH_EVIDENCE]


def open_sets(root=None):
    return P.open_pair((DATA if root is None else root) / P.STORE, ROOT / P.INDEX)


def binding_sources():
    return T.source_hashes(ROOT, T.BINDING_SOURCES)


# ---------------------------------------------------------------- static bindings

def validate_preflight_evidence(root):
    """Reused measured memory evidence: arm d sampled peak + 512 MiB spare must fit under the cap."""
    path = Path(root) / PREFLIGHT_MANIFEST[0]
    if path.is_symlink() or not path.is_file() or P.sha256_file(path) != PREFLIGHT_MANIFEST[1]:
        raise ValueError('pair preflight manifest differs')
    manifest = json.loads(path.read_text())
    arms = {a['name']: a for a in manifest.get('arms', [])}
    arm = arms.get(T.VERIFY_ARM) or {}
    peak = (arm.get('memory') or {}).get('sampled_peak_conservative_bytes')
    if manifest.get('status') != 'passed' or arm.get('status') != 'completed' or type(peak) is not int:
        raise ValueError('passing preflight with a completed arm-d memory measurement required')
    if peak + P.SPARE_MIB * P.MIB > P.MAXIMUM_TOTAL_DEVICE_MIB * P.MIB:
        raise ValueError('preflight arm-d peak does not leave the 512 MiB spare under the cap')
    return dict(path=str(path), sha256=PREFLIGHT_MANIFEST[1], arm=T.VERIFY_ARM, sampled_peak_conservative_bytes=peak,
                use=('memory admission basis; gradient accumulation reuses native .grad buffers, so 256 microsteps '
                     'do not add device memory over 32; sampled telemetry can miss brief spikes'))


def expected_authorization(dry_sha, dry, qa_sha):
    return dict(task_id=GPU_TASK_ID, code_task_id=CODE_TASK_ID, kind=T.VERIFY_KIND, label=T.VERIFY_LABEL,
                arm=T.VERIFY_ARM, config_sha256=P.digest(T.verification_config()), plan_sha256=dry['plan_sha256'],
                dry_run_sha256=dry_sha, qa_receipt_sha256=qa_sha, preflight_evidence_sha256=PREFLIGHT_MANIFEST[1],
                host_boundary_sha256=P.HOST_BOUNDARY[1], scoped_router_config_sha256=P.SCOPED_ROUTER_CONFIG[1],
                post_load_seconds=P.POSTLOAD_SECONDS, overall_seconds=P.OVERALL_SECONDS,
                maximum_total_device_mib=P.MAXIMUM_TOTAL_DEVICE_MIB, freshness_seconds=P.FRESHNESS_SECONDS,
                spare_mib=P.SPARE_MIB,
                reserves=dict(host_shutdown=P.HOST_SHUTDOWN_RESERVE, host_receipt=P.HOST_RECEIPT_RESERVE,
                              child_exit=P.CHILD_EXIT_RESERVE, finalization=P.FINALIZATION_RESERVE),
                microbatch_origins=T.MICROBATCH_ORIGINS, effective_batch=T.EFFECTIVE_BATCH,
                scratch_updates=T.VERIFY_UPDATES, development_timing_origins=len(dry['plan']['development_timing']['origins']),
                development_scoring=False, pilot_updates=0, scratch_only=True, promotion=False, no_retry=True,
                launches=1, host_approval=P.HOST_APPROVAL)


def verify_qa(root=ROOT):
    """Exact-scope independent PASS with no open conditions (router identity checked separately)."""
    receipt = S._load(QA_RECEIPT)
    if (receipt.get('status') != 'PASS' or receipt.get('open_conditions') != []
            or receipt.get('task_id') != CODE_TASK_ID or receipt.get('qa_task_id') != QA_TASK_ID
            or not isinstance(receipt.get('reviewer_actor'), str)
            or set(receipt.get('source_hashes', {})) != set(T.SOURCES)):
        raise ValueError('independent PASS receipt must bind the exact reviewed task, reviewer and source scope')
    if receipt['source_hashes'] != T.source_hashes(root):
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
    config = T.verification_config()
    if (dry.get('status') != 'passed' or dry.get('mode') != 'cpu_dry_run' or dry.get('cuda_initialized') is not False
            or dry.get('config') != config or dry.get('config_sha256') != P.digest(config)
            or not isinstance(dry.get('plan'), dict) or dry.get('plan_sha256') != P.digest(dry['plan'])):
        raise ValueError('passing CPU dry-run bound to the current config required')
    if dry.get('sources') != sources:
        raise ValueError('dry-run was not produced from the reviewed sources (stale)')
    if dry.get('code_root') != str(ROOT) or dry.get('data_root') != str(DATA):
        raise ValueError('dry-run must come from the main checkout')
    if (dry.get('full_verify') or {}).get('sha256') != P.FULL_VERIFY[1]:
        raise ValueError('dry-run full-verify binding differs')
    if (dry.get('preflight_evidence') or {}).get('sha256') != PREFLIGHT_MANIFEST[1]:
        raise ValueError('dry-run preflight evidence binding differs')
    if (dry.get('stop_receipt') or {}).get('sha256') != P.sha256_file(DATA / STOP_RECEIPT):
        raise ValueError('dry-run stop-receipt binding differs')
    double = dry.get('double') or {}
    if (double.get('status') != 'passed' or double.get('arms') != sorted(T.ARMS)
            or double.get('development_timing_measured') != list(T.DEV_TIMING_ORDER)):
        raise ValueError('dry-run must include the passing CPU double of the verification and every arm')
    if P.digest(T.verification_plan(sets)) != dry['plan_sha256']:
        raise ValueError('recomputed plan differs from the bound dry-run plan')   # forged plan stops before any lock
    if T.validate_verification_batches(sets, dry['plan']) != dry.get('batch_validation'):
        raise ValueError('dry-run batch validation differs')
    return dry, sha


def verify_authorization(dry_sha, dry, qa_sha):
    auth = S._load(AUTHORIZATION)
    for key, value in expected_authorization(dry_sha, dry, qa_sha).items():
        if auth.get(key) != value:
            raise ValueError('GPU authorization differs: ' + key)
    from crypto_predictor.claude_runtime import parse_actor
    parse_actor(auth.get('operator_agent_id'))
    return auth


def static_bindings(sets):
    """Content checks that need no router: identical before the lock and again under it."""
    receipt = verify_qa()
    sources = receipt['source_hashes']
    dry, dry_sha = verify_dry_run(sets, sources)
    qa_sha = P.sha256_file(QA_RECEIPT)
    auth = verify_authorization(dry_sha, dry, qa_sha)
    S.verify_host_boundary()
    S.scoped_config()
    from scripts.highres_probe import validate_stop_receipt
    validate_stop_receipt(S._load(DATA / STOP_RECEIPT))
    bound = dict(sources=sources, binding_sources=binding_sources(),
                 qa_receipt=dict(path=str(QA_RECEIPT), sha256=qa_sha), reviewer_actor=receipt['reviewer_actor'],
                 dry_run=dict(path=str(DRY_RUN), sha256=dry_sha),
                 authorization=dict(path=str(AUTHORIZATION), sha256=P.sha256_file(AUTHORIZATION)),
                 operator_agent_id=auth['operator_agent_id'],
                 preflight_evidence=validate_preflight_evidence(DATA),
                 full_verify=P.validate_full_verify(DATA / P.FULL_VERIFY[0]),
                 stop_receipt=dict(path=str(DATA / STOP_RECEIPT), sha256=P.sha256_file(DATA / STOP_RECEIPT)),
                 host_boundary=dict(path=P.HOST_BOUNDARY[0], sha256=P.HOST_BOUNDARY[1]),
                 scoped_router_config=dict(path=P.SCOPED_ROUTER_CONFIG[0], sha256=P.SCOPED_ROUTER_CONFIG[1]),
                 config_sha256=dry['config_sha256'], plan_sha256=dry['plan_sha256'], data=P.preprocessing_record(sets))
    return dry, bound


# ---------------------------------------------------------------- router bindings (scoped config only)

def verify_approvals(router, reviewer_actor):
    """Formal approvals under the scoped router, root bytes == approved worktree bytes, distinct reviewer."""
    record = {}
    for task in sorted(set(BYTE_BOUND_APPROVALS) | set(STATUS_APPROVALS)):
        status = router.status(task)
        if status.get('independently_approved') is not True:
            raise RuntimeError('required formal approval missing or invalidated: ' + task)
        record[task] = dict(status=status['status'], independently_approved=True,
                            agent_id=(status.get('invocation') or {}).get('agent_id'))
    verify_byte_bindings()
    qa = router.status(QA_TASK_ID)
    producer = record[CODE_TASK_ID]['agent_id']
    reviewer = (qa.get('invocation') or {}).get('agent_id')
    if qa.get('status') != 'verified' or not reviewer or not producer or reviewer == producer:
        raise RuntimeError('distinct verified reviewer invocation required')
    if reviewer != reviewer_actor:
        raise RuntimeError('QA receipt reviewer differs from the router-recorded reviewer')
    record[QA_TASK_ID] = dict(status=qa['status'], agent_id=reviewer)
    return record


def verify_byte_bindings(approved_root=None, current_root=None, mapping=None):
    """Current code bytes == the router-approved worktree snapshot bytes (code only, never docs)."""
    approved_root = ROOT if approved_root is None else Path(approved_root)
    current_root = ROOT if current_root is None else Path(current_root)
    checked = []
    for task, (worktree, files) in (BYTE_BOUND_APPROVALS if mapping is None else mapping).items():
        if not files or any(name.startswith('docs/') for name in files):
            raise RuntimeError('byte binding must cover code files only: ' + task)
        for name in files:
            approved, current = approved_root / worktree / name, current_root / name
            if (approved.is_symlink() or current.is_symlink() or not approved.is_file() or not current.is_file()
                    or approved.read_bytes() != current.read_bytes()):
                raise RuntimeError('root source differs from the router-approved worktree bytes: ' + name)
            checked.append(name)
    return checked


def child_environment(environ=None):
    """Child environment without secret-bearing variables (names only are matched; values never read)."""
    environ = os.environ if environ is None else environ
    kept = {k: v for k, v in environ.items() if not any(m in k.upper() for m in SECRET_MARKERS)}
    kept.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    return kept


def validate_gpu_task(task):
    if (not isinstance(task, dict) or task.get('task_id') != GPU_TASK_ID or task.get('owner') != 'systems'
            or task.get('gpu') is not True or CODE_TASK_ID not in set(task.get('dependencies') or ())):
        raise ValueError('GPU task contract must be the systems-owned verification with the reviewed code dependency')
    return task


def route_and_invoke(router, operator):
    """Existing trusted mechanism: approved-host route, then actual invocation identity."""
    route = router.prepare(validate_gpu_task(S._load(GPU_TASK)), live=True)
    approved = route['approved_route']
    if approved.get('task_id') != GPU_TASK_ID or approved.get('specialist') != 'systems':
        raise RuntimeError('approved route is not the systems verification route')
    S.exclusive_json(ROUTE, route)
    identity = router.record_invocation(GPU_TASK_ID, operator['agent_id'], operator.get('runtime_path'))
    S.exclusive_json(IDENTITY, identity)
    if identity.get('agent_id') != operator['agent_id'] or identity.get('actual_model') != approved['model']:
        raise RuntimeError('operator runtime does not match the effective route; do not launch')
    if identity.get('actual_reasoning_effort') not in (None, approved['reasoning_effort']):
        raise RuntimeError('operator effort differs from the effective route; do not launch')
    return route, identity


def verify_invoked(router, operator_agent_id):
    status = router.status(GPU_TASK_ID)
    if status.get('status') != 'invoked' or (status.get('invocation') or {}).get('agent_id') != operator_agent_id:
        raise RuntimeError('GPU task is not the recorded invocation of the authorized operator')
    return dict(status=status['status'], agent_id=operator_agent_id)


# ---------------------------------------------------------------- CPU dry run

def _double_arms(sets, out):
    """Every trainable arm: one complete 256-set update, commit and strict resume on the CPU double."""
    from crypto_predictor.asset_set_optim import SetGPUAccumulatedCPUAdamW
    result = {}
    for arm in sorted(T.ARMS):
        context, rank = T.ARMS[arm]
        config = T.trainer_config(arm, kind='cpu_double_arm_check', label='CPU double code-path check; not evidence',
                                  updates=1, development_updates=(), checkpoint_every=1)
        root = T.open_window(out / arm)
        model = P.tiny_double(rank); optimizer = SetGPUAccumulatedCPUAdamW(model)
        binding = T.bindings(sets, config, model, sources=binding_sources())
        progress = T.initial_progress(config, binding, sets, window=T.window_record('double-1', output=root))
        window = T.run_window(model=model, optimizer=optimizer, sets=sets, config=config, binding=binding,
                              progress=progress, output=root, additional_update_limit=1)
        model = P.tiny_double(rank); optimizer = SetGPUAccumulatedCPUAdamW(model)
        restored, _ = T.load_resume(root / 'latest.json', model, optimizer, sets=sets, config=config, binding=binding)
        result[arm] = dict(context=context, adapter_rank=rank, stop_reason=window['stop_reason'],
                           updates=restored['updates'], counters=restored['counters'],
                           resumed_progress_equal=P.digest(restored) == P.digest(progress))
        if restored['updates'] != 1 or not result[arm]['resumed_progress_equal']:
            raise RuntimeError('CPU double arm check failed: ' + arm)
    return result


def dry_run(report_path, with_double=False):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise SystemExit('dry-run requires CUDA_VISIBLE_DEVICES= (empty); it never touches a GPU')
    data = S.shared_root(ROOT)
    report_path = Path(report_path).resolve()
    output = (data / T.RUN_DIR / T.OUTPUT_NAME).resolve()
    if report_path == output or output in report_path.parents:
        raise ValueError('dry-run report must not be inside the GPU output directory')
    if report_path.exists():
        raise FileExistsError('dry-run report exists; never overwritten')
    started = time.monotonic()
    from scripts.highres_probe import validate_stop_receipt
    config = T.verification_config()
    report = dict(status='running', mode='cpu_dry_run', kind=T.VERIFY_KIND, label=T.VERIFY_LABEL, created_at=S.now(),
                  code_root=str(ROOT), data_root=str(data), config=config, config_sha256=P.digest(config),
                  sources=T.source_hashes(ROOT), authorization_note='a dry-run report alone is not execution authorization')
    report['full_verify'] = P.validate_full_verify(data / P.FULL_VERIFY[0])
    report['preflight_evidence'] = validate_preflight_evidence(data)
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
    plan = T.verification_plan(sets)
    report['plan'] = plan
    report['plan_sha256'] = P.digest(plan)
    report['batch_validation'] = T.validate_verification_batches(sets, plan)
    report['sequence_estimate'] = T.sequence_estimate()
    import torch
    if with_double:
        from crypto_predictor.asset_set_optim import SetGPUAccumulatedCPUAdamW
        torch.set_num_threads(1)
        out = report_path.parent / (report_path.stem + '-double')
        out.mkdir(parents=False, exist_ok=False)
        verification = {}
        T.run_verification(sets=sets, plan=plan, build_model=P.tiny_double, build_optimizer=SetGPUAccumulatedCPUAdamW,
                           release=gc.collect, output=T.open_window(out / 'verification'), report=verification,
                           commit=lambda: None, sources=binding_sources())
        v = verification['verification']
        report['double'] = dict(
            status='passed' if verification['status'] == 'passed' else 'failed', arms=sorted(T.ARMS),
            verification_status=verification['status'], reload_checks=v['reload']['checks'],
            update_2_checks=v['update_2_checks'],
            development_timing_measured=verification['development_timing_measured'],
            development_valid_cells={e['arm']: e['result']['valid_cells'] for e in verification['development_timing']
                                     if e.get('status') == 'completed'},
            arm_checks=_double_arms(sets, out), output=str(out),
            note='lightweight CPU double on real inputs; exercises the code path only; timings are not throughput evidence')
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

def child_precheck():
    """Under the inherited lock: recheck every mutable condition before any output or CUDA."""
    launch = S._load(LAUNCH)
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
    router = S.status_router()
    approvals = verify_approvals(router, bound['reviewer_actor'])
    invoked = verify_invoked(router, bound['operator_agent_id'])
    return dict(launch=launch, schedule=schedule, sets=sets, plan=dry['plan'], bindings=bound,
                approvals=approvals, invoked=invoked)


def run():
    S.require_project_root()
    from scripts.gpu_probe import require_launcher_lock
    lock = require_launcher_lock()        # without the inherited lock: refuse, write nothing
    try:
        checked = child_precheck()
    except Exception as error:
        S.exclusive_json(PRECHECK_FAILURE, dict(status='failed', stage='child_precheck_under_lock', at=S.now(),
                                                error_type=type(error).__name__, error=str(error),
                                                traceback=traceback.format_exc(), cuda_initialized=False,
                                                model_loaded=False, promotion=False, no_retry=True))
        raise
    schedule, sets, plan = checked['schedule'], checked['sets'], checked['plan']
    child_deadline = schedule['child_deadline_monotonic']
    OUTPUT.mkdir(parents=False, exist_ok=False)
    report = dict(status='running', mode='real_fit_scratch_resume_verification', kind=T.VERIFY_KIND, label=T.VERIFY_LABEL,
                  created_at=S.now(), pid=os.getpid(), scratch_only=True, promotion=False, performance_claim=False,
                  pilot_updates=0, pilot_initialization=False, development_scoring=False, stop_reasons=[], lock=lock,
                  schedule=schedule, bindings=checked['bindings'], approvals=checked['approvals'],
                  invocation=checked['invoked'], launch_receipt=dict(path=str(LAUNCH), sha256=P.sha256_file(LAUNCH)))
    def commit():
        durable_json(OUTPUT / 'manifest.json', report)
    def terminate(signum, frame):
        raise S.HostTermination('host SIGTERM at the overall deadline (signal %d)' % signum)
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
        needed = LOAD_ESTIMATE_SECONDS + T.sequence_estimate()['total'] + P.FINALIZATION_RESERVE
        if child_deadline - clock() < needed:
            report['stop_reasons'].append('insufficient_overall_budget_before_load')
            report.update(status='stopped_not_admitted', required_seconds_before_load=needed)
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
                summary = S.telemetry_summary(sampler.samples[start:])
                summary.update(end_conservative_bytes=sample['total_bytes'] - sample['free_bytes'],
                               torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                               torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                               window_seconds=clock() - opened,
                               limit='whole-device telemetry sampled every 0.1 s; brief spikes can be missed')
                return summary
            return stop
        def allocated():
            torch.cuda.synchronize()
            return torch.cuda.memory_allocated()
        deadline = P.work_deadline(watchdog.deadline, child_deadline)
        report['work_deadline_monotonic'] = deadline
        T.run_verification(sets=sets, plan=plan, build_model=build_model, build_optimizer=SetGPUAccumulatedCPUAdamW,
                           release=release, output=OUTPUT, report=report, commit=commit,
                           sources=checked['bindings']['binding_sources'], device='cuda', check=check,
                           synchronize=torch.cuda.synchronize, clock=clock, deadline=deadline,
                           memory_window=memory_window, frozen_fingerprint=frozen_before, allocated=allocated,
                           full_verify_sha256=P.FULL_VERIFY[1])
        check(); frozen_after = frozen_base_fingerprint(SimpleNamespace(backbone=backbone)); check()
        report['frozen_base'] = dict(before=frozen_before, after=frozen_after, unchanged=frozen_before == frozen_after,
                                     per_checkpoint='each checkpoint and the strict reload compared with before')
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
                report['telemetry_summary'] = S.telemetry_summary(report['telemetry']['samples'])
            except Exception as cleanup_error:
                report.setdefault('cleanup_errors', []).append(str(cleanup_error))
        if report.get('cleanup_errors') and report['status'] != 'failed':
            report.update(status='failed', error_type='CleanupError', error='; '.join(report['cleanup_errors']))
        finished = clock()
        report.update(finished_at=S.now(), finished_monotonic=finished,
                      seconds_before_child_deadline=child_deadline - finished,
                      seconds_before_host_terminate=schedule['terminate_at_monotonic'] - finished)
        commit()
        if watchdog is not None:
            watchdog.finish()
    return EXIT_PASSED if report['status'] == 'passed' else EXIT_STOPPED


# ---------------------------------------------------------------- host launch

def cleanup_receipt(launcher_pid, schedule):
    """Read-only host checks after exit, bounded by what remains of the overall budget."""
    manifest_path = OUTPUT / 'manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    processes = dict(launcher=S._process_absent(launcher_pid), verification=S._process_absent(manifest.get('pid')),
                     telemetry=S._process_absent(manifest.get('telemetry_worker_pid')))
    reacquired = S._lock_reacquired()
    def budget():
        return min(P.NVIDIA_SMI_TIMEOUT, (schedule['overall_deadline_monotonic'] - clock() - 1.) / 2)
    query = S._query(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader'], budget())
    memory = S._query(['nvidia-smi', '--query-gpu=memory.used,memory.total,memory.free',
                       '--format=csv,noheader,nounits'], budget())
    absent = all(v is not False for v in processes.values())
    checkpoints = sorted({c['sha256'] for key in ('window_update_1', 'window_update_2')
                          for c in ((manifest.get('verification') or {}).get(key) or {}).get('checkpoints', [])})
    finished = clock()
    return dict(status='PASS' if absent and reacquired else 'FAIL', checked_at=S.now(),
                processes_absent=processes, lock_reacquired_nonblocking=reacquired,
                compute_apps=query, device_memory=memory, manifest_status=manifest.get('status'),
                verification_status=(manifest.get('verification') or {}).get('status'),
                development_timing_measured=manifest.get('development_timing_measured'),
                manifest_sha256=P.sha256_file(manifest_path) if manifest_path.is_file() else None,
                scratch_checkpoints=checkpoints, overall_wall_seconds=finished - schedule['opened_monotonic'],
                within_overall_cap=finished <= schedule['overall_deadline_monotonic'],
                promotion=False, note='host-side read-only checks after exit; nvidia-smi only, no CUDA context')


def launch():
    opened = clock()
    schedule = P.schedule(opened)
    P.require_system_monotonic()
    S.require_project_root()
    prior = [str(p) for p in evidence_paths() if p.exists() or p.is_symlink()]
    if prior:
        raise RuntimeError('prior launch evidence exists; no automatic retry: ' + ', '.join(prior))
    # ---- everything below runs BEFORE the GPU lock; a forged/stale artifact stops here.
    stores, sets = open_sets()
    dry, bound = static_bindings(sets)
    approvals = verify_approvals(S.status_router(), bound['reviewer_actor'])
    operator = S._load(OPERATOR)
    if operator.get('agent_id') != bound['operator_agent_id']:
        raise RuntimeError('operator differs from the authorized operator')
    route, identity = route_and_invoke(S.host_router(), operator)
    needed = LOAD_ESTIMATE_SECONDS + T.sequence_estimate()['total'] + P.FINALIZATION_RESERVE
    if schedule['child_deadline_monotonic'] - clock() < needed:
        raise TimeoutError('pre-lock validation consumed the overall budget; not launched')
    command = [str(PYTHON), str(ROOT / 'scripts/gpu_job.py'), '--nonblocking', '--',
               str(PYTHON), str(ROOT / 'scripts/pair_trainer.py'), 'run']
    S.exclusive_json(LAUNCH, dict(
        schema='pair_trainer_verification_launch_v1', kind=T.VERIFY_KIND, label=T.VERIFY_LABEL, created_at=S.now(),
        command=command, output=str(OUTPUT), schedule=schedule, bindings=bound, bindings_sha256=P.digest(bound),
        approvals=approvals, operator_agent_id=operator['agent_id'],
        route=dict(path=str(ROUTE), source=route.get('source'), approved_route=route['approved_route']),
        route_sha256=P.sha256_file(ROUTE), identity_sha256=P.sha256_file(IDENTITY),
        actual_model=identity.get('actual_model'), actual_reasoning_effort=identity.get('actual_reasoning_effort'),
        host_approval=P.HOST_APPROVAL, child_environment='secret-bearing variables removed (*KEY*, *TOKEN*, '
        '*SECRET*, *PASSWORD*, *CREDENTIAL*)', scratch_only=True, promotion=False, no_retry=True))
    environment = child_environment()
    started = S.now()
    terminated = cleanup_unconfirmed = False
    with LOG.open('x') as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=environment,
                                   start_new_session=True)
        S.exclusive_json(PROCESS, dict(pid=process.pid, started_at=started, started_monotonic=clock()))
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
    S.exclusive_json(EXECUTION, dict(exit_code=code, started_at=started, finished_at=S.now(),
                                     wall_seconds=clock() - opened, terminated_by_host_deadline=terminated,
                                     schedule=schedule, cleanup_unconfirmed=cleanup_unconfirmed, command=command,
                                     scratch_only=True, promotion=False, no_retry=True))
    if cleanup_unconfirmed:
        raise RuntimeError('host cleanup unconfirmed; inspect launch evidence; do not relaunch')
    receipt = cleanup_receipt(process.pid, schedule)
    S.exclusive_json(CLEANUP, receipt)
    print(json.dumps(dict(exit_code=code, cleanup=receipt['status'], output=str(OUTPUT),
                          within_overall_cap=receipt['within_overall_cap'])))
    return code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='mode', required=True)
    dry = sub.add_parser('dry-run')
    dry.add_argument('--report', required=True)
    dry.add_argument('--with-double', action='store_true')
    sub.add_parser('launch'); sub.add_parser('run')
    args = parser.parse_args(argv)
    if args.mode == 'dry-run':
        dry_run(args.report, args.with_double); return 0
    if args.mode == 'launch':
        return launch()
    return run()


if __name__ == '__main__':
    raise SystemExit(main())
