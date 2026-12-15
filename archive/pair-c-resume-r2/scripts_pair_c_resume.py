#!/usr/bin/env python3
"""One fixed, reviewed continuation of the pair C-rate run: committed update 12 -> 24 (scratch only).

  dry-run --frozen-plan PATH --report PATH [--with-double]
          CPU only (CUDA_VISIBLE_DEVICES empty). Static checks; parent evidence (sha256-bound, read-only) incl. a
          memory-mapped inspection of the parent u12 checkpoint's saved optimizer groups, moments and RNG; the
          resume-aware references recomputed from the parent records; then, BEFORE the CPU double executes
          anything, writes the frozen plan; then the dry-run report bound to it. Never overwritten.
  launch  host wrapper, at most once: validates wrapper bytes, frozen plan, receipts, dry-run, authorization
          (including the explicit memory-admission decision), parent evidence, BTC/ETH stat identities, approvals,
          route and invocation BEFORE the lock, then scripts/gpu_job.py --nonblocking -- this script run
  run     GPU child; only under gpu_job.py (inherited lock FD); rechecks every binding under the lock

Expected host invocation (reviewed key wrapper, bound by sha256 with its accurate behaviour text):
  .venv-backbone/bin/python runs/pair-trainer-v1/with_key.py <abs .venv-backbone/bin/python> \
      <abs scripts/pair_c_resume.py> launch

Adapted from the reviewed C-run launcher (scripts/pair_c_run.py; its helpers are imported unchanged where they
are path-independent). Unchanged: systems launcher, .gpu.lock via gpu_job.py, 11,100 MiB cap, 3 s freshness,
reserve structure, 2,400 / 3,000 s caps with the reviewed WindowGuardedWatchdog, direct-I/O Phi-4 verification
before the load, store evidence mode, frozen-base checks, secret-stripped child environment, no retry.
Changed (versioned in crypto_predictor/pair_c_resume.py): run directory, task IDs, the strict resume from the
parent u12 checkpoint (no fresh initialization), the ConsumptionLagGuard and guarded release, the memory
admission record (BLOCKED on the measured basis; the in-window rule only under an explicit authorization field).
"""
import argparse
import gc
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from crypto_predictor import pair_preflight as P
from crypto_predictor import pair_trainer as T
from crypto_predictor import pair_c_run as C
from crypto_predictor import pair_c_resume as R
from scripts import pair_preflight as S       # reviewed lifecycle/router helpers, reused unchanged
from scripts import pair_trainer as TS        # reviewed trainer launcher helpers, reused unchanged
from scripts import pair_c_run as CS          # reviewed C-run launcher: path-independent helpers reused unchanged
from scripts.highres_probe import durable_json

DATA = ROOT
RUN_DIR = R.RUN_DIR
RUN = ROOT / RUN_DIR
PARENT_OUTPUT = ROOT / R.PARENT_OUTPUT
# Preserved evidence: never an output (the parent run is read by sha256 only).
PROTECTED_RUN_DIRS = CS.PROTECTED_RUN_DIRS + (R.PARENT_RUN_DIR,)
OUTPUT = RUN / R.OUTPUT_NAME
QA_RECEIPT = RUN / 'code-qa-receipt.json'
AUTHORIZATION = RUN / 'gpu-authorization.json'
FROZEN_PLAN = RUN / 'frozen-plan.json'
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
PYTHON = ROOT / '.venv-backbone/bin/python'
EXIT_PASSED, EXIT_STOPPED = 0, 4
CODE_TASK_ID, QA_TASK_ID, GPU_TASK_ID = R.CODE_TASK_ID, R.QA_TASK_ID, R.GPU_TASK_ID
WORKTREE = R.WORKTREE
AUTHORIZATION_SCHEMA = 'pair_c_resume_gpu_authorization_v1'
DRY_RUN_SCHEMA = 'pair_c_resume_dry_run_v1'
LAUNCH_SCHEMA = 'pair_c_resume_launch_v1'
FROZEN_FILE_SCHEMA = 'pair_c_resume_frozen_plan_file_v1'
WEIGHTS_VERIFIER = dict(CS.WEIGHTS_VERIFIER)
BYTE_BOUND_APPROVALS = dict(CS.BYTE_BOUND_APPROVALS, **{CODE_TASK_ID: (WORKTREE, R.CODE_FILES)})
STATUS_APPROVALS = CS.STATUS_APPROVALS
WRAPPER, WRAPPER_BEHAVIOUR, HOST_APPROVAL = CS.WRAPPER, CS.WRAPPER_BEHAVIOUR, CS.HOST_APPROVAL
PROVIDER_KEY, PROHIBITED_MARKERS, STOP_RECEIPT = CS.PROVIDER_KEY, CS.PROHIBITED_MARKERS, CS.STOP_RECEIPT
WEIGHTS, PRIOR_VERIFICATION, REVERIFY = CS.WEIGHTS, CS.PRIOR_VERIFICATION, CS.REVERIFY
prohibited_name_diagnostic = CS.prohibited_name_diagnostic
outcome_of_record = CS.outcome_of_record        # same final statuses (pair_c_run.FINAL_STATUSES)
# Memory admission modes the authorization must name explicitly (launch-time admission is BLOCKED).
MEMORY_MODES = ('blocked', 'in_window_measured_v1')
clock = time.monotonic


def evidence_paths():
    return [globals()[name] for name in LAUNCH_EVIDENCE]


def input_paths():
    return [QA_RECEIPT, AUTHORIZATION, FROZEN_PLAN, DRY_RUN, GPU_TASK, OPERATOR]


# ---------------------------------------------------------------- path guards

def refuse_protected_path(path):
    candidates = {Path(os.path.abspath(path)), Path(os.path.realpath(path))}
    bases = {ROOT, DATA, S.shared_root(ROOT)}
    roots = {Path(os.path.abspath(base / d)) for base in bases for d in PROTECTED_RUN_DIRS}
    roots |= {Path(os.path.realpath(r)) for r in roots}
    for candidate in candidates:
        if any(candidate == r or r in candidate.parents for r in roots):
            raise ValueError('preserved evidence is never a resume input or output: ' + str(path))
    return path


def require_run_path(path):
    refuse_protected_path(RUN)
    refuse_protected_path(path)
    if Path(os.path.abspath(RUN)) not in Path(os.path.abspath(path)).parents:
        raise ValueError('resume evidence must lie under ' + str(RUN) + ': ' + str(path))
    return path


def require_layout():
    for path in input_paths() + evidence_paths():
        require_run_path(path)
    return True


def _load_run(path):
    return S._load(require_run_path(path))


def binding_set():
    return dict(schema=DRY_RUN_SCHEMA, run_dir=RUN_DIR, output=RUN_DIR + '/' + R.OUTPUT_NAME,
                parent_output=R.PARENT_OUTPUT, code_task_id=CODE_TASK_ID, qa_task_id=QA_TASK_ID,
                gpu_task_id=GPU_TASK_ID, worktree=WORKTREE, authorization_schema=AUTHORIZATION_SCHEMA,
                launch_schema=LAUNCH_SCHEMA, frozen_plan_schema=R.FROZEN_SCHEMA, frozen_file_schema=FROZEN_FILE_SCHEMA,
                frozen_plan_path=RUN_DIR + '/frozen-plan.json', weights_verifier=dict(WEIGHTS_VERIFIER),
                run_sources=list(R.RUN_SOURCES), plan_document=R.PLAN_DOCUMENT,
                byte_bound_approvals={t: [w, list(f)] for t, (w, f) in sorted(BYTE_BOUND_APPROVALS.items())},
                status_approvals=list(STATUS_APPROVALS), window=R.window_limits(), memory_modes=list(MEMORY_MODES),
                reverify=dict(path=REVERIFY[0], sha256=REVERIFY[1]),
                protected=dict(run_dirs=list(PROTECTED_RUN_DIRS),
                               rule='preserved unchanged; never an output (bound evidence read by sha256 only)'))


def open_sets(root=None):
    return CS.open_sets(root)


def binding_sources():
    return T.source_hashes(ROOT, R.BINDING_SOURCES)


def parent_binding_sources():
    return T.source_hashes(ROOT, R.PARENT_BINDING_SOURCES)


verify_wrapper = CS.verify_wrapper
verify_reverify_identities = CS.verify_reverify_identities


# ---------------------------------------------------------------- parent evidence (read-only, sha256-bound)

def _file(path, sha256):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or P.sha256_file(path) != sha256:
        raise ValueError('parent evidence differs from its recorded sha256: ' + str(path))
    return json.loads(path.read_text()) if path.suffix == '.json' else None


def parent_stat(root=None):
    """Stat identities of every parent output file (no hashing): compared before launch and in the cleanup receipt."""
    output = (DATA if root is None else Path(root)) / R.PARENT_OUTPUT
    return {p.name: dict(size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns, ino=p.stat().st_ino)
            for p in sorted(output.iterdir())}


def verify_parent(root=None, *, inspect=True):
    """Parent records by sha256; values copied into pair_c_resume constants recomputed; the u12 checkpoint's saved
    optimizer/RNG inspected memory-mapped (one sha256 of the 1.27 GB file; no hashing campaign)."""
    root = DATA if root is None else Path(root)
    out = root / R.PARENT_OUTPUT
    pointer = _file(out / 'latest.json', R.PARENT['pointer']['sha256'])
    best = _file(out / 'best.json', R.PARENT['best_pointer']['sha256'])
    manifest = _file(out / 'manifest.json', R.PARENT['manifest']['sha256'])
    frozen = _file(root / R.PARENT['frozen_plan']['path'], R.PARENT['frozen_plan']['sha256'])
    cleanup = _file(root / R.PARENT['cleanup_receipt']['path'], R.PARENT['cleanup_receipt']['sha256'])
    if (manifest.get('status') != 'completed' or cleanup.get('status') != 'PASS'
            or cleanup.get('outcome_of_record') != 'completed' or frozen.get('content_sha256') != R.PARENT['frozen_plan']['content_sha256']):
        raise ValueError('parent run is not the completed, cleaned-up C run of record')
    expected = R.expected_from_parent(R.PARENT)
    R.check_parent_pointer(out, expected)
    if best.get('name') != R.PARENT['checkpoint']['name'] or best.get('best') != R.PARENT['best']:
        raise ValueError('parent best pointer differs from the recorded best-selection state')
    summary = {c['name']: c['sha256'] for c in manifest['summary']['checkpoints']}
    if summary != R.PARENT['retained_checkpoints']:
        raise ValueError('parent retained checkpoints differ from the record')
    pseudo = dict(update_events=manifest['window']['update_events'], dev_events=manifest['window']['dev_events'])
    if R.parent_reference_from_records(manifest, pseudo) != R.PARENT_REFERENCE:
        raise ValueError('resume-aware references differ from the parent records')
    if manifest['frozen_base']['after'] != R.PARENT['frozen_base_sha256']:
        raise ValueError('parent frozen-base fingerprint differs')
    rate_groups = {g: v['tensors'] for g, v in manifest['rate_groups'].items()}
    if rate_groups != R.EXPECTED_GROUP_TENSORS or manifest['learning_rates'] != R.EXPECTED_RATES:
        raise ValueError('parent rate groups/rates differ from the record')
    origins = frozen['content']['schedule']['origins_sha256']
    if [u['origins_sha256'] for u in manifest['updates']] != origins:
        raise ValueError('parent consumed origins differ from its frozen schedule')
    record = dict(pointer=dict(R.PARENT['pointer']), best_pointer=dict(R.PARENT['best_pointer']),
                  manifest=dict(R.PARENT['manifest']), frozen_plan=dict(R.PARENT['frozen_plan']),
                  cleanup_receipt=dict(R.PARENT['cleanup_receipt']), schedule_origins_sha256=list(origins),
                  memory=dict(sampled_peak_conservative_bytes=manifest['device_guard']['sampled_peak_conservative_bytes'],
                              torch_peak_allocated_bytes=manifest['memory']['torch_peak_allocated_bytes'],
                              torch_peak_reserved_bytes=manifest['memory']['torch_peak_reserved_bytes']),
                  references_equal=True)
    if record['memory']['sampled_peak_conservative_bytes'] != R.C_RUN_PEAK_BYTES:
        raise ValueError('parent sampled peak differs from the memory record')
    if inspect:
        record['checkpoint'] = R.inspect_parent_checkpoint(out / R.PARENT['checkpoint']['name'], expected=expected,
                                                           expected_group_tensors=R.EXPECTED_GROUP_TENSORS,
                                                           effective_batch=R.EFFECTIVE_BATCH)
    return record


# ---------------------------------------------------------------- frozen plan

def expected_frozen_plan(sets, *, root=None, config=None, parent=None):
    config = R.run_config() if config is None else config
    sources = T.source_hashes(ROOT, R.SOURCES)
    parent = verify_parent(root) if parent is None else parent
    schedule = R.build_schedule(sets, config, parent_origins=parent['schedule_origins_sha256'])
    zero = C.check_zero_return(C.zero_return_record(sets), config)
    evidence = {k: v for k, v in parent.items() if k != 'checkpoint'}
    if 'checkpoint' in parent:
        evidence['checkpoint'] = {k: parent['checkpoint'][k] for k in ('sha256', 'bytes', 'progress_sha256', 'updates',
                                                                       'sampler', 'dev_updates', 'best', 'optimizer',
                                                                       'rng', 'frozen_base_sha256')}
    return R.frozen_plan(config=config, schedule_record=schedule, zero_return=zero, sources=sources,
                         plan_document=dict(path=R.PLAN_DOCUMENT, sha256=sources[R.PLAN_DOCUMENT]),
                         binding_set=binding_set(), parent_evidence=evidence), config


def verify_frozen_plan(sets, parent=None):
    require_run_path(FROZEN_PLAN)
    if FROZEN_PLAN.is_symlink() or not FROZEN_PLAN.is_file():
        raise ValueError('regular frozen plan required')
    sha = P.sha256_file(FROZEN_PLAN)
    stored = json.loads(FROZEN_PLAN.read_text())
    expected, config = expected_frozen_plan(sets, parent=parent)
    if (stored.get('schema') != FROZEN_FILE_SCHEMA or stored.get('cuda_initialized') is not False
            or not isinstance(stored.get('content'), dict)
            or stored.get('content_sha256') != P.digest(stored['content'])):
        raise ValueError('frozen plan file is malformed')
    if stored['content_sha256'] != P.digest(expected):
        differing = sorted(k for k in set(expected) | set(stored['content'])
                           if json.dumps(stored['content'].get(k), sort_keys=True)
                           != json.dumps(expected.get(k), sort_keys=True))
        raise ValueError('frozen plan differs from the current sources/config/schedule/parent: ' + ', '.join(differing))
    return dict(path=str(FROZEN_PLAN), sha256=sha, content_sha256=stored['content_sha256'],
                frozen_at=stored.get('frozen_at')), dict(expected, config=config, content_sha256=stored['content_sha256'])


def freeze(path, frozen, *, code_root, data_root):
    """Write the frozen plan exclusively; an existing file is accepted only if its content is identical."""
    digest = P.digest(frozen)
    if path.exists() or path.is_symlink():
        if path.is_symlink() or not path.is_file():
            raise ValueError('regular frozen plan required: ' + str(path))
        existing = json.loads(path.read_text())
        if (existing.get('schema') != FROZEN_FILE_SCHEMA or existing.get('content_sha256') != digest
                or P.digest(existing.get('content')) != digest or existing.get('cuda_initialized') is not False):
            raise FileExistsError('a different frozen plan exists; never overwritten: ' + str(path))
        return existing, True
    import torch
    record = dict(schema=FROZEN_FILE_SCHEMA, content=frozen, content_sha256=digest, frozen_at=S.now(),
                  frozen_by='scripts/pair_c_resume.py dry-run (CPU)', code_root=str(code_root), data_root=str(data_root),
                  cuda_initialized=torch.cuda.is_initialized(),
                  hashing=('content_sha256 = sha256 of canonical JSON (sorted keys, no NaN) of content; content binds '
                           'config, parent evidence and references, schedule, zero-return, stop criteria, memory and '
                           'guard records, window, estimates, integrity, sources and the binding set; recomputed by '
                           'the launcher before and under the lock'))
    if record['cuda_initialized']:
        raise RuntimeError('CUDA was initialized before the freeze')
    S.exclusive_json(path, record)
    return record, False


# ---------------------------------------------------------------- static bindings

def expected_authorization(dry_sha, dry, qa_sha, frozen, memory_mode):
    if memory_mode not in MEMORY_MODES:
        raise ValueError('authorization must name a memory-admission mode: ' + ', '.join(MEMORY_MODES))
    config = R.run_config()
    return dict(schema=AUTHORIZATION_SCHEMA, task_id=GPU_TASK_ID, code_task_id=CODE_TASK_ID, qa_task_id=QA_TASK_ID,
                run_dir=RUN_DIR, output=RUN_DIR + '/' + R.OUTPUT_NAME, parent_output=R.PARENT_OUTPUT,
                parent_checkpoint=dict(R.PARENT['checkpoint']), parent_pointer_sha256=R.PARENT['pointer']['sha256'],
                weights_verifier=dict(WEIGHTS_VERIFIER), kind=R.KIND, label=R.LABEL, arm=R.ARM,
                config_sha256=P.digest(config), trainer_config_sha256=config['trainer_config_sha256'],
                dry_run_sha256=dry_sha, frozen_plan_sha256=frozen['sha256'],
                frozen_plan_content_sha256=frozen['content_sha256'], stop_criteria_sha256=P.digest(R.STOP_CRITERIA),
                qa_receipt_sha256=qa_sha, reverify_sha256=REVERIFY[1], host_boundary_sha256=P.HOST_BOUNDARY[1],
                scoped_router_config_sha256=P.SCOPED_ROUTER_CONFIG[1],
                key_wrapper=dict(path=WRAPPER[0], sha256=WRAPPER[1], behaviour=WRAPPER_BEHAVIOUR),
                learning_rates=R.rates(), resume_from_update=R.PARENT_UPDATES, updates=R.UPDATES,
                additional_updates=R.ADDITIONAL_UPDATES, development_updates=list(R.NEW_DEVELOPMENT_UPDATES),
                schedule_origins_sha256=dry['frozen_schedule_origins_sha256'], effective_batch=R.EFFECTIVE_BATCH,
                microbatch_origins=T.MICROBATCH_ORIGINS, fresh_start=False, sampler_restart=False,
                checkpoints=dict(retained=True, maximum_files=R.RETAINED_CHECKPOINTS_MAXIMUM, roles=list(T.ROLES)),
                post_load_seconds=R.POSTLOAD_SECONDS, overall_seconds=R.OVERALL_SECONDS,
                maximum_total_device_mib=P.MAXIMUM_TOTAL_DEVICE_MIB, freshness_seconds=P.FRESHNESS_SECONDS,
                spare_mib=P.SPARE_MIB, memory_admission=dict(mode=memory_mode, launch_verdict=R.MEMORY['verdict'],
                                                             rebased=R.MEMORY['rebased']),
                guard=dict(version=R.GUARD['version'], consumption_lag_seconds=P.FRESHNESS_SECONDS),
                reserves=dict(host_shutdown=P.HOST_SHUTDOWN_RESERVE, host_receipt=P.HOST_RECEIPT_RESERVE,
                              child_exit=P.CHILD_EXIT_RESERVE, finalization=P.FINALIZATION_RESERVE),
                development_scoring='dev split only (updates 16/20/24); calibration, validation and holdout untouched',
                pilot_updates=0, pilot_initialization=False, scratch_only=True, promotion=False, no_retry=True,
                launches=1, integrity_not_attested=R.INTEGRITY['not_attested'], host_approval=HOST_APPROVAL)


def verify_qa(root=ROOT):
    receipt = _load_run(QA_RECEIPT)
    if (receipt.get('status') != 'PASS' or receipt.get('open_conditions') != []
            or receipt.get('task_id') != CODE_TASK_ID or receipt.get('qa_task_id') != QA_TASK_ID
            or not isinstance(receipt.get('reviewer_actor'), str)
            or set(receipt.get('source_hashes', {})) != set(R.SOURCES)):
        raise ValueError('independent PASS receipt must bind the exact reviewed task, reviewer and source scope')
    if receipt['source_hashes'] != T.source_hashes(root, R.SOURCES):
        raise ValueError('reviewed source changed after PASS')
    report = Path(refuse_protected_path(receipt['report_path']))
    if report.is_symlink() or not report.is_file() or P.sha256_file(report) != receipt['report_sha256']:
        raise ValueError('reviewed QA report changed')
    return receipt


def verify_dry_run(sets, sources, frozen, content):
    require_run_path(DRY_RUN)
    if DRY_RUN.is_symlink() or not DRY_RUN.is_file():
        raise ValueError('regular dry-run report required')
    sha = P.sha256_file(DRY_RUN)
    dry = json.loads(DRY_RUN.read_text())
    config = R.run_config()
    if (dry.get('status') != 'passed' or dry.get('mode') != 'cpu_dry_run' or dry.get('cuda_initialized') is not False
            or dry.get('config') != config or dry.get('config_sha256') != P.digest(config)):
        raise ValueError('passing CPU dry-run bound to the current config required')
    if dry.get('schema') != DRY_RUN_SCHEMA or dry.get('binding_set') != binding_set():
        raise ValueError('dry-run is not bound to the resume directory, task IDs and window')
    if dry.get('sources') != sources:
        raise ValueError('dry-run was not produced from the reviewed sources (stale)')
    if dry.get('code_root') != str(ROOT) or dry.get('data_root') != str(DATA):
        raise ValueError('dry-run must come from the main checkout')
    if (dry.get('frozen_plan') or {}).get('sha256') != frozen['sha256'] or \
            (dry.get('frozen_plan') or {}).get('content_sha256') != frozen['content_sha256']:
        raise ValueError('dry-run frozen-plan binding differs')
    if dry.get('frozen_schedule_origins_sha256') != content['schedule']['origins_sha256']:
        raise ValueError('dry-run schedule differs from the frozen plan')
    if (dry.get('full_verify') or {}).get('sha256') != P.FULL_VERIFY[1]:
        raise ValueError('dry-run full-verify binding differs')
    if (dry.get('stop_receipt') or {}).get('sha256') != P.sha256_file(DATA / STOP_RECEIPT):
        raise ValueError('dry-run stop-receipt binding differs')
    if (dry.get('key_wrapper') or {}).get('sha256') != WRAPPER[1]:
        raise ValueError('dry-run key-wrapper binding differs')
    double = dry.get('double') or {}
    if (double.get('status') != 'completed' or double.get('resumed_from_update') != R.PARENT_UPDATES
            or double.get('refusals_ok') is not True or double.get('equals_uninterrupted') is not True):
        raise ValueError('dry-run must include the passing CPU double of the parent run, the strict resume and refusals')
    return dry, sha


def verify_authorization(dry_sha, dry, qa_sha, frozen):
    auth = _load_run(AUTHORIZATION)
    mode = (auth.get('memory_admission') or {}).get('mode')
    for key, value in expected_authorization(dry_sha, dry, qa_sha, frozen, mode).items():
        if auth.get(key) != value:
            raise ValueError('GPU authorization differs: ' + key)
    if mode != 'in_window_measured_v1':
        raise ValueError('memory admission is BLOCKED (10,593 + 512 > 11,100 MiB); launch requires the explicitly '
                         'authorized in-window measured admission')
    from crypto_predictor.claude_runtime import parse_actor
    parse_actor(auth.get('operator_agent_id'))
    return auth


def static_bindings(sets):
    """Content checks that need no router: identical before the lock and again under it."""
    require_layout()
    wrapper = verify_wrapper()
    receipt = verify_qa()
    sources = receipt['source_hashes']
    parent = verify_parent()
    frozen, content = verify_frozen_plan(sets, parent=parent)
    dry, dry_sha = verify_dry_run(sets, sources, frozen, content)
    qa_sha = P.sha256_file(QA_RECEIPT)
    auth = verify_authorization(dry_sha, dry, qa_sha, frozen)
    S.verify_host_boundary()
    S.scoped_config()
    from scripts.highres_probe import validate_stop_receipt
    validate_stop_receipt(S._load(DATA / STOP_RECEIPT))
    bound = dict(sources=sources, binding_sources=binding_sources(), parent_binding_sources=parent_binding_sources(),
                 key_wrapper=wrapper, key_wrapper_behaviour=WRAPPER_BEHAVIOUR,
                 qa_receipt=dict(path=str(QA_RECEIPT), sha256=qa_sha), reviewer_actor=receipt['reviewer_actor'],
                 frozen_plan=frozen, dry_run=dict(path=str(DRY_RUN), sha256=dry_sha),
                 authorization=dict(path=str(AUTHORIZATION), sha256=P.sha256_file(AUTHORIZATION)),
                 operator_agent_id=auth['operator_agent_id'], memory_mode=auth['memory_admission']['mode'],
                 parent={k: v for k, v in parent.items() if k != 'checkpoint'},
                 parent_checkpoint=parent['checkpoint'], parent_stat=parent_stat(),
                 reverify=verify_reverify_identities(), full_verify=P.validate_full_verify(DATA / P.FULL_VERIFY[0]),
                 stop_receipt=dict(path=str(DATA / STOP_RECEIPT), sha256=P.sha256_file(DATA / STOP_RECEIPT)),
                 host_boundary=dict(path=P.HOST_BOUNDARY[0], sha256=P.HOST_BOUNDARY[1]),
                 scoped_router_config=dict(path=P.SCOPED_ROUTER_CONFIG[0], sha256=P.SCOPED_ROUTER_CONFIG[1]),
                 config_sha256=dry['config_sha256'], data=P.preprocessing_record(sets))
    return dict(dry=dry, content=content), bound


# ---------------------------------------------------------------- router bindings (scoped config only)

def verify_approvals(router, reviewer_actor):
    record = {}
    for task in sorted(set(BYTE_BOUND_APPROVALS) | set(STATUS_APPROVALS)):
        status = router.status(task)
        if status.get('independently_approved') is not True:
            raise RuntimeError('required formal approval missing or invalidated: ' + task)
        record[task] = dict(status=status['status'], independently_approved=True,
                            agent_id=(status.get('invocation') or {}).get('agent_id'))
    TS.verify_byte_bindings(approved_root=ROOT, current_root=ROOT, mapping=BYTE_BOUND_APPROVALS)
    qa = router.status(QA_TASK_ID)
    producer = record[CODE_TASK_ID]['agent_id']
    reviewer = (qa.get('invocation') or {}).get('agent_id')
    if qa.get('status') != 'verified' or not reviewer or not producer or reviewer == producer:
        raise RuntimeError('distinct verified reviewer invocation required')
    if reviewer != reviewer_actor:
        raise RuntimeError('QA receipt reviewer differs from the router-recorded reviewer')
    record[QA_TASK_ID] = dict(status=qa['status'], agent_id=reviewer)
    return record


def validate_gpu_task(task):
    if (not isinstance(task, dict) or task.get('task_id') != GPU_TASK_ID or task.get('owner') != 'systems'
            or task.get('gpu') is not True or CODE_TASK_ID not in set(task.get('dependencies') or ())):
        raise ValueError('GPU task contract must be the systems-owned resume with the reviewed code dependency')
    return task


def route_and_invoke(router, operator):
    route = router.prepare(validate_gpu_task(_load_run(GPU_TASK)), live=True)
    approved = route['approved_route']
    if approved.get('task_id') != GPU_TASK_ID or approved.get('specialist') != 'systems':
        raise RuntimeError('approved route is not the systems resume route')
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


# ---------------------------------------------------------------- CPU dry run (freezes before executing)

def uninterrupted_equality(sets, resumed_output, trainer, straight_dir, *, sources):
    """The resumed u24 state equals 24 uninterrupted updates of the same double (no dev evaluations: they never
    change the training state). Returns (equal, final resumed progress)."""
    eb = trainer['effective_batch_sets']
    plain_config = T.trainer_config(R.ARM, kind='uninterrupted_reference_double', label='CPU double reference only',
                                    updates=R.UPDATES, development_updates=(), checkpoint_every=R.UPDATES,
                                    effective_batch=eb, test_only=trainer['test_only'])
    model = P.tiny_double(R.RANK); optimizer = C.CRateCheckpointAdamW(model)
    binding = T.bindings(sets, plain_config, model, sources={'uninterrupted': '2' * 64})
    straight = T.open_window(straight_dir)
    plain = T.initial_progress(plain_config, binding, sets, window=T.window_record('uninterrupted', output=straight))
    T.run_window(model=model, optimizer=optimizer, sets=sets, config=plain_config, binding=binding, progress=plain,
                 output=straight, additional_update_limit=R.UPDATES)
    resumed_model = P.tiny_double(R.RANK)
    resumed = R.ResumeCRateAdamW(resumed_model, expected_updates=R.UPDATES, expected_microsteps=R.UPDATES * eb,
                                 expected_group_tensors=None)
    final, _ = T.load_resume(Path(resumed_output) / 'latest.json', resumed_model, resumed, sets=sets, config=trainer,
                             binding=T.bindings(sets, trainer, resumed_model, sources=sources))
    return P._optimizer_fingerprint(resumed) == P._optimizer_fingerprint(optimizer), final


def run_double(sets, frozen, out):
    """CPU double on the real inputs (code path only): a parent 12-update C run, the strict resume to 24, the
    equality of the resumed trajectory with an uninterrupted 24-update run, and the refusals."""
    from crypto_predictor.asset_set_optim import SetGPUAccumulatedCPUAdamW
    eb = R.EFFECTIVE_BATCH
    parent_out = T.open_window(out / 'parent')
    parent_report = {}
    parent_frozen = dict(C.frozen_plan(config=C.run_config(), schedule_record=C.build_schedule(sets, C.run_config()),
                                       zero_return=frozen['zero_return'], sources={'double': '0' * 64},
                                       plan_document=dict(path=C.PLAN_DOCUMENT, sha256='0' * 64),
                                       corrections_document=dict(path=C.CORRECTIONS_DOCUMENT, sha256='0' * 64),
                                       binding_set={}, v3_baselines_record={}), config=C.run_config())
    C.run_experiment(sets=sets, frozen=parent_frozen, build_model=P.tiny_double, build_optimizer=C.CRateCheckpointAdamW,
                     release=gc.collect, output=parent_out, report=parent_report, commit=lambda: None,
                     sources={'double': '0' * 64}, real_model_expectations=False)
    pointer = json.loads((parent_out / 'latest.json').read_text())
    expected = dict(pointer_sha256=P.sha256_file(parent_out / 'latest.json'), checkpoint_name=pointer['name'],
                    sha256=pointer['sha256'], bytes=None, progress_sha256=pointer['progress_sha256'],
                    bindings_sha256=pointer['bindings_sha256'], config_sha256=pointer['config_sha256'],
                    updates=R.PARENT_UPDATES, window_id=C.WINDOW_ID, kind=C.KIND,
                    frozen_base_sha256=pointer['frozen_base_sha256'])
    import torch
    progress = torch.load(parent_out / pointer['name'], map_location='cpu', weights_only=False, mmap=True)['progress']
    reference = R.parent_reference_from_records(parent_report, progress)
    double_tensors = None
    output = T.open_window(out / 'resume')
    report = {}
    R.run_continuation(sets=sets, frozen=frozen, build_model=P.tiny_double,
                       build_optimizer=lambda m: R.ResumeCRateAdamW(m, expected_group_tensors=double_tensors),
                       release=lambda: R.guarded_release([('gc_collect', gc.collect)], check=lambda: None),
                       output=output, parent_output=parent_out, report=report, commit=lambda: None,
                       sources={'double-resume': '1' * 64}, parent_sources={'double': '0' * 64}, expected=expected,
                       reference=reference, real_model_expectations=False)
    if report['status'] != 'completed':
        raise RuntimeError('CPU double did not complete the continuation: %s %s' % (report['status'], report.get('stop')))
    trainer = frozen['config']['trainer_config']
    equal, final = uninterrupted_equality(sets, output, trainer, out / 'uninterrupted', sources={'double-resume': '1' * 64})
    refused = []
    for name, build in (('production A-rate optimizer', lambda m: SetGPUAccumulatedCPUAdamW(m)),
                        ('plain C-rate optimizer', lambda m: C.CRateCheckpointAdamW(m)),
                        ('wrong tensor counts', lambda m: R.ResumeCRateAdamW(m, expected_group_tensors=dict(encoder=1, mean=2, variance=2)))):
        bad = {}
        try:
            R.run_continuation(sets=sets, frozen=frozen, build_model=P.tiny_double, build_optimizer=build,
                               release=lambda: None, output=T.open_window(out / ('refused-' + name.replace(' ', '-'))),
                               parent_output=parent_out, report=bad, commit=lambda: None,
                               sources={'double-resume': '1' * 64}, parent_sources={'double': '0' * 64},
                               expected=expected, reference=reference, real_model_expectations=False)
        except RuntimeError:
            pass
        refused.append(bad.get('status') == 'stopped_integrity')
    return dict(status=report['status'], resumed_from_update=report['resume']['inspection']['updates'],
                parent_updates=parent_report['summary']['committed_updates'],
                updates=[u['update'] for u in report['updates']], dev_updates=[d['update'] for d in report['development']],
                checkpoints=[c['name'] for c in report['summary']['checkpoints']],
                origins_sha256=[u['origins_sha256'] for u in report['updates']],
                schedule_equal=[u['origins_sha256'] for u in report['updates']] == frozen['schedule']['continued_origins_sha256'],
                final_updates=final['updates'], equals_uninterrupted=equal, refusals_ok=all(refused),
                startup_checks_passed=report['startup_checks']['passed'], output=str(output),
                note=('lightweight CPU double on the real inputs; exercises the code path only; no loss, gradient, timing '
                      'or selection value is evidence'))


def _output_path(path, output, *, may_exist=False):
    path = Path(path).resolve()
    if path == output or output in path.parents:
        raise ValueError('dry-run outputs must not be inside the GPU output directory')
    refuse_protected_path(path)
    if path.exists() and not may_exist:
        raise FileExistsError('dry-run output exists; never overwritten: ' + str(path))
    return path


def dry_run(report_path, frozen_plan_path, with_double=False):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise SystemExit('dry-run requires CUDA_VISIBLE_DEVICES= (empty); it never touches a GPU')
    data = S.shared_root(ROOT)
    output = (data / RUN_DIR / OUTPUT.name).resolve()
    report_path = _output_path(report_path, output)
    frozen_plan_path = _output_path(frozen_plan_path, output, may_exist=True)
    if report_path == frozen_plan_path:
        raise ValueError('frozen plan and dry-run report must be different files')
    started = time.monotonic()
    from scripts.highres_probe import validate_stop_receipt
    config = R.run_config()
    report = dict(status='running', mode='cpu_dry_run', schema=DRY_RUN_SCHEMA, binding_set=binding_set(), kind=R.KIND,
                  label=R.LABEL, created_at=S.now(), code_root=str(ROOT), data_root=str(data), config=config,
                  config_sha256=P.digest(config), sources=T.source_hashes(ROOT, R.SOURCES),
                  memory_admission=dict(verdict=R.MEMORY['verdict'], rebased=R.MEMORY['rebased']),
                  authorization_note='a dry-run report alone is not execution authorization')
    report['key_wrapper'] = verify_wrapper(data)
    report['full_verify'] = P.validate_full_verify(data / P.FULL_VERIFY[0])
    stop = data / STOP_RECEIPT
    validate_stop_receipt(json.loads(stop.read_text()))
    report['stop_receipt'] = dict(path=str(stop), sha256=P.sha256_file(stop))
    report['reverify'] = verify_reverify_identities(data)
    manifest = json.loads((data / WEIGHTS / 'download-manifest.json').read_text())
    if manifest.get('revision') != P.REVISION:
        raise ValueError('pinned Phi-4 revision required')
    if output.exists():
        raise FileExistsError('GPU output directory already exists; launch would be refused')
    report['gpu_output_absent'] = True
    report['binding_sources'] = binding_sources()
    report['parent_binding_sources'] = parent_binding_sources()
    parent = verify_parent(data)
    report['parent'] = parent
    report['parent_stat'] = parent_stat(data)
    stores, sets = open_sets(data)
    report['stores'] = {p: stores[p]['verification'] for p in P.PAIR}
    frozen, _ = expected_frozen_plan(sets, root=data, config=config, parent=parent)
    frozen_file, reused = freeze(frozen_plan_path, frozen, code_root=ROOT, data_root=data)
    report['frozen_plan'] = dict(path=str(frozen_plan_path), sha256=P.sha256_file(frozen_plan_path),
                                 content_sha256=frozen_file['content_sha256'], frozen_at=frozen_file['frozen_at'],
                                 reused_identical_existing_file=reused)
    report['frozen_schedule_origins_sha256'] = frozen['schedule']['origins_sha256']
    report['schedule'] = frozen['schedule']
    report['zero_return'] = frozen['zero_return']
    report['estimates'] = frozen['estimates']
    import torch
    if with_double:
        torch.set_num_threads(1)
        out = report_path.parent / (report_path.stem + '-double')
        out.mkdir(parents=False, exist_ok=False)
        report['double'] = run_double(sets, dict(frozen, config=config, content_sha256=frozen_file['content_sha256']), out)
    report['cuda_initialized'] = torch.cuda.is_initialized()
    if report['cuda_initialized']:
        raise RuntimeError('CUDA was initialized during the dry run')
    report['status'] = 'passed'
    report['seconds'] = time.monotonic() - started
    S.exclusive_json(report_path, report)
    print(json.dumps(dict(status='passed', report=str(report_path), frozen_plan=str(frozen_plan_path),
                          frozen_plan_sha256=report['frozen_plan']['sha256'],
                          frozen_plan_content_sha256=frozen_file['content_sha256'],
                          config_sha256=report['config_sha256'], dry_run_sha256=P.sha256_file(report_path),
                          memory_admission=R.MEMORY['verdict'])))
    return report


# ---------------------------------------------------------------- GPU child

def child_precheck():
    """Under the inherited lock: recheck every mutable condition before any output or CUDA."""
    require_layout()
    launch = _load_run(LAUNCH)
    schedule = R.validate_schedule(launch.get('schedule'))
    P.require_system_monotonic()
    if clock() >= schedule['child_deadline_monotonic']:
        raise TimeoutError('overall budget exhausted before the child started')
    for path, key in ((ROUTE, 'route_sha256'), (IDENTITY, 'identity_sha256')):
        if path.is_symlink() or not path.is_file() or P.sha256_file(path) != launch.get(key):
            raise RuntimeError('route/identity evidence changed after launch validation')
    stores, sets = open_sets()
    static, bound = static_bindings(sets)
    if P.digest(bound) != launch.get('bindings_sha256'):
        raise RuntimeError('bindings changed between pre-lock validation and lock acquisition')
    router = S.status_router()
    approvals = verify_approvals(router, bound['reviewer_actor'])
    invoked = verify_invoked(router, bound['operator_agent_id'])
    return dict(launch=launch, schedule=schedule, sets=sets, frozen=static['content'], bindings=bound,
                approvals=approvals, invoked=invoked)


def run():
    S.require_project_root()
    from scripts.gpu_probe import require_launcher_lock
    lock = require_launcher_lock()        # without the inherited lock: refuse, write nothing
    require_layout()
    environment = prohibited_name_diagnostic()
    try:
        checked = child_precheck()
    except Exception as error:
        S.exclusive_json(PRECHECK_FAILURE, dict(status='failed', stage='child_precheck_under_lock', at=S.now(),
                                                error_type=type(error).__name__, error=str(error),
                                                traceback=traceback.format_exc(), cuda_initialized=False,
                                                model_loaded=False, child_environment=environment,
                                                promotion=False, no_retry=True))
        raise
    schedule, sets, frozen = checked['schedule'], checked['sets'], checked['frozen']
    child_deadline = schedule['child_deadline_monotonic']
    OUTPUT.mkdir(parents=False, exist_ok=False)
    report = dict(status='running', mode='real_fit_scratch_c_rate_continuation', kind=R.KIND, label=R.LABEL,
                  created_at=S.now(), pid=os.getpid(), scratch_only=True, promotion=False, performance_claim=False,
                  pilot_updates=0, pilot_initialization=False, lock=lock, child_environment=environment,
                  schedule=schedule, bindings=checked['bindings'], approvals=checked['approvals'],
                  invocation=checked['invoked'], launch_receipt=dict(path=str(LAUNCH), sha256=P.sha256_file(LAUNCH)),
                  integrity=dict(R.INTEGRITY), disclosures=dict(R.DISCLOSURES), memory_admission_record=dict(R.MEMORY),
                  guard_record=dict(R.GUARD))
    def commit():
        durable_json(OUTPUT / 'manifest.json', report)
    def terminate(signum, frame):
        raise S.HostTermination('host SIGTERM at the overall deadline (signal %d)' % signum)
    signal.signal(signal.SIGTERM, terminate)
    watchdog = sampler = backbone = loaded = None
    cached = {}
    exit_code = EXIT_STOPPED
    commit()
    try:
        from scripts.highres_probe import device_snapshot
        from scripts.probe_asset_set import parameter_accounting
        from crypto_predictor.weights_direct import verify_official_weights_direct
        report['weights_verifier'] = dict(WEIGHTS_VERIFIER)
        commit()
        t = clock()
        try:
            report['weights_verification'] = verify_official_weights_direct(DATA / WEIGHTS, DATA / PRIOR_VERIFICATION)
        except Exception as error:
            report['weights_verification'] = dict(status='failed', error_type=type(error).__name__,
                                                  diagnostics=getattr(error, 'diagnostics', None))
            raise C.RunStop('stopped_integrity', 'Phi-4 direct-I/O verification failed: ' + str(error)) from error
        finally:
            report['weights_verification_seconds'] = clock() - t
        report['weights_verification_scope'] = R.INTEGRITY['not_attested']
        free = shutil.disk_usage(RUN).free
        report['disk'] = dict(free_bytes=free, required_bytes=R.DISK_REQUIRED_BYTES)
        commit()
        if free < R.DISK_REQUIRED_BYTES:
            raise C.RunStop('stopped_admission', 'insufficient disk for the retained checkpoints')
        if child_deadline - clock() < R.full_estimate():
            report['required_seconds_before_load'] = R.full_estimate()
            raise C.RunStop('stopped_admission', 'insufficient overall budget before load')
        import torch, bitsandbytes, transformers
        from types import SimpleNamespace
        from transformers import Phi3Model, BitsAndBytesConfig
        from crypto_predictor.asset_set_model import AssetRegistry, AssetSetConfig
        from crypto_predictor.asset_set_checkpointed import CheckpointedAssetSetPhi4Model
        from crypto_predictor.asset_set_checkpoint import frozen_base_fingerprint
        from crypto_predictor.highres_model import ENCODER_PARAMETERS
        from crypto_predictor.highres_memory import allocator_budget
        from crypto_predictor.highres_telemetry import ProcessTelemetry
        torch.set_num_threads(1)
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('CUDA and BF16 required')
        report['environment'] = dict(torch=torch.__version__, transformers=transformers.__version__,
                                     bitsandbytes=bitsandbytes.__version__)
        sampler = ProcessTelemetry(); sampler.__enter__()
        report['telemetry_worker_pid'] = sampler.process.pid
        guard = R.ConsumptionLagGuard(sampler, maximum_mib=P.MAXIMUM_TOTAL_DEVICE_MIB, max_age=P.FRESHNESS_SECONDS)
        watchdog = C.window_watchdog_class()(OUTPUT, R.POSTLOAD_SECONDS, guard).start()
        report['watchdog'] = dict(watchdog.window_record)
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
        report['load_attestation'] = 'buffered from_pretrained load; NOT attested by the direct-I/O verification'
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
        def frozen_check():
            check(); value = frozen_base_fingerprint(SimpleNamespace(backbone=backbone)); check()
            return value
        t = clock(); frozen_before = frozen_check(); report['frozen_fingerprint_seconds'] = clock() - t
        report['frozen_base_after_load'] = frozen_before
        report['frozen_base_equals_parent'] = frozen_before == R.PARENT['frozen_base_sha256']
        commit()
        if not report['frozen_base_equals_parent']:
            raise C.RunStop('stopped_integrity', 'post-load frozen base differs from the parent recorded fingerprint')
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
            return R.guarded_release((('gc_collect', gc.collect), ('cuda_empty_cache', torch.cuda.empty_cache),
                                      ('tighten', tighten)), check=check, clock=clock)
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
        memory = None
        if checked['bindings']['memory_mode'] == 'in_window_measured_v1':
            memory = R.MemoryAdmission(lambda: sampler.samples, loaded)
        deadline = R.work_deadline(watchdog.deadline, child_deadline) - T.CONTINGENCY * R.MEASURED['frozen_fingerprint']['value']
        report['work_deadline_monotonic'] = deadline
        report['work_deadline_note'] = 'post-load/overall caps less finalization and the final frozen-base check'
        R.run_continuation(sets=sets, frozen=frozen, build_model=build_model, build_optimizer=R.ResumeCRateAdamW,
                           release=release, output=OUTPUT, parent_output=PARENT_OUTPUT, report=report, commit=commit,
                           sources=checked['bindings']['binding_sources'],
                           parent_sources=checked['bindings']['parent_binding_sources'], device='cuda', check=check,
                           synchronize=torch.cuda.synchronize, clock=clock, deadline=deadline,
                           frozen_fingerprint=frozen_before, memory_window=memory_window, memory=memory,
                           authorization=dict(path=str(AUTHORIZATION), sha256=checked['bindings']['authorization']['sha256']),
                           full_verify_sha256=P.FULL_VERIFY[1])
        if report['status'] == 'stopped_host_sigterm':
            report['frozen_base'] = dict(before=frozen_before, after=None, unchanged=None,
                                         note='final check skipped after host SIGTERM (gpu_job SIGKILLs after 5 s)')
            raise S.HostTermination('host SIGTERM recorded by the window')
        frozen_after = frozen_check()
        report['frozen_base'] = dict(before=frozen_before, after=frozen_after, unchanged=frozen_before == frozen_after,
                                     equals_parent=frozen_after == R.PARENT['frozen_base_sha256'],
                                     per_checkpoint='each checkpoint commit compared with the post-load fingerprint')
        if frozen_before != frozen_after:
            report['status'] = 'stopped_integrity'
            report['stop'] = dict(status='stopped_integrity', reason='frozen base changed during the window')
        report['final_memory'] = snapshot(); report['device_guard'] = guard.summary()
        report['output_files'] = sorted(p.name for p in OUTPUT.iterdir())
        exit_code = EXIT_PASSED if report['status'] == 'completed' else EXIT_STOPPED
    except Exception as error:
        status = report.get('status') if report.get('status') in C.STOP_STATUSES + ('failed',) else C.classify(error)
        if watchdog is not None:
            watchdog._persist_loading(force=True, stop_reason=type(error).__name__ + ': ' + str(error))
        report.update(status=status, error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
        report.setdefault('stop', dict(status=status, reason=str(error)))
        try:
            from scripts.probe_asset_set import failure_diagnostics
            report['failure_diagnostics'] = failure_diagnostics(sys.modules.get('torch'), cached)
        except Exception as diagnostic_error:
            report['failure_diagnostics'] = dict(error=str(diagnostic_error))
        if status == 'failed':
            report.setdefault('stop_reasons', []).append('terminal_failure_no_retry')
            raise
        exit_code = EXIT_STOPPED                                         # predefined stop: record kept, no retry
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
        if report.get('cleanup_errors') and report['status'] in ('completed',) + C.STOP_STATUSES:
            report.update(cleanup_failed=True, status_before_cleanup_failure=report['status'], status='failed',
                          error_type='CleanupError', error='; '.join(report['cleanup_errors']))
        finished = clock()
        report.update(finished_at=S.now(), finished_monotonic=finished,
                      seconds_before_child_deadline=child_deadline - finished,
                      seconds_before_host_terminate=schedule['terminate_at_monotonic'] - finished)
        commit()
        if watchdog is not None:
            watchdog.finish()
    return exit_code if report['status'] != 'failed' else 1


# ---------------------------------------------------------------- host reading rule and launch

def cleanup_receipt(launcher_pid, schedule, parent_before):
    manifest_path = OUTPUT / 'manifest.json'
    try:
        manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    except ValueError:
        manifest = {}
    processes = dict(launcher=S._process_absent(launcher_pid), run=S._process_absent(manifest.get('pid')),
                     telemetry=S._process_absent(manifest.get('telemetry_worker_pid')))
    reacquired = S._lock_reacquired()
    def budget():
        return min(P.NVIDIA_SMI_TIMEOUT, (schedule['overall_deadline_monotonic'] - clock() - 1.) / 2)
    query = S._query(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader'], budget())
    memory = S._query(['nvidia-smi', '--query-gpu=memory.used,memory.total,memory.free',
                       '--format=csv,noheader,nounits'], budget())
    absent = all(v is not False for v in processes.values())
    try:
        wrapper_unchanged = verify_wrapper()['sha256'] == WRAPPER[1]
    except ValueError:
        wrapper_unchanged = False
    try:
        parent_unchanged = parent_stat() == parent_before
    except OSError:
        parent_unchanged = False
    checkpoints = sorted(p.name for p in OUTPUT.glob('*.pt')) if OUTPUT.is_dir() else []
    temporaries = sorted(p.name for p in OUTPUT.glob('.ckpt-*')) if OUTPUT.is_dir() else []
    pointers = {}
    for role in T.ROLES:
        path = OUTPUT / (role + '.json')
        if path.is_file():
            record = json.loads(path.read_text())
            pointers[role] = dict(name=record.get('name'), sha256=record.get('sha256'), updates=record.get('updates'),
                                  path=record.get('path'))
    finished = clock()
    return dict(status='PASS' if absent and reacquired and wrapper_unchanged and parent_unchanged and not temporaries else 'FAIL',
                checked_at=S.now(), processes_absent=processes, lock_reacquired_nonblocking=reacquired,
                compute_apps=query, device_memory=memory, manifest_status=manifest.get('status'),
                outcome_of_record=outcome_of_record(OUTPUT),
                manifest_sha256=P.sha256_file(manifest_path) if manifest_path.is_file() else None,
                key_wrapper_bytes_unchanged_after_run=wrapper_unchanged, parent_output_unchanged=parent_unchanged,
                checkpoint_files=checkpoints, checkpoint_temporaries=temporaries, pointers=pointers,
                retained_checkpoints_within_maximum=len(checkpoints) <= R.RETAINED_CHECKPOINTS_MAXIMUM,
                overall_wall_seconds=finished - schedule['opened_monotonic'],
                within_overall_cap=finished <= schedule['overall_deadline_monotonic'],
                promotion=False, note='host-side read-only checks after exit; nvidia-smi and stat only, no CUDA context')


def launch():
    opened = clock()
    schedule = R.schedule(opened)
    P.require_system_monotonic()
    S.require_project_root()
    require_layout()
    prior = [str(p) for p in evidence_paths() if p.exists() or p.is_symlink()]
    if prior:
        raise RuntimeError('prior launch evidence exists; no automatic retry: ' + ', '.join(prior))
    wrapper = verify_wrapper()                          # wrapper bytes first: nothing else runs on a mismatch
    provider_key_present = PROVIDER_KEY in os.environ  # boolean only; the value is never read
    stores, sets = open_sets()
    static, bound = static_bindings(sets)
    approvals = verify_approvals(S.status_router(), bound['reviewer_actor'])
    operator = _load_run(OPERATOR)
    if operator.get('agent_id') != bound['operator_agent_id']:
        raise RuntimeError('operator differs from the authorized operator')
    route, identity = route_and_invoke(S.host_router(), operator)
    if schedule['child_deadline_monotonic'] - clock() < R.full_estimate():
        raise TimeoutError('pre-lock validation consumed the overall budget; not launched')
    command = [str(PYTHON), str(ROOT / 'scripts/gpu_job.py'), '--nonblocking', '--',
               str(PYTHON), str(ROOT / 'scripts/pair_c_resume.py'), 'run']
    environment = TS.child_environment()
    child_names = prohibited_name_diagnostic(environment)
    if child_names['any_prohibited_present']:
        raise RuntimeError('prepared child environment still carries a prohibited name; not launched')
    S.exclusive_json(LAUNCH, dict(
        schema=LAUNCH_SCHEMA, kind=R.KIND, label=R.LABEL, created_at=S.now(),
        command=command, output=str(OUTPUT), parent_output=str(PARENT_OUTPUT), schedule=schedule, bindings=bound,
        bindings_sha256=P.digest(bound), approvals=approvals, operator_agent_id=operator['agent_id'],
        route=dict(path=str(ROUTE), source=route.get('source'), approved_route=route['approved_route']),
        route_sha256=P.sha256_file(ROUTE), identity_sha256=P.sha256_file(IDENTITY),
        actual_model=identity.get('actual_model'), actual_reasoning_effort=identity.get('actual_reasoning_effort'),
        host_approval=HOST_APPROVAL, key_wrapper=wrapper, key_wrapper_behaviour=WRAPPER_BEHAVIOUR,
        routing_process=dict(provider_key_present=provider_key_present,
                             note='boolean only; whether this process was exec-ed by the wrapper is not provable here'),
        launcher_environment=prohibited_name_diagnostic(), prepared_child_environment=child_names,
        child_environment_rule='secret-bearing names removed (*KEY*, *TOKEN*, *SECRET*, *PASSWORD*, *CREDENTIAL*)',
        scratch_only=True, promotion=False, no_retry=True))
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
    receipt = cleanup_receipt(process.pid, schedule, bound['parent_stat'])
    S.exclusive_json(CLEANUP, receipt)
    print(json.dumps(dict(exit_code=code, cleanup=receipt['status'], output=str(OUTPUT),
                          outcome_of_record=receipt['outcome_of_record'], within_overall_cap=receipt['within_overall_cap'])))
    return code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='mode', required=True)
    dry = sub.add_parser('dry-run')
    dry.add_argument('--report', required=True)
    dry.add_argument('--frozen-plan', required=True)
    dry.add_argument('--with-double', action='store_true')
    sub.add_parser('launch'); sub.add_parser('run')
    args = parser.parse_args(argv)
    if args.mode == 'dry-run':
        dry_run(args.report, args.frozen_plan, args.with_double); return 0
    if args.mode == 'launch':
        return launch()
    return run()


if __name__ == '__main__':
    raise SystemExit(main())
