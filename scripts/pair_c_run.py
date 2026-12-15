#!/usr/bin/env python3
"""One fixed, reviewed fresh-start C-rate run of the BTC/ETH pair trainer (12 updates; scratch only).

  dry-run --frozen-plan PATH --report PATH [--with-double]
          CPU only (CUDA_VISIBLE_DEVICES empty). Static checks; then, BEFORE the CPU double executes anything,
          writes the frozen plan (config, rates, schedule with the real update-1/2 origin hashes asserted equal to
          v3's, CPU zero-return dev baseline, stop criteria, window caps, estimates, integrity statement, sources,
          plan and corrections documents) computed by code; then the dry-run report bound to it. Never
          overwritten: an existing frozen plan is reused only if its content is identical.
  launch  host wrapper, at most once: validates the key-wrapper bytes, frozen plan, receipts, dry-run,
          authorization, BTC/ETH stat identities, approvals, route and invocation BEFORE the lock, then
          scripts/gpu_job.py --nonblocking -- this script run
  run     GPU child; only under gpu_job.py (inherited lock FD); rechecks every binding under the lock

Expected host invocation (reviewed key wrapper, bound by sha256 with its ACCURATE behaviour text):
  .venv-backbone/bin/python runs/pair-trainer-v1/with_key.py <abs .venv-backbone/bin/python> \
      <abs scripts/pair_c_run.py> launch

Adapted from the reviewed v3 launcher (scripts/pair_diagnostic_v3.py; its v2/trainer/preflight helpers are
imported unchanged). Unchanged: systems launcher, shared .gpu.lock via gpu_job.py, 11,100 MiB whole-device cap,
3 s telemetry freshness, 512 MiB spare (preflight evidence), reserve structure, direct-I/O Phi-4 verification
before the load (no buffered fallback), store evidence mode, frozen-base checks, secret-stripped child
environment, no retry. Changed (versioned in crypto_predictor/pair_c_run.py): run directory, task IDs, rates,
schedule, checkpoints (retained), post-load 2,400 s / overall 3,000 s window with the narrow watchdog subclass,
stop criteria, the accurate key-wrapper description (every new record's key_wrapper.behaviour) and host-approval
wording, and an added (never weakening) stat-identity and recorded-hash-vs-current-manifest check of the 2026-10-28
re-verification record. Not carried over: the v3 dry-run batch validation (V3.validate_batches) has no C-run
counterpart; the in-run checks fail closed instead (finite available features, frozen origin hash per update,
sampler and dev-population binding equality).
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
from crypto_predictor import pair_diagnostic_v3 as V3
from crypto_predictor import pair_c_run as C
from scripts import pair_preflight as S       # reviewed lifecycle/router helpers, reused unchanged
from scripts import pair_trainer as TS        # reviewed trainer launcher helpers, reused unchanged
from scripts import pair_diagnostic as V2     # reviewed v2 launcher: wrapper, environment, verifier constants
from scripts import pair_diagnostic_v3 as V3S  # reviewed v3 launcher: byte-bound approvals of reused code
from scripts.highres_probe import durable_json

DATA = ROOT
RUN_DIR = C.RUN_DIR
RUN = ROOT / RUN_DIR
# Preserved evidence: never an output of this run (read-only bound evidence is read by sha256 only).
PROTECTED_RUN_DIRS = ('runs/pair-diagnostic-v1', 'runs/pair-diagnostic-v2', 'runs/pair-diagnostic-v3',
                      'runs/pair-trainer-v1', 'runs/pair-preflight-v1', 'runs/ltc-fast-manual', 'runs/ltc-highres')
OUTPUT = RUN / C.OUTPUT_NAME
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
CODE_TASK_ID, QA_TASK_ID, GPU_TASK_ID = C.CODE_TASK_ID, C.QA_TASK_ID, C.GPU_TASK_ID
WORKTREE = C.WORKTREE
AUTHORIZATION_SCHEMA = 'pair_c_run_gpu_authorization_v1'
DRY_RUN_SCHEMA = 'pair_c_run_dry_run_v1'
LAUNCH_SCHEMA = 'pair_c_run_launch_v1'
FROZEN_FILE_SCHEMA = 'pair_c_run_frozen_plan_file_v1'
WEIGHTS_VERIFIER = dict(V2.WEIGHTS_VERIFIER)
BYTE_BOUND_APPROVALS = dict(V3S.BYTE_BOUND_APPROVALS, **{CODE_TASK_ID: (WORKTREE, C.CODE_FILES)})
STATUS_APPROVALS = P.STATUS_APPROVALS
WRAPPER = V2.WRAPPER
# Accurate description (corrects the v2/v3 WRAPPER_BEHAVIOUR text "reads only the ... line").
WRAPPER_BEHAVIOUR = ('reads every line of the project .env in memory and keeps the LAST FASTINO_API_KEY match; sets it '
                     'in the environment of the command it execs (GLiDE routing key for the host launcher only; the GPU '
                     'child environment filter removes names containing KEY/TOKEN/SECRET/PASSWORD/CREDENTIAL); prints '
                     'exactly one boolean line "provider key propagated to launcher: <bool>" (whether a matching line was found, '
                     'even if its value is empty); chdirs to the project '
                     'root; os.execv(argv[1], argv[1:]); writes no file and never prints or stores the value')
HOST_APPROVAL = ('the exact launch command is subject to the host permission system; whether it is accepted '
                 'interactively or automatically by the configured policy is shown by the permission record of the '
                 'launching session, not by this file; not machine-verifiable here and not CLI proof')
PROVIDER_KEY = V2.PROVIDER_KEY
PROHIBITED_MARKERS = V2.PROHIBITED_MARKERS
STOP_RECEIPT = V2.STOP_RECEIPT
WEIGHTS = V2.WEIGHTS
PRIOR_VERIFICATION = V2.PRIOR_VERIFICATION
REVERIFY = ('runs/pair-diagnostic-v1/reverify-2026-10-28/reverify.json',
            '86a693589520588c193bd068ec888db7b4b20921eff055da3d9ed2d1870bb15f')
REVERIFY_ROOT = '/home/linde/Desktop/crypto-predictor/'      # absolute prefix recorded in that file
prohibited_name_diagnostic = V2.prohibited_name_diagnostic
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
            raise ValueError('preserved evidence is never a C-run input or output: ' + str(path))
    return path


def require_run_path(path):
    refuse_protected_path(RUN)
    refuse_protected_path(path)
    if Path(os.path.abspath(RUN)) not in Path(os.path.abspath(path)).parents:
        raise ValueError('C-run evidence must lie under ' + str(RUN) + ': ' + str(path))
    return path


def require_layout():
    for path in input_paths() + evidence_paths():
        require_run_path(path)
    return True


def _load_run(path):
    return S._load(require_run_path(path))


def binding_set():
    return dict(schema=DRY_RUN_SCHEMA, run_dir=RUN_DIR, output=RUN_DIR + '/' + C.OUTPUT_NAME,
                code_task_id=CODE_TASK_ID, qa_task_id=QA_TASK_ID, gpu_task_id=GPU_TASK_ID, worktree=WORKTREE,
                authorization_schema=AUTHORIZATION_SCHEMA, launch_schema=LAUNCH_SCHEMA,
                frozen_plan_schema=C.FROZEN_SCHEMA, frozen_file_schema=FROZEN_FILE_SCHEMA,
                frozen_plan_path=RUN_DIR + '/frozen-plan.json', weights_verifier=dict(WEIGHTS_VERIFIER),
                run_sources=list(C.RUN_SOURCES), plan_document=C.PLAN_DOCUMENT,
                corrections_document=C.CORRECTIONS_DOCUMENT,
                byte_bound_approvals={t: [w, list(f)] for t, (w, f) in sorted(BYTE_BOUND_APPROVALS.items())},
                status_approvals=list(STATUS_APPROVALS), window=C.window_limits(),
                v3_manifest=dict(path=C.V3_MANIFEST[0], sha256=C.V3_MANIFEST[1]),
                reverify=dict(path=REVERIFY[0], sha256=REVERIFY[1]),
                protected=dict(run_dirs=list(PROTECTED_RUN_DIRS),
                               rule='preserved unchanged; never an output (bound evidence read by sha256 only)'))


def open_sets(root=None):
    index = ROOT / P.INDEX if (ROOT / P.INDEX).is_file() else S.shared_root(ROOT) / P.INDEX  # sha-checked by the opener
    return P.open_pair((DATA if root is None else root) / P.STORE, index)


def binding_sources():
    return T.source_hashes(ROOT, C.BINDING_SOURCES)


def verify_wrapper(root=None):
    """Reviewed wrapper bytes check (v2), recorded with the ACCURATE behaviour text only."""
    record = V2.verify_wrapper(DATA if root is None else root)
    return dict(path=record['path'], sha256=record['sha256'], behaviour=WRAPPER_BEHAVIOUR,
                historical_gap=record['historical_gap'])


# ---------------------------------------------------------------- read-only evidence

def verify_v3_baselines(root=None):
    """READ-ONLY: the v3 manifest bytes and the baseline values copied into pair_c_run.V3_BASELINES."""
    path = (DATA if root is None else Path(root)) / C.V3_MANIFEST[0]
    if path.is_symlink() or not path.is_file() or P.sha256_file(path) != C.V3_MANIFEST[1]:
        raise ValueError('v3 manifest differs from its recorded sha256')
    if C.baselines_from_manifest(json.loads(path.read_text())) != C.V3_BASELINES:
        raise ValueError('v3 baseline values differ from the v3 manifest')
    return dict(path=C.V3_MANIFEST[0], sha256=C.V3_MANIFEST[1], values_equal=True,
                use='stop-threshold calibration and descriptive update-1 comparison only; never a resume source')


def verify_reverify_identities(root=None):
    """The 2026-10-28 direct-read record is reusable only while every recorded file identity and manifest value
    (weights/phi4/download-manifest.json, store metadata.json payloads) is unchanged."""
    root = DATA if root is None else Path(root)
    path = root / REVERIFY[0]
    if path.is_symlink() or not path.is_file() or P.sha256_file(path) != REVERIFY[1]:
        raise ValueError('2026-10-28 re-verification record differs from its recorded sha256')
    record = json.loads(path.read_text())
    if record.get('mismatches') != [] or len(record.get('files') or []) != 36:
        raise ValueError('re-verification record must list 36 files and no direct-read mismatch')
    keys = ('dev', 'ino', 'size', 'mtime_ns', 'ctime_ns')
    # Cheap JSON comparison (no file hashing): recorded expected sha256 == current manifest value, full coverage.
    manifests = {'weights/phi4/' + e['name']: e['sha256']
                 for e in json.loads((root / WEIGHTS / 'download-manifest.json').read_text())['files']}
    for product in P.PAIR:
        payloads = json.loads((root / P.STORE / product / 'metadata.json').read_text())['payloads']
        manifests.update({'%s/%s/%s.npy' % (P.STORE, product, k): v['sha256'] for k, v in payloads.items()})
    recorded = {e['path'][len(REVERIFY_ROOT):]: e['expected_sha256'] for e in record['files']}
    if recorded != manifests:
        raise ValueError('recorded expected sha256 values differ from the current manifests (or coverage differs)')
    for entry in record['files']:
        if not entry['path'].startswith(REVERIFY_ROOT):
            raise ValueError('unexpected re-verification path')
        current = root / entry['path'][len(REVERIFY_ROOT):]
        stat = current.stat()
        now = {k: getattr(stat, 'st_' + k) for k in keys}
        if (entry['before'] != entry['after'] or {k: entry['before'][k] for k in keys} != now
                or entry['expected_sha256'] != entry['direct_sha256'] or entry.get('ok') is not True):
            raise ValueError('file identity changed since the 2026-10-28 re-verification: ' + entry['path'])
    return dict(path=REVERIFY[0], sha256=REVERIFY[1], files=36, stat_identities_unchanged=True,
                recorded_hashes_equal_current_manifests=True,
                record_all_pass=record.get('all_pass'), buffered=record.get('buffered'),
                note=('stat/identity and manifest-JSON comparison only, no new hashing; the record\'s own all_pass is '
                      'false (buffered Phi-4 shard-2 verifier failure); direct reads and BTC/ETH buffered checks passed'))


# ---------------------------------------------------------------- frozen plan

def expected_frozen_plan(sets, *, root=None, config=None):
    config = C.run_config() if config is None else config
    sources = T.source_hashes(ROOT, C.SOURCES)
    schedule = C.build_schedule(sets, config)
    zero = C.check_zero_return(C.zero_return_record(sets), config)
    return C.frozen_plan(config=config, schedule_record=schedule, zero_return=zero, sources=sources,
                         plan_document=dict(path=C.PLAN_DOCUMENT, sha256=sources[C.PLAN_DOCUMENT]),
                         corrections_document=dict(path=C.CORRECTIONS_DOCUMENT, sha256=sources[C.CORRECTIONS_DOCUMENT]),
                         binding_set=binding_set(), v3_baselines_record=verify_v3_baselines(root)), config


def verify_frozen_plan(sets):
    require_run_path(FROZEN_PLAN)
    if FROZEN_PLAN.is_symlink() or not FROZEN_PLAN.is_file():
        raise ValueError('regular frozen plan required')
    sha = P.sha256_file(FROZEN_PLAN)
    stored = json.loads(FROZEN_PLAN.read_text())
    expected, config = expected_frozen_plan(sets)
    if (stored.get('schema') != FROZEN_FILE_SCHEMA or stored.get('cuda_initialized') is not False
            or not isinstance(stored.get('content'), dict)
            or stored.get('content_sha256') != P.digest(stored['content'])):
        raise ValueError('frozen plan file is malformed')
    if stored['content_sha256'] != P.digest(expected):
        differing = sorted(k for k in set(expected) | set(stored['content'])
                           if json.dumps(stored['content'].get(k), sort_keys=True)
                           != json.dumps(expected.get(k), sort_keys=True))
        raise ValueError('frozen plan differs from the current sources/config/schedule: ' + ', '.join(differing))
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
                  frozen_by='scripts/pair_c_run.py dry-run (CPU)', code_root=str(code_root), data_root=str(data_root),
                  cuda_initialized=torch.cuda.is_initialized(),
                  hashing=('content_sha256 = sha256 of canonical JSON (sorted keys, no NaN) of content; content binds '
                           'config, trainer config, schedule, zero-return baseline, stop criteria, window, estimates, '
                           'integrity, sources (incl. plan and corrections documents) and the binding set; recomputed '
                           'by the launcher before and under the lock'))
    if record['cuda_initialized']:
        raise RuntimeError('CUDA was initialized before the freeze')
    S.exclusive_json(path, record)
    return record, False


# ---------------------------------------------------------------- static bindings

def expected_authorization(dry_sha, dry, qa_sha, frozen):
    config = C.run_config()
    return dict(schema=AUTHORIZATION_SCHEMA, task_id=GPU_TASK_ID, code_task_id=CODE_TASK_ID, qa_task_id=QA_TASK_ID,
                run_dir=RUN_DIR, output=RUN_DIR + '/' + C.OUTPUT_NAME, weights_verifier=dict(WEIGHTS_VERIFIER),
                kind=C.KIND, label=C.LABEL, arm=C.ARM, config_sha256=P.digest(config),
                trainer_config_sha256=config['trainer_config_sha256'], dry_run_sha256=dry_sha,
                frozen_plan_sha256=frozen['sha256'], frozen_plan_content_sha256=frozen['content_sha256'],
                stop_criteria_sha256=P.digest(C.STOP_CRITERIA), qa_receipt_sha256=qa_sha,
                preflight_evidence_sha256=TS.PREFLIGHT_MANIFEST[1], v3_manifest_sha256=C.V3_MANIFEST[1],
                reverify_sha256=REVERIFY[1], host_boundary_sha256=P.HOST_BOUNDARY[1],
                scoped_router_config_sha256=P.SCOPED_ROUTER_CONFIG[1],
                key_wrapper=dict(path=WRAPPER[0], sha256=WRAPPER[1], behaviour=WRAPPER_BEHAVIOUR),
                learning_rates=C.rates(), authoritative_rates_A=dict(V3.AUTHORITATIVE_A_RATES),
                updates=C.UPDATES, development_updates=list(C.DEVELOPMENT_UPDATES),
                schedule_origins_sha256=dry['frozen_schedule_origins_sha256'], effective_batch=C.EFFECTIVE_BATCH,
                microbatch_origins=T.MICROBATCH_ORIGINS, seed=P.SEED, fresh_start=True,
                checkpoints=dict(retained=True, maximum_files=C.RETAINED_CHECKPOINTS_MAXIMUM, roles=list(T.ROLES)),
                post_load_seconds=C.POSTLOAD_SECONDS, overall_seconds=C.OVERALL_SECONDS,
                post_load_ceiling_seconds=C.POSTLOAD_CEILING_SECONDS,
                maximum_total_device_mib=P.MAXIMUM_TOTAL_DEVICE_MIB, freshness_seconds=P.FRESHNESS_SECONDS,
                spare_mib=P.SPARE_MIB,
                reserves=dict(host_shutdown=P.HOST_SHUTDOWN_RESERVE, host_receipt=P.HOST_RECEIPT_RESERVE,
                              child_exit=P.CHILD_EXIT_RESERVE, finalization=P.FINALIZATION_RESERVE),
                development_scoring='dev split only (updates 0/4/8/12); calibration, validation and holdout untouched',
                pilot_updates=0, pilot_initialization=False, scratch_only=True, promotion=False, no_retry=True,
                launches=1, integrity_not_attested=C.INTEGRITY['not_attested'], host_approval=HOST_APPROVAL)


def verify_qa(root=ROOT):
    receipt = _load_run(QA_RECEIPT)
    if (receipt.get('status') != 'PASS' or receipt.get('open_conditions') != []
            or receipt.get('task_id') != CODE_TASK_ID or receipt.get('qa_task_id') != QA_TASK_ID
            or not isinstance(receipt.get('reviewer_actor'), str)
            or set(receipt.get('source_hashes', {})) != set(C.SOURCES)):
        raise ValueError('independent PASS receipt must bind the exact reviewed task, reviewer and source scope')
    if receipt['source_hashes'] != T.source_hashes(root, C.SOURCES):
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
    config = C.run_config()
    if (dry.get('status') != 'passed' or dry.get('mode') != 'cpu_dry_run' or dry.get('cuda_initialized') is not False
            or dry.get('config') != config or dry.get('config_sha256') != P.digest(config)):
        raise ValueError('passing CPU dry-run bound to the current config required')
    if dry.get('schema') != DRY_RUN_SCHEMA or dry.get('binding_set') != binding_set():
        raise ValueError('dry-run is not bound to the C-run directory, task IDs and window')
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
    if (dry.get('preflight_evidence') or {}).get('sha256') != TS.PREFLIGHT_MANIFEST[1]:
        raise ValueError('dry-run preflight evidence binding differs')
    if (dry.get('stop_receipt') or {}).get('sha256') != P.sha256_file(DATA / STOP_RECEIPT):
        raise ValueError('dry-run stop-receipt binding differs')
    if (dry.get('key_wrapper') or {}).get('sha256') != WRAPPER[1]:
        raise ValueError('dry-run key-wrapper binding differs')
    double = dry.get('double') or {}
    if double.get('status') != 'completed' or double.get('reload_ok') is not True or \
            double.get('production_optimizer_refused') is not True:
        raise ValueError('dry-run must include the passing CPU double of the complete schedule and strict reload')
    return dry, sha


def verify_authorization(dry_sha, dry, qa_sha, frozen):
    auth = _load_run(AUTHORIZATION)
    for key, value in expected_authorization(dry_sha, dry, qa_sha, frozen).items():
        if auth.get(key) != value:
            raise ValueError('GPU authorization differs: ' + key)
    from crypto_predictor.claude_runtime import parse_actor
    parse_actor(auth.get('operator_agent_id'))
    return auth


def static_bindings(sets):
    """Content checks that need no router: identical before the lock and again under it."""
    require_layout()
    wrapper = verify_wrapper()
    receipt = verify_qa()
    sources = receipt['source_hashes']
    frozen, content = verify_frozen_plan(sets)
    dry, dry_sha = verify_dry_run(sets, sources, frozen, content)
    qa_sha = P.sha256_file(QA_RECEIPT)
    auth = verify_authorization(dry_sha, dry, qa_sha, frozen)
    S.verify_host_boundary()
    S.scoped_config()
    from scripts.highres_probe import validate_stop_receipt
    validate_stop_receipt(S._load(DATA / STOP_RECEIPT))
    bound = dict(sources=sources, binding_sources=binding_sources(), key_wrapper=wrapper,
                 key_wrapper_behaviour=WRAPPER_BEHAVIOUR,
                 qa_receipt=dict(path=str(QA_RECEIPT), sha256=qa_sha), reviewer_actor=receipt['reviewer_actor'],
                 frozen_plan=frozen, dry_run=dict(path=str(DRY_RUN), sha256=dry_sha),
                 authorization=dict(path=str(AUTHORIZATION), sha256=P.sha256_file(AUTHORIZATION)),
                 operator_agent_id=auth['operator_agent_id'], v3_baselines=verify_v3_baselines(),
                 reverify=verify_reverify_identities(),
                 preflight_evidence=TS.validate_preflight_evidence(DATA),
                 full_verify=P.validate_full_verify(DATA / P.FULL_VERIFY[0]),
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
        raise ValueError('GPU task contract must be the systems-owned C run with the reviewed code dependency')
    return task


def route_and_invoke(router, operator):
    route = router.prepare(validate_gpu_task(_load_run(GPU_TASK)), live=True)
    approved = route['approved_route']
    if approved.get('task_id') != GPU_TASK_ID or approved.get('specialist') != 'systems':
        raise RuntimeError('approved route is not the systems C-run route')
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

def run_double(sets, frozen, out):
    """The complete fixed schedule on the lightweight CPU double over the real inputs (code path only),
    then a strict reload into a fresh C-rate optimizer and the production-optimizer refusal."""
    from crypto_predictor.asset_set_optim import SetGPUAccumulatedCPUAdamW
    output = T.open_window(out / 'run')
    report = {}
    C.run_experiment(sets=sets, frozen=frozen, build_model=P.tiny_double, build_optimizer=C.CRateCheckpointAdamW,
                     release=gc.collect, output=output, report=report, commit=lambda: None,
                     sources=binding_sources(), real_model_expectations=False)
    if report['status'] != 'completed':
        raise RuntimeError('CPU double did not complete the schedule: %s %s' % (report['status'], report.get('stop')))
    config = frozen['config']['trainer_config']
    model = P.tiny_double(C.RANK); optimizer = C.CRateCheckpointAdamW(model)
    binding = T.bindings(sets, config, model, sources=binding_sources())
    progress, pointer = T.load_resume(output / 'latest.json', model, optimizer, sets=sets, config=config, binding=binding)
    refused = False
    try:
        model = P.tiny_double(C.RANK)
        T.load_resume(output / 'latest.json', model, SetGPUAccumulatedCPUAdamW(model), sets=sets, config=config,
                      binding=binding)
    except ValueError:
        refused = True
    return dict(
        status=report['status'], updates=progress['updates'], dev_updates=[e['update'] for e in progress['dev_events']],
        checkpoints=[c['name'] for c in report['summary']['checkpoints']],
        origins_sha256=[u['origins_sha256'] for u in report['updates']],
        schedule_equal=[u['origins_sha256'] for u in report['updates']] == frozen['schedule']['origins_sha256'],
        reload_ok=progress['updates'] == C.UPDATES and pointer['role'] == 'latest',
        production_optimizer_refused=refused, output=str(output),
        note=('lightweight CPU double on the real inputs; exercises the code path only; no loss, gradient, timing or '
              'selection value is evidence'))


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
    config = C.run_config()
    report = dict(status='running', mode='cpu_dry_run', schema=DRY_RUN_SCHEMA, binding_set=binding_set(),
                  kind=C.KIND, label=C.LABEL, created_at=S.now(), code_root=str(ROOT), data_root=str(data),
                  config=config, config_sha256=P.digest(config), sources=T.source_hashes(ROOT, C.SOURCES),
                  authorization_note='a dry-run report alone is not execution authorization')
    # ---- 1. static checks (no execution)
    report['key_wrapper'] = verify_wrapper(data)
    report['full_verify'] = P.validate_full_verify(data / P.FULL_VERIFY[0])
    report['preflight_evidence'] = TS.validate_preflight_evidence(data)
    stop = data / STOP_RECEIPT
    validate_stop_receipt(json.loads(stop.read_text()))
    report['stop_receipt'] = dict(path=str(stop), sha256=P.sha256_file(stop))
    report['reverify'] = verify_reverify_identities(data)
    manifest = json.loads((data / WEIGHTS / 'download-manifest.json').read_text())
    if manifest.get('revision') != P.REVISION:
        raise ValueError('pinned Phi-4 revision required')
    report['weights'] = dict(revision=P.REVISION, verifier=dict(WEIGHTS_VERIFIER),
                             full_sha256_verification='deferred to the GPU run (pre-load, direct I/O)',
                             not_attested=C.INTEGRITY['not_attested'])
    if output.exists():
        raise FileExistsError('GPU output directory already exists; launch would be refused')
    report['gpu_output_absent'] = True
    report['binding_sources'] = binding_sources()
    stores, sets = open_sets(data)
    report['stores'] = {p: stores[p]['verification'] for p in P.PAIR}
    # ---- 2. freeze: computed by code from the current sources and inputs BEFORE the double executes anything.
    frozen, _ = expected_frozen_plan(sets, root=data, config=config)
    frozen_file, reused = freeze(frozen_plan_path, frozen, code_root=ROOT, data_root=data)
    report['frozen_plan'] = dict(path=str(frozen_plan_path), sha256=P.sha256_file(frozen_plan_path),
                                 content_sha256=frozen_file['content_sha256'], frozen_at=frozen_file['frozen_at'],
                                 reused_identical_existing_file=reused)
    report['frozen_schedule_origins_sha256'] = frozen['schedule']['origins_sha256']
    report['schedule'] = frozen['schedule']
    report['zero_return'] = frozen['zero_return']
    report['estimates'] = frozen['estimates']
    # ---- 3. the CPU double (code path only)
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
                          config_sha256=report['config_sha256'], dry_run_sha256=P.sha256_file(report_path))))
    return report


# ---------------------------------------------------------------- GPU child

def child_precheck():
    """Under the inherited lock: recheck every mutable condition before any output or CUDA."""
    require_layout()
    launch = _load_run(LAUNCH)
    schedule = C.validate_schedule(launch.get('schedule'))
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
    report = dict(status='running', mode='real_fit_scratch_c_rate_run', kind=C.KIND, label=C.LABEL, created_at=S.now(),
                  pid=os.getpid(), scratch_only=True, promotion=False, performance_claim=False, pilot_updates=0,
                  pilot_initialization=False, lock=lock, child_environment=environment, schedule=schedule,
                  bindings=checked['bindings'], approvals=checked['approvals'], invocation=checked['invoked'],
                  launch_receipt=dict(path=str(LAUNCH), sha256=P.sha256_file(LAUNCH)), integrity=dict(C.INTEGRITY),
                  disclosures=dict(C.DISCLOSURES))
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
        from scripts.probe_asset_set import failure_diagnostics, parameter_accounting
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
        report['weights_verification_scope'] = C.INTEGRITY['not_attested']
        free = shutil.disk_usage(RUN).free
        report['disk'] = dict(free_bytes=free, required_bytes=C.DISK_REQUIRED_BYTES)
        commit()
        if free < C.DISK_REQUIRED_BYTES:
            raise C.RunStop('stopped_admission', 'insufficient disk for the retained checkpoints')
        if child_deadline - clock() < C.full_estimate():
            report['required_seconds_before_load'] = C.full_estimate()
            raise C.RunStop('stopped_admission', 'insufficient overall budget before load')
        import torch, bitsandbytes, transformers
        from types import SimpleNamespace
        from transformers import Phi3Model, BitsAndBytesConfig
        from crypto_predictor.asset_set_model import AssetRegistry, AssetSetConfig
        from crypto_predictor.asset_set_checkpointed import CheckpointedAssetSetPhi4Model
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
        watchdog = C.window_watchdog_class()(OUTPUT, C.POSTLOAD_SECONDS, guard).start()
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
        deadline = C.work_deadline(watchdog.deadline, child_deadline) - T.CONTINGENCY * C.MEASURED['frozen_fingerprint']['value']
        report['work_deadline_monotonic'] = deadline
        report['work_deadline_note'] = 'post-load/overall caps less finalization and the final frozen-base check'
        C.run_experiment(sets=sets, frozen=frozen, build_model=build_model, build_optimizer=C.CRateCheckpointAdamW,
                         release=release, output=OUTPUT, report=report, commit=commit,
                         sources=checked['bindings']['binding_sources'], device='cuda', check=check,
                         synchronize=torch.cuda.synchronize, clock=clock, deadline=deadline,
                         frozen_fingerprint=frozen_before, memory_window=memory_window,
                         authorization=dict(path=str(AUTHORIZATION), sha256=checked['bindings']['authorization']['sha256']),
                         full_verify_sha256=P.FULL_VERIFY[1])
        if report['status'] == 'stopped_host_sigterm':
            report['frozen_base'] = dict(before=frozen_before, after=None, unchanged=None,
                                         note='final check skipped after host SIGTERM (gpu_job SIGKILLs after 5 s)')
            raise S.HostTermination('host SIGTERM recorded by the window')
        frozen_after = frozen_check()
        report['frozen_base'] = dict(before=frozen_before, after=frozen_after, unchanged=frozen_before == frozen_after,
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

def outcome_of_record(output):
    """Host classification of a finished output directory (also covers the watchdog's os._exit paths).

    timeout.json (watchdog hard exit 124) -> stopped_watchdog_timeout; guard-failure.json (watchdog thread guard
    stop, exit 125) -> stopped_guard; otherwise the manifest's final status; a manifest still 'running' or
    missing (hard kill, non-Exception exit) -> invalid_unfinished. Committed checkpoints and pointers are never
    altered by this reading.
    """
    output = Path(output)
    if (output / 'timeout.json').is_file():
        return 'stopped_watchdog_timeout'
    if (output / 'guard-failure.json').is_file():
        return 'stopped_guard'
    path = output / 'manifest.json'
    try:
        manifest = json.loads(path.read_text()) if path.is_file() else None
    except ValueError:
        manifest = None
    status = (manifest or {}).get('status')
    return status if status in C.FINAL_STATUSES + ('failed',) else 'invalid_unfinished'


def cleanup_receipt(launcher_pid, schedule):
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
    checkpoints = sorted(p.name for p in OUTPUT.glob('*.pt')) if OUTPUT.is_dir() else []
    temporaries = sorted(p.name for p in OUTPUT.glob('.ckpt-*')) if OUTPUT.is_dir() else []
    pointers = {}
    for role in T.ROLES:
        path = OUTPUT / (role + '.json')
        if path.is_file():
            record = json.loads(path.read_text())
            pointers[role] = dict(name=record.get('name'), sha256=record.get('sha256'), updates=record.get('updates'))
    finished = clock()
    return dict(status='PASS' if absent and reacquired and wrapper_unchanged and not temporaries else 'FAIL',
                checked_at=S.now(), processes_absent=processes, lock_reacquired_nonblocking=reacquired,
                compute_apps=query, device_memory=memory, manifest_status=manifest.get('status'),
                outcome_of_record=outcome_of_record(OUTPUT),
                manifest_sha256=P.sha256_file(manifest_path) if manifest_path.is_file() else None,
                key_wrapper_bytes_unchanged_after_run=wrapper_unchanged, checkpoint_files=checkpoints,
                checkpoint_temporaries=temporaries, pointers=pointers,
                retained_checkpoints_within_maximum=len(checkpoints) <= C.RETAINED_CHECKPOINTS_MAXIMUM,
                overall_wall_seconds=finished - schedule['opened_monotonic'],
                within_overall_cap=finished <= schedule['overall_deadline_monotonic'],
                promotion=False, note='host-side read-only checks after exit; nvidia-smi only, no CUDA context')


def launch():
    opened = clock()
    schedule = C.schedule(opened)
    P.require_system_monotonic()
    S.require_project_root()
    require_layout()
    prior = [str(p) for p in evidence_paths() if p.exists() or p.is_symlink()]
    if prior:
        raise RuntimeError('prior launch evidence exists; no automatic retry: ' + ', '.join(prior))
    wrapper = verify_wrapper()                          # wrapper bytes first: nothing else runs on a mismatch
    provider_key_present = PROVIDER_KEY in os.environ  # boolean only; the value is never read
    # ---- everything below runs BEFORE the GPU lock; a forged/stale artifact stops here.
    stores, sets = open_sets()
    static, bound = static_bindings(sets)
    approvals = verify_approvals(S.status_router(), bound['reviewer_actor'])
    operator = _load_run(OPERATOR)
    if operator.get('agent_id') != bound['operator_agent_id']:
        raise RuntimeError('operator differs from the authorized operator')
    route, identity = route_and_invoke(S.host_router(), operator)
    if schedule['child_deadline_monotonic'] - clock() < C.full_estimate():
        raise TimeoutError('pre-lock validation consumed the overall budget; not launched')
    command = [str(PYTHON), str(ROOT / 'scripts/gpu_job.py'), '--nonblocking', '--',
               str(PYTHON), str(ROOT / 'scripts/pair_c_run.py'), 'run']
    environment = TS.child_environment()
    child_names = prohibited_name_diagnostic(environment)
    if child_names['any_prohibited_present']:
        raise RuntimeError('prepared child environment still carries a prohibited name; not launched')
    S.exclusive_json(LAUNCH, dict(
        schema=LAUNCH_SCHEMA, kind=C.KIND, label=C.LABEL, created_at=S.now(),
        command=command, output=str(OUTPUT), schedule=schedule, bindings=bound, bindings_sha256=P.digest(bound),
        approvals=approvals, operator_agent_id=operator['agent_id'],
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
    receipt = cleanup_receipt(process.pid, schedule)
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
