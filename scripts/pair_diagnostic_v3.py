#!/usr/bin/env python3
"""One fixed, reviewed update-stability diagnostic v3 of the BTC/ETH pair trainer (branches B and C).

  dry-run --frozen-plan PATH --report PATH [--with-double]
          CPU only (CUDA_VISIBLE_DEVICES empty). After the static checks and BEFORE the CPU double executes
          anything, writes the frozen plan (decision criteria, rates, config/plan/source/plan-document sha256,
          v2 reference, limits, integrity disclosure) computed by code from the current sources; then the
          dry-run report bound to it. Never overwritten: an existing frozen plan is reused only if its content
          is identical. The launch requires both at runs/pair-diagnostic-v3/{frozen-plan,dry-run}.json.
  launch  host wrapper, at most once: validates the key-wrapper bytes, frozen plan, receipts, dry-run,
          authorization, approvals, route and invocation BEFORE the lock, then
          scripts/gpu_job.py --nonblocking -- this script run
  run     GPU child; only under gpu_job.py (inherited lock FD); rechecks every binding under the lock

Expected host invocation (reviewed non-printing key wrapper, bound by sha256 in the authorization):
  .venv-backbone/bin/python runs/pair-trainer-v1/with_key.py <abs .venv-backbone/bin/python> \
      <abs scripts/pair_diagnostic_v3.py> launch

Adapted from the reviewed v2 launcher (scripts/pair_diagnostic.py, imported unchanged for the wrapper,
environment and verifier constants). Unchanged: systems launcher, shared .gpu.lock via gpu_job.py, 11,100
MiB whole-device cap, 3 s telemetry freshness, 600 s post-load / 1,500 s overall schedule and reserves,
v2 admission rule, direct-I/O Phi-4 verification before the load (no buffered fallback), store evidence
mode, frozen-base checks, secret-stripped child environment, no retry. Changed: run directory, task IDs,
branch rates (B, C), frozen-plan binding, v2 reference binding, decision record (final status failed or
unfinished -> invalid), and open_sets: the artifact index falls back to the shared checkout when this checkout
lacks it (a worktree); the opener sha-checks the index against the approved digest, and main-checkout
behaviour is unchanged. v1 and v2 evidence is never
a v3 input or output; only the bound v2 manifest/dry-run are READ (sha256-checked) as the B reference.

Integrity disclosure (not resolved here): the direct-I/O check attests only the bytes it read before the
load; Phi3Model.from_pretrained then reads the shards buffered (page cache / mmap). That load was not
attested in v2 and is not attested in v3; never report "loaded weights equal the manifest".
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
from crypto_predictor import pair_diagnostic as D
from crypto_predictor import pair_diagnostic_v3 as V3
from scripts import pair_preflight as S       # reviewed lifecycle/router helpers, reused unchanged
from scripts import pair_trainer as TS        # reviewed trainer launcher helpers, reused unchanged
from scripts import pair_diagnostic as V2     # reviewed v2 launcher: wrapper, environment, verifier constants
from scripts.highres_probe import durable_json

DATA = ROOT
RUN_DIR = 'runs/pair-diagnostic-v3'
RUN = ROOT / RUN_DIR
PRIOR_RUN_DIRS = ('runs/pair-diagnostic-v1', 'runs/pair-diagnostic-v2')     # preserved evidence; never v3 I/O
SUPERSEDED_V3_TASK_IDS = ('pair-diagnostic-v3-code', 'pair-diagnostic-v3-code-qa', 'pair-diagnostic-v3-code-r2',
                          'pair-diagnostic-v3-code-r2-qa', 'pair-diagnostic-v3-code-r3', 'pair-diagnostic-v3-code-r3-qa')
PRIOR_TASK_IDS = (V2.V1_TASK_IDS + (V2.CODE_TASK_ID, V2.QA_TASK_ID, V2.GPU_TASK_ID, 'pair-diagnostic-v2-gpu-artifact-qa')
                  + SUPERSEDED_V3_TASK_IDS)      # earlier v3 boundaries: their approvals bind superseded bytes
PRIOR_QA_REPORTS = ('docs/QA_PAIR_DIAGNOSTIC_CODE.md', 'docs/QA_PAIR_DIAGNOSTIC_V2.md',
                    'docs/QA_PAIR_DIAGNOSTIC_V2_ARTIFACTS.md')
OUTPUT = RUN / 'actual-diagnostic'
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
CODE_TASK_ID = 'pair-diagnostic-v3-code-r4'      # the router task whose approval binds these final bytes
QA_TASK_ID = 'pair-diagnostic-v3-code-r4-qa'
GPU_TASK_ID = 'pair-diagnostic-v3-gpu'
WORKTREE = '.worktrees/pair-diagnostic-v3'
AUTHORIZATION_SCHEMA = 'pair_diagnostic_gpu_authorization_v3'
DRY_RUN_SCHEMA = 'pair_diagnostic_dry_run_v3'
LAUNCH_SCHEMA = 'pair_diagnostic_launch_v3'
FROZEN_FILE_SCHEMA = 'pair_diagnostic_v3_frozen_plan_file_v1'
WEIGHTS_VERIFIER = dict(V2.WEIGHTS_VERIFIER)
CODE_FILES = tuple(s for s in V3.DIAGNOSTIC_SOURCES if not s.startswith('docs/'))
BYTE_BOUND_APPROVALS = dict(V2.BYTE_BOUND_APPROVALS, **{CODE_TASK_ID: (WORKTREE, CODE_FILES)})
STATUS_APPROVALS = P.STATUS_APPROVALS
WRAPPER = V2.WRAPPER
WRAPPER_BEHAVIOUR = V2.WRAPPER_BEHAVIOUR
PROVIDER_KEY = V2.PROVIDER_KEY
PROHIBITED_MARKERS = V2.PROHIBITED_MARKERS
STOP_RECEIPT = V2.STOP_RECEIPT
WEIGHTS = V2.WEIGHTS
PRIOR_VERIFICATION = V2.PRIOR_VERIFICATION
LOAD_ESTIMATE_SECONDS = V2.LOAD_ESTIMATE_SECONDS
prohibited_name_diagnostic = V2.prohibited_name_diagnostic
clock = time.monotonic


def evidence_paths():
    return [globals()[name] for name in LAUNCH_EVIDENCE]


def input_paths():
    return [QA_RECEIPT, AUTHORIZATION, FROZEN_PLAN, DRY_RUN, GPU_TASK, OPERATOR]


# ---------------------------------------------------------------- path guards (v1 and v2 evidence refused)

def refuse_prior_path(path):
    """Preserved v1/v2 evidence (run dirs in this or the shared checkout, prior QA reports) is never v3 I/O."""
    candidates = {Path(os.path.abspath(path)), Path(os.path.realpath(path))}
    bases = {ROOT, DATA, S.shared_root(ROOT)}
    roots = {Path(os.path.abspath(base / d)) for base in bases for d in PRIOR_RUN_DIRS}
    roots |= {Path(os.path.realpath(r)) for r in roots}
    reports = {Path(os.path.realpath(base / r)) for base in bases for r in PRIOR_QA_REPORTS}
    for candidate in candidates:
        if candidate in reports or any(candidate == r or r in candidate.parents for r in roots):
            raise ValueError('v1/v2 evidence is never a v3 input or output: ' + str(path))
    return path


def require_v3_path(path):
    refuse_prior_path(RUN)
    refuse_prior_path(path)
    run = Path(os.path.abspath(RUN))
    if run not in Path(os.path.abspath(path)).parents:
        raise ValueError('v3 evidence must lie under ' + str(run) + ': ' + str(path))
    return path


def require_v3_layout():
    for path in input_paths() + evidence_paths():
        require_v3_path(path)
    return True


def _load_v3(path):
    return S._load(require_v3_path(path))


def binding_set():
    return dict(schema=DRY_RUN_SCHEMA, run_dir=RUN_DIR, code_task_id=CODE_TASK_ID, qa_task_id=QA_TASK_ID,
                gpu_task_id=GPU_TASK_ID, worktree=WORKTREE, authorization_schema=AUTHORIZATION_SCHEMA,
                launch_schema=LAUNCH_SCHEMA, frozen_plan_schema=V3.FROZEN_SCHEMA, frozen_file_schema=FROZEN_FILE_SCHEMA,
                frozen_plan_path=RUN_DIR + '/frozen-plan.json', weights_verifier=dict(WEIGHTS_VERIFIER),
                diagnostic_sources=list(V3.DIAGNOSTIC_SOURCES), plan_document=V3.PLAN_DOCUMENT,
                byte_bound_approvals={t: [w, list(f)] for t, (w, f) in sorted(BYTE_BOUND_APPROVALS.items())},
                status_approvals=list(STATUS_APPROVALS), limits=dict(V3.LIMITS),
                v2_reference=dict(manifest=V3.V2_REFERENCE['manifest'], sha256=V3.V2_REFERENCE['manifest_sha256'],
                                  dry_run=V3.V2_REFERENCE['dry_run'], dry_run_sha256=V3.V2_REFERENCE['dry_run_sha256']),
                prior_refused=dict(run_dirs=list(PRIOR_RUN_DIRS), task_ids=list(PRIOR_TASK_IDS),
                                   qa_reports=list(PRIOR_QA_REPORTS),
                                   rule='preserved unchanged; never a v3 input or output (v2 reference read-only)'))


def open_sets(root=None):
    index = ROOT / P.INDEX if (ROOT / P.INDEX).is_file() else S.shared_root(ROOT) / P.INDEX  # sha-checked by the opener
    return P.open_pair((DATA if root is None else root) / P.STORE, index)


def binding_sources():
    return T.source_hashes(ROOT, tuple(s for s in V3.SOURCES if not s.startswith('tests/')))


def verify_wrapper(root=None):
    return V2.verify_wrapper(DATA if root is None else root)


# ---------------------------------------------------------------- v2 reference and frozen plan

def verify_v2_reference(root=None):
    """READ-ONLY: the bound v2 manifest/dry-run bytes and the B reference values copied into the v3 code."""
    root = DATA if root is None else Path(root)
    ref = V3.V2_REFERENCE
    record = {}
    for key in ('manifest', 'dry_run'):
        path = root / ref[key]
        if path.is_symlink() or not path.is_file() or P.sha256_file(path) != ref[key + '_sha256']:
            raise ValueError('v2 reference evidence differs from its recorded sha256: ' + ref[key])
        record[key] = dict(path=ref[key], sha256=ref[key + '_sha256'])
    manifest = json.loads((root / ref['manifest']).read_text())
    dry = json.loads((root / ref['dry_run']).read_text())
    actual = V3.reference_from_manifest(manifest)
    expected = {k: ref[k] for k in actual}
    if actual != expected:
        raise ValueError('v2 branch B reference values differ from the v2 manifest')
    if dry.get('plan_sha256') != ref['plan_sha256'] or dry.get('config_sha256') != ref['config_sha256']:
        raise ValueError('v2 dry-run plan/config binding differs')
    record.update(values_equal=True, branch='B', plan_sha256=ref['plan_sha256'], config_sha256=ref['config_sha256'],
                  use=ref['use'])
    return record


def expected_frozen_plan(sets, *, root=None):
    config = V3.diagnostic_config()
    plan = V3.build_plan(sets, config, expected_batch_sha256=V3.EXPECTED_BATCH_SHA256,
                         expected_v2_plan_sha256=V3.V2_REFERENCE['plan_sha256'])
    sources = T.source_hashes(ROOT, V3.SOURCES)
    return V3.frozen_plan(config=config, plan=plan, sources=sources,
                          plan_document=dict(path=V3.PLAN_DOCUMENT, sha256=sources[V3.PLAN_DOCUMENT]),
                          v2_reference_record=verify_v2_reference(root), binding_set=binding_set()), plan


def verify_frozen_plan(sets):
    """The frozen plan file must equal the plan recomputed now from the current sources and inputs."""
    require_v3_path(FROZEN_PLAN)
    if FROZEN_PLAN.is_symlink() or not FROZEN_PLAN.is_file():
        raise ValueError('regular frozen plan required')
    sha = P.sha256_file(FROZEN_PLAN)
    stored = json.loads(FROZEN_PLAN.read_text())
    expected, plan = expected_frozen_plan(sets)
    if (stored.get('schema') != FROZEN_FILE_SCHEMA or stored.get('cuda_initialized') is not False
            or not isinstance(stored.get('content'), dict)
            or stored.get('content_sha256') != P.digest(stored['content'])):
        raise ValueError('frozen plan file is malformed')
    if stored['content_sha256'] != P.digest(expected):
        differing = sorted(k for k in set(expected) | set(stored['content'])
                           if json.dumps(stored['content'].get(k), sort_keys=True)
                           != json.dumps(expected.get(k), sort_keys=True))
        raise ValueError('frozen plan differs from the current sources/config/plan: ' + ', '.join(differing))
    return dict(path=str(FROZEN_PLAN), sha256=sha, content_sha256=stored['content_sha256'],
                frozen_at=stored.get('frozen_at')), plan


# ---------------------------------------------------------------- static bindings

def expected_authorization(dry_sha, dry, qa_sha, frozen):
    config = V3.diagnostic_config()
    return dict(schema=AUTHORIZATION_SCHEMA, task_id=GPU_TASK_ID, code_task_id=CODE_TASK_ID, qa_task_id=QA_TASK_ID,
                run_dir=RUN_DIR, weights_verifier=dict(WEIGHTS_VERIFIER),
                superseded=dict(run_dirs=list(PRIOR_RUN_DIRS), task_ids=list(PRIOR_TASK_IDS),
                                rule='v1/v2 evidence preserved unchanged; never a v3 input (v2 reference read-only)'),
                kind=V3.KIND, label=V3.LABEL, arm=V3.ARM,
                config_sha256=P.digest(config), plan_sha256=dry['plan_sha256'], dry_run_sha256=dry_sha,
                frozen_plan_sha256=frozen['sha256'], frozen_plan_content_sha256=frozen['content_sha256'],
                decision_criteria_sha256=P.digest(V3.DECISION_CRITERIA),
                v2_reference_manifest_sha256=V3.V2_REFERENCE['manifest_sha256'],
                qa_receipt_sha256=qa_sha, preflight_evidence_sha256=TS.PREFLIGHT_MANIFEST[1],
                host_boundary_sha256=P.HOST_BOUNDARY[1], scoped_router_config_sha256=P.SCOPED_ROUTER_CONFIG[1],
                key_wrapper=dict(path=WRAPPER[0], sha256=WRAPPER[1], behaviour=WRAPPER_BEHAVIOUR),
                post_load_seconds=P.POSTLOAD_SECONDS, overall_seconds=P.OVERALL_SECONDS,
                maximum_total_device_mib=P.MAXIMUM_TOTAL_DEVICE_MIB, freshness_seconds=P.FRESHNESS_SECONDS,
                spare_mib=P.SPARE_MIB,
                reserves=dict(host_shutdown=P.HOST_SHUTDOWN_RESERVE, host_receipt=P.HOST_RECEIPT_RESERVE,
                              child_exit=P.CHILD_EXIT_RESERVE, finalization=P.FINALIZATION_RESERVE),
                learning_rates={b['name']: b['learning_rates'] for b in config['branches']},
                authoritative_rates_A=dict(V3.AUTHORITATIVE_A_RATES),
                branch_order=config['branch_order'], updates_per_branch=V3.UPDATES_PER_BRANCH,
                scratch_updates_maximum=config['scratch_updates_maximum'], microbatch_origins=T.MICROBATCH_ORIGINS,
                effective_batch=V3.EFFECTIVE_BATCH, monitor_origins=V3.MONITOR_ORIGINS, subset_origins=V3.SUBSET_ORIGINS,
                batch_origins_sha256=list(V3.EXPECTED_BATCH_SHA256), development_scoring=False, pilot_updates=0,
                checkpoints=False, scratch_only=True, promotion=False, no_retry=True, launches=1,
                integrity_not_attested=V3.INTEGRITY['not_attested'],
                integrity_unresolved=V3.INTEGRITY['unresolved_prerequisite'], host_approval=P.HOST_APPROVAL)


def verify_qa(root=ROOT):
    receipt = _load_v3(QA_RECEIPT)
    if (receipt.get('status') != 'PASS' or receipt.get('open_conditions') != []
            or receipt.get('task_id') != CODE_TASK_ID or receipt.get('qa_task_id') != QA_TASK_ID
            or not isinstance(receipt.get('reviewer_actor'), str)
            or set(receipt.get('source_hashes', {})) != set(V3.SOURCES)):
        raise ValueError('independent PASS receipt must bind the exact reviewed task, reviewer and source scope')
    if receipt['source_hashes'] != T.source_hashes(root, V3.SOURCES):
        raise ValueError('reviewed source changed after PASS')
    report = Path(refuse_prior_path(receipt['report_path']))
    if report.is_symlink() or not report.is_file() or P.sha256_file(report) != receipt['report_sha256']:
        raise ValueError('reviewed QA report changed')
    return receipt


def verify_dry_run(sets, sources, frozen, plan):
    require_v3_path(DRY_RUN)
    if DRY_RUN.is_symlink() or not DRY_RUN.is_file():
        raise ValueError('regular dry-run report required')
    sha = P.sha256_file(DRY_RUN)
    dry = json.loads(DRY_RUN.read_text())
    config = V3.diagnostic_config()
    if (dry.get('status') != 'passed' or dry.get('mode') != 'cpu_dry_run' or dry.get('cuda_initialized') is not False
            or dry.get('config') != config or dry.get('config_sha256') != P.digest(config)
            or not isinstance(dry.get('plan'), dict) or dry.get('plan_sha256') != P.digest(dry['plan'])):
        raise ValueError('passing CPU dry-run bound to the current config required')
    if dry.get('schema') != DRY_RUN_SCHEMA or dry.get('binding_set') != binding_set():
        raise ValueError('dry-run is not bound to the v3 run directory, task IDs and weights verifier')
    if dry.get('sources') != sources:
        raise ValueError('dry-run was not produced from the reviewed sources (stale)')
    if dry.get('code_root') != str(ROOT) or dry.get('data_root') != str(DATA):
        raise ValueError('dry-run must come from the main checkout')
    if (dry.get('frozen_plan') or {}).get('sha256') != frozen['sha256'] or \
            (dry.get('frozen_plan') or {}).get('content_sha256') != frozen['content_sha256']:
        raise ValueError('dry-run frozen-plan binding differs')
    if dry['plan_sha256'] != P.digest(plan):
        raise ValueError('recomputed plan differs from the bound dry-run plan')
    if (dry.get('full_verify') or {}).get('sha256') != P.FULL_VERIFY[1]:
        raise ValueError('dry-run full-verify binding differs')
    if (dry.get('preflight_evidence') or {}).get('sha256') != TS.PREFLIGHT_MANIFEST[1]:
        raise ValueError('dry-run preflight evidence binding differs')
    if (dry.get('stop_receipt') or {}).get('sha256') != P.sha256_file(DATA / STOP_RECEIPT):
        raise ValueError('dry-run stop-receipt binding differs')
    if (dry.get('key_wrapper') or {}).get('sha256') != WRAPPER[1]:
        raise ValueError('dry-run key-wrapper binding differs')
    double = dry.get('double') or {}
    if double.get('status') != 'passed' or double.get('comparison') != 'complete' or double.get('reset_equal') is not True:
        raise ValueError('dry-run must include the passing CPU double of the complete diagnostic')
    if V3.validate_batches(sets, dry['plan']) != dry.get('batch_validation'):
        raise ValueError('dry-run batch validation differs')
    return dry, sha


def verify_authorization(dry_sha, dry, qa_sha, frozen):
    auth = _load_v3(AUTHORIZATION)
    for key, value in expected_authorization(dry_sha, dry, qa_sha, frozen).items():
        if auth.get(key) != value:
            raise ValueError('GPU authorization differs: ' + key)
    from crypto_predictor.claude_runtime import parse_actor
    parse_actor(auth.get('operator_agent_id'))
    return auth


def static_bindings(sets):
    """Content checks that need no router: identical before the lock and again under it."""
    require_v3_layout()
    wrapper = verify_wrapper()
    receipt = verify_qa()
    sources = receipt['source_hashes']
    frozen, plan = verify_frozen_plan(sets)
    dry, dry_sha = verify_dry_run(sets, sources, frozen, plan)
    qa_sha = P.sha256_file(QA_RECEIPT)
    auth = verify_authorization(dry_sha, dry, qa_sha, frozen)
    S.verify_host_boundary()
    S.scoped_config()
    from scripts.highres_probe import validate_stop_receipt
    validate_stop_receipt(S._load(DATA / STOP_RECEIPT))
    bound = dict(sources=sources, binding_sources=binding_sources(), key_wrapper=wrapper,
                 qa_receipt=dict(path=str(QA_RECEIPT), sha256=qa_sha), reviewer_actor=receipt['reviewer_actor'],
                 frozen_plan=frozen, dry_run=dict(path=str(DRY_RUN), sha256=dry_sha),
                 authorization=dict(path=str(AUTHORIZATION), sha256=P.sha256_file(AUTHORIZATION)),
                 operator_agent_id=auth['operator_agent_id'],
                 v2_reference=verify_v2_reference(),
                 preflight_evidence=TS.validate_preflight_evidence(DATA),
                 full_verify=P.validate_full_verify(DATA / P.FULL_VERIFY[0]),
                 stop_receipt=dict(path=str(DATA / STOP_RECEIPT), sha256=P.sha256_file(DATA / STOP_RECEIPT)),
                 host_boundary=dict(path=P.HOST_BOUNDARY[0], sha256=P.HOST_BOUNDARY[1]),
                 scoped_router_config=dict(path=P.SCOPED_ROUTER_CONFIG[0], sha256=P.SCOPED_ROUTER_CONFIG[1]),
                 config_sha256=dry['config_sha256'], plan_sha256=dry['plan_sha256'], data=P.preprocessing_record(sets))
    return dry, bound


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
        raise ValueError('GPU task contract must be the systems-owned v3 diagnostic with the reviewed code dependency')
    return task


def route_and_invoke(router, operator):
    route = router.prepare(validate_gpu_task(_load_v3(GPU_TASK)), live=True)
    approved = route['approved_route']
    if approved.get('task_id') != GPU_TASK_ID or approved.get('specialist') != 'systems':
        raise RuntimeError('approved route is not the systems diagnostic route')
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

def run_double(sets, plan, config=None):
    """The complete diagnostic on the lightweight CPU double over the planned real inputs (code path only)."""
    report = {}
    V3.run_diagnostic(sets=sets, plan=plan, config=config, build_model=P.tiny_double, release=gc.collect,
                      report=report, commit=lambda: None)
    c = report['branches'].get('C') or {}
    return report, dict(
        status='passed' if report['status'] == 'passed' else 'failed', comparison=report['comparison']['status'],
        reset_equal=(c.get('reset_equality') or {}).get('all_equal'),
        initial_predictions_equal=(c.get('initial_prediction_equality') or {}).get('bytes_equal'),
        completed_updates=report['comparison']['completed_updates'], scratch_updates=report['scratch_updates'],
        learning_rates={n: report['branches'][n]['learning_rates'] for n in report['branches']},
        decision_gates=report['decision']['gates'], decision_mechanics_outcome=report['decision']['outcome'],
        note=('lightweight CPU double on the planned real inputs; exercises the code path only; no loss, gradient, '
              'timing or decision value is recorded as evidence or meaningful'))


def _output_path(path, output, *, may_exist=False):
    path = Path(path).resolve()
    if path == output or output in path.parents:
        raise ValueError('dry-run outputs must not be inside the GPU output directory')
    refuse_prior_path(path)
    if path.exists() and not may_exist:
        raise FileExistsError('dry-run output exists; never overwritten: ' + str(path))
    return path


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
                  frozen_by='scripts/pair_diagnostic_v3.py dry-run (CPU)', code_root=str(code_root),
                  data_root=str(data_root), cuda_initialized=torch.cuda.is_initialized(),
                  note=('content_sha256 is recomputed and compared by the launcher before and under the lock; any '
                        'source, config, plan, plan-document, criteria or reference difference refuses the launch'))
    if record['cuda_initialized']:
        raise RuntimeError('CUDA was initialized before the freeze')
    S.exclusive_json(path, record)
    return record, False


def dry_run(report_path, frozen_plan_path, with_double=False):
    """CPU dry run: static checks, then the freeze (before any execution), then the double and the report."""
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
    config = V3.diagnostic_config()
    report = dict(status='running', mode='cpu_dry_run', schema=DRY_RUN_SCHEMA, binding_set=binding_set(),
                  kind=V3.KIND, label=V3.LABEL, created_at=S.now(),
                  code_root=str(ROOT), data_root=str(data), config=config, config_sha256=P.digest(config),
                  sources=T.source_hashes(ROOT, V3.SOURCES),
                  authorization_note='a dry-run report alone is not execution authorization')
    # ---- 1. static checks (no execution)
    report['key_wrapper'] = verify_wrapper(data)
    report['full_verify'] = P.validate_full_verify(data / P.FULL_VERIFY[0])
    report['preflight_evidence'] = TS.validate_preflight_evidence(data)
    stop = data / STOP_RECEIPT
    validate_stop_receipt(json.loads(stop.read_text()))
    report['stop_receipt'] = dict(path=str(stop), sha256=P.sha256_file(stop))
    manifest = json.loads((data / WEIGHTS / 'download-manifest.json').read_text())
    if manifest.get('revision') != P.REVISION:
        raise ValueError('pinned Phi-4 revision required')
    report['weights'] = dict(revision=P.REVISION, verifier=dict(WEIGHTS_VERIFIER),
                             full_sha256_verification='deferred to the GPU run (pre-load, direct I/O)',
                             not_attested=V3.INTEGRITY['not_attested'])
    if output.exists():
        raise FileExistsError('GPU output directory already exists; launch would be refused')
    report['gpu_output_absent'] = True
    report['binding_sources'] = binding_sources()
    report['v3_layout'] = dict(run_dir=str(data / RUN_DIR), inputs=[p.name for p in input_paths()],
                               launch_evidence=[p.name for p in evidence_paths()],
                               prior_v3_launch_evidence=sorted(p.name for p in evidence_paths()
                                                               if (data / RUN_DIR / p.name).exists()),
                               prior_refused=list(PRIOR_RUN_DIRS))
    stores, sets = open_sets(data)
    report['stores'] = {p: stores[p]['verification'] for p in P.PAIR}
    # ---- 2. freeze: computed by code from the current sources and inputs BEFORE the double executes anything.
    frozen, plan = expected_frozen_plan(sets, root=data)
    frozen_file, reused = freeze(frozen_plan_path, frozen, code_root=ROOT, data_root=data)
    report['frozen_plan'] = dict(path=str(frozen_plan_path), sha256=P.sha256_file(frozen_plan_path),
                                 content_sha256=frozen_file['content_sha256'], frozen_at=frozen_file['frozen_at'],
                                 reused_identical_existing_file=reused)
    report['plan'] = plan
    report['plan_sha256'] = P.digest(plan)
    report['batch_validation'] = V3.validate_batches(sets, plan)
    report['sequence_estimate'] = D.sequence_estimate()
    report['load_estimate_seconds'] = LOAD_ESTIMATE_SECONDS
    report['full_estimate_seconds'] = full_estimate()
    # ---- 3. the CPU double (code path only)
    import torch
    if with_double:
        torch.set_num_threads(1)
        _, report['double'] = run_double(sets, plan, config)
    report['cuda_initialized'] = torch.cuda.is_initialized()
    if report['cuda_initialized']:
        raise RuntimeError('CUDA was initialized during the dry run')
    report['status'] = 'passed'
    report['seconds'] = time.monotonic() - started
    S.exclusive_json(report_path, report)
    print(json.dumps(dict(status='passed', report=str(report_path), frozen_plan=str(frozen_plan_path),
                          frozen_plan_sha256=report['frozen_plan']['sha256'],
                          frozen_plan_content_sha256=frozen_file['content_sha256'],
                          config_sha256=report['config_sha256'], plan_sha256=report['plan_sha256'],
                          decision_criteria_sha256=P.digest(V3.DECISION_CRITERIA),
                          dry_run_sha256=P.sha256_file(report_path))))
    return report


# ---------------------------------------------------------------- GPU child

def full_estimate():
    return LOAD_ESTIMATE_SECONDS + D.sequence_estimate()['total'] + P.FINALIZATION_RESERVE


def child_precheck():
    """Under the inherited lock: recheck every mutable condition before any output or CUDA."""
    require_v3_layout()
    launch = _load_v3(LAUNCH)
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
    require_v3_layout()                   # never write into preserved v1/v2 evidence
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
    schedule, sets, plan = checked['schedule'], checked['sets'], checked['plan']
    child_deadline = schedule['child_deadline_monotonic']
    OUTPUT.mkdir(parents=False, exist_ok=False)
    report = dict(status='running', mode='real_fit_scratch_update_stability_diagnostic_v3', kind=V3.KIND,
                  label=V3.LABEL, created_at=S.now(), pid=os.getpid(), scratch_only=True, promotion=False,
                  performance_claim=False, pilot_updates=0, pilot_initialization=False, development_scoring=False,
                  stop_reasons=[], lock=lock, child_environment=environment, schedule=schedule,
                  bindings=checked['bindings'], approvals=checked['approvals'], invocation=checked['invoked'],
                  launch_receipt=dict(path=str(LAUNCH), sha256=P.sha256_file(LAUNCH)),
                  integrity=dict(V3.INTEGRITY))
    def commit():
        durable_json(OUTPUT / 'manifest.json', report)
    def terminate(signum, frame):
        raise S.HostTermination('host SIGTERM at the overall deadline (signal %d)' % signum)
    signal.signal(signal.SIGTERM, terminate)
    watchdog = sampler = backbone = loaded = None
    cached = {}
    commit()
    try:
        from scripts.highres_probe import device_snapshot
        from scripts.probe_asset_set import GuardedWatchdog, failure_diagnostics, parameter_accounting
        from crypto_predictor.weights_direct import verify_official_weights_direct
        report['weights_verifier'] = dict(WEIGHTS_VERIFIER)
        commit()
        t = clock()
        try:
            report['weights_verification'] = verify_official_weights_direct(DATA / WEIGHTS, DATA / PRIOR_VERIFICATION)
        except Exception as error:
            report['weights_verification'] = dict(status='failed', error_type=type(error).__name__,
                                                  diagnostics=getattr(error, 'diagnostics', None))
            raise
        finally:
            report['weights_verification_seconds'] = clock() - t
        report['weights_verification_scope'] = V3.INTEGRITY['not_attested']
        commit()
        if child_deadline - clock() < full_estimate():
            report['stop_reasons'].append('insufficient_overall_budget_before_load')
            report.update(status='stopped_not_admitted', required_seconds_before_load=full_estimate(),
                          decision=V3.no_conclusion('incomplete', 'insufficient_overall_budget_before_load'))
            return EXIT_STOPPED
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
        def frozen():
            check(); value = frozen_base_fingerprint(SimpleNamespace(backbone=backbone)); check()
            return value
        t = clock(); frozen_before = frozen(); report['frozen_fingerprint_seconds'] = clock() - t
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
        deadline = P.work_deadline(watchdog.deadline, child_deadline) - D.CONTINGENCY * D.FROZEN_CHECK_SECONDS
        report['work_deadline_monotonic'] = deadline
        report['work_deadline_note'] = 'post-load/overall caps less finalization and the final frozen-base check'
        V3.run_diagnostic(sets=sets, plan=plan, build_model=build_model, release=release, report=report, commit=commit,
                          device='cuda', check=check, synchronize=torch.cuda.synchronize, clock=clock, deadline=deadline,
                          frozen_check=frozen, frozen_reference=frozen_before, memory_window=memory_window,
                          v2_reference=V3.V2_REFERENCE)
        frozen_after = frozen()
        report['frozen_base'] = dict(before=frozen_before, after=frozen_after, unchanged=frozen_before == frozen_after)
        report['decision'] = V3.evaluate(report, v2_reference=V3.V2_REFERENCE, require_frozen_final=True)
        if frozen_before != frozen_after:
            raise RuntimeError('frozen base changed')
        report['final_memory'] = snapshot(); report['device_guard'] = guard.summary()
        report['output_files'] = sorted(p.name for p in OUTPUT.iterdir())
    except Exception as error:
        if watchdog is not None:
            watchdog._persist_loading(force=True, stop_reason=type(error).__name__ + ': ' + str(error))
        report.update(status='failed', error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
        report['decision'] = V3.no_conclusion('invalid', 'terminal_failure:' + type(error).__name__)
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
        # frozen reading rule: failed or unfinished (non-Exception exit) -> invalid; missing final decision -> invalid
        V3.finalize_decision(report, 'cleanup_failure' if report.get('cleanup_errors') else None)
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
    manifest_path = OUTPUT / 'manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    processes = dict(launcher=S._process_absent(launcher_pid), diagnostic=S._process_absent(manifest.get('pid')),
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
    finished = clock()
    return dict(status='PASS' if absent and reacquired and wrapper_unchanged and not checkpoints else 'FAIL',
                checked_at=S.now(), processes_absent=processes, lock_reacquired_nonblocking=reacquired,
                compute_apps=query, device_memory=memory, manifest_status=manifest.get('status'),
                comparison_status=(manifest.get('comparison') or {}).get('status'),
                decision_outcome=(manifest.get('decision') or {}).get('outcome'),
                manifest_sha256=P.sha256_file(manifest_path) if manifest_path.is_file() else None,
                key_wrapper_bytes_unchanged_after_run=wrapper_unchanged, checkpoint_files=checkpoints,
                overall_wall_seconds=finished - schedule['opened_monotonic'],
                within_overall_cap=finished <= schedule['overall_deadline_monotonic'],
                promotion=False, note='host-side read-only checks after exit; nvidia-smi only, no CUDA context')


def launch():
    opened = clock()
    schedule = P.schedule(opened)
    P.require_system_monotonic()
    S.require_project_root()
    require_v3_layout()
    prior = [str(p) for p in evidence_paths() if p.exists() or p.is_symlink()]
    if prior:
        raise RuntimeError('prior launch evidence exists; no automatic retry: ' + ', '.join(prior))
    wrapper = verify_wrapper()                          # wrapper bytes first: nothing else runs on a mismatch
    provider_key_present = PROVIDER_KEY in os.environ  # boolean only; the value is never read
    # ---- everything below runs BEFORE the GPU lock; a forged/stale artifact stops here.
    stores, sets = open_sets()
    dry, bound = static_bindings(sets)
    approvals = verify_approvals(S.status_router(), bound['reviewer_actor'])
    operator = _load_v3(OPERATOR)
    if operator.get('agent_id') != bound['operator_agent_id']:
        raise RuntimeError('operator differs from the authorized operator')
    route, identity = route_and_invoke(S.host_router(), operator)
    if schedule['child_deadline_monotonic'] - clock() < full_estimate():
        raise TimeoutError('pre-lock validation consumed the overall budget; not launched')
    command = [str(PYTHON), str(ROOT / 'scripts/gpu_job.py'), '--nonblocking', '--',
               str(PYTHON), str(ROOT / 'scripts/pair_diagnostic_v3.py'), 'run']
    environment = TS.child_environment()
    child_names = prohibited_name_diagnostic(environment)
    if child_names['any_prohibited_present']:
        raise RuntimeError('prepared child environment still carries a prohibited name; not launched')
    S.exclusive_json(LAUNCH, dict(
        schema=LAUNCH_SCHEMA, kind=V3.KIND, label=V3.LABEL, created_at=S.now(),
        command=command, output=str(OUTPUT), schedule=schedule, bindings=bound, bindings_sha256=P.digest(bound),
        approvals=approvals, operator_agent_id=operator['agent_id'],
        route=dict(path=str(ROUTE), source=route.get('source'), approved_route=route['approved_route']),
        route_sha256=P.sha256_file(ROUTE), identity_sha256=P.sha256_file(IDENTITY),
        actual_model=identity.get('actual_model'), actual_reasoning_effort=identity.get('actual_reasoning_effort'),
        host_approval=P.HOST_APPROVAL, key_wrapper=wrapper,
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
                          within_overall_cap=receipt['within_overall_cap'])))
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
