"""Fixed BTC/ETH synchronized-set GPU *profiling* preflight: config, plan, deadlines, arms.

Reviewable core of one systems-run preflight (scripts/pair_preflight.py). For each
admitted configuration it measures exactly ONE isolated profiling update of
effective batch 32 (32 fit-origin microsteps at microbatch 1), followed by a
complete scratch checkpoint write and strict reload. These are NOT pilot training
updates (the pilot of docs/ASSET_SET_PAIR_PILOT_PROPOSAL.md uses effective batch
256) and they complete no part of that pilot. Fixed configuration order:

  1. d_joint_qk_lora8 - joint position-free set + rank-8 Q/K-only LoRA
  2. c_joint_frozen   - joint position-free set, frozen backbone, no LoRA
  3. b_independent_n1 - independent per-asset forecasting, only if time remains

(a) zero-return is a comparator only: no optimizer and no GPU time. The same 32
predetermined distinct eligible FIT origins are used by every configuration; no
development, calibration, validation or holdout data are read in this session.
Nothing here is a forecasting result; checkpoints are scratch and never promoted.

Everything device-specific (CUDA sync, telemetry, guard, Phi-4 load) is injected
by the caller so the same loop runs on CPU with a lightweight double in tests.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from . import multiasset_contracts as C
from . import multiasset_sets as M
from .highres_memory import ADAMW_PRESET

MIB = 1024**2
PAIR = ('BTC-USD', 'ETH-USD')
PAIR_REGISTRY = tuple(M.registry_key(p) for p in PAIR)
SEED, EPOCH = 7, 0
MICROBATCH_ORIGINS = 1
PROFILE_MICROSTEPS = 32
EFFECTIVE_BATCH = PROFILE_MICROSTEPS        # profiling update only
PILOT_EFFECTIVE_BATCH = 256                 # the proposal's pilot; never run here
UPDATES_PER_ARM = 1
UPDATE_KIND = 'isolated_profiling_update_effective_batch_32'
PROFILE_LABEL = 'profiling (effective batch 32); not a pilot update (pilot effective batch 256)'
POSTLOAD_SECONDS = 600.     # reviewed GuardedWatchdog cap (stricter than the 15 min spec limit)
OVERALL_SECONDS = 1500.     # 25 min incl. pre-lock checks, integrity, load, shutdown, cleanup
MAXIMUM_TOTAL_DEVICE_MIB = 11100
FRESHNESS_SECONDS = 3.
SPARE_MIB = 512
FIRST_ARM_MIN_SECONDS = 180.
FIRST_ARM_POST_UPDATE_RESERVE = 120.
FINALIZATION_RESERVE = 60.
# Overall-budget reserves, all inside OVERALL_SECONDS (monotonic, from launch entry).
HOST_SHUTDOWN_RESERVE = 8.  # gpu_job: SIGTERM forwarded, 5 s grace, SIGKILL, reap
NVIDIA_SMI_TIMEOUT = 4.     # per read-only host query in the cleanup receipt (two queries)
HOST_RECEIPT_RESERVE = 12.  # 2 x 4 s queries + lock probe + process checks + receipt write
CHILD_EXIT_RESERVE = 30.    # telemetry worker exit, CUDA cache release, final manifest, exit
COMMIT_EVERY_MICROSTEPS = 8
ARMS = (('d_joint_qk_lora8', 'joint', 8),
        ('c_joint_frozen', 'joint', 0),
        ('b_independent_n1', 'independent', 0))
EXCLUDED_ARMS = {'a_zero_return': 'comparator only; no optimizer, no GPU training measurement'}
RUN_DIR = 'runs/pair-preflight-v1'
OUTPUT_NAME = 'actual-preflight'
STORE = 'data/multiasset-history-60d-v1'
INDEX = 'docs/MULTIASSET_ARTIFACT_INDEX.json'
FULL_VERIFY = ('runs/multiasset-adapter-v1/full-verify-btc-eth.json',
               'dba465641d7bd4fac4345cf58a3d34d0b198fe9bb304373cafeac9a92230986e')
# Reused measured evidence (asset-set-allocation-gpu-v1): N2/B1 rank0/rank8 sampled peaks.
# The original lives in a disposable worktree; the launch uses a byte-for-byte durable copy.
REFERENCE_SOURCE = '.worktrees/systems/runs/asset-set-allocation-v1/actual-probe/manifest.json'
REFERENCE_SHA256 = '3bf7ab8931ce749f54a5aa5222772d0da159af227223cb363113dc980cadd818'
REFERENCE_COPY = RUN_DIR + '/evidence/allocation-reference-manifest.json'
REFERENCE_PROVENANCE = RUN_DIR + '/evidence/allocation-reference-manifest.provenance.json'
REVISION = '2db69c1c3e91a05d2c64a3185acfbaf36f744e25'
GPU_TASK_ID = 'multiasset-pair-preflight-gpu-v1'
REVISION_TASK_ID = 'multiasset-pair-preflight-revision-v2'
REVISION_QA_TASK_ID = 'multiasset-pair-preflight-revision-v2-qa3'
# Router approvals are snapshots of the producer worktree; root bytes must equal them.
BYTE_BOUND_APPROVALS = {
    REVISION_TASK_ID: ('.worktrees/multiasset-preflight-rev',
                       ('crypto_predictor/pair_preflight.py', 'scripts/pair_preflight.py',
                        'tests/test_pair_preflight.py', 'docs/ASSET_SET_PAIR_PILOT_PROPOSAL.md')),
    'multiasset-pair-preflight-code-v1': ('.worktrees/multiasset-preflight',
                                          ('crypto_predictor/multiasset_sets.py', 'tests/test_multiasset_sets.py')),
}
# Same formal approvals the reviewed allocation launch required for the reused model stack.
# Every required approval (legacy model stack and the Claude-recorded multiasset tasks) is
# judged by ONE router on the sha-bound scoped LTC config, exactly as
# runs/asset-set-allocation-v1/approved_probe_once.py does; under the default config they are invalid.
STATUS_APPROVALS = ('multiasset-sync-adapter-v1', 'asset-set-model-v1', 'asset-set-probe-code-v1',
                    'asset-set-checkpointed-v1', 'asset-set-memory-probe-code-v1', 'asset-set-allocation-code-v1')
SCOPED_ROUTER_CONFIG = ('runs/ltc-highres/scoped-config.json',
                        'd5f77ccc2803fa8486accdc7e3cddbcf45133770e649b9db39b3c28ad7eac0b9')
# Existing trusted host boundary (ApprovedHostRouter) reused by approved_probe_once.py.
HOST_BOUNDARY = ('runs/ltc-highres/constant-adamw/approved_training_once.py',
                 'b055d4ff14a6e31e2efddb4fa8d89b078f9eac8a72df2ef174a914cde6378337')
HOST_APPROVAL = ('requested through the host permission prompt for the exact launch command; '
                 'not machine-verifiable and not recorded as CLI proof')
# Exact reviewed scope that an independent PASS receipt must bind.
SOURCES = (
    'crypto_predictor/pair_preflight.py', 'scripts/pair_preflight.py', 'tests/test_pair_preflight.py',
    'crypto_predictor/multiasset_sets.py', 'tests/test_multiasset_sets.py',
    'docs/ASSET_SET_PAIR_PILOT_PROPOSAL.md',
    'crypto_predictor/multiasset_contracts.py', 'crypto_predictor/multiasset_store.py',
    'crypto_predictor/highres_contracts.py', 'crypto_predictor/highres_features.py',
    'crypto_predictor/asset_set_model.py', 'crypto_predictor/asset_set_attention.py',
    'crypto_predictor/asset_set_checkpointed.py', 'crypto_predictor/asset_set_optim.py',
    'crypto_predictor/asset_set_checkpoint.py', 'crypto_predictor/highres_model.py',
    'crypto_predictor/mean_variance.py', 'crypto_predictor/highres_memory.py',
    'crypto_predictor/highres_telemetry.py', 'crypto_predictor/systems.py',
    'scripts/gpu_job.py', 'scripts/gpu_probe.py', 'scripts/probe_asset_set.py', 'scripts/highres_probe.py')


class InsufficientBudget(RuntimeError):
    """Projected completion would cross the deadline; accumulation discarded, nothing stepped."""
    def __init__(self, record):
        super().__init__('insufficient post-load budget: ' + json.dumps(record, sort_keys=True))
        self.record = record


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def sha256_file(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _array_sha(values):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(values, dtype=np.int64)).tobytes()).hexdigest()


def source_hashes(root):
    root = Path(root)
    result = {}
    for name in SOURCES:
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError('reviewed source missing or symlinked: ' + name)
        result[name] = sha256_file(path)
    return result


# ---------------------------------------------------------------- deadlines

def require_system_monotonic():
    """Cross-process deadlines need one system-wide clock (Linux CLOCK_MONOTONIC)."""
    info = time.get_clock_info('monotonic')
    if 'CLOCK_MONOTONIC' not in info.implementation or 'RAW' in info.implementation or info.adjustable:
        raise RuntimeError('system-wide CLOCK_MONOTONIC required for cross-process deadlines')
    return info.implementation


def schedule(opened):
    """Every phase inside OVERALL_SECONDS from launch entry (monotonic seconds).

    opened -> pre-lock checks -> gpu_job/child (lock, integrity, load, arms, finalization)
    child_deadline: child stops starting work; CHILD_EXIT_RESERVE remains for its own exit.
    terminate_at: host SIGTERMs gpu_job (forwarded; SIGKILL after its 5 s grace).
    terminate_at + HOST_SHUTDOWN_RESERVE + HOST_RECEIPT_RESERVE == overall_deadline.
    Wall-clock enforcement is best effort: host stalls (suspend, swap, blocked I/O,
    scheduler delay) delay every timer and signal; overruns are recorded, never hidden.
    """
    if not isinstance(opened, (int, float)) or not math.isfinite(opened):
        raise ValueError('finite monotonic launch time required')
    overall = opened + OVERALL_SECONDS
    terminate = overall - HOST_RECEIPT_RESERVE - HOST_SHUTDOWN_RESERVE
    child = terminate - CHILD_EXIT_RESERVE
    if not HOST_RECEIPT_RESERVE >= 2 * NVIDIA_SMI_TIMEOUT + 1:
        raise ValueError('receipt reserve must cover its bounded queries')
    return dict(clock='time.monotonic (CLOCK_MONOTONIC, system-wide)', opened_monotonic=float(opened),
                overall_deadline_monotonic=overall, terminate_at_monotonic=terminate,
                child_deadline_monotonic=child, overall_seconds=OVERALL_SECONDS,
                host_shutdown_reserve_seconds=HOST_SHUTDOWN_RESERVE,
                host_receipt_reserve_seconds=HOST_RECEIPT_RESERVE, child_exit_reserve_seconds=CHILD_EXIT_RESERVE,
                finalization_reserve_seconds=FINALIZATION_RESERVE, postload_seconds=POSTLOAD_SECONDS)


def validate_schedule(value):
    if not isinstance(value, dict) or value != schedule(value.get('opened_monotonic')):
        raise ValueError('launch schedule differs from the fixed budget')
    return value


def work_deadline(watchdog_deadline, child_deadline):
    """Last moment for arm work: earlier of the post-load and overall caps, less finalization."""
    return min(watchdog_deadline, child_deadline) - FINALIZATION_RESERVE


# ---------------------------------------------------------------- config and plan

def preflight_config():
    """Fixed revised configuration; its digest is bound by the GPU authorization."""
    return dict(
        schema='pair_preflight_config_v2', gpu_task_id=GPU_TASK_ID, revision_task_id=REVISION_TASK_ID,
        kind=UPDATE_KIND, label=PROFILE_LABEL,
        pair=list(PAIR), registry=list(PAIR_REGISTRY),
        registry_ids={k: i for i, k in enumerate(PAIR_REGISTRY)},
        dataset=dict(version=C.VERSION, layout_hash=C.LAYOUT_HASH, store=STORE, index=INDEX,
                     approved_index_sha256=M.APPROVED_INDEX_SHA256, verify='evidence',
                     full_verify_receipt=dict(path=FULL_VERIFY[0], sha256=FULL_VERIFY[1]),
                     min_available_assets=1, survivorship=M.SURVIVORSHIP),
        splits_used=dict(fit='one 32-set profiling update per admitted configuration'),
        splits_untouched=['development (no scoring or timing in this session)', 'calibration', 'validation',
                          'final holdout (not addressable)'],
        sampler=dict(source='SynchronizedSets.epoch_order', rng='PCG64(SeedSequence([seed, epoch]))',
                     seed=SEED, epoch=EPOCH, without_replacement=True, split='fit',
                     update_origins='first 32 of the permutation; fixed before GPU work; identical for every '
                                    'configuration; never selected by observed loss'),
        microbatch_origins=MICROBATCH_ORIGINS, profile_microsteps=PROFILE_MICROSTEPS,
        effective_batch_sets=EFFECTIVE_BATCH, pilot_effective_batch_sets=PILOT_EFFECTIVE_BATCH,
        pilot_updates_run=0, updates_per_arm=UPDATES_PER_ARM,
        arms=[dict(name=n, context=c, adapter_rank=r) for n, c, r in ARMS],
        arm_order=[n for n, _, _ in ARMS], excluded_arms=EXCLUDED_ARMS,
        third_arm='only if admission (time and memory) permits after the second',
        independent_contract=('one origin per microstep; the [1,2] set is reshaped to [2,1]: each asset '
                              'is its own one-token set (no cross-asset attention); one shared model; same '
                              'identity embedding, encoder, readout, valid cells, pooled valid-cell '
                              'normalization and optimizer as the joint frozen configuration; set '
                              'presentations (origins), model sequences and asset presentations counted separately'),
        isolation=('torch.manual_seed(7) immediately before each model construction; fresh optimizer, '
                   'sampler progress and output per configuration; no trained weights carried across '
                   'configurations (checked by exact initial-forecast parity with the first configuration)'),
        model=dict(cls='CheckpointedAssetSetPhi4Model', activation_checkpointing=True,
                   attention_mode='position_free_full', adapter_alpha=8, adapter_dropout=0.,
                   lora_targets='Q,K only (V exactly zero)', encoder='HistoryEncoder 17600->5120 FP32',
                   backbone=dict(revision=REVISION, quantization='NF4 double-quant, BF16 compute',
                                 frozen=True, quantized_modules=160)),
        initialization=dict(torch_manual_seed=SEED, when='immediately before each configuration model construction',
                            consequence='shared trainables identical across configurations; LoRA B zero'),
        optimizer=dict(backend='SetGPUAccumulatedCPUAdamW', preset=ADAMW_PRESET,
                       clipping=dict(mean_shared=1., variance=1.),
                       normalization=('valid_cell_weighted: each microstep loss (point and uncertainty means '
                                      'over its valid cells) x its valid cells, summed, divided by the '
                                      'profiling update total valid cells'),
                       scheduler=None, state='fresh per configuration; complete native AdamW moments checkpointed'),
        loss=dict(function='set_mean_variance_loss', uncertainty_weight=1., variance_floor=1e-4,
                  pooling='mean over valid cells of available assets; variance branch detached'),
        development='not scored or timed in this session; full-development time unmeasured',
        limits=dict(postload_seconds=POSTLOAD_SECONDS, overall_seconds=OVERALL_SECONDS,
                    maximum_total_device_mib=MAXIMUM_TOTAL_DEVICE_MIB, freshness_seconds=FRESHNESS_SECONDS,
                    reserves=dict(host_shutdown_seconds=HOST_SHUTDOWN_RESERVE, host_receipt_seconds=HOST_RECEIPT_RESERVE,
                                  nvidia_smi_timeout_seconds=NVIDIA_SMI_TIMEOUT, child_exit_seconds=CHILD_EXIT_RESERVE,
                                  finalization_seconds=FINALIZATION_RESERVE),
                    arm_admission=dict(spare_mib=SPARE_MIB, first_arm_min_seconds=FIRST_ARM_MIN_SECONDS,
                                       first_arm_post_update_reserve_seconds=FIRST_ARM_POST_UPDATE_RESERVE,
                                       finalization_reserve_seconds=FINALIZATION_RESERVE,
                                       rule='first: reference N2 peak + spare <= cap and seconds left >= 180; later: '
                                            'prior configuration sampled peak + spare <= cap and seconds left >= '
                                            'prior configuration seconds + reserve'),
                    whole_updates_only=True, launches=1, automatic_restart=False, oom_ladder=False, trial_ladder=False),
        reference_evidence=dict(source=REFERENCE_SOURCE, durable_copy=REFERENCE_COPY,
                                provenance=REFERENCE_PROVENANCE, sha256=REFERENCE_SHA256),
        host_boundary=dict(path=HOST_BOUNDARY[0], sha256=HOST_BOUNDARY[1]),
        scoped_router_config=dict(path=SCOPED_ROUTER_CONFIG[0], sha256=SCOPED_ROUTER_CONFIG[1],
                                  used_for=['host GPU route and invocation', 'every required approval',
                                            'reviewer distinctness', 'GPU invocation status']),
        required_approvals=sorted(set(BYTE_BOUND_APPROVALS) | set(STATUS_APPROVALS)),
        outputs=dict(run_dir=RUN_DIR, output=RUN_DIR + '/' + OUTPUT_NAME, scratch_only=True, promotion=False))


def open_pair(store_root, index_path):
    """Approved stores in evidence mode (full rehash already receipted) and pair sets."""
    stores = M.open_stores(store_root, PAIR, verify='evidence', index_path=index_path)
    return stores, M.SynchronizedSets(stores, PAIR, registry_keys=PAIR_REGISTRY, min_available_assets=1)


def _cells(sets, split, origins):
    """Valid supervised cells (target valid AND input available) per asset/horizon."""
    total = np.zeros((len(sets.products), len(C.HORIZONS)), dtype=np.int64)
    both = assets = 0
    for start in range(0, len(origins), M.MAX_BATCH_ORIGINS):
        b = sets.batch(split, origins[start:start + M.MAX_BATCH_ORIGINS])
        total += (b['target_valid'] & b['input_available'][..., None]).sum(axis=0)
        both += int(b['input_available'].all(axis=1).sum())
        assets += int(b['input_available'].sum())
    return total, both, assets


def build_plan(sets):
    """Deterministic inputs fixed before any GPU work; bound by digest."""
    if sets.products != PAIR or sets.registry_keys != PAIR_REGISTRY or sets.min_available_assets != 1:
        raise ValueError('preflight requires the exact BTC/ETH pair registry')
    order = sets.epoch_order('fit', seed=SEED, epoch=EPOCH)
    update = order[:PROFILE_MICROSTEPS]
    if len(update) != PROFILE_MICROSTEPS or len(np.unique(update)) != PROFILE_MICROSTEPS:
        raise ValueError('32 distinct eligible fit origins required')
    cells, both, assets = _cells(sets, 'fit', update)
    selection = sets.label_selection()
    counts = sets.eligibility()
    return dict(
        schema='pair_preflight_plan_v2', config_sha256=digest(preflight_config()), kind=UPDATE_KIND,
        fit_eligible_origins=int(len(order)), fit_order_sha256=_array_sha(order),
        origin_rule='first 32 of the fixed seed-7 epoch-0 permutation; never chosen by loss',
        update_origins=[int(t) for t in update], update_origins_sha256=_array_sha(update),
        update_valid_cells_by_asset_horizon={p: cells[j].tolist() for j, p in enumerate(PAIR)},
        update_valid_cells=int(cells.sum()), update_both_available_origins=both,
        update_asset_presentations=assets,
        sampler_state_after_update=dict(split='fit', seed=SEED, epoch=EPOCH, position=PROFILE_MICROSTEPS,
                                        total=int(len(order)), order_sha256=_array_sha(order)),
        coverage=dict(set_presentations=PROFILE_MICROSTEPS, unique_origins=PROFILE_MICROSTEPS, repetitions=0,
                      fraction_of_fit_population=PROFILE_MICROSTEPS / len(order),
                      pilot_progress='none: profiling updates are not pilot updates'),
        eligibility=dict(fit=counts['fit']), label_selection=dict(fit=selection['fit']))


def _reference_peaks(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or sha256_file(path) != REFERENCE_SHA256:
        raise ValueError('reused allocation reference manifest differs')
    manifest = json.loads(path.read_text())
    if manifest.get('status') != 'passed':
        raise ValueError('passing reference manifest required')
    peaks = {}
    for variant in manifest['configurations']:
        cells = [c for c in variant['configurations'] if c['assets'] == 2 and c['status'] == 'completed']
        if len(cells) != 1:
            raise ValueError('reference lacks one completed N2 cell')
        peaks[variant['rank']] = cells[0]['memory']['conservative_total_bytes']
    if set(peaks) != {0, 8} or max(peaks.values()) + SPARE_MIB * MIB > MAXIMUM_TOTAL_DEVICE_MIB * MIB:
        raise ValueError('reference N2 peaks do not leave the 512 MiB spare under the cap')
    return {str(k): v for k, v in peaks.items()}


def reference_provenance(copied_at, copier):
    return dict(schema='durable_evidence_copy_v1', source=REFERENCE_SOURCE, destination=REFERENCE_COPY,
                sha256=REFERENCE_SHA256, method='byte-for-byte copy; source left unmodified',
                copied_at=copied_at, copier=copier,
                origin='asset-set-allocation-gpu-v1 actual probe manifest (verified, QA_ASSET_SET_ALLOCATION_RESULTS.md)')


def validate_reference(root, *, require_durable):
    """Reused N2 memory evidence: durable byte-identical copy with provenance (launch) or source (dry run)."""
    root = Path(root)
    copy, provenance = root / REFERENCE_COPY, root / REFERENCE_PROVENANCE
    if copy.exists() or copy.is_symlink():
        peaks = _reference_peaks(copy)
        if provenance.is_symlink() or not provenance.is_file():
            raise ValueError('durable reference copy lacks provenance')
        record = json.loads(provenance.read_text())
        expected = reference_provenance(record.get('copied_at'), record.get('copier'))
        if record != expected or not isinstance(record['copied_at'], str) or not isinstance(record['copier'], str):
            raise ValueError('durable reference provenance differs')
        if record.get('sha256') != sha256_file(copy) or copy.stat().st_size <= 0:
            raise ValueError('durable reference copy differs from its provenance')
        return dict(path=str(copy), sha256=REFERENCE_SHA256, durable=True,
                    provenance=dict(path=str(provenance), sha256=sha256_file(provenance)),
                    n2_sampled_peak_bytes=peaks, use='admission of the first configuration and disclosure; not re-measured')
    if require_durable:
        raise ValueError('durable reference copy required: run scripts/pair_preflight.py copy-evidence')
    peaks = _reference_peaks(root / REFERENCE_SOURCE)
    return dict(path=str(root / REFERENCE_SOURCE), sha256=REFERENCE_SHA256, durable=False,
                n2_sampled_peak_bytes=peaks, use='dry-run only; the launch requires the durable copy')


def validate_full_verify(path):
    path = Path(path)
    if path.is_symlink() or sha256_file(path) != FULL_VERIFY[1]:
        raise ValueError('full-verify receipt differs')
    value = json.loads(path.read_text())
    for product in PAIR:
        entry = value['products'][product]
        if entry.get('full') != 'pass' or entry.get('evidence_vs_index') != 'pass':
            raise ValueError('full verification did not pass: ' + product)
    return dict(path=str(path), sha256=FULL_VERIFY[1], products=list(PAIR))


def check_plan(sets, plan):
    """Recompute the plan from the stores and require exact equality."""
    actual = build_plan(sets)
    if not isinstance(plan, dict) or digest(actual) != digest(plan):
        raise ValueError('recomputed plan differs from the bound dry-run plan')
    return digest(actual)


def arm_inputs(batch, context, registry_keys, device='cpu'):
    """Model tensors for one arm; registry binding is checked by to_model_inputs."""
    inputs = M.to_model_inputs(batch, device, registry_keys=registry_keys)
    if context == 'joint':
        return inputs
    if context != 'independent':
        raise ValueError('context must be joint or independent')
    b, n = inputs['asset_ids'].shape
    # Row-major [B,N,...] -> [B*N,1,...]: each asset is its own one-token set.
    return {k: v.reshape(b * n, 1, *v.shape[2:]) for k, v in inputs.items()}


def validate_batches(sets, plan, registry_keys=PAIR_REGISTRY):
    """CPU pre-launch check of every tensor the GPU session will consume."""
    import torch
    per = {}
    for _, context, _ in ARMS:
        if context in per:
            continue
        cells = sequences = assets = 0
        for origin in plan['update_origins']:
            batch = sets.batch('fit', [origin])
            inputs = arm_inputs(batch, context, registry_keys)
            shape = (1, 2) if context == 'joint' else (2, 1)
            if tuple(inputs['asset_ids'].shape) != shape or tuple(inputs['features'].shape) != shape + (M.INPUT_SIZE,):
                raise ValueError('unexpected arm tensor shape')
            if not torch.isfinite(inputs['features']).all() or not inputs['input_available'].any():
                raise ValueError('nonfinite or all-unavailable input')
            valid = inputs['target_valid'] & inputs['input_available'][..., None]
            if not valid.any():
                raise ValueError('fit microstep without a valid cell')
            cells += int(valid.sum()); sequences += int(inputs['asset_ids'].shape[0])
            assets += int(inputs['input_available'].sum())
        per[context] = dict(set_presentations=len(plan['update_origins']), model_sequences=sequences,
                            asset_presentations=assets, valid_cells=cells)
    if len({(v['valid_cells'], v['asset_presentations']) for v in per.values()}) != 1:
        raise ValueError('configurations must see identical valid cells and asset presentations')
    if per['joint']['valid_cells'] != plan['update_valid_cells'] or per['joint']['asset_presentations'] != plan['update_asset_presentations']:
        raise ValueError('valid-cell count differs from plan')
    return dict(fit=per)


# ---------------------------------------------------------------- arm execution

def _optimizer_fingerprint(optimizer, *, shared_only=False):
    """SHA256 of CPU masters plus complete native AdamW moments (CPU tensors only)."""
    digest_ = hashlib.sha256()
    for name, _, shadow in optimizer.pairs:
        if shared_only and name.startswith('attention.adapters.'):
            continue
        digest_.update(name.encode())
        digest_.update(shadow.detach().contiguous().numpy().tobytes())
        for key, value in sorted(optimizer.state.get(shadow, {}).items()):
            digest_.update(key.encode())
            digest_.update(value.detach().contiguous().numpy().tobytes() if hasattr(value, 'numpy') else repr(value).encode())
    return digest_.hexdigest()


def one_update(model, optimizer, sets, origins, context, *, registry_keys=PAIR_REGISTRY, device='cpu',
               check=lambda: None, synchronize=lambda: None, clock=time.monotonic, deadline=math.inf,
               reserve_seconds=FIRST_ARM_POST_UPDATE_RESERVE, allow_zero_lora_a=True, progress=None, state=None):
    """Exactly one complete profiling update over `origins` at microbatch 1 origin.

    `state` (a dict) is updated in place so a caller can record committed progress if
    accumulation is interrupted; an interrupted accumulation is never stepped.
    """
    import torch
    from scripts.probe_asset_set import family, sampled_weights
    from .asset_set_model import set_mean_variance_loss
    state = {} if state is None else state
    state.update(accumulated_microsteps=0, optimizer_stepped=False)
    origins = [int(o) for o in origins]
    if len(set(origins)) != len(origins):
        raise ValueError('duplicate origin in effective batch')
    if optimizer.state or optimizer.timings['microsteps'] or optimizer.valid_cells:
        raise RuntimeError('fresh optimizer required for an isolated profiling update')
    check(); synchronize(); started = clock()
    before = dict(optimizer.timings)
    old = sampled_weights(model)
    optimizer.zero_grad()
    cells = np.zeros((len(sets.products), len(C.HORIZONS)), dtype=np.int64)
    data_seconds = forward_backward_seconds = instrumentation = 0.
    micro, losses, sequences, assets = [], [], 0, 0
    for i, origin in enumerate(origins):
        check()
        t0 = clock()
        batch = sets.batch('fit', [origin])
        inputs = arm_inputs(batch, context, registry_keys, device)
        t1 = clock()
        mu, rho = model(inputs['features'], inputs['asset_ids'], inputs['input_available'])
        loss = set_mean_variance_loss(mu, rho, inputs['target'], inputs['target_valid'], inputs['input_available'])
        if loss is None:
            raise RuntimeError('eligible fit origin produced no valid cell')
        optimizer.accumulate_loss(loss)
        losses.append(float(loss['total'].detach()))
        synchronize(); t2 = clock()
        data_seconds += t1 - t0; forward_backward_seconds += t2 - t1; micro.append(t2 - t0)
        cells += (batch['target_valid'] & batch['input_available'][..., None])[0]
        sequences += int(inputs['asset_ids'].shape[0]); assets += int(inputs['input_available'].sum())
        done = i + 1
        state['accumulated_microsteps'] = done
        if progress is not None:
            t3 = clock(); progress(done); instrumentation += clock() - t3
        if 4 <= done < len(origins):
            steady = float(np.mean(micro[1:]))
            projected = t2 + steady * (len(origins) - done) + reserve_seconds
            if projected > deadline:
                optimizer.zero_grad()
                raise InsufficientBudget(dict(
                    completed_microsteps=done, required_microsteps=len(origins), optimizer_stepped=False,
                    gradients_discarded=True, first_microstep_seconds=micro[0], steady_microstep_mean_seconds=steady,
                    projected_complete_accumulation_seconds=micro[0] + steady * (len(origins) - 1),
                    reserve_seconds=reserve_seconds, seconds_to_deadline=deadline - t2,
                    estimate='extrapolated from completed microsteps; not a measured update'))
    accumulated = clock()
    normalization_cells = int(optimizer.valid_cells)
    if normalization_cells != int(cells.sum()) or optimizer._counted_microsteps != len(origins):
        raise RuntimeError('normalization population differs from the accumulated valid cells')
    t = clock(); gradients = optimizer.gradients(); synchronize(); transfer = clock() - t
    norms, zero_a = {}, 0
    for name, grad in gradients.items():
        if grad is None or not torch.isfinite(grad).all():
            raise RuntimeError('missing/nonfinite gradient ' + name)
        value = float(grad.norm())
        group = family(name); norms[group] = norms.get(group, 0.) + value
        if '.adapters.' in name and name.endswith('_A') and value == 0:
            if not allow_zero_lora_a:
                raise RuntimeError('zero LoRA A gradient ' + name)
            zero_a += 1
    required = {'encoder', 'identity', 'token_norm', 'mean', 'variance'} | ({'Q', 'K'} if model.config.adapter_rank else set())
    if any(norms.get(k, 0) <= 0 for k in required):
        raise RuntimeError('missing nonzero gradient group ' + repr(norms))
    check(); t = clock(); optimizer.step(); state['optimizer_stepped'] = True; synchronize(); step = clock() - t; check()
    updates = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            diff = float((p.detach().flatten()[:1024].cpu() - old[name]).abs().max())
            group = family(name); updates[group] = max(updates.get(group, 0.), diff)
    if any(updates.get(k, 0) <= 0 for k in required):
        raise RuntimeError('missing sampled update group ' + repr(updates))
    after = dict(optimizer.timings)
    result = dict(
        status='completed', kind=UPDATE_KIND, label=PROFILE_LABEL, pilot_update=False, context=context,
        microsteps=len(origins), effective_batch_sets=len(origins), unique_origins=len(set(origins)),
        set_presentations=len(origins), model_sequences=sequences, asset_presentations=assets,
        valid_cells=int(cells.sum()), normalization_valid_cells=normalization_cells,
        valid_cells_by_asset_horizon={p: cells[j].tolist() for j, p in enumerate(sets.products)},
        fit_objective_mean=float(np.mean(losses)), fit_objective_note='training objective on FIT only; not an evaluation',
        timings=dict(microstep_seconds=micro, data_assembly_seconds=data_seconds,
                     forward_backward_accumulate_seconds=forward_backward_seconds,
                     first_microstep_seconds=micro[0],
                     steady_microstep_mean_seconds=float(np.mean(micro[1:])) if len(micro) > 1 else micro[0],
                     accumulation_wall_seconds=accumulated - started,
                     gradient_normalize_clip_transfer_seconds=transfer, optimizer_step_seconds=step,
                     complete_update_wall_seconds=clock() - started,
                     instrumentation_callback_seconds=instrumentation,
                     instrumentation_note=('a device synchronize follows every microstep and progress is committed '
                                           'every 8 microsteps; both add overhead an unsynchronized loop would not have'),
                     optimizer_internal_deltas={k: after[k] - before[k] for k in after}),
        gradient_group_norm_sums=norms, zero_lora_a_gradient_tensors=zero_a,
        zero_lora_a_note='expected on the first update: LoRA B is zero-initialized',
        sampled_update_group_max_abs=updates, update_sample_elements_per_parameter=1024,
        clip_norms=optimizer.last_clip_norms, optimizer_memory=optimizer.memory_evidence())
    optimizer.zero_grad()
    return result


def checkpoint_and_reload(model, optimizer, path, probe, *, preprocessing, target_scales, progress,
                          expected_frozen=None, check=lambda: None, synchronize=lambda: None, clock=time.monotonic):
    """Write the complete scratch checkpoint, corrupt live state, strictly reload, verify exactness."""
    import torch
    from .asset_set_checkpoint import save_set_checkpoint, load_set_checkpoint
    path = Path(path)
    if path.exists():
        raise FileExistsError('scratch checkpoint path exists; never overwrite: ' + str(path))
    check()
    with torch.no_grad():
        expected = tuple(t.detach().cpu().clone() for t in model(*probe))
    t = clock(); state_sha = _optimizer_fingerprint(optimizer); fingerprint_seconds = clock() - t
    t = clock()
    payload = save_set_checkpoint(path, model, optimizer, preprocessing=preprocessing,
                                  target_scales=target_scales, progress=progress)
    frozen = payload['frozen_base_sha256']
    del payload
    synchronize(); save_seconds = clock() - t
    if expected_frozen is not None and frozen != expected_frozen:
        raise RuntimeError('frozen base fingerprint at checkpoint differs from the post-load fingerprint')
    t = clock(); file_sha = sha256_file(path); hash_seconds = clock() - t
    with torch.no_grad():
        model.head.mean_head.weight.view(-1)[0].add_(.1)
        shadow = optimizer.pairs[0][2]
        optimizer.state[shadow]['exp_avg'].view(-1)[0].add_(1.)
    check(); t = clock()
    payload = load_set_checkpoint(path, model, optimizer, expected_preprocessing=preprocessing)
    synchronize(); reload_seconds = clock() - t
    restored_progress = payload['progress'] == progress
    del payload
    if not restored_progress:
        raise RuntimeError('sampler/progress state not restored exactly')
    if _optimizer_fingerprint(optimizer) != state_sha:
        raise RuntimeError('CPU masters/AdamW moments differ after strict reload')
    if any(not torch.equal(p.detach().cpu(), s) for _, p, s in optimizer.pairs):
        raise RuntimeError('model trainables differ from CPU masters after reload')
    with torch.no_grad():
        actual = model(*probe)
    errors = [float((a - b.detach().cpu()).abs().max()) for a, b in zip(expected, actual)]
    if any(e != 0 for e in errors):
        raise RuntimeError('reloaded forecasts differ')
    check()
    return dict(path=str(path), bytes=path.stat().st_size, sha256=file_sha, save_seconds=save_seconds,
                reload_seconds=reload_seconds, file_hash_seconds=hash_seconds,
                state_fingerprint_seconds=fingerprint_seconds, optimizer_state_sha256=state_sha,
                reload_max_abs=errors, cpu_masters_exact=True, sampler_state=progress['sampler'],
                kind=progress['kind'], frozen_base_sha256=frozen,
                frozen_base_matches_post_load=None if expected_frozen is None else True,
                promotion=False)


def admit_arm(index, previous, seconds_left):
    """Fail-closed configuration admission; adds a check, never relaxes the guard or admit_next."""
    if not isinstance(seconds_left, (int, float)) or math.isnan(seconds_left):
        raise ValueError('numeric seconds_left required (inf only for the undeadlined CPU double)')
    if index == 0:
        ok = seconds_left >= FIRST_ARM_MIN_SECONDS
        return dict(admitted=ok, reason='admitted' if ok else 'budget_reserve', seconds_left=seconds_left,
                    memory_basis='reused reference N2 peak + 512 MiB spare <= cap (validated before load)')
    peak = previous.get('sampled_peak_conservative_bytes')
    memory_ok = type(peak) is int and peak + SPARE_MIB * MIB <= MAXIMUM_TOTAL_DEVICE_MIB * MIB
    prior_seconds = previous.get('arm_seconds')
    time_ok = (isinstance(prior_seconds, (int, float)) and math.isfinite(prior_seconds)
               and seconds_left >= prior_seconds + FINALIZATION_RESERVE)
    return dict(admitted=memory_ok and time_ok, seconds_left=seconds_left, previous_peak_bytes=peak,
                previous_arm_seconds=prior_seconds, spare_bytes=SPARE_MIB * MIB,
                reason='admitted' if memory_ok and time_ok else ('memory_headroom' if not memory_ok else 'budget_reserve'))


def preprocessing_record(sets):
    meta = sets.audit_metadata()
    return dict(dataset_version=meta['dataset_version'], layout_hash=meta['layout_hash'],
                approved_index_sha256=M.APPROVED_INDEX_SHA256, registry=list(sets.registry_keys),
                assets={p: {k: meta['assets'][p][k] for k in ('data_hash', 'preprocessing_hash', 'manifest_hash',
                                                               'scaler_fit_rule', 'target_counts')}
                        for p in sets.products})


def _discard(optimizer):
    try:
        optimizer.zero_grad()
        return True
    except Exception:
        return False


def run_arms(*, sets, plan, build_model, build_optimizer, release, output, report, commit,
             device='cpu', check=lambda: None, synchronize=lambda: None, clock=time.monotonic,
             deadline=math.inf, memory_window=None, arms=ARMS, registry_keys=PAIR_REGISTRY,
             frozen_fingerprint=None):
    """Fixed order LoRA, frozen, independent; one profiling update, checkpoint, strict reload each."""
    import torch
    output = Path(output)
    for key in ('arms', 'stop_reasons', 'admissions'):
        report.setdefault(key, [])
    report['configuration_order'] = [n for n, _, _ in arms]
    probe_batch = sets.batch('fit', [plan['update_origins'][0]])
    preprocessing = preprocessing_record(sets)
    target_scales = {k: sets.target_scales[j].tolist() for j, k in enumerate(registry_keys)}
    previous, init, first_initial = None, {}, None
    for index, (name, context, rank) in enumerate(arms):
        check()
        decision = admit_arm(index, previous or {}, deadline - clock())
        report['admissions'].append(dict(arm=name, **decision)); commit()
        if not decision['admitted']:
            report['stop_reasons'].append(name + ':' + decision['reason']); break
        release()
        arm = dict(name=name, context=context, adapter_rank=rank, kind=UPDATE_KIND, label=PROFILE_LABEL,
                   status='constructing', promoted=False)
        report['arms'].append(arm); commit()
        started = clock()
        window = memory_window() if memory_window is not None else None
        model = build_model(rank)
        if tuple(model.registry.keys) != tuple(registry_keys):
            raise ValueError('model registry differs from the pair registry')
        optimizer = build_optimizer(model)
        optimizer.progress_callback = lambda _: check()
        arm['construction_seconds'] = clock() - started
        if model.config.adapter_rank != rank:
            raise ValueError('arm rank mismatch')
        if optimizer.state or optimizer.timings['microsteps']:
            raise RuntimeError('optimizer state carried into a new configuration')
        arm['initial_trainables_sha256'] = _optimizer_fingerprint(optimizer)
        arm['initial_shared_trainables_sha256'] = _optimizer_fingerprint(optimizer, shared_only=True)
        init[name] = arm['initial_shared_trainables_sha256']
        if init[name] != init[arms[0][0]]:
            raise RuntimeError('initial shared trainables differ from the first configuration (state carryover?)')
        probe = tuple(arm_inputs(probe_batch, 'joint', registry_keys, device)[k] for k in ('features', 'asset_ids', 'input_available'))
        with torch.no_grad():
            initial = tuple(t.detach().cpu().clone() for t in model(*probe))
        if first_initial is None:
            first_initial = initial
        else:
            arm['initial_forecast_parity_max_abs'] = [float((a - b).abs().max()) for a, b in zip(first_initial, initial)]
            if any(v != 0 for v in arm['initial_forecast_parity_max_abs']):
                raise RuntimeError('initial forecasts differ from the first configuration (state carryover?)')
        arm['status'] = 'updating'; commit()
        reserve = FIRST_ARM_POST_UPDATE_RESERVE if previous is None else previous['post_update_seconds'] + FINALIZATION_RESERVE
        update_state = {}
        def progress(done, arm=arm):
            arm['accumulated_microsteps'] = done
            if done % COMMIT_EVERY_MICROSTEPS == 0:
                commit()
        try:
            arm['update'] = one_update(model, optimizer, sets, plan['update_origins'], context,
                                       registry_keys=registry_keys, device=device, check=check,
                                       synchronize=synchronize, clock=clock, deadline=deadline,
                                       reserve_seconds=reserve, allow_zero_lora_a=rank == 8,
                                       progress=progress, state=update_state)
        except InsufficientBudget as stop:
            arm.update(status='interrupted_insufficient_budget', estimate=stop.record, promoted=False,
                       committed_update=False, gradients_discarded=_discard(optimizer), update_state=dict(update_state))
            report['stop_reasons'].append(name + ':insufficient_budget_during_accumulation')
            if window is not None:
                arm['memory'] = window()
            commit(); model = optimizer = None; release(); break
        except BaseException as error:
            # Preserve failure evidence; never step or checkpoint a partial accumulation.
            arm.update(status='interrupted_during_update', error_type=type(error).__name__, error=str(error),
                       update_state=dict(update_state), committed_update=bool(update_state.get('optimizer_stepped')),
                       gradients_discarded=_discard(optimizer), promoted=False)
            commit(); raise
        arm['committed_update'] = True; arm['status'] = 'checkpointing'
        commit()
        after_update = clock()
        progress_record = dict(kind=UPDATE_KIND, label=PROFILE_LABEL, pilot_update=False,
                               updates=UPDATES_PER_ARM, arm=name, config_sha256=plan['config_sha256'],
                               plan_sha256=digest(plan), microbatch_origins=MICROBATCH_ORIGINS,
                               effective_batch=EFFECTIVE_BATCH, sampler=plan['sampler_state_after_update'])
        try:
            arm['checkpoint'] = checkpoint_and_reload(
                model, optimizer, output / (name + '.profiling-eb32.pt'), probe, preprocessing=preprocessing,
                target_scales=target_scales, progress=progress_record, check=check, synchronize=synchronize,
                clock=clock, expected_frozen=frozen_fingerprint)
        except BaseException as error:
            arm.update(status='failed_checkpoint', error_type=type(error).__name__, error=str(error), promoted=False)
            commit(); raise
        if window is not None:
            arm['memory'] = window()
        arm['arm_seconds'] = clock() - started
        arm['status'] = 'completed'; arm['promoted'] = False
        commit()
        previous = dict(sampled_peak_conservative_bytes=(arm.get('memory') or {}).get('sampled_peak_conservative_bytes'),
                        arm_seconds=arm['arm_seconds'], post_update_seconds=clock() - after_update)
        model = optimizer = None
    release()
    names = [n for n, _, _ in arms]
    done = [a['name'] for a in report['arms'] if a['status'] == 'completed']
    report['initial_shared_trainables_identical'] = len(set(init.values())) <= 1
    report['completed_arms'] = done
    report['unmeasured_arms'] = [n for n in names if n not in done]
    report['estimates'] = estimates(report)
    report['status'] = 'passed' if done == names else 'stopped_unmeasured_configurations'
    commit()
    return report


def estimates(report):
    """Labelled estimates for a 256-set update; accumulation scaled, fixed overhead counted once."""
    result = {}
    for arm in report.get('arms', []):
        if arm.get('status') == 'completed':
            t = arm['update']['timings']
            n = arm['update']['microsteps']
            fixed = t['gradient_normalize_clip_transfer_seconds'] + t['optimizer_step_seconds']
            accumulation = t['first_microstep_seconds'] + t['steady_microstep_mean_seconds'] * (PILOT_EFFECTIVE_BATCH - 1)
            result[arm['name']] = dict(
                kind='estimate, not a benchmark', measured_profile_microsteps=n,
                measured_profile_update_seconds=t['complete_update_wall_seconds'],
                measured_accumulation_seconds=t['accumulation_wall_seconds'],
                measured_fixed_update_overhead_seconds=fixed,
                measured_checkpoint_write_seconds=arm['checkpoint']['save_seconds'],
                measured_strict_reload_seconds=arm['checkpoint']['reload_seconds'],
                warmup_first_microstep_seconds=t['first_microstep_seconds'],
                estimated_256_set_accumulation_seconds=accumulation,
                estimated_256_set_update_seconds=accumulation + fixed,
                basis=('accumulation = first + steady mean x 255 microsteps; gradient transfer and CPU optimizer '
                       'counted once per update; not the 32-step duration multiplied by 8; not measured at 256'),
                uncertainties=['warm-up beyond the first microstep', 'accumulation length 32 vs 256',
                               'sampled memory at 32 steps does not establish batch-256 memory safety',
                               'per-microstep synchronize instrumentation overhead'])
        elif arm.get('estimate'):
            e = arm['estimate']
            result[arm['name']] = dict(kind='partial extrapolation, not measured; no committed update',
                                       extrapolated_profile_accumulation_seconds=e['projected_complete_accumulation_seconds'],
                                       basis='partial accumulation (%d/%d microsteps)' % (e['completed_microsteps'], e['required_microsteps']))
    return dict(per_arm=result, development_evaluation='unmeasured in this session; any schedule is provisional',
                memory_limit='sampled whole-device telemetry at 0.1 s can miss brief spikes')


def tiny_double(rank, *, registry_keys=PAIR_REGISTRY, seed=SEED):
    """Lightweight CPU double of the production model: real 17600 inputs, 16-wide Phi3."""
    import torch
    from torch import nn
    from transformers import Phi3Config, Phi3Model
    from .asset_set_model import AssetRegistry, AssetSetConfig
    from .asset_set_checkpointed import CheckpointedAssetSetPhi4Model
    torch.manual_seed(seed)
    config = Phi3Config(hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=4,
                        num_key_value_heads=2, vocab_size=32, pad_token_id=0, bos_token_id=1, eos_token_id=2,
                        max_position_embeddings=32, original_max_position_embeddings=32,
                        resid_pdrop=0., embd_pdrop=0., attention_dropout=0.)
    config._attn_implementation = 'eager'
    base = Phi3Model(config).float().eval()
    for p in base.parameters():
        p.requires_grad_(False)
    torch.manual_seed(seed)   # same rule as production: seed immediately before model construction
    return CheckpointedAssetSetPhi4Model(base, AssetRegistry(registry_keys),
                                         AssetSetConfig(input_size=M.INPUT_SIZE, hidden_size=16, adapter_rank=rank),
                                         activation_checkpointing=True, encoder=nn.Linear(M.INPUT_SIZE, 16),
                                         test_only=True).eval()
