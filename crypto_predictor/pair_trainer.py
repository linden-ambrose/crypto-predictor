"""Resumable BTC/ETH synchronized-set pair trainer and one-shot resume-verification core.

Extends the reviewed one-shot profiler (crypto_predictor/pair_preflight.py) into a
multi-update, resumable trainer without changing any model, adapter, optimizer or
checkpoint contract. Reused unchanged: the approved adapter (multiasset_sets), arm
input construction (pair_preflight.arm_inputs), the asset-set model and loss
(asset_set_model / asset_set_checkpointed), the native-gradient CPU AdamW backend with
valid-cell normalization and separate clipping (asset_set_optim, ADAMW_PRESET), and the
strict trainable-only checkpoint (asset_set_checkpoint: trainables, complete native AdamW
moments, torch/NumPy/Python/CUDA RNG, preprocessing, target scales, progress, frozen-base
fingerprint; exclusive hard-link publication). New here: a progress record carried in the
checkpoint's `progress` slot (sampler cursor, counters, update/development history,
best-selection state, provenance bindings, window lineage), atomic role pointers
(latest/best), strict bound resume, streamed development evaluation and the
verification sequence of docs/ASSET_SET_PAIR_PILOT_PROPOSAL.md (spec part 6).

Arms (trainable; zero-return is a CPU comparator with no optimizer):
  b_independent_n1  each origin's [1,2] set reshaped to [2,1]: one-token sets, no
                    cross-asset attention; ONE shared model and optimizer (see INDEPENDENT)
  c_joint_frozen    joint position-free set; frozen backbone, trainable encoder,
                    identities, token norm and heads
  d_joint_qk_lora8  (c) plus rank-8 Q/K-only LoRA (alpha 8, dropout 0, V exactly zero)

Everything device-specific is injected so the identical loop runs on CPU with a
lightweight double in tests. Nothing here is a forecasting result; scratch outputs are
never promoted and never replace production checkpoints 39/352.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
import random
import time
import weakref
from pathlib import Path

import numpy as np

from . import multiasset_contracts as C
from . import multiasset_sets as M
from . import pair_preflight as P
from .highres_memory import ADAMW_PRESET

SCHEMA = 'pair_trainer_config_v1'
PROGRESS_SCHEMA = 'pair_trainer_progress_v1'
POINTER_SCHEMA = 'pair_trainer_pointer_v1'
PAIR, PAIR_REGISTRY, SEED, EPOCH = P.PAIR, P.PAIR_REGISTRY, P.SEED, P.EPOCH
MICROBATCH_ORIGINS = 1
EFFECTIVE_BATCH = 256
ARMS = {'b_independent_n1': ('independent', 0), 'c_joint_frozen': ('joint', 0), 'd_joint_qk_lora8': ('joint', 8)}
COMPARATOR = 'a_zero_return'
PILOT_KIND = 'pair_pilot_training_effective_batch_256'
PILOT_UPDATES = 100
PILOT_DEVELOPMENT_UPDATES = tuple(range(0, PILOT_UPDATES + 1, 10))
PILOT_CHECKPOINT_EVERY = 5
ROLES = ('latest', 'best')
BINDING_KEYS = ('assets', 'architecture', 'objective', 'normalization', 'index', 'backbone',
                'schedule', 'config', 'sources')

# Measured in the executed pair preflight (runs/pair-preflight-v1, docs/ASSET_SET_PAIR_PILOT_PROPOSAL.md).
# Admission inputs only: never reported as results of this trainer.
UPDATE_SECONDS_ESTIMATE = {'d_joint_qk_lora8': 85.4, 'c_joint_frozen': 63.1, 'b_independent_n1': 63.7}
STEADY_MICROSTEP_SECONDS = {'d_joint_qk_lora8': .320, 'c_joint_frozen': .236, 'b_independent_n1': .238}
CHECKPOINT_SAVE_SECONDS = 11.2 + 1.0     # save incl. frozen fingerprint + file sha256
RELOAD_SECONDS = 9.8 + 1.0               # strict reload incl. frozen fingerprint + file sha256
CONSTRUCTION_SECONDS = 1.5
DESTROY_SECONDS = 10.
PREDICTION_CHECK_SECONDS = 5.
CONTINGENCY = 1.25

# Verification (spec part 6): exactly two scratch 256-set updates of arm d.
VERIFY_KIND = 'scratch_resume_verification_effective_batch_256'
VERIFY_LABEL = ('scratch verification of two complete 256-set updates with destroy/reconstruct/strict reload; '
                'not pilot progress, never promoted, never a pilot initialization')
VERIFY_ARM = 'd_joint_qk_lora8'
VERIFY_UPDATES = 2
DEV_TIMING_ORIGINS = 256
DEV_TIMING_WARMUP = 16
DEV_TIMING_ORDER = ('d_joint_qk_lora8', 'c_joint_frozen', 'b_independent_n1')
PREDICTION_TOLERANCE = 1e-5    # max abs, standardized forecast units; observed value always reported

OBJECTIVE = dict(
    function='set_mean_variance_loss', uncertainty_weight=1., variance_floor=1e-4,
    point='0.5 x squared standardized error, mean over valid cells',
    variance_branch='detached (uncertainty trains only the variance head)',
    valid_cells=('target_valid AND input_available; invalid (NaN) labels are selected out before any '
                 'arithmetic and never feed inputs, identities or attention masks'),
    normalization=('valid_cell_weighted: each microstep loss (point and uncertainty means over its valid '
                   'cells) x its valid cells, summed, divided by the update total valid cells'),
    partial_update='a final partial update is normalized by its own actual valid cells')
OPTIMIZER = dict(backend='SetGPUAccumulatedCPUAdamW', preset=ADAMW_PRESET, clipping=dict(mean_shared=1., variance=1.),
                 scheduler=None, scaler=None, state='complete native AdamW moments and CPU masters checkpointed')
INDEPENDENT = ('b_independent_n1: one origin per microstep; the [1,2] set is reshaped to [2,1] so each asset is its '
               'own one-token set (no cross-asset attention); ONE shared model (shared encoder, token norm and '
               'heads, per-asset identity embedding) and ONE optimizer; the loss pools both assets\' valid cells '
               'exactly as the joint arms (identical objective, normalization, clipping, preset, origins, cells '
               'and initialization); not two separately optimized per-asset models. Remaining differences: '
               'per-token context and backbone sequence layout (two one-token sequences vs one two-token '
               'sequence, near-equal FLOPs); (d) adds 5,324,800 LoRA parameters and about 35% compute per update')
ISOLATION = ('torch.manual_seed(7) immediately before each model construction; fresh optimizer, sampler '
             'progress and output per arm; no arm loads another arm\'s checkpoint (architecture.arm binding)')

RUN_DIR = 'runs/pair-trainer-v1'
OUTPUT_NAME = 'actual-verification'
TRAINER_SOURCES = ('crypto_predictor/pair_trainer.py', 'scripts/pair_trainer.py', 'tests/test_pair_trainer.py')
# Exact reviewed scope an independent PASS must bind: the trainer plus every reused reviewed source.
SOURCES = TRAINER_SOURCES + tuple(s for s in P.SOURCES if not s.startswith('docs/')) + (
    'crypto_predictor/highres_continuation.py',)
# Resume binding: code only (editing tests or docs does not orphan checkpoints; code does).
BINDING_SOURCES = tuple(s for s in SOURCES if not s.startswith('tests/'))


def source_hashes(root, names=SOURCES):
    root = Path(root)
    result = {}
    for name in names:
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError('reviewed source missing or symlinked: ' + name)
        result[name] = P.sha256_file(path)
    return result


class ResumeMismatch(ValueError):
    """A resume component is missing or bound to different provenance; never silently restarted."""


def _noop(*_args, **_kwargs):
    return None


def _finite(value):
    """JSON-safe seconds: None for the undeadlined CPU double (inf)."""
    return float(value) if math.isfinite(value) else None


def _json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=repr).encode()).hexdigest()


# ---------------------------------------------------------------- configuration

def trainer_config(arm, *, kind, label, updates, development_updates, checkpoint_every,
                   effective_batch=EFFECTIVE_BATCH, test_only=False):
    """Immutable arm/training contract; bound by digest into every checkpoint."""
    if arm not in ARMS:
        raise ValueError('unknown trainable arm (zero-return is a CPU comparator): ' + str(arm))
    context, rank = ARMS[arm]
    if type(updates) is not int or updates < 1:
        raise ValueError('finite positive update budget required')
    dev = [int(u) for u in development_updates]
    if dev != sorted(set(dev)) or any(not 0 <= u <= updates for u in dev):
        raise ValueError('development updates must be sorted, unique and within the update budget')
    if type(test_only) is not bool:
        raise TypeError('test_only must be boolean')
    if type(effective_batch) is not int or effective_batch < 1 or (effective_batch != EFFECTIVE_BATCH and not test_only):
        raise ValueError('effective batch 256 sets required (other sizes only for the CPU test double)')
    if type(checkpoint_every) is not int or checkpoint_every < 1:
        raise ValueError('positive checkpoint interval required')
    return dict(
        schema=SCHEMA, kind=kind, label=label, arm=arm, context=context, adapter_rank=rank,
        pair=list(PAIR), registry=list(PAIR_REGISTRY), seed=SEED, epoch=EPOCH,
        sampler=dict(source='SynchronizedSets.epoch_order', rng='PCG64(SeedSequence([seed, epoch]))', split='fit',
                     seed=SEED, epoch=EPOCH, without_replacement=True, epochs=1,
                     rule=('update u consumes permutation[(u-1)*B : u*B]; the final update of the epoch takes the '
                           'remaining tail (partial); origins are never selected by observed loss')),
        microbatch_origins=MICROBATCH_ORIGINS, effective_batch_sets=effective_batch, updates=updates,
        development_updates=dev, checkpoint_every_updates=checkpoint_every,
        checkpoint_policy=('commit only at complete optimizer-update boundaries: every checkpoint_every updates, '
                           'after each development evaluation, and at window end; exclusive immutable files, '
                           'atomic role pointers; latest (resume) and best (selection) tracked separately'),
        development=dict(split='dev', origins='all eligible dev origins (SynchronizedSets.eligible_origins)',
                         microbatch_origins=1, selection_metric='pooled dev point loss over all valid dev cells',
                         ties='earliest (strict improvement required)',
                         uncertainty='diagnostics only; never used for selection'),
        objective=copy.deepcopy(OBJECTIVE), optimizer=copy.deepcopy(OPTIMIZER),
        model=dict(cls='CheckpointedAssetSetPhi4Model', activation_checkpointing=True, attention_mode='position_free_full',
                   adapter_rank=rank, adapter_alpha=8, adapter_dropout=0., encoder='HistoryEncoder 17600->5120 FP32',
                   frozen='backbone only; encoder, identities, token norm, heads (and LoRA) trainable',
                   backbone_revision=P.REVISION),
        independent_contract=INDEPENDENT, isolation=ISOLATION,
        counting='set presentations (origins), model sequences, asset presentations and valid cells counted separately',
        test_only=test_only)


def check_config(config):
    """The config must be exactly what trainer_config produces for its own fields."""
    try:
        rebuilt = trainer_config(config['arm'], kind=config['kind'], label=config['label'], updates=config['updates'],
                                 development_updates=config['development_updates'],
                                 checkpoint_every=config['checkpoint_every_updates'],
                                 effective_batch=config['effective_batch_sets'], test_only=config['test_only'])
    except (KeyError, TypeError) as error:
        raise ValueError('incomplete trainer config') from error
    if P.digest(rebuilt) != P.digest(config):
        raise ValueError('trainer config differs from its contract')
    return config


def pilot_config(arm):
    """The proposal's pilot contract (100 updates, dev every 10). Running it needs a separate authorization."""
    return trainer_config(arm, kind=PILOT_KIND, label='pair pilot; each execution window separately authorized',
                          updates=PILOT_UPDATES, development_updates=PILOT_DEVELOPMENT_UPDATES,
                          checkpoint_every=PILOT_CHECKPOINT_EVERY)


def verification_config():
    return trainer_config(VERIFY_ARM, kind=VERIFY_KIND, label=VERIFY_LABEL, updates=VERIFY_UPDATES,
                          development_updates=(), checkpoint_every=1)


# ---------------------------------------------------------------- sampler and cells

def fit_order(sets, config):
    return sets.epoch_order('fit', seed=config['seed'], epoch=config['epoch'])


def max_updates(total, effective_batch):
    return -(-int(total) // int(effective_batch))


def update_slice(order, effective_batch, update):
    """Origins of 1-based update `update`; the last update of the epoch is the partial tail."""
    start = (update - 1) * effective_batch
    window = order[start:start + effective_batch]
    if update < 1 or not len(window):
        raise ValueError('update beyond the without-replacement epoch')
    return window


def origin_cells(sets, split, origins):
    """Valid supervised cells [B,N,H] (target valid AND input available) and availability [B,N].

    Read from the adapter's own split tables (no feature reads); equals the
    batch-derived counts (tested).
    """
    part = sets._get_split(split)
    begin, end = M.SPLIT_BOUNDS[split]
    origins = np.asarray(origins, dtype=np.int64)
    if origins.ndim != 1 or np.any(origins < begin) or np.any(origins >= end) or np.any(origins % 3600):
        raise ValueError('origins must be exact hours inside the requested split')
    slot = (origins - begin) // 3600
    if not part['eligible'][slot].all():
        raise ValueError('origin not eligible')
    available = part['rows'][slot] >= 0
    return part['target_valid'][slot] & available[..., None], available


def _cells_record(sets, cells):
    per = cells.sum(axis=0)
    return {p: per[j].tolist() for j, p in enumerate(sets.products)}


def _zero_counters(sets):
    return dict(set_presentations=0, model_sequences=0, asset_presentations=0, valid_cells=0,
                valid_cells_by_asset_horizon={p: [0] * len(C.HORIZONS) for p in sets.products})


def _expected_event_counts(sets, config, order, update):
    window = update_slice(order, config['effective_batch_sets'], update)
    cells, available = origin_cells(sets, 'fit', window)
    per_sequence = 1 if config['context'] == 'joint' else len(sets.products)
    start = (update - 1) * config['effective_batch_sets']
    return dict(update=update, origins=int(len(window)), origins_sha256=P._array_sha(window),
                start_position=start, end_position=start + int(len(window)),
                first_origin=int(window[0]), last_origin=int(window[-1]),
                partial=bool(len(window) < config['effective_batch_sets']),
                set_presentations=int(len(window)), model_sequences=int(len(window)) * per_sequence,
                asset_presentations=int(available.sum()), valid_cells=int(cells.sum()),
                valid_cells_by_asset_horizon=_cells_record(sets, cells))


# ---------------------------------------------------------------- provenance bindings

def bindings(sets, config, model, *, sources, full_verify_sha256=None):
    """Everything a resume must match exactly; mismatches name the component."""
    check_config(config)
    if sets.products != PAIR or sets.registry_keys != PAIR_REGISTRY or sets.min_available_assets != 1:
        raise ValueError('pair trainer requires the exact BTC/ETH pair registry')
    if tuple(model.registry.keys) != tuple(sets.registry_keys):
        raise ValueError('model registry differs from the pair registry')
    if model.config.adapter_rank != config['adapter_rank']:
        raise ValueError('model adapter rank differs from the arm')
    meta = model.checkpoint_metadata()
    order = fit_order(sets, config)
    dev = sets.eligible_origins('dev')
    dev_cells, _ = origin_cells(sets, 'dev', dev)
    audit = sets.audit_metadata()
    backbone = meta['backbone']
    return dict(
        assets=dict(pair=list(sets.products), registry=list(sets.registry_keys),
                    asset_ids={k: i for i, k in enumerate(sets.registry_keys)},
                    min_available_assets=sets.min_available_assets),
        architecture=dict(arm=config['arm'], context=config['context'], adapter_rank=config['adapter_rank'],
                          model_class=type(model).__name__, activation_checkpointing=meta.get('activation_checkpointing'),
                          checkpoint_metadata_sha256=_json_sha(meta)),
        objective=dict(objective=config['objective'], optimizer=config['optimizer'],
                       microbatch_origins=config['microbatch_origins'], effective_batch_sets=config['effective_batch_sets']),
        normalization=dict(preprocessing=P.preprocessing_record(sets),
                           target_scales={k: sets.target_scales[j].tolist() for j, k in enumerate(sets.registry_keys)}),
        index=dict(approved_index_sha256=M.APPROVED_INDEX_SHA256,
                   verification={p: audit['assets'][p]['verification'] for p in sets.products},
                   full_verify_sha256=full_verify_sha256),
        backbone=dict(expected_revision=P.REVISION, observed_revision=backbone.get('observed_revision'),
                      revision_verified=backbone.get('revision_verified'), test_only=meta.get('test_only')),
        schedule=dict(fit_eligible_origins=int(len(order)), fit_order_sha256=P._array_sha(order),
                      max_updates=max_updates(len(order), config['effective_batch_sets']),
                      dev_eligible_origins=int(len(dev)), dev_origins_sha256=P._array_sha(dev),
                      dev_valid_cells=int(dev_cells.sum())),
        config=dict(config_sha256=P.digest(config)),
        sources=dict(sources))


def check_bindings(saved, expected):
    if not isinstance(saved, dict) or set(saved) != set(BINDING_KEYS):
        raise ResumeMismatch('resume bindings missing or incomplete')
    for key in BINDING_KEYS:
        if P.digest(saved[key]) != P.digest(expected[key]):
            raise ResumeMismatch('resume binding differs: ' + key)
    return True


# ---------------------------------------------------------------- progress

def window_record(window_id, *, output, authorization=None, limits=None, parent=None):
    return dict(window_id=str(window_id), output=str(output), authorization=copy.deepcopy(authorization),
                limits=copy.deepcopy(limits), parent=copy.deepcopy(parent))


def initial_progress(config, binding, sets, *, window):
    check_config(config)
    if config['updates'] > binding['schedule']['max_updates']:
        raise ValueError('update budget exceeds one without-replacement epoch')
    return dict(schema=PROGRESS_SCHEMA, kind=config['kind'], label=config['label'], arm=config['arm'],
                pilot_progress=config['kind'] == PILOT_KIND, config_sha256=P.digest(config),
                bindings=copy.deepcopy(binding), bindings_sha256=P.digest(binding),
                sampler=dict(split='fit', seed=config['seed'], epoch=config['epoch'], position=0,
                             total=binding['schedule']['fit_eligible_origins'],
                             order_sha256=binding['schedule']['fit_order_sha256']),
                updates=0, counters=_zero_counters(sets), update_events=[], dev_events=[],
                pending_dev=0 in config['development_updates'], best=None, lineage=[copy.deepcopy(window)])


def _selection(dev_events):
    best = None
    for index, event in enumerate(dev_events):
        improved = best is None or event['score'] < best['score']
        if event.get('improved') is not improved:
            raise ResumeMismatch('saved selection decision differs')
        if improved:
            best = dict(update=event['update'], score=event['score'], dev_event=index)
    return best


def validate_progress(progress, config, binding, sets):
    """Strict consistency of a saved progress record with the schedule, data and bindings."""
    check_config(config)
    if not isinstance(progress, dict) or progress.get('schema') != PROGRESS_SCHEMA:
        raise ResumeMismatch('missing or incompatible trainer progress')
    check_bindings(progress.get('bindings'), binding)
    if progress.get('bindings_sha256') != P.digest(progress['bindings']):
        raise ResumeMismatch('progress binding digest differs')
    if progress.get('config_sha256') != P.digest(config) or progress.get('arm') != config['arm'] or progress.get('kind') != config['kind']:
        raise ResumeMismatch('resume binding differs: config')
    order = fit_order(sets, config)
    updates = progress.get('updates')
    if type(updates) is not int or not 0 <= updates <= config['updates']:
        raise ResumeMismatch('saved update count invalid')
    events = progress.get('update_events')
    if not isinstance(events, list) or [e.get('update') for e in events] != list(range(1, updates + 1)):
        raise ResumeMismatch('saved committed update log differs')
    totals = _zero_counters(sets)
    keys = ('update', 'origins', 'origins_sha256', 'start_position', 'end_position', 'first_origin', 'last_origin',
            'partial', 'set_presentations', 'model_sequences', 'asset_presentations', 'valid_cells',
            'valid_cells_by_asset_horizon')
    for event in events:
        expected = _expected_event_counts(sets, config, order, event['update'])
        if {k: event.get(k) for k in keys} != expected:
            raise ResumeMismatch('saved update %d origins/counts differ from the schedule' % event['update'])
        for key in ('set_presentations', 'model_sequences', 'asset_presentations', 'valid_cells'):
            totals[key] += expected[key]
        for p in sets.products:
            totals['valid_cells_by_asset_horizon'][p] = [a + b for a, b in zip(totals['valid_cells_by_asset_horizon'][p],
                                                                                expected['valid_cells_by_asset_horizon'][p])]
    if progress.get('counters') != totals:
        raise ResumeMismatch('saved presentation/valid-cell counters differ')
    position = events[-1]['end_position'] if events else 0
    sampler = dict(split='fit', seed=config['seed'], epoch=config['epoch'], position=position, total=int(len(order)),
                   order_sha256=P._array_sha(order))
    if progress.get('sampler') != sampler:
        raise ResumeMismatch('saved sampler permutation/cursor differs')
    pending = progress.get('pending_dev')
    dev_updates = config['development_updates']
    observed = [e.get('update') for e in progress.get('dev_events') or []]
    expected_dev = [u for u in dev_updates if u < updates or (u == updates and not pending)]
    if type(pending) is not bool or observed != expected_dev or pending != (updates in dev_updates and updates not in observed):
        raise ResumeMismatch('saved development progress differs')
    for event in progress['dev_events']:
        if (event.get('origins') != binding['schedule']['dev_eligible_origins']
                or event.get('valid_cells') != binding['schedule']['dev_valid_cells']
                or not isinstance(event.get('score'), float) or not math.isfinite(event['score'])):
            raise ResumeMismatch('saved development event differs')
    best = _selection(progress['dev_events'])
    saved_best = progress.get('best')
    if (best is None) != (saved_best is None) or (best is not None and {k: saved_best.get(k) for k in best} != best):
        raise ResumeMismatch('saved best-selection state differs')
    lineage = progress.get('lineage')
    if not isinstance(lineage, list) or not lineage or len({w.get('window_id') for w in lineage}) != len(lineage):
        raise ResumeMismatch('saved window lineage differs')
    return progress


# ---------------------------------------------------------------- checkpoint commits

def _durable_json(path, value):
    from scripts.highres_probe import durable_json
    durable_json(path, value)


def _optimizer_steps(optimizer):
    return sorted({int(s['step']) for s in optimizer.state.values()})


def check_step_count(optimizer, updates):
    """Native AdamW step count must equal the completed updates ([] before the first update)."""
    steps = _optimizer_steps(optimizer)
    if steps != ([updates] if updates else []):
        raise ResumeMismatch('AdamW step count %r differs from %d completed updates' % (steps, updates))
    return steps


FAILED_MARK = '_pair_trainer_failed'


def _refuse_failed(*objects):
    for value in objects:
        reason = getattr(value, FAILED_MARK, None)
        if reason:
            raise RuntimeError('trainer state used after a failure in its window (%s); rebuild and resume from the '
                               'latest committed checkpoint' % reason)


def _mark_failed(reason, *objects):
    for value in objects:
        try:
            setattr(value, FAILED_MARK, reason)
        except Exception:
            pass


def commit_checkpoint(output, model, optimizer, progress, roles, *, expected_frozen=None, clock=time.monotonic,
                      synchronize=_noop):
    """Exclusive immutable checkpoint at an update boundary, then atomic role pointers (latest first).

    latest.json is written first and best.json second: a crash between the two leaves
    latest authoritative and best stale, which begin_window recovers deterministically
    (the resumed best-selection state then names latest's own checkpoint).
    """
    from .asset_set_checkpoint import save_set_checkpoint
    output = Path(output)
    if not roles or any(r not in ROLES for r in roles):
        raise ValueError('checkpoint roles must be latest and/or best')
    _refuse_failed(model, optimizer)
    check_step_count(optimizer, progress['updates'])
    name = 'ckpt-u%04d-e%d.pt' % (progress['updates'], len(progress['dev_events']))
    path = output / name
    binding = progress['bindings']
    started = clock()
    payload = save_set_checkpoint(path, model, optimizer, preprocessing=binding['normalization']['preprocessing'],
                                  target_scales=binding['normalization']['target_scales'], progress=progress)
    frozen = payload['frozen_base_sha256']
    del payload
    synchronize()
    save_seconds = clock() - started
    if expected_frozen is not None and frozen != expected_frozen:
        raise RuntimeError('frozen base fingerprint at checkpoint differs from the post-load fingerprint')
    started = clock()
    sha = P.sha256_file(path)
    hash_seconds = clock() - started
    record = dict(schema=POINTER_SCHEMA, path=str(path.resolve()), name=name, sha256=sha, bytes=path.stat().st_size,
                  updates=progress['updates'], dev_events=len(progress['dev_events']), pending_dev=progress['pending_dev'],
                  sampler=copy.deepcopy(progress['sampler']), best=copy.deepcopy(progress['best']),
                  progress_sha256=P.digest(progress), bindings=copy.deepcopy(binding),
                  bindings_sha256=progress['bindings_sha256'], config_sha256=progress['config_sha256'],
                  arm=progress['arm'], kind=progress['kind'], window_id=progress['lineage'][-1]['window_id'],
                  frozen_base_sha256=frozen, promotion=False, pilot_progress=progress['pilot_progress'])
    for role in sorted(roles, key=lambda r: r != 'latest'):      # latest pointer is written first
        _durable_json(output / (role + '.json'), dict(record, role=role))
    return dict(record, roles=list(roles), save_seconds=save_seconds, file_hash_seconds=hash_seconds)


def _read_pointer(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ResumeMismatch('committed checkpoint pointer missing: ' + str(path) + ' (never silently restarted)')
    return json.loads(path.read_text())


def load_resume(pointer_path, model, optimizer, *, sets, config, binding, expected_frozen=None):
    """Strict resume from a latest pointer: bindings, bytes, checkpoint, progress; fails clearly."""
    from .asset_set_checkpoint import load_set_checkpoint
    pointer = _read_pointer(pointer_path)
    if pointer.get('schema') != POINTER_SCHEMA or pointer.get('role') != 'latest':
        raise ResumeMismatch('only a latest pointer can resume (best is for development selection only)')
    check_bindings(pointer.get('bindings'), binding)
    if pointer.get('config_sha256') != P.digest(config) or pointer.get('arm') != config['arm']:
        raise ResumeMismatch('resume binding differs: config')
    path = Path(pointer['path'])
    if path.is_symlink() or not path.is_file() or P.sha256_file(path) != pointer.get('sha256'):
        raise ResumeMismatch('checkpoint bytes differ from the committed pointer')
    payload = load_set_checkpoint(path, model, optimizer, expected_preprocessing=binding['normalization']['preprocessing'])
    progress, frozen = payload['progress'], payload['frozen_base_sha256']
    del payload
    if P.digest(progress) != pointer.get('progress_sha256'):
        raise ResumeMismatch('checkpoint progress differs from the committed pointer')
    if expected_frozen is not None and frozen != expected_frozen:
        raise ResumeMismatch('frozen backbone differs from the post-load fingerprint')
    validate_progress(progress, config, binding, sets)
    check_step_count(optimizer, progress['updates'])
    return progress, pointer


def open_window(output):
    """Single-use output directory: the reviewed transition barrier (highres_continuation.reserve_output)."""
    from .highres_continuation import reserve_output
    return reserve_output(output)


def begin_window(progress, window, *, parent_output):
    """New execution window from a resumed parent: lineage is append-only; everything else is immutable.

    Prior windows' files and receipts are never rewritten. The best pointer of the
    parent window is verified and carried into the new window unchanged.
    """
    if any(w.get('window_id') == window['window_id'] for w in progress['lineage']):
        raise ValueError('window id already used in this lineage')
    latest_path = Path(parent_output) / 'latest.json'
    latest = _read_pointer(latest_path)
    if latest.get('role') != 'latest' or latest.get('progress_sha256') != P.digest(progress):
        raise ResumeMismatch('parent latest pointer is not the resumed progress (wrong parent window?)')
    parent = dict(output=str(parent_output), latest=P.sha256_file(latest_path))
    best = recovered = None
    best_path = Path(parent_output) / 'best.json'
    if progress['best'] is not None:
        record = _read_pointer(best_path) if best_path.is_file() and not best_path.is_symlink() else None
        valid = (record is not None and record.get('role') == 'best' and record.get('updates') == progress['best']['update']
                 and record.get('best') == progress['best'] and P.sha256_file(record['path']) == record['sha256'])
        if valid:
            best = record
        elif (progress['best'].get('checkpoint') == latest.get('name') and latest.get('best') == progress['best']
              and P.sha256_file(latest['path']) == latest['sha256']):
            # Crash between the latest and best pointer writes: latest's own checkpoint is the best.
            best = dict(latest, role='best')
            recovered = 'best pointer rebuilt from the latest pointer (interrupted pointer publication)'
        else:
            raise ResumeMismatch('parent best pointer differs from the resumed best-selection state')
    elif best_path.exists():
        raise ResumeMismatch('parent best pointer without best-selection state')
    progress['lineage'].append(dict(copy.deepcopy(window), parent=parent))
    output = Path(window['output'])
    if best is not None:
        _durable_json(output / 'best.json', dict(best, carried_from=str(best_path), recovered=recovered))
    return progress


# ---------------------------------------------------------------- one training update


def train_update(model, optimizer, sets, origins, context, *, registry_keys=PAIR_REGISTRY, device='cpu',
                 check=_noop, synchronize=_noop, clock=time.monotonic, deadline=math.inf, reserve_seconds=0.,
                 progress=None, state=None):
    """One complete valid-cell-normalized optimizer update over `origins` at microbatch 1.

    An interrupted or unaffordable accumulation is discarded (zero_grad) and never
    stepped; nothing is committed. `state` records accumulation progress for evidence.
    """
    import torch
    from scripts.probe_asset_set import family, sampled_weights
    from .asset_set_model import set_mean_variance_loss
    state = {} if state is None else state
    state.update(accumulated_microsteps=0, optimizer_stepped=False)
    origins = [int(o) for o in origins]
    if not origins or len(set(origins)) != len(origins):
        raise ValueError('nonempty duplicate-free effective batch required')
    if optimizer.pending_microsteps or optimizer.valid_cells or any(p.grad is not None for _, p, _ in optimizer.pairs):
        raise RuntimeError('optimizer holds an uncommitted accumulation')
    first_step = not optimizer.state
    steps_before = (_optimizer_steps(optimizer) or [0])[0]
    if len(_optimizer_steps(optimizer)) > 1:
        raise RuntimeError('inconsistent AdamW step counts')
    try:
        check(); synchronize(); started = clock()
        before = dict(optimizer.timings)
        old = sampled_weights(model)
        optimizer.zero_grad()
        cells = np.zeros((len(sets.products), len(C.HORIZONS)), dtype=np.int64)
        micro, sums = [], dict(total=0., point=0., uncertainty=0.)
        data_seconds = forward_backward_seconds = 0.
        sequences = assets = 0
        for i, origin in enumerate(origins):
            check()
            t0 = clock()
            batch = sets.batch('fit', [origin])
            inputs = P.arm_inputs(batch, context, registry_keys, device)
            t1 = clock()
            mu, rho = model(inputs['features'], inputs['asset_ids'], inputs['input_available'])
            loss = set_mean_variance_loss(mu, rho, inputs['target'], inputs['target_valid'], inputs['input_available'])
            if loss is None:
                raise RuntimeError('eligible fit origin produced no valid cell')
            optimizer.accumulate_loss(loss)
            for key in sums:
                sums[key] += float(loss[key].detach()) * loss['valid_cells']
            synchronize(); t2 = clock()
            data_seconds += t1 - t0; forward_backward_seconds += t2 - t1; micro.append(t2 - t0)
            cells += (batch['target_valid'] & batch['input_available'][..., None])[0]
            sequences += int(inputs['asset_ids'].shape[0]); assets += int(inputs['input_available'].sum())
            del mu, rho, loss, inputs, batch
            done = i + 1
            state['accumulated_microsteps'] = done
            if progress is not None:
                progress(done)
            if 4 <= done < len(origins):
                steady = float(np.mean(micro[1:]))
                if t2 + steady * (len(origins) - done) + reserve_seconds > deadline:
                    raise P.InsufficientBudget(dict(
                        completed_microsteps=done, required_microsteps=len(origins), optimizer_stepped=False,
                        gradients_discarded=True, steady_microstep_mean_seconds=steady,
                        projected_complete_accumulation_seconds=micro[0] + steady * (len(origins) - 1),
                        reserve_seconds=reserve_seconds, seconds_to_deadline=deadline - t2,
                        estimate='extrapolated from completed microsteps; not a measured update'))
        accumulated = clock()
        if int(optimizer.valid_cells) != int(cells.sum()) or optimizer._counted_microsteps != len(origins):
            raise RuntimeError('normalization population differs from the accumulated valid cells')
        t = clock(); gradients = optimizer.gradients(); synchronize(); transfer = clock() - t
        norms, zero_a = {}, 0
        for name, grad in gradients.items():
            if grad is None or not torch.isfinite(grad).all():
                raise RuntimeError('missing/nonfinite gradient ' + name)
            value = float(grad.norm())
            norms[family(name)] = norms.get(family(name), 0.) + value
            if '.adapters.' in name and name.endswith('_A') and value == 0:
                if not first_step:
                    raise RuntimeError('zero LoRA A gradient after the first update: ' + name)
                zero_a += 1
        required = {'encoder', 'identity', 'token_norm', 'mean', 'variance'} | ({'Q', 'K'} if model.config.adapter_rank else set())
        if any(norms.get(k, 0) <= 0 for k in required):
            raise RuntimeError('missing nonzero gradient group ' + repr(norms))
        check(); t = clock()
        state['optimizer_stepped'] = True     # from here on, an interruption leaves masters/moments possibly stepped
        optimizer.step(); synchronize(); step = clock() - t
        check_step_count_after = _optimizer_steps(optimizer)
        if check_step_count_after != [steps_before + 1]:
            raise RuntimeError('AdamW step count %r after one update from %d' % (check_step_count_after, steps_before))
        updates = {}
        for name, p in model.named_parameters():
            if p.requires_grad:
                diff = float((p.detach().flatten()[:1024].cpu() - old[name]).abs().max())
                updates[family(name)] = max(updates.get(family(name), 0.), diff)
        if any(updates.get(k, 0) <= 0 for k in required):
            raise RuntimeError('missing sampled update group ' + repr(updates))
        after = dict(optimizer.timings)
        total_cells = int(cells.sum())
        result = dict(
            origins=len(origins), valid_cells=total_cells, normalization_valid_cells=total_cells,
            set_presentations=len(origins), model_sequences=sequences, asset_presentations=assets,
            valid_cells_by_asset_horizon={p: cells[j].tolist() for j, p in enumerate(sets.products)},
            fit_objective={k: v / total_cells for k, v in sums.items()},
            fit_objective_note='valid-cell-weighted training objective on FIT only; not an evaluation',
            gradient_group_norm_sums=norms, zero_lora_a_gradient_tensors=zero_a, clip_norms=optimizer.last_clip_norms,
            sampled_update_group_max_abs=updates, optimizer_steps_after=_optimizer_steps(optimizer),
            timings=dict(first_microstep_seconds=micro[0],
                         steady_microstep_mean_seconds=float(np.mean(micro[1:])) if len(micro) > 1 else micro[0],
                         data_assembly_seconds=data_seconds, forward_backward_accumulate_seconds=forward_backward_seconds,
                         accumulation_wall_seconds=accumulated - started,
                         gradient_normalize_clip_transfer_seconds=transfer, optimizer_step_seconds=step,
                         complete_update_wall_seconds=clock() - started,
                         optimizer_internal_deltas={k: after[k] - before[k] for k in after},
                         instrumentation_note='a device synchronize follows every microstep'))
        optimizer.zero_grad()
        return result
    except BaseException as error:
        if state.get('optimizer_stepped'):
            _mark_failed('interrupted during or after optimizer.step: ' + type(error).__name__, model, optimizer)
        else:
            try:
                optimizer.zero_grad()
                state['gradients_discarded'] = True
            except Exception:
                state['gradients_discarded'] = False
        raise


def _apply_update(progress, sets, config, order, update):
    """Advance in-memory progress after a completed step (durable only once committed)."""
    expected = _expected_event_counts(sets, config, order, progress['updates'] + 1)
    for key in ('origins', 'valid_cells', 'set_presentations', 'model_sequences', 'asset_presentations',
                'valid_cells_by_asset_horizon'):
        if update[key] != expected[key]:
            raise RuntimeError('completed update differs from its scheduled origins/cells: ' + key)
    if update['normalization_valid_cells'] != expected['valid_cells']:
        raise RuntimeError('normalization population differs from the scheduled valid cells')
    event = dict(expected, normalization_valid_cells=update['normalization_valid_cells'],
                 fit_objective=update['fit_objective'], clip_norms=update['clip_norms'],
                 optimizer_steps_after=update['optimizer_steps_after'], timings=update['timings'],
                 window_id=progress['lineage'][-1]['window_id'])
    progress['update_events'].append(event)
    progress['updates'] = event['update']
    counters = progress['counters']
    for key in ('set_presentations', 'model_sequences', 'asset_presentations', 'valid_cells'):
        counters[key] += event[key]
    for p in sets.products:
        counters['valid_cells_by_asset_horizon'][p] = [a + b for a, b in zip(counters['valid_cells_by_asset_horizon'][p],
                                                                             event['valid_cells_by_asset_horizon'][p])]
    progress['sampler']['position'] = event['end_position']
    progress['pending_dev'] = event['update'] in config['development_updates']
    return event


# ---------------------------------------------------------------- development evaluation

def _rng_snapshot():
    import torch
    return (torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None)


def _rng_restore(snapshot):
    import torch
    torch.set_rng_state(snapshot[0])
    if snapshot[1] is not None:
        torch.cuda.set_rng_state_all(snapshot[1])


def evaluate_development(model, sets, origins, context, *, registry_keys=PAIR_REGISTRY, device='cpu', check=_noop,
                         synchronize=_noop, clock=time.monotonic, deadline=math.inf, reserve_seconds=0.,
                         warmup=0, discard_scores=False, variance_floor=OBJECTIVE['variance_floor']):
    """Bounded-memory streamed microbatch-1 dev evaluation; `model=None` is the zero-return comparator.

    Fixed eligibility and valid-label masks; point loss (0.5 x squared standardized
    error) is the selection metric; uncertainty diagnostics are separate. No graph,
    prediction or hidden state is retained across origins; modes and RNG are
    restored; optimizer, sampler and preprocessing are not touched.
    """
    import torch
    from .mean_variance import variance_from_rho
    origins = [int(o) for o in origins]
    if not origins or len(set(origins)) != len(origins):
        raise ValueError('nonempty duplicate-free development origins required')
    if type(warmup) is not int or not 0 <= warmup < len(origins):
        raise ValueError('warm-up must be a strict prefix of the slice')
    n, h = len(sets.products), len(C.HORIZONS)
    modes = {name: m.training for name, m in model.named_modules()} if model is not None else {}
    rng = _rng_snapshot()
    acc = torch.zeros((5, n, h), dtype=torch.float64, device=device)   # cells, sq error, nll, variance, floor hits
    micro, forward_s, reduce_s, data_s = [], 0., 0., 0.
    completed = 0
    try:
        if model is not None:
            model.eval()
        with torch.no_grad():
            check(); synchronize(); started = clock()
            for i, origin in enumerate(origins):
                check()
                t0 = clock()
                batch = sets.batch('dev', [origin])
                inputs = P.arm_inputs(batch, context, registry_keys, device)
                t1 = clock()
                valid = inputs['target_valid'] & inputs['input_available'][..., None]
                if model is None:
                    mu = torch.zeros_like(inputs['target']); rho = None
                else:
                    mu, rho = model(inputs['features'], inputs['asset_ids'], inputs['input_available'])
                synchronize(); t2 = clock()
                target = torch.where(valid, inputs['target'], torch.zeros_like(inputs['target'])).double()
                mean = torch.where(valid, mu.double(), torch.zeros_like(target))
                if not torch.isfinite(mean).all():
                    raise RuntimeError('nonfinite development forecast')
                weight = valid.double()
                square = (target - mean).square() * weight
                ids = inputs['asset_ids'].clamp_min(0)
                one_hot = torch.nn.functional.one_hot(ids, n).double()          # [B,S,n]: asset of each token
                rows = [weight, square]
                if rho is not None:
                    variance = variance_from_rho(torch.where(valid, rho, torch.zeros_like(rho)), variance_floor).double()
                    rows += [.5 * (variance.log() + (target - mean).square() / variance) * weight, variance * weight,
                             (variance <= variance_floor * (1 + 1e-3)).double() * weight]
                else:
                    rows += [torch.zeros_like(weight)] * 3
                for k, value in enumerate(rows):
                    acc[k] += torch.einsum('bsn,bsh->nh', one_hot, value)
                synchronize(); t3 = clock()
                data_s += t1 - t0; forward_s += t2 - t1; reduce_s += t3 - t2; micro.append(t3 - t0)
                del inputs, batch, mu, rho, valid, target, mean, weight, square, rows
                completed = i + 1
                if completed > max(warmup, 1) and completed < len(origins):
                    steady = float(np.mean(micro[warmup:])) if completed > warmup else float(np.mean(micro))
                    if t3 + steady * (len(origins) - completed) + reserve_seconds > deadline:
                        raise P.InsufficientBudget(dict(
                            completed_origins=completed, required_origins=len(origins), committed=False,
                            steady_origin_seconds=steady, seconds_to_deadline=deadline - t3,
                            estimate='extrapolated from completed origins; evaluation discarded'))
            synchronize(); finished = clock()
    finally:
        for name, m in (model.named_modules() if model is not None else ()):
            m.train(modes[name])
        _rng_restore(rng)
    values = acc.cpu().numpy()
    counts = values[0].astype(np.int64)
    total = int(counts.sum())
    if total <= 0:
        raise ValueError('no valid development cells')
    result = dict(
        comparator='zero_return' if model is None else 'model', context=context, origins=len(origins),
        origins_sha256=P._array_sha(origins), valid_cells=total,
        valid_cells_by_asset_horizon={p: counts[j].tolist() for j, p in enumerate(sets.products)},
        timings=dict(total_seconds=finished - started, warmup_origins=warmup,
                     warmup_seconds=float(sum(micro[:warmup])), steady_seconds=float(sum(micro[warmup:])),
                     steady_origin_mean_seconds=float(np.mean(micro[warmup:])),
                     data_assembly_seconds=data_s, forward_seconds=forward_s, streaming_reduction_seconds=reduce_s,
                     instrumentation_note='a device synchronize brackets every forward and reduction'))
    if discard_scores:
        result['scores'] = 'computed for reduction timing only; discarded, not recorded'
        return result
    def ratio(row, scale=1.):
        return {p: [None if counts[j, k] == 0 else float(scale * values[row][j, k] / values[0][j, k]) for k in range(h)]
                for j, p in enumerate(sets.products)}
    diagnostics = dict(applicable=False, note='zero-return has no variance forecast')
    if model is not None:
        diagnostics = dict(applicable=True, gaussian_nll_mean=float(values[2].sum() / total),
                           gaussian_nll_mean_by_asset_horizon=ratio(2), mean_variance_by_asset_horizon=ratio(3),
                           floor_fraction_by_asset_horizon=ratio(4))
    result.update(point=float(.5 * values[1].sum() / total), point_by_asset_horizon=ratio(1, .5),
                  selection_metric='point (pooled over all valid dev cells)',
                  uncertainty_diagnostics=diagnostics, uncertainty_note='diagnostics only; never used for selection')
    return result


def zero_return_development(sets, origins):
    """Comparator (a): point forecast 0 on the identical canonical targets, origins and masks; CPU only."""
    return evaluate_development(None, sets, origins, 'joint')


# ---------------------------------------------------------------- execution window

def estimates_for(arm):
    return dict(update_seconds=CONTINGENCY * UPDATE_SECONDS_ESTIMATE[arm],
                checkpoint_seconds=CONTINGENCY * CHECKPOINT_SAVE_SECONDS,
                development_origin_seconds=CONTINGENCY * STEADY_MICROSTEP_SECONDS[arm],
                basis=('pair preflight measurements x %.2f contingency; development uses the fit '
                       'forward+backward microstep as an upper-bound proxy until measured') % CONTINGENCY)


def run_window(*, model, optimizer, **kwargs):
    """Complete updates and development evaluations until the schedule, limit or budget stops.

    Only complete optimizer updates advance progress; checkpoints are committed only at
    update boundaries. Work that is projected not to finish (with the checkpoint and
    `reserve_seconds` reserved) is refused before it starts or discarded before its step.
    Any exception escaping a window marks its model and optimizer failed: they are never
    reused or committed; continuation rebuilds them from the latest committed checkpoint.
    """
    _refuse_failed(model, optimizer)
    try:
        return _run_window(model=model, optimizer=optimizer, **kwargs)
    except BaseException as error:
        _mark_failed('exception in window: ' + type(error).__name__, model, optimizer)
        raise


def _run_window(*, model, optimizer, sets, config, binding, progress, output, additional_update_limit,
                device='cpu', check=_noop, synchronize=_noop, clock=time.monotonic, deadline=math.inf,
                reserve_seconds=0., estimates=None, expected_frozen=None, commit=_noop, report=None):
    if type(additional_update_limit) is not int or additional_update_limit < 1:
        raise ValueError('finite positive additional-update limit required')
    validate_progress(progress, config, binding, sets)
    check_step_count(optimizer, progress['updates'])
    estimates = dict(estimates or estimates_for(config['arm']))
    order = fit_order(sets, config)
    dev_origins = sets.eligible_origins('dev')
    report = {} if report is None else report
    report.update(status='running', updates_completed=0, update_events=[], dev_events=[], checkpoints=[],
                  stop_reason=None, additional_update_limit=additional_update_limit,
                  durable_updates=progress['updates'])
    optimizer.progress_callback = lambda _: check()
    eb, done, since_save = config['effective_batch_sets'], 0, 0

    def save(roles):
        nonlocal since_save
        record = commit_checkpoint(output, model, optimizer, progress, roles, expected_frozen=expected_frozen,
                                   clock=clock, synchronize=synchronize)
        report['checkpoints'].append(record); report['durable_updates'] = progress['updates']
        since_save = 0
        commit()
        return record

    while True:
        check()
        if progress['pending_dev']:
            measured = estimates.get('development_seconds')
            need = ((CONTINGENCY * measured if measured is not None else estimates['development_origin_seconds'] * len(dev_origins))
                    + estimates['checkpoint_seconds'] + reserve_seconds)
            if deadline - clock() < need:
                report['stop_reason'] = 'insufficient_budget_for_development'
                break
            report['phase'] = 'development'; commit()
            try:
                result = evaluate_development(model, sets, dev_origins, config['context'], registry_keys=sets.registry_keys,
                                              device=device, check=check, synchronize=synchronize, clock=clock,
                                              deadline=deadline, reserve_seconds=estimates['checkpoint_seconds'] + reserve_seconds)
            except P.InsufficientBudget as stop:
                report['stop_reason'] = 'insufficient_budget_during_development'; report['development_estimate'] = stop.record
                break
            if result['origins'] != binding['schedule']['dev_eligible_origins'] or result['valid_cells'] != binding['schedule']['dev_valid_cells']:
                raise RuntimeError('development omitted eligible origins or valid cells')
            estimates['development_seconds'] = result['timings']['total_seconds']
            score = result['point']
            if not math.isfinite(score):
                raise RuntimeError('nonfinite development point criterion')
            improved = progress['best'] is None or score < progress['best']['score']
            event = dict(update=progress['updates'], partition='dev', criterion='point', score=score, improved=improved,
                         window_id=progress['lineage'][-1]['window_id'],
                         **{k: result[k] for k in ('origins', 'valid_cells', 'valid_cells_by_asset_horizon',
                                                    'point_by_asset_horizon', 'uncertainty_diagnostics', 'timings')})
            progress['dev_events'].append(event); progress['pending_dev'] = False
            if improved:
                progress['best'] = dict(update=event['update'], score=score, dev_event=len(progress['dev_events']) - 1,
                                        checkpoint='ckpt-u%04d-e%d.pt' % (progress['updates'], len(progress['dev_events'])),
                                        window_id=event['window_id'])
            report['dev_events'].append(event)
            save(('best', 'latest') if improved else ('latest',))
            continue
        if progress['updates'] >= config['updates']:
            report['stop_reason'] = 'schedule_complete'
            break
        if done >= additional_update_limit:
            report['stop_reason'] = 'additional_update_limit_reached'
            break
        need = estimates['update_seconds'] + estimates['checkpoint_seconds'] + reserve_seconds
        if deadline - clock() < need:
            report['stop_reason'] = 'insufficient_budget_for_next_update'
            report['admission'] = dict(required_seconds=need, seconds_left=_finite(deadline - clock()))
            break
        window = update_slice(order, eb, progress['updates'] + 1)
        report['phase'] = 'update %d' % (progress['updates'] + 1); report['accumulation'] = {}
        commit()
        model.train(); model.backbone.eval()
        try:
            update = train_update(model, optimizer, sets, window, config['context'], registry_keys=sets.registry_keys,
                                  device=device, check=check, synchronize=synchronize, clock=clock, deadline=deadline,
                                  reserve_seconds=estimates['checkpoint_seconds'] + reserve_seconds,
                                  state=report['accumulation'])
        except P.InsufficientBudget as stop:
            report['stop_reason'] = 'insufficient_budget_during_accumulation'; report['accumulation_estimate'] = stop.record
            break
        event = _apply_update(progress, sets, config, order, update)
        report['update_events'].append(event)
        estimates['update_seconds'] = CONTINGENCY * update['timings']['complete_update_wall_seconds']
        done += 1; since_save += 1; report['updates_completed'] = done
        due = since_save >= config['checkpoint_every_updates'] or progress['updates'] >= config['updates'] or done >= additional_update_limit
        if due and not progress['pending_dev']:      # a pending dev boundary is committed after its evaluation
            save(('latest',))
    if since_save:
        save(('latest',))                            # window-end commit (reserved by admission)
    report.update(status='stopped', phase='stopped', final_updates=progress['updates'], pending_dev=progress['pending_dev'])
    commit()
    return report


# ---------------------------------------------------------------- verification (spec part 6)

def verification_plan(sets):
    """Deterministic verification inputs fixed before GPU work; bound by digest."""
    config = verification_config()
    if sets.products != PAIR or sets.registry_keys != PAIR_REGISTRY or sets.min_available_assets != 1:
        raise ValueError('verification requires the exact BTC/ETH pair registry')
    order = fit_order(sets, config)
    eb = config['effective_batch_sets']
    if len(order) < VERIFY_UPDATES * eb + 1:
        raise ValueError('too few eligible fit origins for two complete updates and a check input')
    updates = []
    for u in range(1, VERIFY_UPDATES + 1):
        record = _expected_event_counts(sets, config, order, u)
        if record['partial']:
            raise ValueError('verification updates must be complete 256-set updates')
        updates.append(dict(record, origin_list=[int(t) for t in update_slice(order, eb, u)]))
    dev = sets.eligible_origins('dev')
    slice_ = dev[:DEV_TIMING_ORIGINS]
    cells, available = origin_cells(sets, 'dev', slice_)
    if len(slice_) <= DEV_TIMING_WARMUP:
        raise ValueError('development timing slice too small')
    return dict(
        schema='pair_trainer_verification_plan_v1', config_sha256=P.digest(config), kind=VERIFY_KIND, label=VERIFY_LABEL,
        arm=VERIFY_ARM, fit_eligible_origins=int(len(order)), fit_order_sha256=P._array_sha(order), updates=updates,
        update_rule='update 1 = permutation[0:256], update 2 = permutation[256:512]; fixed before GPU work',
        check_input=dict(split='fit', origin=int(order[-1]),
                         rule='last origin of the fixed seed-7 epoch-0 permutation; in neither update; predetermined'),
        prediction_tolerance=dict(max_abs=PREDICTION_TOLERANCE, units='standardized forecast units',
                                  claim='tolerance only; no bitwise CUDA equivalence claim'),
        development_timing=dict(split='dev', origins=[int(t) for t in slice_], origins_sha256=P._array_sha(slice_),
                                rule='first 256 eligible dev origins in chronological order; same slice for every configuration',
                                warmup_origins=DEV_TIMING_WARMUP, warmup_rule='first 16 origins of the slice, counted within it',
                                valid_cells=int(cells.sum()), valid_cells_by_asset_horizon=_cells_record(sets, cells),
                                asset_presentations=int(available.sum()), configuration_order=list(DEV_TIMING_ORDER),
                                scores_recorded=False, optimizer_updates_for_other_arms=0,
                                use='timing evidence only; no scores, selection or tuning'),
        splits_untouched=['calibration', 'validation', 'final holdout (not addressable)'],
        eligibility=dict(fit=sets.eligibility()['fit'], dev=sets.eligibility()['dev']))


def validate_verification_batches(sets, plan, registry_keys=PAIR_REGISTRY):
    """CPU pre-launch check of every tensor the verification will consume."""
    import torch
    result = {}
    groups = dict(fit=[t for u in plan['updates'] for t in u['origin_list']] + [plan['check_input']['origin']],
                  dev=plan['development_timing']['origins'])
    for split, origins in groups.items():
        per = {}
        for context in ('joint', 'independent'):
            cells = assets = sequences = 0
            for origin in origins:
                inputs = P.arm_inputs(sets.batch(split, [origin]), context, registry_keys)
                shape = (1, 2) if context == 'joint' else (2, 1)
                if tuple(inputs['asset_ids'].shape) != shape or tuple(inputs['features'].shape) != shape + (M.INPUT_SIZE,):
                    raise ValueError('unexpected arm tensor shape')
                if not torch.isfinite(inputs['features']).all() or not inputs['input_available'].any():
                    raise ValueError('nonfinite or all-unavailable input')
                valid = inputs['target_valid'] & inputs['input_available'][..., None]
                if not valid.any():
                    raise ValueError('origin without a valid cell')
                cells += int(valid.sum()); assets += int(inputs['input_available'].sum())
                sequences += int(inputs['asset_ids'].shape[0])
            per[context] = dict(origins=len(origins), valid_cells=cells, asset_presentations=assets, model_sequences=sequences)
        if per['joint']['valid_cells'] != per['independent']['valid_cells']:
            raise ValueError('contexts must see identical valid cells')
        result[split] = per
    expected_fit = sum(u['valid_cells'] for u in plan['updates'])
    check_cells = int(origin_cells(sets, 'fit', [plan['check_input']['origin']])[0].sum())
    if result['fit']['joint']['valid_cells'] != expected_fit + check_cells:
        raise ValueError('fit valid cells differ from plan')
    if result['dev']['joint']['valid_cells'] != plan['development_timing']['valid_cells']:
        raise ValueError('dev valid cells differ from plan')
    return result


def sequence_estimate():
    """Admission estimate for the complete verification sequence (no partial substitution)."""
    update = CONTINGENCY * UPDATE_SECONDS_ESTIMATE[VERIFY_ARM]
    parts = dict(construction=2 * CONSTRUCTION_SECONDS, update_1=update, checkpoint_1=CONTINGENCY * CHECKPOINT_SAVE_SECONDS,
                 prediction_checks=PREDICTION_CHECK_SECONDS, destroy=DESTROY_SECONDS,
                 strict_reload=CONTINGENCY * RELOAD_SECONDS, update_2=update,
                 checkpoint_2=CONTINGENCY * CHECKPOINT_SAVE_SECONDS)
    return dict(parts=parts, total=sum(parts.values()),
                basis='pair preflight measurements x %.2f contingency; estimate, not a benchmark' % CONTINGENCY)


def _numpy_state():
    state = np.random.get_state()
    return [state[0], state[1].tolist(), int(state[2]), int(state[3]), float(state[4])]


def _predict(model, probe):
    import torch
    modes = {name: m.training for name, m in model.named_modules()}
    rng = _rng_snapshot()
    try:
        model.eval()
        with torch.no_grad():
            return tuple(t.detach().cpu().clone() for t in model(*probe))
    finally:
        for name, m in model.named_modules():
            m.train(modes[name])
        _rng_restore(rng)


def _masters_match(optimizer):
    import torch
    return all(torch.equal(p.detach().cpu(), s.detach()) for _, p, s in optimizer.pairs)


def run_verification(*, sets, plan, build_model, build_optimizer, release, output, report, commit, sources,
                     device='cpu', check=_noop, synchronize=_noop, clock=time.monotonic, deadline=math.inf,
                     memory_window=None, frozen_fingerprint=None, allocated=lambda: None, full_verify_sha256=None,
                     window_id='verification-window-1'):
    """Spec part 6: update 1, checkpoint, destroy/reconstruct, strict reload, update 2, dev timing."""
    import torch
    output = Path(output)
    config = verification_config()
    if plan.get('config_sha256') != P.digest(config):
        raise ValueError('verification plan is bound to a different config')
    v = report.setdefault('verification', {})
    report.setdefault('development_timing', [])
    report.setdefault('stop_reasons', [])
    estimate = sequence_estimate()
    left = deadline - clock()
    v['admission'] = dict(required_seconds=estimate['total'], seconds_left=_finite(left), estimate=estimate,
                          admitted=left >= estimate['total'])
    commit()
    if not v['admission']['admitted']:
        v['status'] = 'not_admitted'; report['stop_reasons'].append('insufficient_budget_for_verification_sequence')
        report['status'] = 'stopped_not_admitted'; commit()
        return report
    rank = ARMS[VERIFY_ARM][1]
    release()
    window = memory_window() if memory_window is not None else None
    t = clock(); model = build_model(rank); optimizer = build_optimizer(model); v['construction_seconds'] = clock() - t
    if optimizer.state or optimizer.timings['microsteps']:
        raise RuntimeError('fresh optimizer required')
    binding = bindings(sets, config, model, sources=sources, full_verify_sha256=full_verify_sha256)
    initial = P._optimizer_fingerprint(optimizer)
    v['initial_trainables_sha256'] = initial
    progress = initial_progress(config, binding, sets, window=window_record(window_id, output=output,
                                                                             limits=dict(updates=VERIFY_UPDATES)))
    probe_inputs = P.arm_inputs(sets.batch('fit', [plan['check_input']['origin']]), 'joint', sets.registry_keys, device)
    probe = tuple(probe_inputs[k] for k in ('features', 'asset_ids', 'input_available'))
    del probe_inputs
    reserve = estimate['total'] - estimate['parts']['construction'] / 2 - estimate['parts']['update_1'] - estimate['parts']['checkpoint_1']
    v['status'] = 'update_1'; commit()
    first = run_window(model=model, optimizer=optimizer, sets=sets, config=config, binding=binding, progress=progress,
                       output=output, additional_update_limit=1, device=device, check=check, synchronize=synchronize,
                       clock=clock, deadline=deadline, reserve_seconds=reserve, expected_frozen=frozen_fingerprint,
                       commit=commit, report=v.setdefault('window_update_1', {}))
    event = progress['update_events'][0] if progress['update_events'] else None
    if progress['updates'] != 1 or first['durable_updates'] != 1:
        v['status'] = 'stopped_before_checkpoint'; report['stop_reasons'].append('update_1:' + str(first['stop_reason']))
        report['status'] = 'stopped_incomplete'; commit()
        return report
    if event['origins_sha256'] != plan['updates'][0]['origins_sha256'] or event['valid_cells'] != plan['updates'][0]['valid_cells']:
        raise RuntimeError('update 1 did not consume the planned origins')
    if window is not None:
        v['memory_update_1'] = window()
    saved = dict(predictions=_predict(model, probe), optimizer_sha256=P._optimizer_fingerprint(optimizer),
                 steps=_optimizer_steps(optimizer), progress_sha256=P.digest(progress), rng=torch.get_rng_state().clone(),
                 numpy_rng=_numpy_state(), python_rng=random.getstate(),
                 cuda_rng=[t.clone() for t in torch.cuda.get_rng_state_all()] if torch.cuda.is_initialized() else None,
                 checkpoint=first['checkpoints'][-1]['sha256'])
    v['saved'] = dict(optimizer_sha256=saved['optimizer_sha256'], optimizer_steps=saved['steps'],
                      progress_sha256=saved['progress_sha256'], checkpoint=first['checkpoints'][-1])
    # ---- destroy trainable, optimizer and sampler state; the frozen backbone stays loaded.
    v['status'] = 'destroying'; commit()
    t = clock()
    before = allocated()
    refs = [weakref.ref(model), weakref.ref(optimizer), weakref.ref(optimizer.pairs[0][1]), weakref.ref(optimizer.pairs[0][2])]
    model = optimizer = progress = binding = None
    release(); gc.collect()
    live = [i for i, r in enumerate(refs) if r() is not None]
    if live:
        raise RuntimeError('destroy incomplete: trainable/optimizer objects still referenced %r' % live)
    v['destroy'] = dict(seconds=clock() - t, allocated_before_bytes=before, allocated_after_bytes=allocated(),
                        model_optimizer_parameter_master_released=True,
                        sampler_progress_released='in-memory progress discarded; restored only from the checkpoint')
    commit()
    need = (CONTINGENCY * (first['update_events'][0]['timings']['complete_update_wall_seconds'] + RELOAD_SECONDS
                           + CHECKPOINT_SAVE_SECONDS) + CONSTRUCTION_SECONDS + PREDICTION_CHECK_SECONDS)
    left = deadline - clock()
    v['resume_admission'] = dict(required_seconds=need, seconds_left=_finite(left), admitted=left >= need)
    if not v['resume_admission']['admitted']:
        v['status'] = 'stopped_after_checkpoint'; report['stop_reasons'].append('insufficient_budget_before_resume')
        report['status'] = 'stopped_incomplete'; commit()
        return report
    # ---- reconstruct around the same backbone and strictly reload.
    v['status'] = 'reconstructing'; commit()
    t = clock(); model = build_model(rank); optimizer = build_optimizer(model); v['reconstruction_seconds'] = clock() - t
    if P._optimizer_fingerprint(optimizer) != initial or optimizer.state:
        raise RuntimeError('reconstructed initial state differs (carryover?)')
    binding = bindings(sets, config, model, sources=sources, full_verify_sha256=full_verify_sha256)
    t = clock()
    progress, pointer = load_resume(output / 'latest.json', model, optimizer, sets=sets, config=config, binding=binding,
                                    expected_frozen=frozen_fingerprint)
    synchronize(); reload_seconds = clock() - t
    actual = _predict(model, probe)
    errors = [float((a - b).abs().max()) for a, b in zip(saved['predictions'], actual)]
    checks = dict(progress_restored=P.digest(progress) == saved['progress_sha256'],
                  optimizer_state_restored=P._optimizer_fingerprint(optimizer) == saved['optimizer_sha256'],
                  optimizer_steps=_optimizer_steps(optimizer), cpu_masters_equal_model=_masters_match(optimizer),
                  torch_rng_restored=bool(torch.equal(torch.get_rng_state(), saved['rng'])),
                  numpy_rng_restored=_numpy_state() == saved['numpy_rng'],
                  python_rng_restored=random.getstate() == saved['python_rng'],
                  cuda_rng_restored=(None if saved['cuda_rng'] is None else
                                     len(saved['cuda_rng']) == torch.cuda.device_count() and
                                     all(bool(torch.equal(a, b)) for a, b in zip(torch.cuda.get_rng_state_all(), saved['cuda_rng']))),
                  cuda_rng_note='None only when CUDA is not initialized (CPU double)',
                  pointer_checkpoint=pointer['sha256'] == saved['checkpoint'],
                  sampler_after_reload=copy.deepcopy(progress['sampler']),
                  prediction_max_abs=errors, prediction_exactly_equal=all(e == 0 for e in errors),
                  prediction_tolerance=PREDICTION_TOLERANCE,
                  prediction_within_tolerance=all(e <= PREDICTION_TOLERANCE for e in errors),
                  claim='tolerance-labelled; no bitwise CUDA equivalence claim')
    v['reload'] = dict(seconds=reload_seconds, checks=checks)
    if not (checks['progress_restored'] and checks['optimizer_state_restored'] and checks['cpu_masters_equal_model']
            and checks['torch_rng_restored'] and checks['numpy_rng_restored'] and checks['python_rng_restored']
            and checks['cuda_rng_restored'] is not False and (checks['cuda_rng_restored'] is True) == torch.cuda.is_initialized()
            and checks['pointer_checkpoint'] and checks['optimizer_steps'] == [1]
            and checks['prediction_within_tolerance'] and progress['sampler']['position'] == plan['updates'][0]['end_position']):
        raise RuntimeError('strict reload verification failed: ' + json.dumps(checks, default=repr))
    commit()
    v['status'] = 'update_2'; commit()
    second = run_window(model=model, optimizer=optimizer, sets=sets, config=config, binding=binding, progress=progress,
                        output=output, additional_update_limit=1, device=device, check=check, synchronize=synchronize,
                        clock=clock, deadline=deadline, expected_frozen=frozen_fingerprint, commit=commit,
                        report=v.setdefault('window_update_2', {}))
    if progress['updates'] != 2 or second['durable_updates'] != 2:
        v['status'] = 'stopped_before_second_commit'; report['stop_reasons'].append('update_2:' + str(second['stop_reason']))
        report['status'] = 'stopped_incomplete'; commit()
        return report
    event = progress['update_events'][1]
    v['update_2_checks'] = dict(
        consumed_next_scheduled_origins=event['origins_sha256'] == plan['updates'][1]['origins_sha256'],
        start_position=event['start_position'], end_position=event['end_position'],
        optimizer_steps_after=_optimizer_steps(optimizer),
        presentations=copy.deepcopy(progress['counters']))
    if (not v['update_2_checks']['consumed_next_scheduled_origins'] or event['start_position'] != plan['updates'][0]['end_position']
            or v['update_2_checks']['optimizer_steps_after'] != [2]):
        raise RuntimeError('update 2 did not continue the restored schedule/optimizer')
    if window is not None:
        v['memory_training'] = window()
    v['status'] = 'completed'; v['scratch_updates'] = 2; v['pilot_progress'] = False; v['promoted'] = False
    commit()
    # ---- bounded development forward timing (timing evidence only).
    slice_ = plan['development_timing']['origins']
    measured = None
    for index, arm in enumerate(DEV_TIMING_ORDER):
        context, arm_rank = ARMS[arm]
        if measured is None:
            need = CONTINGENCY * STEADY_MICROSTEP_SECONDS[arm] * len(slice_)
        else:
            need = CONTINGENCY * measured + CONSTRUCTION_SECONDS + DESTROY_SECONDS
        left = deadline - clock()
        entry = dict(arm=arm, context=context, adapter_rank=arm_rank, required_seconds=need, seconds_left=_finite(left),
                     admitted=left >= need, scores_recorded=False, optimizer_updates=0)
        report['development_timing'].append(entry); commit()
        if not entry['admitted']:
            entry['status'] = 'not_admitted_provisional_estimate'
            report['stop_reasons'].append('development_timing:%s:budget' % arm)
            break
        if arm == VERIFY_ARM:
            entry['state'] = 'scratch model after the two verification updates'
        else:
            model = optimizer = None
            release()
            t = clock(); model = build_model(arm_rank); entry['construction_seconds'] = clock() - t
            entry['state'] = 'fresh seed-7 initialization; no optimizer; no training'
        timing_window = memory_window() if memory_window is not None else None
        try:
            result = evaluate_development(model, sets, slice_, context, registry_keys=sets.registry_keys, device=device,
                                          check=check, synchronize=synchronize, clock=clock, deadline=deadline,
                                          warmup=DEV_TIMING_WARMUP, discard_scores=True)
        except P.InsufficientBudget as stop:
            entry.update(status='interrupted_insufficient_budget', estimate=stop.record)
            report['stop_reasons'].append('development_timing:%s:interrupted' % arm)
            break
        if result['valid_cells'] != plan['development_timing']['valid_cells']:
            raise RuntimeError('development timing valid cells differ from the plan')
        entry.update(status='completed', result=result)
        if timing_window is not None:
            entry['memory'] = timing_window()
        measured = result['timings']['total_seconds']
        commit()
    model = optimizer = None
    release()
    done = [e['arm'] for e in report['development_timing'] if e.get('status') == 'completed']
    report['development_timing_measured'] = done
    report['development_timing_unmeasured'] = [a for a in DEV_TIMING_ORDER if a not in done]
    report['unmeasured_note'] = 'unmeasured configurations keep an explicitly provisional estimate'
    report['status'] = 'passed' if VERIFY_ARM in done else 'resume_verified_development_timing_unmeasured'
    commit()
    return report
