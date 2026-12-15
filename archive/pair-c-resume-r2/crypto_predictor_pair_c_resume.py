"""Bounded continuation of the reviewed pair C-rate run: committed update 12 -> update 24 (scratch only).

Preparation code for ONE window that continues runs/pair-c-run/actual-run (ckpt-u0012-e4.pt, sha256 1aba59f1...)
from its SAVED state. Nothing is restarted, re-initialized or inferred: weights/adapters, complete AdamW moments,
step counters (12), torch/NumPy/Python/CUDA RNG, the without-replacement sampler (permutation 78b61e4a..., cursor
3,072), dev history and best-selection state come from the checkpoint, through the reviewed strict loader.

Reused unchanged (reviewed bytes): pair_trainer (load_resume, begin_window, validate_progress, run_window,
commit_checkpoint, evaluate_development), pair_c_run (CRateCheckpointAdamW, rates, StopMonitor, evaluate_update,
classify, check_membership, zero-return record, the WindowGuardedWatchdog for the unchanged 2,400 s budget).

New here (versioned, this module only):
  compatibility  the continuation trainer config is the reviewed trainer_config (updates 24, dev 0/4/8/12/16/20/24);
                 the parent is loaded under ITS OWN config and bindings, then the progress is rebound to the
                 continuation (only config, sources, kind and label change; every other binding must be equal) with
                 a lineage entry naming the parent checkpoint. The stale A-rate optimizer TEXT that pair_trainer.
                 check_config forces into config/bindings.objective (and the inherited memory_backend.preset) stays
                 byte-identical because the reviewed loader compares it; it is never read for rates. The true rates
                 are validated from the SAVED native param_groups (ResumeCRateAdamW / inspect_optimizer_state) and
                 stated by OPTIMIZER_DESCRIPTION, which is bound into the config, the frozen plan and every new
                 checkpoint's lineage.
  startup        restored-state checks before update 13 (steps, masters, RNG digests, group norms vs the parent
                 manifest, sampler cursor, next scheduled batch, probe forward).
  stops          pair_c_run_stop_v1 rules with resume-aware references (update-12 values from the checkpoint).
  memory         launch-time admission on the measured C-run peak is BLOCKED (10,593 + 512 > 11,100 MiB); the
                 in-window measured-admission rule (MemoryAdmission) is a proposal requiring explicit authorization.
  guard          ConsumptionLagGuard (fail closed when telemetry is consumed > 3 s after receipt) and
                 guarded_release (guard checks around and timings of the GIL-holding release sub-steps).
Nothing here is a forecasting result, pilot progress, a pilot initialization or a promotion; calibration,
validation and the final holdout are never read.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import threading
import time
from pathlib import Path

import numpy as np

from . import pair_c_run as C
from . import pair_diagnostic as D
from . import pair_preflight as P
from . import pair_trainer as T
from .highres_memory import ADAMW_PRESET, DeviceGuard, MemoryLimit

SCHEMA = 'pair_c_resume_config_v1'
FROZEN_SCHEMA = 'pair_c_resume_frozen_plan_v1'
DESCRIPTION_SCHEMA = 'pair_c_resume_optimizer_description_v1'
KIND = 'pair_c_resume_scratch_c_rate_effective_batch_256'
LABEL = ('scratch research continuation of the pair C-rate run from committed update 12 to update 24 (12 further '
         'complete 256-set updates of d_joint_qk_lora8 at v3 branch-C rates encoder 3e-06, mean 3e-06, variance '
         '1.0000000000000002e-06; dev at 16/20/24); never promoted, never a pilot initialization, not pilot progress')
ARM, CONTEXT, RANK, BRANCH = C.ARM, C.CONTEXT, C.RANK, C.BRANCH
EXPECTED_RATES = dict(C.EXPECTED_RATES)
PARENT_UPDATES = C.UPDATES                       # 12
ADDITIONAL_UPDATES = 12
UPDATES = PARENT_UPDATES + ADDITIONAL_UPDATES    # 24
DEVELOPMENT_UPDATES = C.DEVELOPMENT_UPDATES + (16, 20, 24)
NEW_DEVELOPMENT_UPDATES = (16, 20, 24)
CHECKPOINT_EVERY = C.CHECKPOINT_EVERY
EFFECTIVE_BATCH = T.EFFECTIVE_BATCH
EXPECTED_GROUP_TENSORS = {g: v['tensors'] for g, v in C.EXPECTED_RATE_GROUPS.items()}     # 173 / 2 / 2
WINDOW_ID = 'pair-c-resume-window-1'
RUN_DIR = 'runs/pair-c-resume'
OUTPUT_NAME = 'actual-run'
CODE_TASK_ID = 'pair-c-resume-code-r2'
QA_TASK_ID = 'pair-c-resume-qa-r2'
GPU_TASK_ID = 'pair-c-resume-gpu'
WORKTREE = '.worktrees/pair-c-resume'
PLAN_DOCUMENT = 'docs/PAIR_C_RESUME_PLAN.md'
RUN_SOURCES = ('crypto_predictor/pair_c_resume.py', 'scripts/pair_c_resume.py', 'tests/test_pair_c_resume.py',
               PLAN_DOCUMENT)
# Exact reviewed scope a PASS receipt and the frozen plan bind: these files plus every C-run source.
SOURCES = RUN_SOURCES + tuple(s for s in C.SOURCES if s not in RUN_SOURCES)
CODE_FILES = tuple(s for s in RUN_SOURCES if not s.startswith('docs/'))
BINDING_SOURCES = tuple(s for s in SOURCES if not s.startswith('tests/'))
PARENT_BINDING_SOURCES = C.BINDING_SOURCES      # what the parent checkpoint's bindings.sources were computed over
REBOUND_BINDING_KEYS = ('config', 'sources')
MIB = P.MIB


def _noop(*_args, **_kwargs):
    return None


class ResumeIncompatible(T.ResumeMismatch):
    """The saved state is not exactly the recorded parent C-rate state; never reset, never inferred."""


# ---------------------------------------------------------------- the recorded parent (read-only evidence)

PARENT_RUN_DIR = C.RUN_DIR
PARENT_OUTPUT = C.RUN_DIR + '/' + C.OUTPUT_NAME
PARENT = dict(
    run_dir=PARENT_RUN_DIR, output=PARENT_OUTPUT, window_id=C.WINDOW_ID, kind=C.KIND,
    pointer=dict(name='latest.json', sha256='9c63c406c5af6a68506aa1929f642afcfd476d2885e2c01870567a3f97997380'),
    best_pointer=dict(name='best.json', sha256='25dd8e412db6ffcc8c5c18bcaade1754f4ada3132525bf5e582b7a1b9d766748'),
    manifest=dict(name='manifest.json', sha256='990be2968648e289989fc4b2e30bd18b18a65719ffd3b3c14e51ea2e3a85e816'),
    frozen_plan=dict(path=PARENT_RUN_DIR + '/frozen-plan.json',
                     sha256='a27a427ed10f29614c0d3a74a8d4a99e932d9ee31dd36f3e6a7532a97afb8825',
                     content_sha256='a326249b7f3e0e16556ec95cd3086c2097442e2134143684c575fe1bc3a8e940'),
    cleanup_receipt=dict(path=PARENT_RUN_DIR + '/cleanup-receipt.json',
                         sha256='8b482927971ac5afd756e047370e541fe7b9b58d72553f00d40dbf7f8dcb2fdc'),
    checkpoint=dict(name='ckpt-u0012-e4.pt', sha256='1aba59f1a5adbd36fffdfa4b88e3ec2612e41d91b3063b475b18e7436fd8dd00',
                    bytes=1272328371),
    retained_checkpoints={
        'ckpt-u0000-e1.pt': '7a8208285f749f05579b1d866dcd54363e55557a98bdbac4edc6e0eaa350e5e8',
        'ckpt-u0004-e2.pt': '1600dd02edcd24e61d3bda9cddc09471c90a5754266b146aa4c71b502f704748',
        'ckpt-u0008-e3.pt': 'c9cc691244a9760479224d6064f2143e29fa84b1b4cd13b0929398df4fd2be55',
        'ckpt-u0012-e4.pt': '1aba59f1a5adbd36fffdfa4b88e3ec2612e41d91b3063b475b18e7436fd8dd00'},
    progress_sha256='29002eaae31949e3772740c8ed60f136c1b1a51c62dbb98e468073407a2fba6c',
    bindings_sha256='b2b5dc46e3c7aa64c57afe0afdb86b9556c547a38c38b0cdfad54c83f2042924',
    trainer_config_sha256='af33c5d2fb8ed3edad22f01d3f263c64fb5f83a54a0893fc14104e2ad0ef7ed3',
    run_config_sha256='cddca8c3a63ba93e499144a6637d9d7e87f0f13846c757b4e1b1d257e465e79d',
    updates=12, dev_updates=[0, 4, 8, 12],
    sampler=dict(split='fit', seed=7, epoch=0, position=3072, total=48173,
                 order_sha256='78b61e4a01cbca5c8a622b9703749f3f850b9f0563290385b8b3a9dd961d041d'),
    best=dict(update=12, score=0.6335264888795332, dev_event=3, checkpoint='ckpt-u0012-e4.pt',
              window_id=C.WINDOW_ID),
    frozen_base_sha256='363820540a83111857dcc371f290865d2d8664d88974495a6f160dde26b6b64b',
    microsteps=3072)

# Resume-aware references, read from the parent records (manifest 990be296..., checkpoint progress). Report and
# stop-threshold inputs only; the dry-run recomputes them from the bound files and refuses any difference.
PARENT_REFERENCE = dict(
    update_12=dict(fit_point=0.9113783167721339, pre_clip_mean_shared=117.98859405517578,
                   pre_clip_variance=8.691404342651367),
    update_1=dict(fit_point=1.2586808931179754, pre_clip_mean_shared=152.63534545898438),
    dev_points={0: 0.9584974850269249, 4: 0.7734110331956843, 8: 0.6902699847627269, 12: 0.6335264888795332},
    parameter_norm_after_update_12={'encoder': 126.52655157015134, 'mean': 0.9978005609696798,
                                    'variance': 0.9373494241790711},
    zero_return_point=C.ZERO_RETURN_DEV['point'])


def parent_reference_from_records(manifest, progress):
    """PARENT_REFERENCE recomputed from a parent manifest and its restored progress (read-only)."""
    events = progress['update_events']
    last, first = events[-1], events[0]
    record = manifest['updates'][-1]
    if record['update'] != last['update'] or record['fit_objective'] != last['fit_objective']:
        raise ResumeIncompatible('parent manifest and checkpoint progress disagree on the last update')
    return dict(
        update_12=dict(fit_point=last['fit_objective']['point'], pre_clip_mean_shared=last['clip_norms']['mean_shared'],
                       pre_clip_variance=last['clip_norms']['variance']),
        update_1=dict(fit_point=first['fit_objective']['point'], pre_clip_mean_shared=first['clip_norms']['mean_shared']),
        dev_points={e['update']: e['score'] for e in progress['dev_events']},
        parameter_norm_after_update_12={g: v['parameter_norm_after'] for g, v in record['rate_groups'].items()},
        zero_return_point=C.ZERO_RETURN_DEV['point'])


def _jsonable_reference(reference):
    """JSON-stable form (integer dev keys become strings exactly once)."""
    result = copy.deepcopy(reference)
    result['dev_points'] = {str(k): v for k, v in reference['dev_points'].items()}
    return result


# ---------------------------------------------------------------- rates, optimizer description and validation

def rates():
    result = C.rates()
    if result != EXPECTED_RATES:
        raise RuntimeError('branch-C rates differ from the recorded values')
    return result


OPTIMIZER_DESCRIPTION = dict(
    schema=DESCRIPTION_SCHEMA,
    supersedes=('the A-preset optimizer TEXT in trainer_config.optimizer (pair_trainer.OPTIMIZER), in every '
                'checkpoint progress (config is bound by digest; bindings.objective.optimizer) and in the inherited '
                'memory_backend.preset of the optimizer metadata'),
    backend=('pair_c_run.CRateCheckpointAdamW (unchanged reviewed class; v3 ChainedRateSetAdamW branch C over the '
             'production SetGPUAccumulatedCPUAdamW), loaded through ResumeCRateAdamW, a validation-only subclass'),
    type='torch.optim.AdamW (plain, decoupled decay), FP32 CPU masters and moments, native .grad accumulation',
    learning_rates=dict(EXPECTED_RATES), group_order=['encoder', 'mean', 'variance'],
    group_tensors=dict(EXPECTED_GROUP_TENSORS), weight_decay=ADAMW_PRESET['weight_decay'],
    betas=list(ADAMW_PRESET['betas']), eps=ADAMW_PRESET['eps'], foreach=False,
    clipping=dict(mean_shared=1., variance=1.), scheduler=None, warmup=None, update_cap=None, scaler=None,
    source_of_truth=('the native param_groups of the SAVED optimizer state (validated before any optimizer mutation: '
                     'lr exact per group, tensors per group, parameter order 0..N-1 in group order, decay/betas/eps/'
                     'foreach, complete moments at step 12) and ResumeCRateAdamW.rates = pair_c_run.rates()'),
    stale_text=dict(
        fields=['trainer_config.optimizer.preset', 'progress.bindings.objective.optimizer',
                'pointer.bindings.objective.optimizer', 'optimizer.memory_backend.preset'],
        value='ADAMW_PRESET (A rates 3e-4 / 3e-4 / 1e-4)',
        handling=('kept byte-identical: pair_trainer.check_config forces it into every trainer config and '
                  'asset_set_checkpoint.load_set_checkpoint requires memory_backend == optimizer.metadata(); changing '
                  'it would orphan the parent checkpoint. It is never read for rates; this record supersedes it and '
                  'is bound into the config, the frozen plan and the lineage of every new checkpoint')),
    reviewed_change_not_made=('a text fix inside the trainer config would need a reviewed change of '
                              'pair_trainer.check_config/OPTIMIZER (e.g. an optional optimizer description); not '
                              'done: reviewed sources stay byte-identical'))


def inspect_optimizer_state(state, *, expected_updates, expected_microsteps, expected_group_tensors=EXPECTED_GROUP_TENSORS,
                            learning_rates=None):
    """Strict structural check of a SAVED C-rate optimizer state dict (pure; nothing is mutated).

    Rates are read from the native param_groups only (never from memory_backend.preset). Refuses: other group
    names/order/count, any lr not exactly the C rate, other decay/betas/eps/foreach/execution options, other
    tensors per group, parameter ids that are not 0..N-1 in group order, missing or partial moments (a fresh
    optimizer is never accepted as a resume), any step other than `expected_updates`, a microstep counter other
    than `expected_microsteps`, and metadata that does not carry the same C rates.
    """
    learning_rates = rates() if learning_rates is None else learning_rates
    if not isinstance(state, dict) or set(state) != {'memory_backend', 'native', 'timings'}:
        raise ResumeIncompatible('optimizer state incomplete')
    native, meta, timings = state['native'], state['memory_backend'], state['timings']
    if not isinstance(native, dict) or set(native) != {'state', 'param_groups'}:
        raise ResumeIncompatible('native optimizer state incomplete')
    groups = native['param_groups']
    names = [g.get('group_name') for g in groups] if isinstance(groups, list) else None
    if names != ['encoder', 'mean', 'variance']:
        raise ResumeIncompatible('saved optimizer groups/order differ: %r' % (names,))
    order, record = [], []
    for g in groups:
        name, lr = g['group_name'], g.get('lr')
        if type(lr) is not float or lr != learning_rates[name]:
            raise ResumeIncompatible('saved %s learning rate %r is not the C rate %r' % (name, lr, learning_rates[name]))
        if (g.get('weight_decay'), tuple(g.get('betas', ())), g.get('eps'), g.get('foreach')) != (
                ADAMW_PRESET['weight_decay'], tuple(ADAMW_PRESET['betas']), ADAMW_PRESET['eps'], False):
            raise ResumeIncompatible('saved %s decay/betas/eps/foreach differ' % name)
        if any(g.get(k) not in (False, None) for k in ('amsgrad', 'maximize', 'capturable', 'differentiable', 'fused')):
            raise ResumeIncompatible('saved %s AdamW execution option differs' % name)
        if expected_group_tensors is not None and len(g['params']) != expected_group_tensors[name]:
            raise ResumeIncompatible('saved %s group has %d tensors, expected %d' % (name, len(g['params']),
                                                                                  expected_group_tensors[name]))
        order += list(g['params'])
        record.append(dict(group=name, learning_rate=lr, tensors=len(g['params'])))
    if order != list(range(len(order))):
        raise ResumeIncompatible('saved parameter order is not 0..N-1 in group order')
    shapes = meta.get('names_shapes') if isinstance(meta, dict) else None
    if not isinstance(shapes, list) or len(shapes) != len(order):
        raise ResumeIncompatible('saved optimizer names/shapes differ from the parameter order')
    if (meta.get('learning_rates') != learning_rates or meta.get('rate_branch') != BRANCH
            or meta.get('pair_c_run_optimizer') != C.OPTIMIZER_SCHEMA):
        raise ResumeIncompatible('saved optimizer metadata is not the C-rate checkpoint optimizer')
    moments = native['state']
    if not isinstance(moments, dict) or set(moments) != set(order):
        raise ResumeIncompatible('saved AdamW moments missing or partial (a fresh optimizer is never a resume)')
    steps = set()
    for index in order:
        entry = moments[index]
        if not isinstance(entry, dict) or set(entry) != {'step', 'exp_avg', 'exp_avg_sq'}:
            raise ResumeIncompatible('saved AdamW moment components incomplete')
        for key in ('exp_avg', 'exp_avg_sq'):
            if list(entry[key].shape) != list(shapes[index][1]) or str(entry[key].dtype) != 'torch.float32':
                raise ResumeIncompatible('saved AdamW moment shape/dtype differs: ' + shapes[index][0])
        steps.add(float(entry['step'].reshape(-1)[0]))
    if steps != {float(expected_updates)}:
        raise ResumeIncompatible('saved AdamW steps %r differ from %d updates' % (sorted(steps), expected_updates))
    if not isinstance(timings, dict) or timings.get('microsteps') != expected_microsteps:
        raise ResumeIncompatible('saved optimizer microstep counter %r differs from %d'
                                 % ((timings or {}).get('microsteps'), expected_microsteps))
    return dict(groups=record, parameters=len(order), moments=len(moments), steps=sorted(int(s) for s in steps),
                microsteps=timings['microsteps'], rates_source='native param_groups',
                stale_preset_learning_rates=(meta.get('preset') or {}).get('learning_rates'),
                stale_preset_note='recorded for disclosure only; never used')


class ResumeCRateAdamW(C.CRateCheckpointAdamW):
    """pair_c_run.CRateCheckpointAdamW with stricter LOADING only (construction, metadata, step, save inherited).

    metadata() is inherited byte-for-byte, so the reviewed loader's memory_backend equality still binds the parent
    checkpoint. _validate_native(saved=True) runs inside load_set_checkpoint BEFORE any model mutation and adds the
    exact per-group tensor counts; load_state_dict runs inspect_optimizer_state before the inherited load (so a
    fresh or partial moment state, a wrong step or microstep counter is refused before the optimizer changes).
    """

    def __init__(self, model, *, instrument=True, expected_updates=PARENT_UPDATES,
                 expected_microsteps=PARENT_UPDATES * EFFECTIVE_BATCH, expected_group_tensors=EXPECTED_GROUP_TENSORS):
        super().__init__(model, instrument=instrument)
        self.expected_updates, self.expected_microsteps = expected_updates, expected_microsteps
        self.expected_group_tensors = expected_group_tensors
        self.load_record = None

    def _validate_native(self, groups, saved=False):
        super()._validate_native(groups, saved)
        if saved and self.expected_group_tensors is not None:
            counts = {g['group_name']: len(g['params']) for g in groups}
            if counts != self.expected_group_tensors:
                raise ResumeIncompatible('saved rate-group tensor counts %r differ from %r' % (counts, self.expected_group_tensors))

    def load_state_dict(self, state):
        self.load_record = inspect_optimizer_state(state, expected_updates=self.expected_updates,
                                                   expected_microsteps=self.expected_microsteps,
                                                   expected_group_tensors=self.expected_group_tensors,
                                                   learning_rates=self.rates)
        return super().load_state_dict(state)


# ---------------------------------------------------------------- configuration

def trainer_config(*, effective_batch=EFFECTIVE_BATCH, test_only=False):
    """The reviewed trainer contract for 24 updates (its optimizer field is the stale A text; see the description)."""
    return T.trainer_config(ARM, kind=KIND, label=LABEL, updates=UPDATES, development_updates=DEVELOPMENT_UPDATES,
                            checkpoint_every=CHECKPOINT_EVERY, effective_batch=effective_batch, test_only=test_only)


def parent_trainer_config(*, effective_batch=EFFECTIVE_BATCH, test_only=False):
    return C.trainer_config(effective_batch=effective_batch, test_only=test_only)


STOP_CRITERIA = dict(
    version='pair_c_resume_stop_v1',
    status=('pair_c_run_stop_v1 rules and thresholds with resume-aware references (update-12 values bound in the '
            'parent checkpoint and manifest); experiment-specific heuristics fixed before execution and frozen by '
            'content hash; not statistical tests; the C-run values were known when they were written'),
    hard=C.STOP_CRITERIA['hard'] + [
        'resume compatibility failure (pointer/checkpoint sha256, parent bindings, optimizer groups/rates/counts/order, '
        'moments/steps/microsteps, RNG digests, sampler cursor, restored group norms, frozen fingerprint, rebinding) or '
        'a failed startup check before update 13 -> stopped_integrity',
        'guard consumption lag (telemetry consumed more than 3 s after receipt, ConsumptionLagGuard via check or the '
        'watchdog thread) -> stopped_guard',
        'memory admission (only under the authorized in-window rule): sampled whole-device peak since load + 512 MiB '
        '> 11,100 MiB at a boundary -> stopped_admission'],
    runaway=dict(
        fit_point_ratio=C.STOP_CRITERIA['runaway']['fit_point_ratio'],
        fit_rule=('update u >= 13: training-mode fit objective POINT of update u > 2.5 x the update-12 value recorded '
                  'in the parent checkpoint (0.9113783167721339; state after 11 steps, its own batch)'),
        pre_clip_ratio=C.STOP_CRITERIA['runaway']['pre_clip_ratio'],
        pre_clip_rule='update u >= 13: mean_shared pre-clip gradient norm > 3.0 x the update-12 value (117.98859405517578)',
        dev_point_ratio=C.STOP_CRITERIA['runaway']['dev_point_ratio'],
        dev_rule=('dev evaluation at update 16, 20 or 24: pooled dev point loss > 2.0 x max(update-12 dev point '
                  '0.6335264888795332, CPU zero-return dev point 0.33730761623193123); the C-run rule relative to the '
                  'initialization (2.0 x 0.9585) is also evaluated and is weaker'),
        reference_choice=('update 12, not update 1: it is the state the continuation starts from and is bound in the '
                          'checkpoint; update 1 measured the seed-7 initialization (fit 1.259, pre-clip 152.6), so a '
                          'doubling from the u12 level would stay below 2.5 x u1. Within the C run, updates 2-12 stayed '
                          'within 1.00-1.19 x (fit) and 0.86-1.17 x (pre-clip) of the u12 values, far from 2.5 / 3.0'),
        latency=C.STOP_CRITERIA['runaway']['latency'] + '; update 13 measures the restored state itself',
        on_stop=C.STOP_CRITERIA['runaway']['on_stop']),
    not_stops=C.STOP_CRITERIA['not_stops'] + ['no improvement over update 12'],
    never=['retry, relaunch, extension, rate change, extra evaluation (no update-0 or update-12 re-evaluation), extra '
           'update, smaller batch, partial-update substitution, sampler restart, moment reset, validation/calibration/'
           'holdout access, checkpoint pruning or modification of the parent run'])


def evaluate_dev_resume(record, update_12_point, zero_point, criteria=STOP_CRITERIA):
    """(status, reason) of the resume-aware dev rule, else None (pure)."""
    threshold = criteria['runaway']['dev_point_ratio'] * max(update_12_point, zero_point)
    if record['update'] > PARENT_UPDATES and record['point'] > threshold:
        return 'stopped_runaway', 'dev point %.6g at update %d > %.6g (2 x max(update 12, zero-return))' % (
            record['point'], record['update'], threshold)
    return None


# ---------------------------------------------------------------- memory admission (measured; BLOCKED at launch)

CAP_BYTES = P.MAXIMUM_TOTAL_DEVICE_MIB * MIB
SPARE_BYTES = P.SPARE_MIB * MIB
C_RUN_PEAK_BYTES = 11107565568
PREFLIGHT_PEAK_BYTES = 10727981056


def admission_arithmetic(peak_bytes, *, cap_bytes=CAP_BYTES, spare_bytes=SPARE_BYTES):
    """Exact integer rule (no rounding, no waiver): admitted iff peak + spare <= cap."""
    required = peak_bytes + spare_bytes
    return dict(peak_bytes=peak_bytes, peak_mib=peak_bytes / MIB, spare_mib=spare_bytes / MIB,
                required_mib=required / MIB, cap_mib=cap_bytes / MIB, headroom_mib=(cap_bytes - peak_bytes) / MIB,
                margin_mib=(cap_bytes - required) / MIB, admitted=required <= cap_bytes)


MEMORY = dict(
    version='pair_c_resume_memory_admission_v1',
    verdict='BLOCKED',
    statement=('launch-time memory admission on the measured basis is BLOCKED: the C-run sampled whole-device peak '
               '11,107,565,568 B = 10,593.0 MiB + 512 MiB spare = 11,105.0 MiB > 11,100 MiB (5.0 MiB short; 507.0 MiB '
               'headroom does not qualify). No reduction below is credited without a measurement.'),
    enforced_rule=('scripts/pair_trainer.validate_preflight_evidence (reused unchanged by the C-run launcher): the '
                   'preflight arm-d sampled peak 10,727,981,056 B = 10,231.0 MiB + 512 MiB <= 11,100 MiB, a static check '
                   'before launch; the runtime enforcement is only the 11,100 MiB DeviceGuard cap. That basis passes '
                   '(10,743.0 MiB) but is superseded by the measured C-run peak of this very configuration (QA D1)'),
    preflight=admission_arithmetic(PREFLIGHT_PEAK_BYTES),
    rebased=admission_arithmetic(C_RUN_PEAK_BYTES),
    decomposition=dict(
        plateau=('whole-device total-minus-free during training and dev after update 1: 10,407-10,456 MiB (margin 132 '
                 'MiB to the 10,588 MiB admission limit; dev 4/8/12 sit on the plateau; only dev at update 0 before '
                 'training is lower: 9,692-9,713 MiB); torch peak allocated 9,323,415,040 B (8,891.5 MiB), peak '
                 'reserved 9,783,214,080 B (9,330.0 MiB); total-free-used constant 459-460 MiB (driver)'),
        peak=('an alternating 8-sample pattern over ~1.1 s at ~1,256-1,257 s after load, mid-accumulation of update 10 '
              '(samples 9888-9895: 10,437 / 10,551 / 10,437 / 10,551 / 10,437 / 10,555 / 10,437 / 10,593 MiB), up to +171 '
              'MiB over the 10,422 MiB level before and after it; nvidia used 10,134 MiB at the peak'),
        reading=('the excursion is NOT PyTorch caching-allocator growth (final reserved equals peak reserved, '
                 '9,783,214,080 B, the allocator quota was never reached, and the level returned to 10,422 MiB); it is non-allocator memory: in-process non-PyTorch allocations or '
                 'another process on this desktop GPU (395-428 MiB used with no compute process). Unproven which')),
    reductions=[
        dict(candidate='torch.cuda.empty_cache after dev evaluation or fingerprint', effect='not credited',
             reason='the plateau is set by training reserve and was unchanged across dev phases (10,407-10,456 MiB); '
                    'empty_cache only returns cached blocks the next update re-reserves; does not touch the transient'),
        dict(candidate='CPU-side snapshots (sampled_weights, instrumentation shadow snapshot, checkpoint state dicts)',
             effect='none on device', reason='host memory only (v2/v3 instrumentation is CPU-only by construction)'),
        dict(candidate='gradient dtype / accumulation buffers', effect='excluded',
             reason='native FP32 .grad accumulation is the reviewed optimizer semantics (changing it changes numerics)'),
        dict(candidate='dev prediction recorder', effect='negligible', reason='9 float64 [2,3] accumulators'),
        dict(candidate='PYTORCH_CUDA_ALLOC_CONF=expandable_segments (fragmentation slack 439 MiB = reserved - allocated)',
             effect='not credited', reason='allocator/environment change with unmeasured interaction with the load and '
                                            'the per-process quota; would need its own measurement and review')],
    in_window_proposal=dict(
        rule=('measured admission at boundaries: A0 after the strict reload and startup checks (before update 13), A1 '
              'after update 13 (before update 14), A2 after the dev-16 checkpoint, then at every later boundary except '
              'immediately before a pending dev evaluation (that update is evaluated and committed first): sampled '
              'whole-device total-minus-free peak since load + 512 MiB <= 11,100 MiB, else stopped_admission (committed '
              'checkpoints kept, uncommitted updates discarded); at window end a breach is recorded, not a stop'),
        consequence=('the C run itself would have stopped at the boundary after update 10 under this rule; a recurrence '
                     'of a similar excursion stops the continuation at its next boundary; with one excursion per 1,651 s '
                     'observed and a 132 MiB plateau margin, an early stopped_admission (possibly with nothing new '
                     'committed) is a realistic outcome'),
        nature=('a NEW measured admission policy, not a stricter version of the reviewed one: it admits a launch whose '
                'only measured basis fails, and enforces the spare retrospectively at boundaries only. Between boundaries '
                'the GPU can run with less than 512 MiB spare for up to one update (~91-114 s) or one dev evaluation plus '
                'its checkpoint (~135-170 s), guarded only by the 11,100 MiB cap; a breach at window end is recorded, not '
                'a stop. This launcher does not run the old static pair_trainer.validate_preflight_evidence check '
                '(superseded basis)'),
        status=('PROPOSAL: requires an explicit user decision on the memory mode because launch-time admission is '
                'BLOCKED; declining (mode blocked) means no launch; the 11,100 MiB hard guard is unchanged')))


class MemoryAdmission:
    """In-window measured admission over the sampler's accepted samples since `since` (main thread only)."""

    def __init__(self, samples, since, *, cap_bytes=CAP_BYTES, spare_bytes=SPARE_BYTES):
        self.samples, self.since, self.cap_bytes, self.spare_bytes = samples, float(since), cap_bytes, spare_bytes
        self.index, self.peak, self.peak_sample, self.breaches = 0, None, None, []

    def _scan(self):
        samples = self.samples()
        for sample in samples[self.index:]:
            if sample.get('received_monotonic', sample.get('monotonic', -math.inf)) < self.since:
                continue
            value = sample['total_bytes'] - sample['free_bytes']
            if self.peak is None or value > self.peak:
                self.peak = value
                self.peak_sample = {k: sample.get(k) for k in ('sequence', 'received_monotonic', 'used_bytes')}
        self.index = len(samples)

    def evaluate(self, label):
        self._scan()
        if self.peak is None:
            return dict(label=label, admitted=False, reason='no post-load sample')
        record = dict(label=label, **admission_arithmetic(self.peak, cap_bytes=self.cap_bytes,
                                                          spare_bytes=self.spare_bytes),
                      peak_sample=self.peak_sample)
        if not record['admitted']:
            self.breaches.append(record)
        return record


# ---------------------------------------------------------------- guard consumption (defensive) and release

GUARD = dict(
    version='pair_c_resume_guard_v1',
    evidence=('C-run telemetry (manifest 990be296...): 22 samples (sequences 711-732, received 7.34-10.18 s after load) '
              'were consumed together at 10.30 s; the largest drain gap of the run was 3.03 s (7.27 -> 10.30 s), max '
              'consumption lag 2.965 s; elsewhere lag <= 0.45 s (drain gaps <= 0.57 s). Total-minus-free dropped by 362 '
              'MiB (empty_cache frees) between the samples received at 10.18 and 10.31 s, just before tighten()\'s drain. '
              'The external worker kept publishing every ~0.135 s '
              'throughout (receive gaps <= 0.48 s), so the host and the telemetry directory were responsive'),
    location=('NOT the frozen-base fingerprint: run_experiment admission read the clock at load + 7.354 s '
              '(work deadline - seconds_left), so the 6.85 s fingerprint had ended by then (it ran ~0.4-7.27 s while '
              'the watchdog thread drained every ~0.1 s). The gap covers the admission commit() (manifest durable_json) '
              'and then pair_c_run.run_experiment -> release() = gc.collect(); torch.cuda.empty_cache(); tighten(), and '
              'ended at tighten()\'s guard.fresh drain (10.30 s)'),
    mechanism=('most likely: one GIL-holding call in release() (a full cyclic gc.collect holds the GIL for its whole '
               'traversal and finalization - demonstrated on CPU: a 5 ms polling thread is starved for the full '
               'collection; torch.cuda.empty_cache may also hold it). Excluded: lock contention on ProcessTelemetry.'
               '_lock (the main thread was not draining) and slow telemetry file I/O (the worker wrote the same '
               'directory on cadence). Which sub-step took ~3 s is unmeasured; the same release() stayed <= 0.47 s in '
               'v2, v3 and the trainer verification, so the duration is not deterministic'),
    channels=dict(sample_freshness='worker publishes every ~0.1 s plus query time (unaffected)',
                  consumption='DeviceGuard.check via ProcessTelemetry._drain (RLock, file reads) from the main thread '
                              'check() calls and the GuardedWatchdog thread (polls every 0.1 s)',
                  responsiveness='both in-process consumers need the GIL; neither can run during a GIL-holding call'),
    change=('ConsumptionLagGuard (DeviceGuard subclass): fail closed (MemoryLimit -> stopped_guard on the main thread, '
            'guard-failure.json + os._exit(125) on the watchdog thread, both unchanged paths) when any sample is consumed '
            'more than 3 s after receipt; guarded_release: guard check before and after each release sub-step '
            '(gc.collect, empty_cache, tighten) with per-step durations recorded'),
    label=('DEFENSIVE: detection after the stall plus localization, not prevention; no in-process mechanism can enforce '
           'the cap while the GIL is held (that would need an out-of-process guard, a systems change not proposed '
           'here). The C run (max lag 2.965 s) would not have tripped it; a recurrence above 3 s stops the window, '
           'possibly before update 13'),
    unchanged='3 s freshness, 11,100 MiB cap, 0.1 s watchdog polling, timeout/guard receipts and os._exit(124/125)')


class ConsumptionLagGuard(DeviceGuard):
    """DeviceGuard plus a fail-closed bound on consumption lag (consumer_observed - received <= max_age).

    The reviewed check() (cap, validity, receipt age of the newest sample) runs first and unchanged. Then every
    newly accepted sample's consumption lag is compared with the same 3 s bound: a lag above it means the cap was
    applied to that sample later than the freshness contract allows (the main thread and the watchdog thread were
    both unable to drain). The violation is sticky (re-raised on every later check).
    """

    def __init__(self, sampler, **kwargs):
        super().__init__(sampler, **kwargs)
        self._lag_lock = threading.Lock()
        self.lag_checked = 0
        self.max_consumption_lag = 0.
        self.max_consumption_sample = None
        self.unmeasured = 0

    def check(self):
        super().check()
        samples = self.sampler.samples
        with self._lag_lock:
            end = len(samples)
            for sample in samples[self.lag_checked:end]:
                observed = sample.get('consumer_observed_monotonic')
                received = sample.get('received_monotonic', sample.get('monotonic'))
                if not isinstance(observed, (int, float)) or not isinstance(received, (int, float)):
                    self.unmeasured += 1
                    continue
                lag = observed - received
                if lag > self.max_consumption_lag:
                    self.max_consumption_lag = lag
                    self.max_consumption_sample = dict(sequence=sample.get('sequence'), lag_seconds=lag)
                if not math.isfinite(lag) or lag > self.max_age:
                    raise MemoryLimit('guard consumption lag %.3f s exceeds the %.1f s freshness bound (telemetry '
                                      'consumed late; in-process consumers starved)' % (lag, self.max_age))
            self.lag_checked = end

    def summary(self, samples=None):
        result = super().summary(samples)
        result.update(consumption_lag=dict(max_seconds=self.max_consumption_lag, sample=self.max_consumption_sample,
                                           bound_seconds=self.max_age, unmeasured_samples=self.unmeasured,
                                           rule=GUARD['change']))
        return result


def guarded_release(steps, *, check, clock=time.monotonic, record=None):
    """Run release sub-steps [(name, callable)] with a guard check before and after each; durations recorded."""
    record = {} if record is None else record
    for name, step in steps:
        check()
        started = clock()
        step()
        record[name + '_seconds'] = clock() - started
    check()
    record['longest_step'] = max(((v, k) for k, v in record.items() if k.endswith('_seconds')), default=(None, None))[1]
    return record


# ---------------------------------------------------------------- window (unchanged caps; versioned name)

POSTLOAD_SECONDS = C.POSTLOAD_SECONDS        # 2,400 s: the reviewed WindowGuardedWatchdog is reused unchanged
OVERALL_SECONDS = C.OVERALL_SECONDS          # 3,000 s
WINDOW_NAME = 'pair_c_resume_window_v1'


def window_limits():
    return dict(C.window_limits(), window=WINDOW_NAME,
                rule=('pair_c_run caps and reserve structure unchanged (post-load 2,400 s with the reviewed '
                      'pair_c_run.WindowGuardedWatchdog, overall 3,000 s); pair_trainer.run_window admission; whole '
                      'continuation admitted before construction; no extension'))


def schedule(opened):
    result = C.schedule(opened)
    result['window'] = WINDOW_NAME
    return result


def validate_schedule(value):
    if not isinstance(value, dict) or value != schedule(value.get('opened_monotonic')):
        raise ValueError('launch schedule differs from the resume window')
    return value


def work_deadline(watchdog_deadline, child_deadline):
    return P.work_deadline(watchdog_deadline, child_deadline)


# Measured inputs (seconds) from the C run (manifest 990be296..., gpu.execution.json) unless labelled otherwise.
MEASURED = dict(
    pre_lock_and_host_overhead=dict(value=27.55, source='C run: execution wall 1,849.43 - post-load 1,650.96 - direct '
                                    'verification 81.60 - load 89.32'),
    weights_verification=dict(value=81.60, source='C run direct-I/O verification'),
    load=dict(value=89.32, source='C run buffered load'),
    frozen_fingerprint=dict(value=6.85, source='C run post-load fingerprint'),
    release_and_construction=dict(value=4.73, source='C run, derived from telemetry: fingerprint end 7.27 s -> '
                                  'first dev drain 12.0 s after load (includes the 3.03 s non-draining release)'),
    parent_inspection=dict(value=0.78 + 2., source='checkpoint file sha256 0.78 (C-run hash of a same-size file) + '
                           'mmap inspection 2.0 (UNMEASURED allowance)'),
    reload=dict(value=10.28, source='LABEL: trainer GPU strict reload of an A-rate update-1 checkpoint (same size class, '
                'includes frozen fingerprint and file sha256); the C-rate u12 reload is UNMEASURED'),
    best_pointer_hash=dict(value=0.78, source='begin_window re-hashes the parent best checkpoint (C-run file hash)'),
    startup_checks=dict(value=T.PREDICTION_CHECK_SECONDS, source='constant allowance (probe forward, CPU norms)'),
    update=dict(value=1097.55 / 12, source='C run: 12 complete updates 1,097.55 s (with v2/v3 instrumentation)'),
    development=dict(value=486.23 / 4, source='C run: 4 full-dev evaluations 486.23 s (120.2 / 119.9 / 121.1 / 125.1)'),
    checkpoint=dict(value=(12.26 + 12.67 + 12.33) / 3, source='C run: trained checkpoints u4/u8/u12 save + sha'),
    other=dict(value=2.33, source='C run post-load residual (commits, monitor) not in the items above'),
    destroy_cleanup=dict(value=T.DESTROY_SECONDS, source='trainer constant'))


def _m(key):
    return MEASURED[key]['value']


def sequence_estimate():
    """Post-load work after construction: inspection, reload, startup, 12 updates, 3 dev, 3 checkpoints, final check."""
    c = T.CONTINGENCY
    parts = dict(parent_inspection=c * _m('parent_inspection'), reload=c * _m('reload'),
                 best_pointer_hash=c * _m('best_pointer_hash'), startup_checks=_m('startup_checks'),
                 updates=ADDITIONAL_UPDATES * c * _m('update'),
                 development=len(NEW_DEVELOPMENT_UPDATES) * c * _m('development'),
                 checkpoints=len(NEW_DEVELOPMENT_UPDATES) * c * _m('checkpoint'),
                 final_frozen_fingerprint=c * _m('frozen_fingerprint'), other=_m('other'))
    return dict(parts=parts, total=sum(parts.values()),
                basis=('C-run measurements x %.2f contingency (reload: trainer A-rate measurement, labelled); estimate, '
                       'not a benchmark') % c)


def run_estimates():
    c = T.CONTINGENCY
    return dict(update_seconds=c * _m('update'), checkpoint_seconds=c * _m('checkpoint'),
                development_origin_seconds=c * _m('development') / C.ZERO_RETURN_DEV['origins'],
                basis='C-run measured x %.2f; run_window replaces them with in-window measurements' % c)


def runtime_table():
    raw = dict(pre_lock_and_host_overhead=_m('pre_lock_and_host_overhead'), weights_verification=_m('weights_verification'),
               load=_m('load'), frozen_fingerprint=_m('frozen_fingerprint'),
               release_and_construction=_m('release_and_construction'), parent_inspection=_m('parent_inspection'),
               reload=_m('reload'), best_pointer_hash=_m('best_pointer_hash'), startup_checks=_m('startup_checks'),
               updates=ADDITIONAL_UPDATES * _m('update'), development=len(NEW_DEVELOPMENT_UPDATES) * _m('development'),
               checkpoints=len(NEW_DEVELOPMENT_UPDATES) * _m('checkpoint'),
               final_frozen_fingerprint=_m('frozen_fingerprint'), other=_m('other'))
    postload_keys = ('frozen_fingerprint', 'release_and_construction', 'parent_inspection', 'reload', 'best_pointer_hash',
                     'startup_checks', 'updates', 'development', 'checkpoints', 'final_frozen_fingerprint', 'other')
    postload_raw = sum(raw[k] for k in postload_keys)
    postload_contingency = _m('frozen_fingerprint') + _m('release_and_construction') + sequence_estimate()['total']
    host = P.CHILD_EXIT_RESERVE + P.HOST_SHUTDOWN_RESERVE + P.HOST_RECEIPT_RESERVE
    preload = raw['pre_lock_and_host_overhead'] + raw['weights_verification'] + raw['load']
    return dict(raw=raw, postload_raw=postload_raw, postload_with_contingency=postload_contingency,
                postload_needed_before_watchdog=postload_contingency + P.FINALIZATION_RESERVE,
                postload_cap=POSTLOAD_SECONDS,
                postload_margin=POSTLOAD_SECONDS - postload_contingency - P.FINALIZATION_RESERVE,
                overall_expected=preload + postload_raw + P.FINALIZATION_RESERVE + host,
                overall_worst_within_caps=preload + POSTLOAD_SECONDS + host, overall_cap=OVERALL_SECONDS,
                overall_margin=OVERALL_SECONDS - preload - POSTLOAD_SECONDS - host, contingency=T.CONTINGENCY,
                measured_c_run=dict(postload=1650.96, overall=1849.93, updates=1097.55, development=486.23,
                                    checkpoints=46.00, verification=81.60, load=89.32),
                extrapolated=['reload (A-rate trainer measurement)', 'parent mmap inspection'])


def full_estimate():
    """Admission before the load: load x contingency + fingerprint + release/construction + sequence + finalization."""
    return (T.CONTINGENCY * _m('load') + _m('frozen_fingerprint') + _m('release_and_construction')
            + sequence_estimate()['total'] + P.FINALIZATION_RESERVE)


RETAINED_CHECKPOINTS_MAXIMUM = len(NEW_DEVELOPMENT_UPDATES) + 1    # dev boundaries + one possible unevaluated end commit
DISK_REQUIRED_BYTES = 2 * RETAINED_CHECKPOINTS_MAXIMUM * PARENT['checkpoint']['bytes']

INTEGRITY = dict(
    retained=C.INTEGRITY['retained'],
    parent=('parent evidence is read-only and bound by sha256 (pointer 9c63c406..., best 25dd8e41..., manifest '
            '990be296..., frozen plan a27a427e..., cleanup receipt 8b482927...); the resume checkpoint is bound to '
            'its recorded sha256 1aba59f1... (pointer, frozen plan and the reviewed load_resume byte check); the '
            'parent directory is a protected path and never an output'),
    frozen_fingerprint=('the post-load frozen-base fingerprint must equal the parent recorded 363820540a83... before '
                        'the reload (a consistency check across the two windows; load_set_checkpoint also compares '
                        'it with the checkpoint) and is rechecked at every checkpoint and at the end'),
    btc_eth_reuse=C.INTEGRITY['btc_eth_reuse'],
    not_attested=C.INTEGRITY['not_attested'],
    fingerprint=C.INTEGRITY['fingerprint'] + '; equality with the parent shows cross-window consistency only',
    oct_28_record='the 2026-10-28 re-verification record\'s own all_pass is false; it is reused only by stat identity '
                  'and recorded-hash comparison (no new hashing campaign)',
    keys='the provider key is read only by the reviewed host wrapper; the GPU child environment carries no secret-bearing name',
    host_risk=C.INTEGRITY['host_risk'], integrity_checks_changed=False)

CHECKPOINT_CONTRACT = dict(
    resume_source=('runs/pair-c-run/actual-run/latest.json (role latest) -> ckpt-u0012-e4.pt, sha256 1aba59f1...; '
                   'best.json of the parent is carried into the new output unchanged (begin_window)'),
    new=('ckpt-u0016-e5.pt, ckpt-u0020-e6.pt, ckpt-u0024-e7.pt after each dev evaluation (roles latest, plus best on '
         'strict improvement over the carried best u12 0.6335264888795332, earliest on ties); a window-end commit at '
         'a non-dev boundary only if the window stops early (labelled unevaluated)'),
    stored=C.CHECKPOINT_CONTRACT['stored'] + '; the lineage entry of this window carries OPTIMIZER_DESCRIPTION and '
                                              'the parent and rebinding record',
    tested=('CPU double: parent 12-update run, strict resume to 24, refusal of A-rate/foreign/partial/fresh/wrong-step '
            'states, wrong pointer/bytes/bindings, RNG/sampler/counter restoration, best continuation'),
    not_tested='GPU strict reload of the C-rate u12 checkpoint remains UNTESTED (CPU fixtures only)')

DISCLOSURES = dict(
    stale_text=OPTIMIZER_DESCRIPTION['stale_text']['handling'],
    selection=('best-selection continues across the lineage: best so far = u12 at 0.6335264888795332; a continued state '
               'becomes best only on strict improvement (ties keep the earliest); the initialization (u0 0.9585) and '
               'update 12 are reported separately from the continued states'),
    no_reevaluation='run_window evaluates dev only for pending boundaries; the restored progress has none, so u0/u12 '
                    'are never re-evaluated',
    claims=('12 further updates (6,144 of 48,173 fit origins in total, 12.8%) on one seed support no convergence, '
            'skill, calibration, rate-choice or twelve-asset claim; C-run u12 is above zero-return in every cell'))


# ---------------------------------------------------------------- config, schedule and frozen plan

def run_config(*, effective_batch=EFFECTIVE_BATCH, test_only=False):
    trainer = trainer_config(effective_batch=effective_batch, test_only=test_only)
    parent = C.run_config(effective_batch=effective_batch, test_only=test_only)
    return dict(
        schema=SCHEMA, kind=KIND, label=LABEL, arm=ARM, context=CONTEXT, adapter_rank=RANK,
        trainer_config=trainer, trainer_config_sha256=P.digest(trainer),
        parent=dict(run_config_sha256=P.digest(parent), trainer_config_sha256=P.digest(parent['trainer_config']),
                    record=None if test_only else copy.deepcopy(PARENT),
                    reference=None if test_only else _jsonable_reference(PARENT_REFERENCE),
                    binding_sources=list(PARENT_BINDING_SOURCES)),
        learning_rates=rates(), branch=BRANCH, optimizer_description=copy.deepcopy(OPTIMIZER_DESCRIPTION),
        expected_group_tensors=None if test_only else dict(EXPECTED_GROUP_TENSORS),
        rate_groups_expected=None if test_only else copy.deepcopy(C.EXPECTED_RATE_GROUPS),
        schedule=dict(parent_updates=PARENT_UPDATES, updates=UPDATES, additional_updates=ADDITIONAL_UPDATES,
                      development_updates=list(DEVELOPMENT_UPDATES), new_development_updates=list(NEW_DEVELOPMENT_UPDATES),
                      checkpoint_every_updates=CHECKPOINT_EVERY, effective_batch_sets=effective_batch,
                      microbatch_origins=T.MICROBATCH_ORIGINS,
                      sampler=('the SAVED pair_trainer.fit_order permutation (seed 7, epoch 0, without replacement) '
                               'continues at the restored cursor: update u consumes permutation[(u-1)B : uB], updates '
                               '13..24 = positions 3,072..6,144; never restarted')),
        stop_criteria=copy.deepcopy(STOP_CRITERIA), stop_criteria_sha256=P.digest(STOP_CRITERIA),
        memory=copy.deepcopy(MEMORY), guard=copy.deepcopy(GUARD), window=window_limits(),
        integrity=copy.deepcopy(INTEGRITY), checkpoint_contract=copy.deepcopy(CHECKPOINT_CONTRACT),
        disclosures=copy.deepcopy(DISCLOSURES), zero_return_expected=None if test_only else copy.deepcopy(C.ZERO_RETURN_DEV),
        task_ids=dict(code=CODE_TASK_ID, qa=QA_TASK_ID, gpu=GPU_TASK_ID), test_only=test_only)


def check_config(config):
    try:
        rebuilt = run_config(effective_batch=config['schedule']['effective_batch_sets'], test_only=config['test_only'])
    except (KeyError, TypeError) as error:
        raise ValueError('incomplete resume config') from error
    if P.digest(rebuilt) != P.digest(config):
        raise ValueError('resume config differs from its contract')
    T.check_config(config['trainer_config'])
    return config


def build_schedule(sets, config, parent_origins=None):
    """All 24 scheduled updates from the saved sampler; the first 12 must equal the parent's recorded origins."""
    trainer = config['trainer_config']
    if sets.products != P.PAIR or sets.registry_keys != P.PAIR_REGISTRY or sets.min_available_assets != 1:
        raise ValueError('resume requires the exact BTC/ETH pair registry')
    order = T.fit_order(sets, trainer)
    if UPDATES > T.max_updates(len(order), trainer['effective_batch_sets']):
        raise ValueError('budget exceeds one without-replacement epoch')
    updates = [T._expected_event_counts(sets, trainer, order, u) for u in range(1, UPDATES + 1)]
    if any(u['partial'] for u in updates):
        raise ValueError('every scheduled update must be a complete batch')
    hashes = [u['origins_sha256'] for u in updates]
    if parent_origins is not None and hashes[:PARENT_UPDATES] != list(parent_origins):
        raise ValueError('updates 1-12 differ from the parent recorded schedule')
    dev = sets.eligible_origins('dev')
    cells, _ = T.origin_cells(sets, 'dev', dev)
    probe = int(order[-1])
    return dict(fit_eligible_origins=int(len(order)), fit_order_sha256=P._array_sha(order), updates=updates[PARENT_UPDATES:],
                origins_sha256=hashes, continued_origins_sha256=hashes[PARENT_UPDATES:],
                start_position=PARENT_UPDATES * trainer['effective_batch_sets'],
                end_position=UPDATES * trainer['effective_batch_sets'],
                distinct_origins=int(len({int(t) for u in range(1, UPDATES + 1)
                                          for t in T.update_slice(order, trainer['effective_batch_sets'], u)})),
                fit_fraction=UPDATES * trainer['effective_batch_sets'] / len(order),
                parent_first_12_equal=parent_origins is not None,
                probe=dict(split='fit', origin=probe, rule='last origin of the saved permutation; consumed by no update'),
                dev=dict(origins=int(len(dev)), origins_sha256=P._array_sha(dev), valid_cells=int(cells.sum())),
                splits_untouched=['calibration', 'validation', 'final holdout (not addressable)'])


def frozen_plan(*, config, schedule_record, zero_return, sources, plan_document, binding_set, parent_evidence):
    check_config(config)
    C.check_zero_return(zero_return, config)
    if schedule_record['dev']['origins_sha256'] != zero_return['origins_sha256'] or \
            schedule_record['dev']['valid_cells'] != zero_return['valid_cells']:
        raise ValueError('zero-return comparator population differs from the dev schedule')
    return dict(
        schema=FROZEN_SCHEMA, kind=KIND, label=LABEL, binding_set=binding_set,
        task_ids=dict(code=CODE_TASK_ID, qa=QA_TASK_ID, gpu=GPU_TASK_ID),
        config_sha256=P.digest(config), trainer_config_sha256=config['trainer_config_sha256'],
        parent=config['parent'], parent_evidence=parent_evidence, learning_rates=config['learning_rates'],
        optimizer_description=config['optimizer_description'], schedule=schedule_record,
        schedule_sha256=P.digest(schedule_record), zero_return=zero_return,
        stop_criteria=copy.deepcopy(STOP_CRITERIA), stop_criteria_sha256=P.digest(STOP_CRITERIA),
        memory=copy.deepcopy(MEMORY), guard=copy.deepcopy(GUARD), window=window_limits(),
        estimates=dict(measured=copy.deepcopy(MEASURED), sequence=sequence_estimate(), table=runtime_table(),
                       full_estimate=full_estimate()),
        integrity=copy.deepcopy(INTEGRITY), checkpoint_contract=copy.deepcopy(CHECKPOINT_CONTRACT),
        disclosures=copy.deepcopy(DISCLOSURES), sources=dict(sources), plan_document=dict(plan_document),
        excluded=['no restart, re-initialization, moment reset, sampler restart or rate inference from text',
                  'no re-evaluation of update 0 or 12; no warm-up, rate change, architecture change or comparison arm',
                  'no calibration, validation or holdout access; no promotion; no pilot initialization'],
        preregistration='self-attested and hash-frozen before execution; NOT externally preregistered')


# ---------------------------------------------------------------- parent inspection, resume and rebinding

def _sha_bytes(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def rng_digests(rng):
    """Digests of a {torch, numpy, python, cuda} RNG record (the checkpoint's `rng` layout)."""
    state = rng['numpy']
    return dict(torch=_sha_bytes(rng['torch']),
                numpy=T._json_sha([state[0], np.asarray(state[1]).tolist(), int(state[2]), int(state[3]), float(state[4])]),
                python=T._json_sha(rng['python']),
                cuda=None if rng['cuda'] is None else [_sha_bytes(t) for t in rng['cuda']])


def live_rng_digests():
    import torch
    return rng_digests(dict(torch=torch.get_rng_state(), numpy=np.random.get_state(), python=random.getstate(),
                            cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None))


def _read_json(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ResumeIncompatible('parent record missing or symlinked: ' + str(path))
    return json.loads(path.read_text())


def check_parent_pointer(parent_output, expected):
    """Parent latest pointer: file bytes, role, checkpoint name/path/sha/size, progress, config and bindings digests."""
    parent_output = Path(parent_output)
    path = parent_output / 'latest.json'
    pointer = _read_json(path)
    if expected.get('pointer_sha256') is not None and P.sha256_file(path) != expected['pointer_sha256']:
        raise ResumeIncompatible('parent latest pointer bytes differ from the recorded sha256')
    checkpoint = Path(pointer.get('path', ''))
    if (pointer.get('schema') != T.POINTER_SCHEMA or pointer.get('role') != 'latest'
            or pointer.get('name') != expected['checkpoint_name'] or checkpoint.name != expected['checkpoint_name']
            or checkpoint.resolve().parent != parent_output.resolve()):
        raise ResumeIncompatible('parent pointer does not name the recorded checkpoint inside the parent output')
    for key in ('sha256', 'progress_sha256', 'bindings_sha256', 'config_sha256', 'updates', 'window_id', 'kind',
                'frozen_base_sha256'):
        if expected.get(key) is not None and pointer.get(key) != expected[key]:
            raise ResumeIncompatible('parent pointer %s differs from the recorded parent' % key)
    if pointer.get('pending_dev') is not False or pointer.get('promotion') is not False:
        raise ResumeIncompatible('parent pointer has a pending evaluation or a promotion flag')
    return pointer


def inspect_parent_checkpoint(path, *, expected, expected_group_tensors, effective_batch):
    """Memory-mapped read of the parent checkpoint BEFORE any model or optimizer mutation (sha256 bound)."""
    import torch
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ResumeIncompatible('parent checkpoint missing or symlinked')
    sha = P.sha256_file(path)
    if sha != expected['sha256'] or (expected.get('bytes') is not None and path.stat().st_size != expected['bytes']):
        raise ResumeIncompatible('parent checkpoint bytes differ from the recorded sha256/size')
    payload = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    try:
        progress = payload['progress']
        if P.digest(progress) != expected['progress_sha256']:
            raise ResumeIncompatible('parent checkpoint progress differs from the pointer')
        if expected.get('frozen_base_sha256') is not None and payload['frozen_base_sha256'] != expected['frozen_base_sha256']:
            raise ResumeIncompatible('parent checkpoint frozen-base fingerprint differs from the recorded value')
        optimizer = inspect_optimizer_state(payload['optimizer'], expected_updates=progress['updates'],
                                            expected_microsteps=progress['updates'] * effective_batch,
                                            expected_group_tensors=expected_group_tensors)
        if progress['updates'] != expected['updates'] or progress['pending_dev'] is not False:
            raise ResumeIncompatible('parent progress is not the committed update-12 dev boundary')
        record = dict(sha256=sha, bytes=path.stat().st_size, progress_sha256=P.digest(progress),
                      updates=progress['updates'], sampler=copy.deepcopy(progress['sampler']),
                      dev_updates=[e['update'] for e in progress['dev_events']], best=copy.deepcopy(progress['best']),
                      optimizer=optimizer, rng=rng_digests(payload['rng']),
                      frozen_base_sha256=payload['frozen_base_sha256'],
                      trainable_tensors=len(payload['trainables']), read='torch.load(mmap=True), sha256-bound')
    finally:
        del payload
    return record


def rebind(progress, parent_binding, binding, config):
    """Continuation progress: only config, sources, kind and label change; every other binding must be equal."""
    T.check_config(config)
    for key in T.BINDING_KEYS:
        if key not in REBOUND_BINDING_KEYS and P.digest(parent_binding[key]) != P.digest(binding[key]):
            raise ResumeIncompatible('continuation binding differs from the parent: ' + key)
    if binding['config'] == parent_binding['config']:
        raise ResumeIncompatible('continuation config must differ from the parent config')
    result = copy.deepcopy(progress)
    result.update(kind=config['kind'], label=config['label'], config_sha256=P.digest(config),
                  bindings=copy.deepcopy(binding), bindings_sha256=P.digest(binding),
                  pilot_progress=config['kind'] == T.PILOT_KIND)
    return result


def window_record(*, output, config, parent_record, authorization=None, frozen_content_sha256=None):
    limits = dict(resume_config_sha256=P.digest(config), learning_rates=config['learning_rates'],
                  optimizer_description=config['optimizer_description'], updates=UPDATES,
                  additional_updates=ADDITIONAL_UPDATES, development_updates=list(DEVELOPMENT_UPDATES),
                  window=window_limits(), stop_criteria_sha256=config['stop_criteria_sha256'],
                  frozen_plan_content_sha256=frozen_content_sha256, parent=copy.deepcopy(parent_record),
                  rebinding=dict(changed=list(REBOUND_BINDING_KEYS) + ['kind', 'label', 'config_sha256'],
                                 parent_trainer_config_sha256=config['parent']['trainer_config_sha256']),
                  trainer_config_optimizer_field='stale A preset text kept for binding compatibility; see '
                                                 'optimizer_description')
    return T.window_record(WINDOW_ID, output=output, authorization=authorization, limits=limits)


def restored_group_norms(optimizer):
    """Per rate-group L2 norm of the CPU masters, computed as the v2/v3 instrumentation does (chunked float64)."""
    families = {}
    for name, _, shadow in optimizer.pairs:
        f = D.family(name)
        families[f] = families.get(f, 0.) + D._sumsq(shadow)
    result = {}
    for group, names in optimizer.group_names.items():
        members = sorted({D.family(n) for n in names})
        result[group] = math.sqrt(sum(math.sqrt(families[f]) ** 2 for f in members))
    return result


NORM_TOLERANCE = 1e-9      # relative; the observed difference is always reported


def startup_checks(*, model, optimizer, progress, sets, config, schedule_record, expected_rng, expected_norms,
                   expected_group_tensors, device='cpu'):
    """Restored-state checks before update 13 (raise ResumeIncompatible on any failure)."""
    import torch
    trainer = config['trainer_config']
    eb = trainer['effective_batch_sets']
    checks = dict(optimizer_steps=T._optimizer_steps(optimizer),
                  masters_equal_model=T._masters_match(optimizer),
                  learning_rates={g['group_name']: g['lr'] for g in optimizer.param_groups},
                  group_tensors={g['group_name']: len(g['params']) for g in optimizer.param_groups},
                  microsteps=optimizer.timings['microsteps'],
                  rng=live_rng_digests(), sampler=copy.deepcopy(progress['sampler']),
                  counters_set_presentations=progress['counters']['set_presentations'],
                  pending_dev=progress['pending_dev'], dev_updates=[e['update'] for e in progress['dev_events']])
    failures = []
    if checks['optimizer_steps'] != [PARENT_UPDATES]:
        failures.append('AdamW steps %r' % checks['optimizer_steps'])
    if not checks['masters_equal_model']:
        failures.append('CPU masters differ from the model parameters')
    if checks['learning_rates'] != rates():
        failures.append('live learning rates differ from branch C')
    if expected_group_tensors is not None and checks['group_tensors'] != expected_group_tensors:
        failures.append('live rate-group tensors differ')
    if checks['microsteps'] != PARENT_UPDATES * eb:
        failures.append('microstep counter %r' % checks['microsteps'])
    if checks['rng'] != expected_rng:
        failures.append('restored RNG digests differ from the checkpoint RNG')
    if (checks['sampler']['position'] != PARENT_UPDATES * eb or checks['sampler']['order_sha256'] != schedule_record['fit_order_sha256']
            or checks['counters_set_presentations'] != PARENT_UPDATES * eb):
        failures.append('sampler cursor/permutation or presentation counters differ')
    if checks['pending_dev'] is not False or checks['dev_updates'] != list(C.DEVELOPMENT_UPDATES):
        failures.append('restored dev history differs (a pending evaluation would repeat a boundary)')
    order = T.fit_order(sets, trainer)
    nxt = T._expected_event_counts(sets, trainer, order, PARENT_UPDATES + 1)
    checks['next_update'] = dict(update=nxt['update'], origins_sha256=nxt['origins_sha256'],
                                 start_position=nxt['start_position'])
    if nxt['origins_sha256'] != schedule_record['continued_origins_sha256'][0] or nxt['start_position'] != PARENT_UPDATES * eb:
        failures.append('update 13 is not the next scheduled batch of the saved permutation')
    norms = restored_group_norms(optimizer)
    if expected_norms is not None:
        diffs = {g: abs(norms[g] - expected_norms[g]) / max(abs(expected_norms[g]), 1e-300) for g in expected_norms}
        checks['group_norms'] = dict(restored=norms, parent_recorded=dict(expected_norms), relative_difference=diffs,
                                     tolerance=NORM_TOLERANCE)
        if set(norms) != set(expected_norms) or any(d > NORM_TOLERANCE for d in diffs.values()):
            failures.append('restored group norms differ from the parent update-12 record')
    else:
        checks['group_norms'] = dict(restored=norms, parent_recorded=None)
    probe_origin = schedule_record['probe']['origin']
    inputs = P.arm_inputs(sets.batch('fit', [probe_origin]), trainer['context'], sets.registry_keys, device)
    mu, rho = T._predict(model, tuple(inputs[k] for k in ('features', 'asset_ids', 'input_available')))
    checks['probe'] = dict(origin=probe_origin, finite=bool(torch.isfinite(mu).all() and torch.isfinite(rho).all()),
                           mu=mu.double().reshape(-1).tolist(), rho=rho.double().reshape(-1).tolist(),
                           note='no parent probe was saved: finiteness and evidence only (no equality claim)')
    if not checks['probe']['finite']:
        failures.append('restored probe prediction is not finite')
    checks['passed'] = not failures
    checks['failures'] = failures
    if failures:
        raise ResumeIncompatible('startup check failed: ' + '; '.join(failures))
    return checks


def resume_parent(*, parent_output, output, model, optimizer, sets, parent_config, parent_binding, config, binding,
                  expected, frozen_fingerprint=None, window=None):
    """Strict resume from the parent's latest pointer, then the lineage transition and rebinding.

    1. pointer and memory-mapped checkpoint inspection (sha256, progress digest, optimizer groups/moments/steps)
       BEFORE any mutation; 2. the reviewed pair_trainer.load_resume under the PARENT config and bindings (bytes,
       metadata, preprocessing, frozen base, trainables, RNG, optimizer, progress, steps); 3. RNG digests equal the
       checkpoint's; 4. begin_window (lineage + carried best pointer); 5. rebind and validate under the continuation.
    """
    pointer = check_parent_pointer(parent_output, expected)
    if frozen_fingerprint is not None and expected.get('frozen_base_sha256') is not None \
            and frozen_fingerprint != expected['frozen_base_sha256']:
        raise ResumeIncompatible('post-load frozen-base fingerprint differs from the parent recorded value')
    inspection = inspect_parent_checkpoint(pointer['path'], expected=dict(expected, sha256=pointer['sha256'],
                                                                          progress_sha256=pointer['progress_sha256']),
                                           expected_group_tensors=optimizer.expected_group_tensors,
                                           effective_batch=parent_config['effective_batch_sets'])
    if optimizer.state or optimizer.timings['microsteps']:
        raise ResumeIncompatible('a fresh optimizer is required before the strict reload')
    progress, loaded = T.load_resume(Path(parent_output) / 'latest.json', model, optimizer, sets=sets,
                                     config=parent_config, binding=parent_binding, expected_frozen=frozen_fingerprint)
    rng = live_rng_digests()
    if rng != inspection['rng']:
        raise ResumeIncompatible('restored RNG differs from the checkpoint RNG')
    if P.digest(progress) != pointer['progress_sha256'] or loaded['sha256'] != pointer['sha256']:
        raise ResumeIncompatible('reloaded progress/bytes differ from the inspected pointer')
    if progress['pending_dev'] or [e['update'] for e in progress['dev_events']] != list(C.DEVELOPMENT_UPDATES):
        raise ResumeIncompatible('parent progress is not the completed update-12 dev boundary')
    parent_record = dict(output=str(parent_output), pointer_sha256=P.sha256_file(Path(parent_output) / 'latest.json'),
                         checkpoint=pointer['name'], checkpoint_sha256=pointer['sha256'],
                         progress_sha256=pointer['progress_sha256'], bindings_sha256=pointer['bindings_sha256'],
                         config_sha256=pointer['config_sha256'], window_id=pointer['window_id'],
                         frozen_base_sha256=pointer['frozen_base_sha256'])
    window = window if window is not None else window_record(output=output, config=config, parent_record=parent_record)
    T.begin_window(progress, window, parent_output=parent_output)
    rebound = rebind(progress, parent_binding, binding, config['trainer_config'])
    T.validate_progress(rebound, config['trainer_config'], binding, sets)
    T.check_step_count(optimizer, PARENT_UPDATES)
    parent_dev = [dict(update=e['update'], point=e['score'], point_by_asset_horizon=e['point_by_asset_horizon'],
                       valid_cells=e['valid_cells']) for e in progress['dev_events']]
    return rebound, dict(pointer=parent_record, inspection=inspection, optimizer_load=optimizer.load_record,
                         rng_restored=True, rebound_progress_sha256=P.digest(rebound), parent_dev_events=parent_dev,
                         carried_best=copy.deepcopy(rebound['best']), lineage=[w['window_id'] for w in rebound['lineage']])


# ---------------------------------------------------------------- stop monitor (resume-aware)

class ResumeStopMonitor(C.StopMonitor):
    """pair_c_run.StopMonitor with resume-aware references and the (authorized-only) memory admission rule."""

    def __init__(self, *, reference, memory=None, **kwargs):
        super().__init__(**kwargs)
        self.reference = dict(fit_point=reference['update_12']['fit_point'],
                              pre_clip_mean_shared=reference['update_12']['pre_clip_mean_shared'])
        self.init_point = reference['dev_points'][0]
        self.update_12_point = reference['dev_points'][PARENT_UPDATES]
        self.memory = memory
        self.report.setdefault('memory_admission', [])

    def admission(self, label):
        if self.memory is None:
            return None
        record = self.memory.evaluate(label)
        self.report['memory_admission'].append(record)
        if record['admitted']:
            return None
        return 'stopped_admission', 'memory admission %s: sampled peak %s MiB + 512 MiB > 11,100 MiB' % (
            label, None if record.get('peak_mib') is None else '%.1f' % record['peak_mib'])

    def __call__(self):
        super().__call__()          # records updates / dev evaluations, applies the runaway rules, persists
        if self.memory is None or self.progress.get('pending_dev'):
            return                  # a pending dev boundary is evaluated and committed before the memory rule acts
        phase = self.window.get('phase')
        stop = self.admission('boundary after update %d (%s)' % (self.progress['updates'], phase))
        if stop is None:
            return
        if phase == 'stopped':
            self.report['memory_spare_breached_at_window_end'] = True           # recorded, not a stop
            self._commit()
            return
        self.report['stop'] = dict(status=stop[0], reason=stop[1], committed_updates=self.window.get('durable_updates'),
                                   last_checkpoint=(self.window.get('checkpoints') or [{}])[-1].get('name'))
        self._commit()
        self.close()
        raise C.RunStop(*stop)

    def _update(self, event):
        if event['update'] <= PARENT_UPDATES:
            return 'stopped_integrity', 'in-window update %d is not a continuation update' % event['update']
        return super()._update(event)

    def _development(self, event):
        if event['update'] <= PARENT_UPDATES:
            self.close()
            return 'stopped_integrity', 'dev boundary %d re-evaluated in the continuation' % event['update']
        stop = super()._development(event)
        record = self.report['development'][-1]
        record['update_12'] = dict(point=self.update_12_point, model_minus_update_12=record['point'] - self.update_12_point,
                                   improved_over_update_12=record['point'] < self.update_12_point)
        return stop or evaluate_dev_resume(record, self.update_12_point, self.zero_return['point'], self.criteria)


# ---------------------------------------------------------------- the continuation (device-injected; CPU double in tests)

def run_continuation(*, sets, frozen, build_model, build_optimizer, release, output, parent_output, report, commit,
                     sources, parent_sources, expected=None, reference=None, device='cpu', check=_noop,
                     synchronize=_noop, clock=time.monotonic, deadline=math.inf, frozen_fingerprint=None,
                     memory_window=None, memory=None, authorization=None, estimates=None, full_verify_sha256=None,
                     criteria=STOP_CRITERIA, real_model_expectations=True):
    """Construct, strictly resume the parent u12 state, check it, then run_window to update 24 under the monitor.

    Returns the report with status `completed` or `stopped_*`; re-raises after recording `failed` otherwise.
    `expected` / `reference` default to the recorded parent (PARENT / PARENT_REFERENCE); the CPU double passes
    its own. `memory` (MemoryAdmission) is only passed under the authorized in-window rule.
    """
    config = check_config(frozen['config'])
    trainer = config['trainer_config']
    eb = trainer['effective_batch_sets']
    parent_trainer = parent_trainer_config(effective_batch=eb, test_only=config['test_only'])
    if P.digest(parent_trainer) != config['parent']['trainer_config_sha256']:
        raise ValueError('reviewed C-run trainer contract no longer produces the parent config')
    expected = expected if expected is not None else expected_from_parent(PARENT)
    reference = reference if reference is not None else PARENT_REFERENCE
    report.update(kind=KIND, label=LABEL, config_sha256=P.digest(config), trainer_config_sha256=P.digest(trainer),
                  stop_criteria_sha256=P.digest(criteria), learning_rates=config['learning_rates'], scratch_only=True,
                  promotion=False, pilot_progress=False, pilot_initialization=False, status='running', outcome=None,
                  parent_output=str(parent_output))
    model = optimizer = monitor = None
    try:
        estimate = sequence_estimate()
        left = deadline - clock()
        report['admission'] = dict(required_seconds=estimate['total'], seconds_left=T._finite(left),
                                   admitted=left >= estimate['total'], estimate=estimate,
                                   rule='start only if the complete continuation fits before the work deadline')
        commit()
        if not report['admission']['admitted']:
            raise C.RunStop('stopped_admission', 'complete continuation does not fit before the work deadline')
        report['release'] = release() or {}
        window_memory = memory_window() if memory_window is not None else None
        t = clock(); model = build_model(RANK); optimizer = build_optimizer(model)
        report['construction_seconds'] = clock() - t
        if not isinstance(optimizer, ResumeCRateAdamW):
            raise C.RunStop('stopped_integrity', 'the resume optimizer must be ResumeCRateAdamW')
        report['rate_groups'] = C.check_membership(optimizer, config['rate_groups_expected'] if real_model_expectations else None)
        parent_binding = T.bindings(sets, parent_trainer, model, sources=parent_sources, full_verify_sha256=full_verify_sha256)
        binding = T.bindings(sets, trainer, model, sources=sources, full_verify_sha256=full_verify_sha256)
        sched = frozen['schedule']
        if (binding['schedule']['fit_order_sha256'] != sched['fit_order_sha256']
                or binding['schedule']['dev_origins_sha256'] != frozen['zero_return']['origins_sha256']
                or binding['schedule']['dev_valid_cells'] != frozen['zero_return']['valid_cells']):
            raise C.RunStop('stopped_integrity', 'sampler or dev population differs from the frozen plan')
        commit()
        t = clock()
        window = window_record(output=output, config=config, parent_record=dict(expected),
                               authorization=authorization, frozen_content_sha256=frozen.get('content_sha256'))
        progress, record = resume_parent(parent_output=parent_output, output=output, model=model, optimizer=optimizer,
                                         sets=sets, parent_config=parent_trainer, parent_binding=parent_binding,
                                         config=config, binding=binding, expected=expected,
                                         frozen_fingerprint=frozen_fingerprint, window=window)
        synchronize(); record['seconds'] = clock() - t
        report['resume'] = record
        commit()
        t = clock()
        report['startup_checks'] = startup_checks(
            model=model, optimizer=optimizer, progress=progress, sets=sets, config=config, schedule_record=sched,
            expected_rng=record['inspection']['rng'],
            expected_norms=reference.get('parameter_norm_after_update_12'),
            expected_group_tensors=config['expected_group_tensors'] if real_model_expectations else None, device=device)
        report['startup_checks']['seconds'] = clock() - t
        window_report = report.setdefault('window', {})
        monitor = ResumeStopMonitor(reference=reference, memory=memory, report=report, window=window_report,
                                    progress=progress, optimizer=optimizer, model=model, products=sets.products,
                                    commit=commit, zero_return=frozen['zero_return'], criteria=criteria,
                                    schedule_hashes=sched['origins_sha256'])
        stop = monitor.admission('A0 before update 13') if memory is not None else None
        commit()
        if stop is not None:
            raise C.RunStop(*stop)
        T.run_window(model=model, optimizer=optimizer, sets=sets, config=trainer, binding=binding, progress=progress,
                     output=output, additional_update_limit=ADDITIONAL_UPDATES, device=device, check=check,
                     synchronize=synchronize, clock=clock, deadline=deadline,
                     estimates=estimates if estimates is not None else run_estimates(),
                     expected_frozen=frozen_fingerprint, commit=monitor, report=window_report)
        report['best_state'] = copy.deepcopy(progress['best'])
        if window_memory is not None:
            report['memory'] = window_memory()
        complete = (progress['updates'] == UPDATES
                    and [e['update'] for e in progress['dev_events']] == list(DEVELOPMENT_UPDATES)
                    and window_report.get('stop_reason') == 'schedule_complete')
        report['status'] = 'completed' if complete else 'stopped_admission'
        if not complete:
            report['stop'] = dict(status='stopped_admission', reason=str(window_report.get('stop_reason')),
                                  committed_updates=progress['updates'])
    except Exception as error:
        status = C.classify(error)
        report.update(status=status, error_type=type(error).__name__, error=str(error))
        if status != 'failed':
            report.setdefault('stop', dict(status=status, reason=str(error)))
    finally:
        if monitor is not None:
            monitor.close()
    summarize(report, output, reference)
    commit()
    if report['status'] == 'failed':
        raise RuntimeError('continuation failed: %s: %s' % (report.get('error_type'), report.get('error')))
    return report


def expected_from_parent(parent):
    """The pointer/checkpoint expectations of the recorded parent (constants; file bytes checked by the launcher)."""
    return dict(pointer_sha256=parent['pointer']['sha256'], checkpoint_name=parent['checkpoint']['name'],
                sha256=parent['checkpoint']['sha256'], bytes=parent['checkpoint']['bytes'],
                progress_sha256=parent['progress_sha256'], bindings_sha256=parent['bindings_sha256'],
                config_sha256=parent['trainer_config_sha256'], updates=parent['updates'], window_id=parent['window_id'],
                kind=parent['kind'], frozen_base_sha256=parent['frozen_base_sha256'])


def summarize(report, output, reference):
    """Initialization, update 12, continued dev states, zero-return, best and latest (separately; report only)."""
    resume = report.get('resume') or {}
    window = report.get('window') or {}
    continued = report.get('development') or []
    checkpoints = window.get('checkpoints') or []
    evaluated = {d['update'] for d in continued}
    parent_dev = resume.get('parent_dev_events') or []
    best = None
    for d in continued:
        if best is None or d['point'] < best['point']:
            best = d
    latest = checkpoints[-1] if checkpoints else None
    report['summary'] = dict(
        initialization=dict(update=0, point=reference['dev_points'][0], source='parent dev event (not re-evaluated)'),
        update_12=dict(update=PARENT_UPDATES, point=reference['dev_points'][PARENT_UPDATES],
                       source='parent dev event (not re-evaluated)'),
        parent_dev_by_asset_horizon=parent_dev,
        continued=[dict(update=d['update'], point=d['point'], point_by_asset_horizon=d['point_by_asset_horizon'],
                        minus_update_12=d.get('update_12', {}).get('model_minus_update_12'),
                        minus_initialization=d.get('model_minus_initialization'),
                        minus_zero_return=d['comparator']['model_minus_zero_return'],
                        minus_zero_return_by_asset_horizon=d['comparator']['model_minus_zero_return_by_asset_horizon'])
                   for d in continued],
        zero_return=dict(point=reference['zero_return_point'],
                         point_by_asset_horizon=C.ZERO_RETURN_DEV['point_by_asset_horizon']),
        best_continued_derived=None if best is None else dict(update=best['update'], point=best['point'],
                                                              note='report-only: lowest of 16/20/24; never a pointer'),
        selection_of_record=None if report.get('best_state') is None else dict(
            report['best_state'], carried_from_parent=report['best_state']['update'] <= PARENT_UPDATES,
            note=('best.json across the lineage: the carried u12 unless a continued state is strictly lower (earliest '
                  'on ties); the trainer selection, not a claim')),
        latest=None if latest is None else dict(name=latest['name'], sha256=latest['sha256'], updates=latest['updates'],
                                                evaluated=latest['updates'] in evaluated),
        checkpoints=[dict(name=c['name'], sha256=c['sha256'], bytes=c['bytes'], roles=c['roles'], updates=c['updates'],
                          label='evaluated' if c['updates'] in evaluated else 'unevaluated')
                     for c in checkpoints],
        committed_updates=window.get('durable_updates'), output=str(output),
        reading=('results, not stops: no improvement over u12, dev not below zero-return and non-monotone dev are valid '
                 'outcomes; no convergence, skill, calibration or rate-choice claim'))
