"""Fresh-start 12-update C-rate run of the reviewed BTC/ETH pair trainer (arm d_joint_qk_lora8); scratch only.

A narrow, versioned adaptation that reuses the reviewed code unchanged:
  loop        crypto_predictor/pair_trainer.run_window (admission, complete updates only, dev evaluation, atomic
              latest/best pointers, exclusive immutable checkpoints, failure marking), train_update,
              evaluate_development, zero_return_development, commit_checkpoint, load_resume, validate_progress
  rates       v3 branch C exactly: pair_diagnostic_v3.rates('C') = (ADAMW_PRESET x 0.1) x 0.1 per rate group,
              encoder 3e-06, mean 3e-06, variance 1.0000000000000002e-06 (asserted against EXPECTED_RATES)
  optimizer   CRateCheckpointAdamW: pair_diagnostic_v3.ChainedRateSetAdamW('C') (v2/v3 CPU instrumentation
              inherited unchanged) with strict save/reload re-enabled under C-rate validation; its metadata
              carries the C rates, so the production A-rate optimizer refuses these checkpoints and this one
              refuses A-rate or foreign optimizer state
  window      versioned caps (POSTLOAD_SECONDS 2,400 / OVERALL_SECONDS 3,000) with the reviewed reserve structure
              of pair_preflight.schedule and work_deadline, and a narrow GuardedWatchdog subclass
              (window_watchdog_class) that only replaces the 600 s post-load budget by the plan constant
  monitor     the run_window commit callback (StopMonitor): per-update CPU instrumentation and runaway /
              non-finite stops, dev prediction summaries, zero-return comparison on identical origins and masks

What changes vs the reviewed trainer: the learning rates (C instead of the A preset), the optimizer class that
carries them, the schedule constants (12 updates, dev at 0/4/8/12) and the window caps. Objective, detach paths,
precision, clipping, normalization, sampler, microbatch 1, effective batch 256, seed-7 initialization,
selection metric and checkpoint format are the trainer's. Nothing here is a forecasting result, pilot progress,
a pilot initialization or a promotion; the run never touches calibration, validation or the final holdout.
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np

from . import pair_diagnostic as D
from . import pair_diagnostic_v3 as V3
from . import pair_preflight as P
from . import pair_trainer as T
from .asset_set_optim import SetGPUAccumulatedCPUAdamW
from .highres_memory import ADAMW_PRESET, CPUAdamW, GPUAccumulatedCPUAdamW

SCHEMA = 'pair_c_run_config_v1'
FROZEN_SCHEMA = 'pair_c_run_frozen_plan_v1'
OPTIMIZER_SCHEMA = 'pair_c_run_c_rate_adamw_v1'
KIND = 'pair_c_run_scratch_c_rate_effective_batch_256'
LABEL = ('scratch research run: fresh seed-7 start, 12 complete 256-set updates of d_joint_qk_lora8 at v3 branch-C '
         'rates (encoder 3e-06, mean 3e-06, variance 1.0000000000000002e-06); never promoted, never a pilot '
         'initialization, not pilot progress')
ARM = 'd_joint_qk_lora8'
CONTEXT, RANK = T.ARMS[ARM]
BRANCH = 'C'
EXPECTED_RATES = {'encoder': 3e-06, 'mean': 3e-06, 'variance': 1.0000000000000002e-06}
UPDATES = 12
DEVELOPMENT_UPDATES = (0, 4, 8, 12)
CHECKPOINT_EVERY = 4
EFFECTIVE_BATCH = T.EFFECTIVE_BATCH
FIT_ELIGIBLE_ORIGINS = 48173
EXPECTED_FIRST_BATCHES = tuple(V3.EXPECTED_BATCH_SHA256)      # v3 (= v2 = trainer verification) update 1 and 2
WINDOW_ID = 'pair-c-run-window-1'
RUN_DIR = 'runs/pair-c-run'
OUTPUT_NAME = 'actual-run'
CODE_TASK_ID = 'pair-c-run-code-r2'
QA_TASK_ID = 'pair-c-run-qa-r2'
GPU_TASK_ID = 'pair-c-run-gpu'
WORKTREE = '.worktrees/pair-c-run'
PLAN_DOCUMENT = 'docs/PAIR_C_RUN_PLAN.md'
CORRECTIONS_DOCUMENT = 'docs/PAIR_RECORD_CORRECTIONS_2026-11-01.md'
RUN_SOURCES = ('crypto_predictor/pair_c_run.py', 'scripts/pair_c_run.py', 'tests/test_pair_c_run.py', PLAN_DOCUMENT,
               CORRECTIONS_DOCUMENT)
# Exact reviewed scope a PASS receipt and the frozen plan bind: these files plus every reused v3 source.
SOURCES = RUN_SOURCES + tuple(s for s in V3.SOURCES if s not in RUN_SOURCES)
CODE_FILES = tuple(s for s in RUN_SOURCES if not s.startswith('docs/'))
BINDING_SOURCES = tuple(s for s in SOURCES if not s.startswith('tests/'))
VARIANCE_FLOOR = T.OBJECTIVE['variance_floor']


def _noop(*_args, **_kwargs):
    return None


# ---------------------------------------------------------------- rates and optimizer

def rates():
    """The v3 branch-C rates from the authoritative chain (ADAMW_PRESET x 0.1 x 0.1), asserted."""
    if ADAMW_PRESET['learning_rates'] != V3.AUTHORITATIVE_A_RATES:
        raise RuntimeError('authoritative trainer rates changed; the C-run plan is void')
    result = V3.rates(BRANCH)
    if result != EXPECTED_RATES or result != V3.EXPECTED_RATES[BRANCH]:
        raise RuntimeError('branch-C rate arithmetic differs from the recorded values')
    return dict(result)


class CRateCheckpointAdamW(V3.ChainedRateSetAdamW):
    """v3 ChainedRateSetAdamW('C') with strict checkpoint save/reload under C-rate validation.

    Construction, groups, membership, decay, betas, eps, foreach, normalization, clipping, step and the v2/v3
    CPU instrumentation are inherited unchanged. Only three things differ from the v3 class: state_dict and
    load_state_dict use the production CPUAdamW/GPUAccumulatedCPUAdamW paths instead of refusing; the native
    validation also accepts saved groups (parameter order must equal this optimizer's) while requiring the C
    rate of every group; and metadata() states the C rates. Because load_set_checkpoint requires the saved
    memory_backend to equal optimizer.metadata(), the production A-rate optimizer refuses these checkpoints and
    this optimizer refuses A-rate (or any other) optimizer state.
    """

    def __init__(self, model, *, instrument=True):
        super().__init__(model, branch=BRANCH, instrument=instrument)
        if self.rates != rates():
            raise RuntimeError('C-run optimizer must carry the branch-C rates')

    def metadata(self):
        result = SetGPUAccumulatedCPUAdamW.metadata(self)       # skip the v2/v3 'never checkpointed' marker
        result.update(pair_c_run_optimizer=OPTIMIZER_SCHEMA, rate_branch=BRANCH, multipliers_of_A=[.1, .1],
                      learning_rates=dict(self.rates),
                      preset_note=('the inherited "preset" field is the unchanged ADAMW_PRESET record (A rates); the '
                                   'native groups run at learning_rates (branch C)'),
                      checkpoint='pair C-run scratch checkpoints only; never a production or pilot resume source')
        return result

    def _validate_native(self, groups, saved=False):
        expected = self.optimizer.state_dict()['param_groups'] if saved else None
        if len(groups) != 3:
            raise ValueError('C-rate AdamW group count differs')
        for i, (family_, names) in enumerate(self.group_names.items()):
            g = groups[i]
            if (g.get('group_name'), g.get('lr'), g.get('weight_decay'), tuple(g.get('betas', ())), g.get('eps'),
                    g.get('foreach')) != (family_, self.rates[family_], .0001, (.9, .999), 1e-8, False):
                raise ValueError('C-rate AdamW group/rate/preset differs (A-rate or foreign optimizer state refused)')
            for key in ('amsgrad', 'maximize', 'capturable', 'differentiable', 'fused'):
                if g.get(key) not in (False, None):
                    raise ValueError('AdamW execution option changed')
            if saved:
                if g['params'] != expected[i]['params']:
                    raise ValueError('C-rate AdamW parameter order differs')
            else:
                wanted = [s for n, _, s in self.pairs if n in names]
                if len(g['params']) != len(wanted) or any(a is not b for a, b in zip(g['params'], wanted)):
                    raise ValueError('C-rate AdamW parameter membership differs')

    def state_dict(self):
        return GPUAccumulatedCPUAdamW.state_dict(self)

    def load_state_dict(self, state):
        return CPUAdamW.load_state_dict(self, state)


# Real-model rate-group membership as recorded by the executed v3 run (manifest 3417f555..., branch C update 1
# instrumentation families and reset param_groups). [tensors, elements] per family.
EXPECTED_RATE_GROUPS = dict(
    encoder=dict(tensors=173, elements=105974784,
                 families=dict(encoder=[10, 100629504], identity=[1, 10240], token_norm=[2, 10240],
                               Q_A=[40, 1638400], Q_B=[40, 1638400], K_A=[40, 1638400], K_B=[40, 409600])),
    mean=dict(tensors=2, elements=15363, families=dict(mean=[2, 15363])),
    variance=dict(tensors=2, elements=15363, families=dict(variance=[2, 15363])))
GROUP_RULE = dict(encoder=('encoder.', 'asset_embedding.', 'token_norm.', 'attention.adapters.'),
                  mean=('head.mean_head.',), variance=('head.variance_head.',))


class MembershipConflict(RuntimeError):
    """A trainable parameter is in a different rate group than the plan states."""


def rate_group_membership(optimizer):
    """Every rate group with its rate, tensor/element counts and families, read from the optimizer itself."""
    shapes = {name: tuple(shadow.shape) for name, _, shadow in optimizer.pairs}
    lrs = {g['group_name']: g['lr'] for g in optimizer.param_groups}
    record = {}
    for group, names in optimizer.group_names.items():
        families = {}
        for name in names:
            f = D.family(name)
            entry = families.setdefault(f, [0, 0])
            entry[0] += 1; entry[1] += int(np.prod(shapes[name]))
        record[group] = dict(learning_rate=lrs[group], tensors=len(names), elements=sum(v[1] for v in families.values()),
                             families=families, names_sha256=T._json_sha(list(names)),
                             prefixes=sorted({n.split('.')[0] for n in names}))
    return record


def check_membership(optimizer, expected=EXPECTED_RATE_GROUPS):
    """Rule check (identity/token norm/LoRA in the encoder group) on names; count check against the record."""
    conflicts = []
    for group, names in optimizer.group_names.items():
        for name in names:
            owner = [g for g, prefixes in GROUP_RULE.items() if name.startswith(prefixes)]
            if owner != [group]:
                conflicts.append('%s in group %s, plan states %s' % (name, group, owner))
    record = rate_group_membership(optimizer)
    if {g: r['learning_rate'] for g, r in record.items()} != rates():
        conflicts.append('group learning rates differ from branch C')
    if expected is not None:
        actual = {g: dict(tensors=r['tensors'], elements=r['elements'], families=r['families']) for g, r in record.items()}
        if actual != expected:
            conflicts.append('rate-group counts differ from the recorded real-model membership: %r' % actual)
    if conflicts:
        raise MembershipConflict('; '.join(conflicts))
    return record


OPTIMIZER = dict(
    backend=('CRateCheckpointAdamW = pair_diagnostic_v3.ChainedRateSetAdamW(branch C) over the production '
             'SetGPUAccumulatedCPUAdamW; strict save/reload enabled under C-rate validation'),
    type='torch.optim.AdamW (plain, decoupled decay), FP32 CPU masters and moments, native .grad accumulation',
    learning_rates='rates() = branch C', weight_decay=ADAMW_PRESET['weight_decay'], betas=list(ADAMW_PRESET['betas']),
    eps=ADAMW_PRESET['eps'], foreach=False, clipping=dict(mean_shared=1., variance=1.),
    scheduler=None, warmup=None, update_cap=None, scaler=None,
    decay_note=V3.rate_arithmetic()['decay_note'])


# ---------------------------------------------------------------- recorded v3 baselines (stop thresholds)

V3_MANIFEST = ('runs/pair-diagnostic-v3/actual-diagnostic/manifest.json',
               '3417f5556680b07e4dffac04f5b981e56452a0eef159f773019a2e1573d15d0f')
V3_BASELINES = dict(
    initial_trainables_sha256='9a67e69445539d2511a8544ceba60f94a0b3af45f9c9da6ea44c9133c2819f5e',
    frozen_base_sha256='363820540a83111857dcc371f290865d2d8664d88974495a6f160dde26b6b64b',
    monitor_initial=dict(point=1.1428562287417119, uncertainty=1.1428562287417119),
    update_1_initial_state=dict(fit_objective=dict(total=2.5173617862359507, point=1.2586808931179754,
                                                   uncertainty=1.2586808931179754),
                                clip_norms=dict(mean_shared=152.63534545898438, variance=17.720964431762695),
                                origins_sha256=EXPECTED_FIRST_BATCHES[0], valid_cells=1532),
    B=dict(subset_point=[1.0554946803754464, 6.021365600979398, 5.384517719531385, 0.8130141924892706],
           monitor_point_after=[5.295316712231678, 1.578750076790412],
           fit_objective_point_update_2=5.634850706514532,
           clip_norms_update_2=dict(mean_shared=515.7535400390625, variance=115.98809051513672)),
    C=dict(subset_point=[1.0554946803754464, 0.4430005638457943, 1.1315281075340093, 0.4562024944129916],
           monitor_point_after=[1.1508598292198515, 1.1085222890608675],
           fit_objective_point_update_2=1.0862438743409175,
           clip_norms_update_2=dict(mean_shared=122.14585876464844, variance=11.047624588012695),
           update_seconds=[87.37036988598993, 87.17619374900823]),
    subset_point_order='[update-1 before, update-1 after, update-2 before, update-2 after] (eval mode, 32 origins)')


def baselines_from_manifest(manifest):
    """The V3_BASELINES fields as read from the v3 manifest (read-only equality check in the dry-run)."""
    b, c = manifest['branches']['B'], manifest['branches']['C']
    u = lambda branch, i: branch['updates'][i]
    subset = lambda br: [u(br, 0)['subset_before']['point'], u(br, 0)['subset_after']['point'],
                         u(br, 1)['subset_before']['point'], u(br, 1)['subset_after']['point']]
    first = u(c, 0)['trainer']
    return dict(
        initial_trainables_sha256=c['reset']['initial_trainables_sha256'],
        frozen_base_sha256=manifest['frozen_base']['before'],
        monitor_initial=dict(point=c['monitor_initial']['point'], uncertainty=c['monitor_initial']['uncertainty']),
        update_1_initial_state=dict(fit_objective=first['fit_objective'], clip_norms=first['clip_norms'],
                                    origins_sha256=u(c, 0)['origins_sha256'], valid_cells=first['valid_cells']),
        B=dict(subset_point=subset(b), monitor_point_after=[u(b, i)['monitor_after']['point'] for i in (0, 1)],
               fit_objective_point_update_2=u(b, 1)['trainer']['fit_objective']['point'],
               clip_norms_update_2=u(b, 1)['trainer']['clip_norms']),
        C=dict(subset_point=subset(c), monitor_point_after=[u(c, i)['monitor_after']['point'] for i in (0, 1)],
               fit_objective_point_update_2=u(c, 1)['trainer']['fit_objective']['point'],
               clip_norms_update_2=u(c, 1)['trainer']['clip_norms'],
               update_seconds=[u(c, i)['trainer']['timings']['complete_update_wall_seconds'] for i in (0, 1)]),
        subset_point_order=V3_BASELINES['subset_point_order'])


# CPU zero-return comparator on DEV (deterministic; measured 2026-11-01 on the approved stores, recomputed and
# compared by the dry-run and the launcher). No calibration, validation or holdout data is read.
ZERO_RETURN_DEV = dict(
    origins=2205, origins_sha256='eb0227e5942c9ead2fc03a030919a7910f8c9e43bda1f0481d8fcdb01a0066aa',
    valid_cells=12858, point=0.33730761623193123,
    valid_cells_by_asset_horizon={'BTC-USD': [2205, 2184, 2040], 'ETH-USD': [2205, 2184, 2040]},
    point_by_asset_horizon={'BTC-USD': [0.3438618581471361, 0.3374395174394353, 0.3186333999893375],
                            'ETH-USD': [0.33279974583025057, 0.35144715562242357, 0.33849110921308173]})
ZERO_RETURN_KEYS = ('origins', 'origins_sha256', 'valid_cells', 'point', 'valid_cells_by_asset_horizon',
                    'point_by_asset_horizon')


def zero_return_record(sets):
    result = T.zero_return_development(sets, sets.eligible_origins('dev'))
    return {k: result[k] for k in ZERO_RETURN_KEYS}


# ---------------------------------------------------------------- stop criteria (fixed before execution)

STOP_CRITERIA = dict(
    version='pair_c_run_stop_v1',
    status=('experiment-specific heuristics fixed by the producing session before execution and frozen by content '
            'hash; not statistical tests; the v3 values they are calibrated on were known when they were written'),
    hard=[
        'non-finite fit objective, accumulated/transferred gradient, CPU master or update, clip norm, dev forecast, '
        'dev uncertainty diagnostic or dev prediction summary -> stopped_nonfinite (includes the fit-forward loss '
        'check "valid predictions and targets must be finite"); non-finite AVAILABLE INPUT FEATURES ("available '
        'features must be finite") are a data defect, not a predefined stop: status failed (terminal)',
        'whole-device use above 11,100 MiB or telemetry older than 3 s (DeviceGuard via check, or the watchdog thread) '
        '-> stopped_guard',
        'post-load cap or overall child deadline reached inside work (check) -> stopped_deadline; watchdog hard exit '
        '-> stopped_watchdog_timeout (host reading rule)',
        'host SIGTERM at terminate_at -> stopped_host_sigterm',
        'admission refusal (whole schedule before training, any update/evaluation that cannot complete with its '
        'checkpoint before the work deadline, unaffordable accumulation) -> stopped_admission',
        'failed integrity, binding or frozen-fingerprint check, scheduled-origin mismatch or rate-group membership '
        'conflict -> stopped_integrity',
        'runaway (rules below) -> stopped_runaway'],
    runaway=dict(
        fit_point_ratio=2.5,
        fit_rule=('update u >= 2: training-mode fit objective POINT of update u (the accumulation forward at the '
                  'pre-update state after u-1 steps, on its own scheduled batch) > 2.5 x the update-1 value of this '
                  'run (state = initialization; v3 recorded 1.2586808931179754 on the same batch)'),
        pre_clip_ratio=3.0,
        pre_clip_rule=('update u >= 2: mean_shared pre-clip gradient norm > 3.0 x the update-1 value of this run '
                       '(v3 recorded 152.63534545898438)'),
        dev_point_ratio=2.0,
        dev_rule=('dev evaluation at update 4, 8 or 12: pooled dev point loss > 2.0 x max(pooled dev point at update 0 '
                  'of this run, CPU zero-return dev point 0.33730761623193123)'),
        calibration=('against the recorded v3 values: B update 2 fit point 5.635 = 4.48x and pre-clip 515.75 = 3.38x '
                     'would stop; C update 2 fit point 1.086 = 0.86x and pre-clip 122.15 = 0.80x would not; B update-1 '
                     'fit-monitor ratio 4.63x exceeds 2.0, C 1.007 does not (the fit monitor is not the dev split; '
                     'the dev rule is calibrated by analogy only)'),
        latency=('the fit/gradient rules see the state after u-1 steps, so a damaging step u-1 is detected after '
                 'update u completes (<= 1 further update); dev rules act at dev boundaries'),
        on_stop=('the window ends through the run_window commit callback; the last committed checkpoint (a dev '
                 'boundary, or the dev boundary just evaluated for a dev-rule stop) and the manifest/progress are '
                 'preserved; the runaway in-memory state after a fit/gradient-rule stop is not saved')),
    not_stops=['dev point loss not below zero-return', 'no improvement over the initialization',
               'non-monotone dev point loss', 'any per asset x horizon cell worse than zero-return',
               'uncertainty diagnostics (NLL, variance, floor hits) moving in any direction'],
    never=['retry, relaunch, extension, rate change, extra evaluation, extra update, smaller batch, partial-update '
           'substitution, validation/calibration/holdout access, checkpoint pruning during the window'])

STOP_STATUSES = ('stopped_admission', 'stopped_deadline', 'stopped_guard', 'stopped_host_sigterm',
                 'stopped_integrity', 'stopped_nonfinite', 'stopped_runaway')
FINAL_STATUSES = ('completed',) + STOP_STATUSES


class RunStop(RuntimeError):
    """A predefined stop: the window ends, committed state and records are preserved."""

    def __init__(self, status, reason):
        if status not in STOP_STATUSES:
            raise ValueError('unknown stop status ' + str(status))
        super().__init__('%s: %s' % (status, reason))
        self.status, self.reason = status, reason


def classify(error):
    """Final status of an exception escaping the window (stopped_* keeps the run record; failed is terminal)."""
    if isinstance(error, RunStop):
        return error.status
    name, text = type(error).__name__, str(error)
    if name == 'MemoryLimit':
        return 'stopped_guard'
    if name == 'HostTermination':
        return 'stopped_host_sigterm'
    if isinstance(error, TimeoutError):
        return 'stopped_deadline'
    if isinstance(error, P.InsufficientBudget):
        return 'stopped_admission'
    if 'nonfinite' in text or (isinstance(error, ValueError) and text == 'valid predictions and targets must be finite'):
        return 'stopped_nonfinite'          # model output/objective; 'available features must be finite' stays failed
    if 'frozen base' in text or 'frozen backbone' in text or isinstance(error, (MembershipConflict, T.ResumeMismatch)):
        return 'stopped_integrity'
    return 'failed'


def _finite(*values):
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)


def evaluate_update(record, reference, criteria=STOP_CRITERIA, expected_origins_sha256=None):
    """(status, reason) of the first triggered stop for one committed update record, else None (pure)."""
    fit = record['fit_objective']
    clip = record['clip']
    groups = record['rate_groups']
    if not (_finite(*fit.values()) and _finite(*(c['pre_clip_norm'] for c in clip.values()))
            and record['finiteness']['all_finite'] and all(g['finite'] for g in groups.values())):
        return 'stopped_nonfinite', 'update %d: non-finite objective, clip norm, gradient or master' % record['update']
    if expected_origins_sha256 is not None and record['origins_sha256'] != expected_origins_sha256:
        return 'stopped_integrity', 'update %d consumed origins other than the frozen schedule' % record['update']
    rules = criteria['runaway']
    if record['update'] >= 2 and reference:
        ratio = fit['point'] / reference['fit_point']
        if ratio > rules['fit_point_ratio']:
            return 'stopped_runaway', 'update %d fit point %.6g = %.3fx update 1' % (record['update'], fit['point'], ratio)
        ratio = clip['mean_shared']['pre_clip_norm'] / reference['pre_clip_mean_shared']
        if ratio > rules['pre_clip_ratio']:
            return 'stopped_runaway', 'update %d mean_shared pre-clip norm = %.3fx update 1' % (record['update'], ratio)
    return None


def evaluate_dev(record, init_point, zero_point, criteria=STOP_CRITERIA):
    """(status, reason) for one dev record, else None (pure)."""
    summary = record['prediction_summary']
    diag = record['uncertainty_diagnostics']
    if not (_finite(record['point']) and summary['finite'] and _finite(diag['gaussian_nll_mean'])):
        return 'stopped_nonfinite', 'dev at update %d: non-finite point, NLL or prediction' % record['update']
    if not record['comparator']['identical_population']:
        return 'stopped_integrity', 'dev at update %d: population differs from the zero-return comparator' % record['update']
    if record['update'] > 0 and init_point is not None:
        threshold = criteria['runaway']['dev_point_ratio'] * max(init_point, zero_point)
        if record['point'] > threshold:
            return 'stopped_runaway', 'dev point %.6g at update %d > %.6g' % (record['point'], record['update'], threshold)
    return None


# ---------------------------------------------------------------- dev prediction summaries (forward hook)

class DevPredictionRecorder:
    """Streaming per asset x horizon min/mean/max of predicted means and variances during a dev evaluation.

    A forward hook on the model reads (mu, rho) and the asset ids / availability of each origin; only small
    float64 accumulators on the model's device are kept (no prediction is retained). Cells are every AVAILABLE
    asset token x horizon (label validity is not visible to the hook; the valid-cell floor fraction and NLL are
    the trainer's own uncertainty diagnostics). Attached only during development evaluation.
    """

    def __init__(self, products, floor=VARIANCE_FLOOR):
        self.products, self.floor, self.acc, self.handle, self.calls = tuple(products), floor, None, None, 0

    def attach(self, model):
        if self.handle is not None:
            raise RuntimeError('recorder already attached')
        self.handle = model.register_forward_hook(self._hook)
        return self

    def detach(self):
        if self.handle is not None:
            self.handle.remove(); self.handle = None

    def _hook(self, module, args, output):
        import torch
        from .mean_variance import variance_from_rho
        mu, rho = output
        asset_ids, available = args[1], args[2]
        with torch.no_grad():
            mu = mu.detach().double(); var = variance_from_rho(rho.detach(), self.floor).double()
            n, h = len(self.products), mu.shape[-1]
            if self.acc is None:
                z = lambda fill=0.: torch.full((n, h), fill, dtype=torch.float64, device=mu.device)
                self.acc = dict(count=z(), mu_sum=z(), mu_min=z(math.inf), mu_max=z(-math.inf), var_sum=z(),
                                var_min=z(math.inf), var_max=z(-math.inf), floor_hits=z(), nonfinite=z())
            a = self.acc
            for j in range(n):
                cell = ((asset_ids == j) & available)[..., None].expand_as(mu)
                bad = (~torch.isfinite(mu) | ~torch.isfinite(var)) & cell
                ok = cell & ~bad
                a['count'][j] += ok.sum(dim=(0, 1)).double(); a['nonfinite'][j] += bad.sum(dim=(0, 1)).double()
                a['mu_sum'][j] += torch.where(ok, mu, 0.).sum(dim=(0, 1))
                a['var_sum'][j] += torch.where(ok, var, 0.).sum(dim=(0, 1))
                a['mu_min'][j] = torch.minimum(a['mu_min'][j], torch.where(ok, mu, math.inf).amin(dim=(0, 1)))
                a['mu_max'][j] = torch.maximum(a['mu_max'][j], torch.where(ok, mu, -math.inf).amax(dim=(0, 1)))
                a['var_min'][j] = torch.minimum(a['var_min'][j], torch.where(ok, var, math.inf).amin(dim=(0, 1)))
                a['var_max'][j] = torch.maximum(a['var_max'][j], torch.where(ok, var, -math.inf).amax(dim=(0, 1)))
                a['floor_hits'][j] += ((var <= self.floor * (1 + 1e-3)) & ok).sum(dim=(0, 1)).double()
        self.calls += 1

    def summary(self):
        if self.acc is None:
            raise RuntimeError('no dev forward was recorded')
        a = {k: v.cpu().numpy() for k, v in self.acc.items()}
        count = a['count']
        per = lambda values: {p: [None if count[j, k] == 0 else float(values[j, k]) for k in range(count.shape[1])]
                              for j, p in enumerate(self.products)}
        safe = np.where(count > 0, count, 1.)
        total = float(count.sum())
        finite = bool(a['nonfinite'].sum() == 0 and total > 0)
        return dict(
            forwards=self.calls, cells=int(total), nonfinite_cells=int(a['nonfinite'].sum()), finite=finite,
            predicted_mean=dict(min=per(a['mu_min']), mean=per(a['mu_sum'] / safe), max=per(a['mu_max']),
                                pooled=dict(min=float(a['mu_min'].min()), max=float(a['mu_max'].max()),
                                            mean=float(a['mu_sum'].sum() / max(total, 1.)))),
            predicted_variance=dict(min=per(a['var_min']), mean=per(a['var_sum'] / safe), max=per(a['var_max']),
                                    pooled=dict(min=float(a['var_min'].min()), max=float(a['var_max'].max()),
                                                mean=float(a['var_sum'].sum() / max(total, 1.)))),
            floor_hit_fraction=dict(by_asset_horizon=per(a['floor_hits'] / safe),
                                    pooled=float(a['floor_hits'].sum() / max(total, 1.))),
            cells_rule='every available asset token x horizon of the dev origins (labels not consulted)',
            variance='softplus(rho) + floor (the objective variance); floor hit = variance <= floor x (1 + 1e-3)')


# ---------------------------------------------------------------- the commit-callback monitor

class StopMonitor:
    """run_window commit callback: records updates and dev evaluations, applies the stop rules, then persists.

    run_window calls commit() before each development evaluation, before each update, after each checkpoint
    and at window end. The monitor (1) turns each newly appended update event into an update record with the
    optimizer's CPU instrumentation (rate groups, pre-clip norms, clipped flags, update magnitudes, finiteness)
    and checks the stop rules; (2) attaches the prediction recorder right before a pending dev evaluation and,
    once its event is appended (after the dev-boundary checkpoint), builds the dev record and checks it;
    (3) persists the manifest; (4) raises RunStop if a rule fired, which ends the window.
    """

    def __init__(self, *, report, window, progress, optimizer, model, products, commit, zero_return, criteria,
                 schedule_hashes=None):
        self.report, self.window, self.progress = report, window, progress
        self.optimizer, self.model, self.products, self._commit = optimizer, model, tuple(products), commit
        self.zero_return, self.criteria, self.schedule_hashes = zero_return, criteria, schedule_hashes
        self.recorder = None
        self.reference = None
        self.init_point = None
        report.setdefault('updates', []); report.setdefault('development', [])

    def __call__(self):
        stop = None
        dev_events = self.window.get('dev_events') or []
        if len(dev_events) > len(self.report['development']):
            if self.recorder is None or len(dev_events) != len(self.report['development']) + 1:
                stop = 'stopped_integrity', 'dev evaluation not observed by the prediction recorder'
            else:
                stop = self._development(dev_events[-1])
        for event in (self.window.get('update_events') or [])[len(self.report['updates']):]:
            stop = stop or self._update(event)
        if (stop is None and self.recorder is None and self.window.get('phase') == 'development'
                and self.progress.get('pending_dev')):
            self.recorder = DevPredictionRecorder(self.products).attach(self.model)
        if stop is not None:
            self.report['stop'] = dict(status=stop[0], reason=stop[1],
                                       committed_updates=self.progress['updates'],
                                       last_checkpoint=(self.window.get('checkpoints') or [{}])[-1].get('name'))
        self._commit()
        if stop is not None:
            self.close()
            raise RunStop(*stop)

    def close(self):
        if self.recorder is not None:
            self.recorder.detach(); self.recorder = None

    def _update(self, event):
        inst = self.optimizer.last_instrumentation
        if inst is None or inst.get('optimizer_steps') != [event['update']]:
            return 'stopped_integrity', 'instrumentation does not belong to update %d' % event['update']
        summary = inst['rate_group_summary']
        record = dict(
            update=event['update'], origins_sha256=event['origins_sha256'], origins=event['origins'],
            start_position=event['start_position'], end_position=event['end_position'],
            valid_cells=event['valid_cells'], valid_cells_by_asset_horizon=event['valid_cells_by_asset_horizon'],
            fit_objective=dict(event['fit_objective']),
            fit_objective_note=('training-mode accumulation objective on this update\'s own FIT batch at the '
                                'pre-update state; not an evaluation'),
            clip=copy.deepcopy(inst['clip']), clip_consistency=copy.deepcopy(summary['clip_consistency']),
            rate_groups={g: {k: v[k] for k in ('learning_rate', 'families', 'tensors', 'elements', 'clip_group',
                                                'clip_coefficient', 'gradient_norm_pre_clip', 'gradient_norm_post_clip',
                                                'update_norm', 'parameter_norm_before', 'parameter_norm_after',
                                                'relative_update', 'update_rms', 'update_rms_over_lr', 'update_max_abs',
                                                'moved_fraction', 'finite')}
                         for g, v in summary['groups'].items()},
            lora=copy.deepcopy(inst.get('lora')), finiteness=copy.deepcopy(inst['finiteness']),
            instrumentation_seconds=copy.deepcopy(inst.get('seconds')),
            timings={k: event['timings'][k] for k in ('complete_update_wall_seconds', 'first_microstep_seconds',
                                                      'steady_microstep_mean_seconds', 'optimizer_step_seconds')})
        if record['update'] == 1:
            first = V3_BASELINES['update_1_initial_state']
            record['v3_update_1_comparison'] = dict(
                fit_objective_equal=record['fit_objective'] == first['fit_objective'],
                clip_norms_equal={k: record['clip'][k]['pre_clip_norm'] == v for k, v in first['clip_norms'].items()},
                note='descriptive only (same init and batch as v3 C update 1); never a stop or gate')
            if _finite(record['fit_objective']['point'], record['clip']['mean_shared']['pre_clip_norm']):
                self.reference = dict(fit_point=record['fit_objective']['point'],
                                      pre_clip_mean_shared=record['clip']['mean_shared']['pre_clip_norm'])
        self.report['updates'].append(record)
        expected = None if self.schedule_hashes is None else self.schedule_hashes[record['update'] - 1]
        return evaluate_update(record, self.reference, self.criteria, expected)

    def _development(self, event):
        summary = self.recorder.summary()
        self.close()
        zero = self.zero_return
        identical = (event['origins'] == zero['origins'] and event['valid_cells'] == zero['valid_cells']
                     and event['valid_cells_by_asset_horizon'] == zero['valid_cells_by_asset_horizon'])
        delta = {p: [None if a is None or b is None else a - b
                     for a, b in zip(event['point_by_asset_horizon'][p], zero['point_by_asset_horizon'][p])]
                 for p in self.products}
        record = dict(
            update=event['update'], point=event['score'], improved_over_previous_best=event['improved'],
            point_by_asset_horizon=event['point_by_asset_horizon'], valid_cells=event['valid_cells'],
            valid_cells_by_asset_horizon=event['valid_cells_by_asset_horizon'], origins=event['origins'],
            comparator=dict(name='zero_return (CPU, deterministic)', point=zero['point'],
                            point_by_asset_horizon=zero['point_by_asset_horizon'],
                            model_minus_zero_return=event['score'] - zero['point'],
                            model_minus_zero_return_by_asset_horizon=delta, identical_population=identical,
                            population=('identical eligible dev origins (sha %s), canonical targets, valid-cell masks '
                                        'and reductions (pair_trainer.evaluate_development)' % zero['origins_sha256'])),
            uncertainty_diagnostics=event['uncertainty_diagnostics'],
            uncertainty_note='diagnostics only; never used for selection or stops except finiteness',
            prediction_summary=summary, timings=event['timings'])
        if event['update'] == 0:
            self.init_point = event['score']
        else:
            record['model_minus_initialization'] = event['score'] - self.init_point if self.init_point is not None else None
        self.report['development'].append(record)
        return evaluate_dev(record, self.init_point, zero['point'], self.criteria)


# ---------------------------------------------------------------- configuration and plan

def trainer_config(*, effective_batch=EFFECTIVE_BATCH, test_only=False):
    """The reviewed trainer contract (its optimizer field states the A preset; see DISCLOSURES)."""
    return T.trainer_config(ARM, kind=KIND, label=LABEL, updates=UPDATES, development_updates=DEVELOPMENT_UPDATES,
                            checkpoint_every=CHECKPOINT_EVERY, effective_batch=effective_batch, test_only=test_only)


DISCLOSURES = dict(
    trainer_config_optimizer_field=(
        'INACCURATE BY CONSTRUCTION: pair_trainer.check_config requires the trainer config to equal trainer_config(), '
        'whose optimizer field records ADAMW_PRESET (A rates 3e-4/3e-4/1e-4) and backend SetGPUAccumulatedCPUAdamW. '
        'That text is saved in every checkpoint\'s progress (config, bindings.objective), in latest.json/best.json '
        '(bindings.objective.optimizer; the pointers carry no C rates, only config_sha256) and, as the inherited '
        'preset field, in the optimizer metadata (memory_backend.preset, next to preset_note). The rates actually used '
        'are branch C; they are recorded in this config (learning_rates, optimizer), in progress.lineage[].limits '
        '(window record), in the optimizer metadata (memory_backend.learning_rates) and in the native param_groups '
        'of the saved optimizer state. Read the trainer config optimizer field of these checkpoints as wrong.'),
    fresh_start=('fresh start from the reproducible seed-7 scratch initialization (torch.manual_seed(7) immediately '
                 'before model construction); v3 kept no training checkpoint and nothing is resumed or reconstructed '
                 'from v3 summaries; updates 1 and 2 re-consume the v3 (= v2) batches'),
    initialization_selectable=('pair_trainer.run_window evaluates dev at update 0 and its selection treats the '
                               'initialization as a candidate (strict improvement, earliest on ties): if no trained '
                               'state beats it, best.json names ckpt-u0000-e1.pt; trained_best_derived (lowest of '
                               'updates 4/8/12) is report-only and never a pointer'),
    claims=('C is a promising stability candidate from one two-update diagnostic, not a proven best rate and not a '
            'forecasting model; 12 updates (3,072 of 48,173 fit origins, 6.4%) on one seed support no convergence, '
            'skill, calibration, rate-choice or twelve-asset claim; there are no comparison arms'))

BUDGET = dict(
    updates=UPDATES, set_presentations=UPDATES * EFFECTIVE_BATCH,
    fit_fraction=UPDATES * EFFECTIVE_BATCH / FIT_ELIGIBLE_ORIGINS, repetition=False,
    rule='fixed in advance by the overseer from runtime; never changed after results (no extension, no early stop '
         'except the predefined stops)',
    rationale=('12 updates (~1,048 s) + 4 full-dev evaluations (~453 s, extrapolated) + 4 checkpoints fit the '
               '2,400 s post-load window with the 1.25 contingency (~2,014 s needed) and the 3,000 s overall cap '
               '(~2,630 s worst case within caps); fixed before any result of this run exists'))


def run_config(*, effective_batch=EFFECTIVE_BATCH, test_only=False):
    trainer = trainer_config(effective_batch=effective_batch, test_only=test_only)
    return dict(
        schema=SCHEMA, kind=KIND, label=LABEL, arm=ARM, context=CONTEXT, adapter_rank=RANK, adapter_alpha=8,
        adapter_dropout=0., value_adapter='none (V exactly zero)',
        trainer_config=trainer, trainer_config_sha256=P.digest(trainer),
        learning_rates=rates(), branch=BRANCH, authoritative_rates_A=dict(V3.AUTHORITATIVE_A_RATES),
        rate_source=copy.deepcopy(V3.RATE_SOURCE), rate_arithmetic=V3.rate_arithmetic(),
        optimizer=copy.deepcopy(OPTIMIZER),
        rate_groups_expected=None if test_only else copy.deepcopy(EXPECTED_RATE_GROUPS),
        group_rule={g: list(v) for g, v in GROUP_RULE.items()},
        seed=P.SEED, initialization='torch.manual_seed(7) immediately before model construction (fresh start)',
        expected_initial_trainables_sha256=None if test_only else V3_BASELINES['initial_trainables_sha256'],
        schedule=dict(updates=UPDATES, development_updates=list(DEVELOPMENT_UPDATES),
                      checkpoint_every_updates=CHECKPOINT_EVERY, effective_batch_sets=effective_batch,
                      microbatch_origins=T.MICROBATCH_ORIGINS,
                      sampler='pair_trainer.fit_order: SynchronizedSets.epoch_order fit, seed 7, epoch 0, without replacement',
                      expected_first_batches=None if test_only else list(EXPECTED_FIRST_BATCHES),
                      checkpoints=('run_window: after each dev evaluation (0/4/8/12; roles latest, plus best when '
                                   'improved) and a window-end latest commit if updates remain uncommitted')),
        budget=copy.deepcopy(BUDGET), stop_criteria=copy.deepcopy(STOP_CRITERIA),
        stop_criteria_sha256=P.digest(STOP_CRITERIA), baselines=copy.deepcopy(V3_BASELINES),
        zero_return_expected=None if test_only else copy.deepcopy(ZERO_RETURN_DEV),
        window=window_limits(), disclosures=copy.deepcopy(DISCLOSURES),
        task_ids=dict(code=CODE_TASK_ID, qa=QA_TASK_ID, gpu=GPU_TASK_ID), test_only=test_only)


def check_config(config):
    try:
        rebuilt = run_config(effective_batch=config['schedule']['effective_batch_sets'], test_only=config['test_only'])
    except (KeyError, TypeError) as error:
        raise ValueError('incomplete C-run config') from error
    if P.digest(rebuilt) != P.digest(config):
        raise ValueError('C-run config differs from its contract')
    T.check_config(config['trainer_config'])
    return config


def build_schedule(sets, config):
    """Every scheduled update (origins hash, positions, valid cells) from the trainer's own sampler."""
    trainer = config['trainer_config']
    if sets.products != P.PAIR or sets.registry_keys != P.PAIR_REGISTRY or sets.min_available_assets != 1:
        raise ValueError('C run requires the exact BTC/ETH pair registry')
    order = T.fit_order(sets, trainer)
    if UPDATES > T.max_updates(len(order), trainer['effective_batch_sets']):
        raise ValueError('budget exceeds one without-replacement epoch')
    updates = [T._expected_event_counts(sets, trainer, order, u) for u in range(1, UPDATES + 1)]
    if any(u['partial'] for u in updates):
        raise ValueError('every scheduled update must be a complete batch')
    expected = config['schedule']['expected_first_batches']
    if expected is not None and [u['origins_sha256'] for u in updates[:2]] != list(expected):
        raise ValueError('updates 1 and 2 differ from the v3 recorded origin sets')
    dev = sets.eligible_origins('dev')
    cells, _ = T.origin_cells(sets, 'dev', dev)
    return dict(fit_eligible_origins=int(len(order)), fit_order_sha256=P._array_sha(order), updates=updates,
                origins_sha256=[u['origins_sha256'] for u in updates],
                distinct_origins=int(len({int(t) for u in range(1, UPDATES + 1)
                                          for t in T.update_slice(order, trainer['effective_batch_sets'], u)})),
                fit_fraction=UPDATES * trainer['effective_batch_sets'] / len(order),
                first_two_equal_v3=expected is not None,
                dev=dict(origins=int(len(dev)), origins_sha256=P._array_sha(dev), valid_cells=int(cells.sum())),
                splits_untouched=['calibration', 'validation', 'final holdout (not addressable)'])


def check_zero_return(record, config):
    expected = config['zero_return_expected']
    if expected is not None and {k: record[k] for k in ZERO_RETURN_KEYS} != expected:
        raise ValueError('recomputed CPU zero-return dev comparator differs from the recorded baseline')
    return record


# ---------------------------------------------------------------- execution window (versioned caps)

POSTLOAD_SECONDS = 2400.
OVERALL_SECONDS = 3000.
POSTLOAD_CEILING_SECONDS = 2400.        # hard ceiling: the watchdog subclass refuses anything above it
OVERALL_CEILING_SECONDS = 3000.
if not (0 < POSTLOAD_SECONDS <= POSTLOAD_CEILING_SECONDS and 0 < OVERALL_SECONDS <= OVERALL_CEILING_SECONDS
        and POSTLOAD_SECONDS < OVERALL_SECONDS):
    raise RuntimeError('C-run window caps outside their ceilings')


def window_limits():
    return dict(postload_seconds=POSTLOAD_SECONDS, overall_seconds=OVERALL_SECONDS,
                postload_ceiling_seconds=POSTLOAD_CEILING_SECONDS, overall_ceiling_seconds=OVERALL_CEILING_SECONDS,
                maximum_total_device_mib=P.MAXIMUM_TOTAL_DEVICE_MIB, freshness_seconds=P.FRESHNESS_SECONDS,
                spare_mib=P.SPARE_MIB,
                reserves=dict(host_shutdown=P.HOST_SHUTDOWN_RESERVE, host_receipt=P.HOST_RECEIPT_RESERVE,
                              child_exit=P.CHILD_EXIT_RESERVE, finalization=P.FINALIZATION_RESERVE),
                launches=1, retries=0, extension=False,
                rule=('pair_preflight.schedule reserve structure and work_deadline rule with these caps; the reviewed '
                      'GuardedWatchdog with only its post-load budget replaced (window_watchdog_class); '
                      'pair_trainer.run_window admission (refuse an update/evaluation that cannot complete with its '
                      'checkpoint before the work deadline; discard an unaffordable accumulation)'))


def schedule(opened):
    """pair_preflight.schedule with the C-run overall cap (identical reserve arithmetic)."""
    if not isinstance(opened, (int, float)) or not math.isfinite(opened):
        raise ValueError('finite monotonic launch time required')
    overall = opened + OVERALL_SECONDS
    terminate = overall - P.HOST_RECEIPT_RESERVE - P.HOST_SHUTDOWN_RESERVE
    child = terminate - P.CHILD_EXIT_RESERVE
    if not P.HOST_RECEIPT_RESERVE >= 2 * P.NVIDIA_SMI_TIMEOUT + 1:
        raise ValueError('receipt reserve must cover its bounded queries')
    return dict(clock='time.monotonic (CLOCK_MONOTONIC, system-wide)', opened_monotonic=float(opened),
                overall_deadline_monotonic=overall, terminate_at_monotonic=terminate,
                child_deadline_monotonic=child, overall_seconds=OVERALL_SECONDS,
                host_shutdown_reserve_seconds=P.HOST_SHUTDOWN_RESERVE,
                host_receipt_reserve_seconds=P.HOST_RECEIPT_RESERVE, child_exit_reserve_seconds=P.CHILD_EXIT_RESERVE,
                finalization_reserve_seconds=P.FINALIZATION_RESERVE, postload_seconds=POSTLOAD_SECONDS,
                window='pair_c_run_window_v1')


def validate_schedule(value):
    if not isinstance(value, dict) or value != schedule(value.get('opened_monotonic')):
        raise ValueError('launch schedule differs from the C-run window')
    return value


def work_deadline(watchdog_deadline, child_deadline):
    return P.work_deadline(watchdog_deadline, child_deadline)


_WATCHDOG_CLASS = None


def window_watchdog_class():
    """GuardedWatchdog with only the post-load budget replaced by POSTLOAD_SECONDS (narrow, versioned).

    The reviewed constructor validates <= 600 s, so it is built with pair_preflight.POSTLOAD_SECONDS (600) and
    `seconds` is then set to the plan constant; arm() computes deadline = loaded + seconds and the timeout
    receipt reports it. Guard polling, loading snapshots, timeout.json / guard-failure.json and os._exit(124 /
    125) are inherited unchanged. Any value other than the plan constant, or above the ceiling, is refused.
    """
    global _WATCHDOG_CLASS
    if _WATCHDOG_CLASS is None:
        from scripts.probe_asset_set import GuardedWatchdog

        class WindowGuardedWatchdog(GuardedWatchdog):
            def __init__(self, output, seconds, guard):
                if (type(seconds) is not float or seconds != POSTLOAD_SECONDS or not math.isfinite(seconds)
                        or not 0 < seconds <= POSTLOAD_CEILING_SECONDS):
                    raise ValueError('C-run post-load budget must equal POSTLOAD_SECONDS (<= ceiling)')
                super().__init__(output, P.POSTLOAD_SECONDS, guard)
                self.seconds = seconds
                self.window_record = dict(constructed_with=P.POSTLOAD_SECONDS, seconds=seconds,
                                          ceiling=POSTLOAD_CEILING_SECONDS, class_='pair_c_run.WindowGuardedWatchdog')

        _WATCHDOG_CLASS = WindowGuardedWatchdog
    return _WATCHDOG_CLASS


# Measured inputs (labelled; admission inputs and the plan's runtime table). Seconds.
MEASURED = dict(
    pre_lock_and_host_overhead=dict(value=14.98, source='v3: execution wall 582.34 - post-load 402.02 - direct '
                                    'verification 81.86 - load 83.48 (pre-lock checks, lock, child precheck, receipt)'),
    weights_verification=dict(value=81.86, source='v3 direct-I/O verification (trainer buffered check 53.17)'),
    load=dict(value=83.48, source='v3 load (trainer 83.62)'),
    frozen_fingerprint=dict(value=6.61, source='v3 post-load fingerprint (6.65 between branches)'),
    construction=dict(value=1.51, source='v3 branch B construction (C 1.40; trainer 1.48)'),
    update=dict(value=87.37, source='v3 C update 1 complete wall incl. v2/v3 instrumentation (u2 87.18; trainer '
                'without instrumentation 85.53 / 83.46)'),
    development_origin=dict(value=13.133828951999021 / 256, source='EXTRAPOLATION: trainer arm-d 256-origin dev '
                            'slice total 13.13 s (incl. warm-up, reductions) / 256; full dev = 2,205 origins'),
    checkpoint=dict(value=T.CHECKPOINT_SAVE_SECONDS, source='trainer save 11.08/11.05 + file sha 0.75 (rounded '
                    'constant 12.2 incl. frozen fingerprint)'),
    destroy_cleanup=dict(value=T.DESTROY_SECONDS, source='trainer destroy 0.62 measured; 10 s reserved constant'),
    reload=dict(value=10.28, source='trainer strict reload; NOT planned in this window'))


def sequence_estimate(dev_origins=ZERO_RETURN_DEV['origins']):
    """Post-load work after the first frozen fingerprint: construction, 4 dev, 12 updates, 4 checkpoints, final check."""
    m = lambda k: MEASURED[k]['value']
    c = T.CONTINGENCY
    parts = dict(construction=m('construction'),
                 development=len(DEVELOPMENT_UPDATES) * c * m('development_origin') * dev_origins,
                 updates=UPDATES * c * m('update'),
                 checkpoints=len(DEVELOPMENT_UPDATES) * c * m('checkpoint'),
                 final_frozen_fingerprint=c * m('frozen_fingerprint'))
    return dict(parts=parts, total=sum(parts.values()),
                basis=('measured values x %.2f contingency on training, dev, checkpoints and the final fingerprint; dev '
                       'per-origin time is an extrapolation from a 256-origin slice; estimate, not a benchmark') % c)


def run_estimates():
    """run_window admission inputs (replaced by in-run measurements after the first update / evaluation)."""
    c = T.CONTINGENCY
    return dict(update_seconds=c * MEASURED['update']['value'], checkpoint_seconds=c * MEASURED['checkpoint']['value'],
                development_origin_seconds=c * MEASURED['development_origin']['value'],
                basis='C-run MEASURED x %.2f; run_window replaces them with measured values' % c)


def runtime_table():
    m = lambda k: MEASURED[k]['value']
    c = T.CONTINGENCY
    seq = sequence_estimate()
    raw = dict(pre_lock_and_host_overhead=m('pre_lock_and_host_overhead'), weights_verification=m('weights_verification'),
               load=m('load'), frozen_fingerprint=m('frozen_fingerprint'), construction=m('construction'),
               updates=UPDATES * m('update'), development=len(DEVELOPMENT_UPDATES) * m('development_origin') * 2205,
               checkpoints=len(DEVELOPMENT_UPDATES) * m('checkpoint'), final_frozen_fingerprint=m('frozen_fingerprint'))
    postload_raw = sum(raw[k] for k in ('frozen_fingerprint', 'construction', 'updates', 'development', 'checkpoints',
                                        'final_frozen_fingerprint'))
    postload_contingency = m('frozen_fingerprint') + seq['total']
    host = P.CHILD_EXIT_RESERVE + P.HOST_SHUTDOWN_RESERVE + P.HOST_RECEIPT_RESERVE
    preload = raw['pre_lock_and_host_overhead'] + raw['weights_verification'] + raw['load']
    return dict(raw=raw, postload_raw=postload_raw, postload_with_contingency=postload_contingency,
                postload_needed_before_watchdog=postload_contingency + P.FINALIZATION_RESERVE,
                postload_cap=POSTLOAD_SECONDS,
                postload_margin=POSTLOAD_SECONDS - postload_contingency - P.FINALIZATION_RESERVE,
                overall_expected=preload + postload_raw + P.FINALIZATION_RESERVE + host,
                overall_worst_within_caps=preload + POSTLOAD_SECONDS + host,
                overall_cap=OVERALL_SECONDS, overall_margin=OVERALL_SECONDS - preload - POSTLOAD_SECONDS - host,
                contingency=c, reload='none planned in-window', extrapolated=['development'])


def full_estimate():
    """Admission before the load (v3 pattern): load estimate + post-load sequence + finalization."""
    return T.CONTINGENCY * 89.1 + MEASURED['frozen_fingerprint']['value'] + sequence_estimate()['total'] + P.FINALIZATION_RESERVE


CHECKPOINT_BYTES = 1272316595            # trainer arm-d checkpoint (ckpt-u0002-e0.pt)
RETAINED_CHECKPOINTS_MAXIMUM = len(DEVELOPMENT_UPDATES) + 1      # safe upper bound; the reachable maximum is 4
DISK_REQUIRED_BYTES = 2 * RETAINED_CHECKPOINTS_MAXIMUM * CHECKPOINT_BYTES

INTEGRITY = dict(
    retained=['launcher runs the existing integrity checks unchanged: Phi-4 direct-I/O verification '
              '(crypto_predictor.weights_direct.verify_official_weights_direct, O_DIRECT, fail closed, no buffered '
              'fallback, no retry) in the GPU child before the load; BTC/ETH stores opened in evidence mode with the '
              'full-verify receipt; frozen-base fingerprint after load, at every checkpoint and at the end; frozen '
              'plan, sources, QA receipt, dry-run, authorization, wrapper bytes, approvals, route/identity; stop on '
              'any mismatch'],
    btc_eth_reuse=('the recorded 2026-10-28 direct-read verification (runs/pair-diagnostic-v1/reverify-2026-10-28/'
                   'reverify.json, sha256 86a69358..., 36 stat identities, manifest bindings) is reusable ONLY while '
                   'file identities and manifests are unchanged, checked by stat/identity comparison; no new full '
                   'hashing; that record\'s own all_pass is false (buffered Phi-4 shard-2 verifier failure; direct '
                   'reads and BTC/ETH buffered checks passed) - see docs/PAIR_RECORD_CORRECTIONS_2026-11-01.md'),
    not_attested=V3.INTEGRITY['not_attested'],
    fingerprint=('an unchanged frozen-base fingerprint proves consistency during execution, not equality to the '
                 'official weights'),
    host_risk=('the user-accepted host-reliability risk is carried explicitly (unexplained buffered/direct read '
               'disagreements on Phi-4 shards 1, 2, 3 and 5); no new hardware investigation, no bypass'),
    integrity_checks_changed=False)

CHECKPOINT_CONTRACT = dict(
    stored=('trainables (encoder, identities, token norm, heads, Q/K LoRA; FP32), complete native AdamW moments and '
            'step counts (CPU), optimizer metadata with the C rates, torch/NumPy/Python/CUDA RNG, preprocessing, target '
            'scales, frozen-base fingerprint, and the trainer progress record: sampler permutation hash and cursor, '
            'committed update/presentation/valid-cell counters, update and dev histories, best-selection state, '
            'bindings (assets, architecture, objective, normalization, index, backbone, schedule, config, sources) and '
            'window lineage with the C-run limits'),
    publication=('exclusive immutable ckpt-uNNNN-eK.pt via hard link; latest.json then best.json (atomic durable '
                 'JSON); a crash between them leaves latest authoritative'),
    roles='latest = resume source; best = lowest pooled dev point loss so far (strict improvement, earliest ties; '
          'the initialization is a candidate); best never resumes',
    tested=('CPU double: commit, strict load_resume into a fresh C-rate optimizer, refusal by the production A-rate '
            'optimizer, refusal of A-rate/foreign state, interrupted save leaves no file, pointers unchanged'),
    not_tested=('GPU strict reload of THIS configuration (C-rate optimizer, 12-update progress) is not covered; the '
                'trainer GPU verification covered the A-rate optimizer at update 1 only; no in-window reload is planned'))


# ---------------------------------------------------------------- frozen plan

def frozen_plan(*, config, schedule_record, zero_return, sources, plan_document, corrections_document, binding_set,
                v3_baselines_record):
    check_config(config)
    check_zero_return(zero_return, config)
    if schedule_record['dev']['origins_sha256'] != zero_return['origins_sha256'] or \
            schedule_record['dev']['valid_cells'] != zero_return['valid_cells']:
        raise ValueError('zero-return comparator population differs from the dev schedule')
    return dict(
        schema=FROZEN_SCHEMA, kind=KIND, label=LABEL, binding_set=binding_set,
        task_ids=dict(code=CODE_TASK_ID, qa=QA_TASK_ID, gpu=GPU_TASK_ID),
        config_sha256=P.digest(config), trainer_config_sha256=config['trainer_config_sha256'],
        learning_rates=config['learning_rates'], rate_groups_expected=config['rate_groups_expected'],
        schedule=schedule_record, schedule_sha256=P.digest(schedule_record),
        zero_return=zero_return, stop_criteria=copy.deepcopy(STOP_CRITERIA), stop_criteria_sha256=P.digest(STOP_CRITERIA),
        baselines=copy.deepcopy(V3_BASELINES), v3_baselines=v3_baselines_record,
        window=window_limits(), estimates=dict(measured=copy.deepcopy(MEASURED), sequence=sequence_estimate(),
                                               table=runtime_table(), full_estimate=full_estimate()),
        integrity=copy.deepcopy(INTEGRITY), checkpoint_contract=copy.deepcopy(CHECKPOINT_CONTRACT),
        disclosures=copy.deepcopy(DISCLOSURES), sources=dict(sources), plan_document=dict(plan_document),
        corrections_document=dict(corrections_document),
        excluded=['no warm-up, update cap, rate sweep, architecture change or comparison arm',
                  'no resume from v3 or any other run; no reconstruction from summaries',
                  'no calibration, validation or holdout access; no promotion; no pilot initialization'],
        preregistration='self-attested and hash-frozen before execution; NOT externally preregistered')


# ---------------------------------------------------------------- the run (device-injected; CPU double in tests)

def window_record(*, output, config, authorization=None, frozen_content_sha256=None):
    limits = dict(c_run_config_sha256=P.digest(config), learning_rates=config['learning_rates'],
                  optimizer=config['optimizer'], updates=UPDATES, development_updates=list(DEVELOPMENT_UPDATES),
                  window=window_limits(), stop_criteria_sha256=config['stop_criteria_sha256'],
                  frozen_plan_content_sha256=frozen_content_sha256,
                  trainer_config_optimizer_field='inaccurate (A preset text); the rates in this record are used')
    return T.window_record(WINDOW_ID, output=output, authorization=authorization, limits=limits)


def run_experiment(*, sets, frozen, build_model, build_optimizer, release, output, report, commit, sources,
                   device='cpu', check=_noop, synchronize=_noop, clock=time.monotonic, deadline=math.inf,
                   frozen_fingerprint=None, memory_window=None, authorization=None, estimates=None,
                   full_verify_sha256=None, criteria=STOP_CRITERIA, real_model_expectations=True):
    """Construct the seed-7 model and C-rate optimizer, then the reviewed run_window under the stop monitor.

    Returns the report with status `completed` or `stopped_*` (the window's committed state preserved);
    re-raises after recording status `failed` for anything that is not a predefined stop.
    `real_model_expectations=False` (CPU double only) skips the two checks that need the real model: the
    recorded rate-group counts and the recorded seed-7 initialization hash (the group RULE is still checked).
    """
    config = check_config(frozen['config'])
    trainer = config['trainer_config']
    report.update(kind=KIND, label=LABEL, config_sha256=P.digest(config), trainer_config_sha256=P.digest(trainer),
                  stop_criteria_sha256=P.digest(criteria), learning_rates=config['learning_rates'],
                  scratch_only=True, promotion=False, pilot_progress=False, pilot_initialization=False,
                  status='running', outcome=None)
    model = optimizer = monitor = None
    try:
        estimate = sequence_estimate(frozen['zero_return']['origins'])
        left = deadline - clock()
        report['admission'] = dict(required_seconds=estimate['total'], seconds_left=T._finite(left),
                                   admitted=left >= estimate['total'], estimate=estimate,
                                   rule='start only if the complete fixed schedule fits before the work deadline')
        commit()
        if not report['admission']['admitted']:
            raise RunStop('stopped_admission', 'complete schedule does not fit before the work deadline')
        release()
        window_memory = memory_window() if memory_window is not None else None
        t = clock(); model = build_model(RANK); optimizer = build_optimizer(model)
        report['construction_seconds'] = clock() - t
        if optimizer.state or optimizer.timings['microsteps']:
            raise RunStop('stopped_integrity', 'fresh optimizer required')
        report['real_model_expectations'] = bool(real_model_expectations)
        report['rate_groups'] = check_membership(
            optimizer, config['rate_groups_expected'] if real_model_expectations else None)
        report['initial_trainables_sha256'] = P._optimizer_fingerprint(optimizer)
        expected_init = config['expected_initial_trainables_sha256'] if real_model_expectations else None
        report['initialization'] = dict(
            seed=P.SEED, expected_sha256=expected_init,
            equal_to_v3_and_trainer=None if expected_init is None else report['initial_trainables_sha256'] == expected_init)
        if expected_init is not None and report['initial_trainables_sha256'] != expected_init:
            raise RunStop('stopped_integrity', 'seed-7 initialization differs from the recorded v3/trainer initialization')
        binding = T.bindings(sets, trainer, model, sources=sources, full_verify_sha256=full_verify_sha256)
        sched = frozen['schedule']
        if (binding['schedule']['fit_order_sha256'] != sched['fit_order_sha256']
                or binding['schedule']['dev_origins_sha256'] != frozen['zero_return']['origins_sha256']
                or binding['schedule']['dev_valid_cells'] != frozen['zero_return']['valid_cells']):
            raise RunStop('stopped_integrity', 'sampler or dev population differs from the frozen plan')
        progress = T.initial_progress(trainer, binding, sets, window=window_record(
            output=output, config=config, authorization=authorization,
            frozen_content_sha256=frozen.get('content_sha256')))
        window = report.setdefault('window', {})
        monitor = StopMonitor(report=report, window=window, progress=progress, optimizer=optimizer, model=model,
                              products=sets.products, commit=commit, zero_return=frozen['zero_return'],
                              criteria=criteria, schedule_hashes=sched['origins_sha256'])
        commit()
        T.run_window(model=model, optimizer=optimizer, sets=sets, config=trainer, binding=binding, progress=progress,
                     output=output, additional_update_limit=UPDATES, device=device, check=check,
                     synchronize=synchronize, clock=clock, deadline=deadline,
                     estimates=estimates if estimates is not None else run_estimates(),
                     expected_frozen=frozen_fingerprint, commit=monitor, report=window)
        if window_memory is not None:
            report['memory'] = window_memory()
        complete = (progress['updates'] == UPDATES and [e['update'] for e in progress['dev_events']] == list(DEVELOPMENT_UPDATES)
                    and window.get('stop_reason') == 'schedule_complete')
        report['status'] = 'completed' if complete else 'stopped_admission'
        if not complete:
            report['stop'] = dict(status='stopped_admission', reason=str(window.get('stop_reason')),
                                  committed_updates=progress['updates'])
    except Exception as error:
        status = classify(error)
        report.update(status=status, error_type=type(error).__name__, error=str(error))
        if status != 'failed':
            report.setdefault('stop', dict(status=status, reason=str(error)))
    finally:
        if monitor is not None:
            monitor.close()
    _summarize(report, output)
    commit()
    if report['status'] == 'failed':
        raise RuntimeError('C run failed: %s: %s' % (report.get('error_type'), report.get('error')))
    return report


def _summarize(report, output):
    dev = report.get('development') or []
    window = report.get('window') or {}
    trained = [d for d in dev if d['update'] > 0]
    best_trained = None
    for d in trained:
        if best_trained is None or d['point'] < best_trained['point']:
            best_trained = d
    selection = None
    for d in dev:
        if selection is None or d['point'] < selection['point']:
            selection = d
    checkpoints = window.get('checkpoints') or []
    report['summary'] = dict(
        committed_updates=window.get('durable_updates'), dev_updates=[d['update'] for d in dev],
        checkpoints=[dict(name=c['name'], sha256=c['sha256'], bytes=c['bytes'], roles=c['roles'], updates=c['updates'])
                     for c in checkpoints],
        selection_of_record=None if selection is None else dict(
            update=selection['update'], point=selection['point'],
            checkpoint=next((c['name'] for c in checkpoints if 'best' in c['roles'] and c['updates'] == selection['update']), None),
            initialization_is_best=selection['update'] == 0,
            note=('the existing trainer selection (best.json): lowest pooled dev point loss among evaluated states '
                  'INCLUDING the initialization; if the initialization is best, no trained state had a lower '
                  'pooled dev point loss and best.json names the update-0 checkpoint')),
        trained_best_derived=None if best_trained is None else dict(
            update=best_trained['update'], point=best_trained['point'],
            minus_initialization=best_trained.get('model_minus_initialization'),
            minus_zero_return=best_trained['comparator']['model_minus_zero_return'],
            note='derived, report-only: lowest pooled dev point among trained evaluations (4/8/12), earliest ties; never a pointer'),
        dev_point_vs_zero_return=[dict(update=d['update'], point=d['point'], zero_return=d['comparator']['point'],
                                       minus_zero_return=d['comparator']['model_minus_zero_return']) for d in dev],
        output=str(output),
        reading=('results, not stops: dev not below zero-return, no improvement over init and non-monotone dev are '
                 'valid outcomes; no convergence, skill, calibration or rate-choice claim'))
