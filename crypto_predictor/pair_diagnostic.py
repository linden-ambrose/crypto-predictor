"""Fixed-example learning-rate stability diagnostic of the BTC/ETH pair trainer (spec parts 3-5).

Question: is the early-step loss jump of the scratch verification (fit objective point 1.26 on
update 1 vs 12.59 on update 2, two DIFFERENT 256-origin batches) batch composition, current-rate
overshoot or an implementation defect? Answered with same-example before/after measurements,
never with different-batch losses alone.

Fixed plan (bound by digest before any GPU work; recomputed and compared under the lock):
  arm        d_joint_qk_lora8 only (joint position-free set + rank-8 Q/K LoRA), approved model,
             NF4/BF16 backbone, FP32 trainables, objective, microbatch 1, effective batch 256
  branches   A = the ACTUAL pair-trainer AdamW rates (ADAMW_PRESET as consumed by
             SetGPUAccumulatedCPUAdamW); B = exactly 0.1 x each rate group (IEEE double product);
             order A then B; nothing else differs (no grid, schedule, warm-up or architecture change)
  batches    update 1 = seed-7 epoch-0 fit permutation[0:256], update 2 = [256:512] (the prior
             scratch schedule; origins_sha256 086a54ea... and 800a2d69...), identical in both branches
  monitor    permutation[512:544]: 32 distinct fit origins, disjoint from the 512 training origins;
             a FIT monitoring set (not out-of-sample; overlapping label windows prevent independence)
  subsets    first 32 origins of each update batch (permutation order)
Each branch starts from the ORIGINAL seed-7 scratch initialization (torch.manual_seed(7) before
construction, fresh optimizer, no checkpoint), with all RNG states restored to one snapshot; reset
equality (trainables, empty moments, gradients, RNG, sampler positions, frozen base) is
demonstrated before B is compared with A. Measurements (deterministic eval mode, no_grad, modes
and RNG restored): monitor set at init and after every committed update; the update's subset
immediately before and after it; the accumulation-time (training-mode) loss of the full batch.
Instrumentation is read-only and CPU-side: clip-group norms from the existing clip call, per
family post-clip gradient norms of the CPU accumulators, one reusable CPU snapshot of the CPU
masters for update norms, low-rank LoRA delta-W norms; no extra device gradient copies.

Admission is deadline-aware: a branch or next update that cannot reasonably complete is not
started; an unaffordable accumulation is discarded (never stepped); the comparison is then
labelled incomplete and completed measurements are preserved. Nothing here is a forecasting
result, pilot progress, a promotion or a pilot initialization; no checkpoint file is written.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import math
import random
import time
import weakref
from datetime import datetime, timezone

import numpy as np

from . import multiasset_contracts as C
from . import multiasset_sets as M
from . import pair_preflight as P
from . import pair_trainer as T
from .asset_set_optim import SetGPUAccumulatedCPUAdamW
from .highres_memory import ADAMW_PRESET

SCHEMA = 'pair_diagnostic_config_v1'
PLAN_SCHEMA = 'pair_diagnostic_plan_v1'
KIND = 'scratch_lr_stability_diagnostic_effective_batch_256'
LABEL = ('fit-only scratch learning-rate stability diagnostic: branches A (approved rates) and B (0.1x), two '
         'complete 256-set updates each from the original seed-7 initialization; not pilot progress, not a '
         'forecast evaluation or arm selection, never promoted, never a pilot initialization')
ARM = 'd_joint_qk_lora8'
CONTEXT, RANK = T.ARMS[ARM]
BRANCHES = (('A', 1.0), ('B', 0.1))
UPDATES_PER_BRANCH = 2
EFFECTIVE_BATCH = T.EFFECTIVE_BATCH
MONITOR_ORIGINS = 32
SUBSET_ORIGINS = 32
EXPECTED_BATCH_SHA256 = ('086a54eac826082c4720c6ecea9808f2f9c8cadd5121c8664657aa781cf3d7d5',
                         '800a2d6982c3a2fc0d64200ba45014599d6b5609bb698d94a0668193d8d80021')
VARIANCE_FLOOR = T.OBJECTIVE['variance_floor']
FLOOR_PROXIMITY = 1e-3          # a variance within 0.1% of the floor counts as "at the floor"
CHUNK = 1 << 22                 # CPU reduction chunk (elements)
FAMILIES = ('encoder', 'identity', 'token_norm', 'mean', 'variance', 'Q_A', 'Q_B', 'K_A', 'K_B')
DIAGNOSTIC_SOURCES = ('crypto_predictor/pair_diagnostic.py', 'scripts/pair_diagnostic.py',
                      'tests/test_pair_diagnostic.py', 'crypto_predictor/weights_direct.py',
                      'tests/test_weights_direct.py')     # v2: direct-I/O Phi-4 weight verifier bound too
SOURCES = DIAGNOSTIC_SOURCES + tuple(s for s in T.SOURCES if s not in DIAGNOSTIC_SOURCES)

# Admission inputs (measured in the prior sessions; estimates, never reported as results).
EVALUATION_SECONDS = 1.6          # 32-origin deterministic forward pass
INSTRUMENTATION_SECONDS = 4.0     # CPU snapshot + reductions per update (CPU benchmark ~2.1 s) + hook
RESET_PROOF_SECONDS = 2.0         # fingerprint hashing + device/master comparison
FROZEN_CHECK_SECONDS = 6.6        # full frozen-base fingerprint (measured post-load)
DESTROY_SECONDS = T.DESTROY_SECONDS
CONSTRUCTION_SECONDS = T.CONSTRUCTION_SECONDS
CONTINGENCY = T.CONTINGENCY


def _noop(*_args, **_kwargs):
    return None


def _iso(t):
    return datetime.fromtimestamp(int(t), tz=timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _finite(value):
    return float(value) if math.isfinite(value) else None


# ---------------------------------------------------------------- rates and configuration

def rates(scale):
    """Per rate group learning rates of a branch: the actual preset rate x scale (IEEE double)."""
    if scale not in dict(BRANCHES).values():
        raise ValueError('only the two approved branch scales (1.0, 0.1) are allowed')
    return {group: float(rate * scale) for group, rate in ADAMW_PRESET['learning_rates'].items()}


def diagnostic_config(*, effective_batch=EFFECTIVE_BATCH, monitor_origins=MONITOR_ORIGINS,
                      subset_origins=SUBSET_ORIGINS, test_only=False):
    if type(test_only) is not bool:
        raise TypeError('test_only must be boolean')
    sizes = (effective_batch, monitor_origins, subset_origins)
    if any(type(v) is not int or v < 1 for v in sizes) or subset_origins > effective_batch:
        raise ValueError('positive integer sizes required (subset within the batch)')
    if sizes != (EFFECTIVE_BATCH, MONITOR_ORIGINS, SUBSET_ORIGINS) and not test_only:
        raise ValueError('effective batch 256, 32 monitoring and 32 subset origins required '
                         '(other sizes only for the CPU test double)')
    return dict(
        schema=SCHEMA, kind=KIND, label=LABEL, arm=ARM, context=CONTEXT, adapter_rank=RANK,
        pair=list(P.PAIR), registry=list(P.PAIR_REGISTRY), seed=P.SEED, epoch=P.EPOCH,
        branches=[dict(name=n, rate_scale=s, learning_rates=rates(s)) for n, s in BRANCHES],
        branch_order=[n for n, _ in BRANCHES],
        rate_rule=('A = the actual per-group rates of the pair trainer optimizer (ADAMW_PRESET consumed by '
                   'SetGPUAccumulatedCPUAdamW); B = exactly 0.1 x each trainable group rate (IEEE double '
                   'product, group ratios preserved); weight decay, betas, eps, clipping, objective, batches, '
                   'initialization and order otherwise identical; no grid, schedule or warm-up'),
        rate_groups=dict(encoder='encoder.*, asset_embedding.* (identity), token_norm.*, attention.adapters.* '
                                 '(Q/K LoRA A and B)',
                         mean='head.mean_head.*', variance='head.variance_head.*'),
        optimizer=dict(backend='SetGPUAccumulatedCPUAdamW (rate-scaled diagnostic subclass; only lr differs)',
                       preset=copy.deepcopy(ADAMW_PRESET), weight_decay=ADAMW_PRESET['weight_decay'],
                       betas=list(ADAMW_PRESET['betas']), eps=ADAMW_PRESET['eps'],
                       clipping=dict(mean_shared=1., variance=1.,
                                     semantics=('once per update, on the accumulated valid-cell-normalized gradient, '
                                                'torch clip_grad_norm_ per clip group (mean_shared = every '
                                                'non-variance-head trainable incl. LoRA; variance = variance head)')),
                       scheduler=None, warmup=None, state='fresh per branch; never checkpointed or reused'),
        objective=copy.deepcopy(T.OBJECTIVE), microbatch_origins=T.MICROBATCH_ORIGINS,
        effective_batch_sets=effective_batch, updates_per_branch=UPDATES_PER_BRANCH,
        scratch_updates_maximum=UPDATES_PER_BRANCH * len(BRANCHES),
        sampler=dict(source='SynchronizedSets.epoch_order', rng='PCG64(SeedSequence([seed, epoch]))', split='fit',
                     seed=P.SEED, epoch=P.EPOCH, without_replacement=True,
                     rule='update u of every branch consumes permutation[(u-1)*B : u*B]; never selected by loss'),
        monitoring=dict(origins=monitor_origins, rule='permutation positions [2B, 2B+M) of the same fit permutation',
                        use=('fixed FIT monitoring set (not out-of-sample); disjoint from the training origins but '
                             'overlapping label windows prevent independence claims')),
        training_subset=dict(origins=subset_origins, rule='first S origins of each update batch (permutation order)'),
        initialization=dict(rule='torch.manual_seed(7) immediately before each branch model construction; fresh '
                                 'optimizer; all RNG states restored to one pre-branch snapshot',
                            source='original scratch initialization; never the verification checkpoint'),
        measurements=dict(
            evaluation='deterministic: eval mode, no_grad, modes and torch/CUDA/NumPy/Python RNG restored, no '
                       'optimizer or sampler access',
            same_example=['monitor set at initialization and after every committed update',
                          'update subset immediately before and immediately after its update'],
            accumulation='training-mode fit objective of the full batch, captured during accumulation at the '
                         'pre-update parameters (forward hook, read-only)',
            per_cell='point and uncertainty losses by asset/horizon with valid-label counts; predicted mean and '
                     'variance summaries; residual and target scale; variance-floor proximity; finiteness',
            optimizer=('clip-group pre-clip norms (from the existing clip call) and incidence, per update; per family '
                       'post-clip gradient norms (CPU accumulators) and derived pre-clip norms; per family update '
                       'norms; relative update ||dp||/max(||p_old||,||p_new||) (defined for zero-initialized '
                       'tensors); RMS update / lr; LoRA ||dB|| and effective ||d(BA)||_F (exact low-rank Gram)'),
            memory='no extra device gradient copies; one reusable CPU snapshot of the CPU masters; chunked CPU '
                   'reductions; no full tensors or per-microstep logs recorded'),
        interpretation=('two fit updates can expose severe overshoot or arithmetic problems; they establish no '
                        'convergence, calibration or skill; uncertainty loss may be negative; total loss alone is '
                        'not an accuracy metric; a more stable lower rate is only a candidate'),
        test_only=test_only, promotion=False, pilot_progress=False, checkpoints=False)


def check_config(config):
    try:
        rebuilt = diagnostic_config(effective_batch=config['effective_batch_sets'],
                                    monitor_origins=config['monitoring']['origins'],
                                    subset_origins=config['training_subset']['origins'], test_only=config['test_only'])
    except (KeyError, TypeError) as error:
        raise ValueError('incomplete diagnostic config') from error
    if P.digest(rebuilt) != P.digest(config):
        raise ValueError('diagnostic config differs from its contract')
    return config


# ---------------------------------------------------------------- frozen plan

def _origin_record(sets, origins, *, start=None):
    cells, available = T.origin_cells(sets, 'fit', origins)
    record = dict(origins=[int(t) for t in origins], origins_utc=[_iso(t) for t in origins],
                  origins_sha256=P._array_sha(origins), count=int(len(origins)),
                  valid_cells=int(cells.sum()), valid_cells_by_asset_horizon=T._cells_record(sets, cells),
                  asset_presentations=int(available.sum()),
                  both_available_origins=int(available.all(axis=1).sum()))
    if start is not None:
        record.update(start_position=int(start), end_position=int(start + len(origins)))
    return record


def build_plan(sets, config=None, *, expected_batch_sha256=None):
    """Deterministic diagnostic inputs (IDs, UTC timestamps, valid-cell counts only; no label values)."""
    config = check_config(diagnostic_config() if config is None else config)
    if sets.products != P.PAIR or sets.registry_keys != P.PAIR_REGISTRY or sets.min_available_assets != 1:
        raise ValueError('diagnostic requires the exact BTC/ETH pair registry')
    order = T.fit_order(sets, config)
    eb, m, s = config['effective_batch_sets'], config['monitoring']['origins'], config['training_subset']['origins']
    if len(order) < UPDATES_PER_BRANCH * eb + m:
        raise ValueError('too few eligible fit origins for two complete updates and the monitoring set')
    batches = []
    for u in range(1, UPDATES_PER_BRANCH + 1):
        window = T.update_slice(order, eb, u)
        if len(window) != eb:
            raise ValueError('diagnostic updates must be complete')
        record = dict(update=u, **_origin_record(sets, window, start=(u - 1) * eb))
        record['subset'] = _origin_record(sets, window[:s])
        batches.append(record)
    start = UPDATES_PER_BRANCH * eb
    monitor = _origin_record(sets, order[start:start + m], start=start)
    training = [t for b in batches for t in b['origins']]
    overlap = sorted(set(monitor['origins']) & set(training))
    if overlap or len(set(training)) != len(training) or len(set(monitor['origins'])) != m:
        raise ValueError('monitoring set overlaps the training origins or origins repeat')
    if expected_batch_sha256 is not None and tuple(b['origins_sha256'] for b in batches) != tuple(expected_batch_sha256):
        raise ValueError('update batches differ from the prior scratch schedule (origins_sha256)')
    horizon = max(C.HORIZONS) * 3600
    train = np.asarray(sorted(training), dtype=np.int64)
    near = [int(np.min(np.abs(train - t))) < horizon for t in monitor['origins']]
    return dict(
        schema=PLAN_SCHEMA, config_sha256=P.digest(config), kind=KIND, arm=ARM,
        fit_eligible_origins=int(len(order)), fit_order_sha256=P._array_sha(order),
        batches=batches, monitor=monitor, branch_order=[n for n, _ in BRANCHES],
        learning_rates={n: rates(sc) for n, sc in BRANCHES},
        overlap=dict(monitor_training_origins=0, training_unique=len(training),
                     monitor_origins_within_168h_of_a_training_origin=int(sum(near)),
                     note='disjoint origins; label windows may overlap (no independence claim)'),
        eligibility=dict(fit=sets.eligibility()['fit']),
        splits_untouched=['development', 'calibration', 'validation', 'final holdout (not addressable)'],
        rule=dict(updates='permutation[0:B] then [B:2B]; identical batches and order in both branches',
                  monitor='permutation[2B:2B+M]', subset='first S of each update batch'),
        frozen='fixed before any GPU work; contains IDs, timestamps and counts only (no labels or results)')


def check_plan(sets, plan, config=None, *, expected_batch_sha256=None):
    actual = build_plan(sets, config, expected_batch_sha256=expected_batch_sha256)
    if not isinstance(plan, dict) or P.digest(actual) != P.digest(plan):
        raise ValueError('recomputed diagnostic plan differs from the frozen plan')
    return P.digest(actual)


def validate_batches(sets, plan, registry_keys=P.PAIR_REGISTRY):
    """CPU pre-launch check of every tensor the session will consume (joint context)."""
    import torch
    result = {}
    groups = dict(update_1=plan['batches'][0], update_2=plan['batches'][1], monitor=plan['monitor'])
    for key, record in groups.items():
        cells = assets = 0
        for origin in record['origins']:
            inputs = P.arm_inputs(sets.batch('fit', [origin]), CONTEXT, registry_keys)
            if tuple(inputs['asset_ids'].shape) != (1, 2) or tuple(inputs['features'].shape) != (1, 2, M.INPUT_SIZE):
                raise ValueError('unexpected joint tensor shape')
            if not torch.isfinite(inputs['features']).all() or not inputs['input_available'].any():
                raise ValueError('nonfinite or all-unavailable input')
            valid = inputs['target_valid'] & inputs['input_available'][..., None]
            if not valid.any():
                raise ValueError('origin without a valid cell')
            cells += int(valid.sum()); assets += int(inputs['input_available'].sum())
        if cells != record['valid_cells'] or assets != record['asset_presentations']:
            raise ValueError('valid cells differ from the frozen plan: ' + key)
        result[key] = dict(origins=len(record['origins']), valid_cells=cells, asset_presentations=assets)
    return result


# ---------------------------------------------------------------- RNG state

def rng_state():
    import torch
    return dict(torch=torch.get_rng_state().clone(),
                cuda=[t.clone() for t in torch.cuda.get_rng_state_all()] if torch.cuda.is_initialized() else None,
                numpy=np.random.get_state(), python=random.getstate())


def restore_rng(state):
    import torch
    torch.set_rng_state(state['torch'])
    if state['cuda'] is not None:
        torch.cuda.set_rng_state_all(state['cuda'])
    np.random.set_state(state['numpy'])
    random.setstate(state['python'])


def rng_sha256(state=None):
    state = rng_state() if state is None else state
    digest = hashlib.sha256(state['torch'].numpy().tobytes())
    for t in state['cuda'] or ():
        digest.update(t.numpy().tobytes())
    name, keys, pos, has_gauss, cached = state['numpy']
    digest.update(repr((name, pos, has_gauss, cached)).encode()); digest.update(np.asarray(keys).tobytes())
    digest.update(repr(state['python']).encode())
    return digest.hexdigest()


# ---------------------------------------------------------------- parameter families and reductions

def family(name):
    from scripts.probe_asset_set import family as base
    group = base(name)
    if group in ('Q', 'K'):
        if name.endswith('_A'):
            return group + '_A'
        if name.endswith('_B'):
            return group + '_B'
        raise ValueError('unknown adapter parameter ' + name)
    return group


def _sumsq(tensor):
    import torch
    flat = tensor.detach().reshape(-1)
    return sum(float(torch.linalg.vector_norm(c, dtype=torch.float64)) ** 2 for c in flat.split(CHUNK)) if flat.numel() else 0.


def _delta_stats(new, old):
    """Chunked ||new-old||^2, ||old||^2, ||new||^2, max|new-old| and nonzero count (CPU)."""
    import torch
    d2 = o2 = n2 = 0.; dmax = 0.; moved = 0
    for a, b in zip(old.detach().reshape(-1).split(CHUNK), new.detach().reshape(-1).split(CHUNK)):
        d = b - a
        d2 += float(torch.linalg.vector_norm(d, dtype=torch.float64)) ** 2
        o2 += float(torch.linalg.vector_norm(a, dtype=torch.float64)) ** 2
        n2 += float(torch.linalg.vector_norm(b, dtype=torch.float64)) ** 2
        if d.numel():
            dmax = max(dmax, float(d.abs().max())); moved += int((d != 0).sum())
    return d2, o2, n2, dmax, moved


def lowrank_delta_norm(b_new, a_new, b_old, a_old, scale=1.):
    """Exact ||scale*(B'A' - BA)||_F via the Gram trick (U=[B',-B], V=[A';A]); float64, no dense product."""
    import torch
    u = torch.cat((b_new.double(), -b_old.double()), dim=1)
    v = torch.cat((a_new.double(), a_old.double()), dim=0)
    value = float(((u.T @ u) * (v @ v.T)).sum())
    return abs(scale) * math.sqrt(max(value, 0.))


def lowrank_norm(b, a, scale=1.):
    import torch
    value = float(((b.double().T @ b.double()) * (a.double() @ a.double().T)).sum())
    return abs(scale) * math.sqrt(max(value, 0.))


def relative_update(delta_norm, old_norm, new_norm):
    """||dp|| / max(||p_old||, ||p_new||): defined (=1 on the first move) for zero-initialized tensors."""
    denominator = max(old_norm, new_norm)
    return None if denominator == 0 else delta_norm / denominator


# ---------------------------------------------------------------- rate-scaled, instrumented optimizer

class DiagnosticSetAdamW(SetGPUAccumulatedCPUAdamW):
    """The pair trainer optimizer with a branch learning-rate scale and read-only CPU instrumentation.

    Groups, membership, decay, betas, eps, normalization, clipping and step are inherited unchanged;
    only each group's lr (preset x scale) and its validation differ. Instrumentation reads the CPU
    accumulators after normalization/clipping and keeps one reusable CPU snapshot of the CPU masters;
    it never touches device gradients, RNG or modes (bitwise-equality tested on the CPU double).
    """

    def __init__(self, model, *, rate_scale, instrument=True):
        self.rate_scale = rate_scale
        self.rates = rates(rate_scale)
        super().__init__(model)
        for group in self.optimizer.param_groups:
            group['lr'] = self.rates[group['group_name']]
        self._validate_native(self.param_groups)
        self.instrument = bool(instrument)
        self.last_instrumentation = None
        self._snapshot = None

    def metadata(self):
        result = super().metadata()
        result.update(diagnostic_rate_scale=self.rate_scale, diagnostic_learning_rates=dict(self.rates),
                      checkpoint='never; incompatible with production resume by construction')
        return result

    def _validate_native(self, groups, saved=False):
        if saved:
            raise ValueError('diagnostic optimizer state is never saved or restored')
        if len(groups) != 3:
            raise ValueError('AdamW group count differs')
        for i, (family_, names) in enumerate(self.group_names.items()):
            g = groups[i]
            if (g.get('group_name'), g.get('lr'), g.get('weight_decay'), tuple(g.get('betas', ())), g.get('eps'),
                    g.get('foreach')) != (family_, self.rates[family_], .0001, (.9, .999), 1e-8, False):
                raise ValueError('diagnostic AdamW group/rate/preset changed')
            for key in ('amsgrad', 'maximize', 'capturable', 'differentiable', 'fused'):
                if g.get(key) not in (False, None):
                    raise ValueError('AdamW execution option changed')
            wanted = [s for n, _, s in self.pairs if n in names]
            if len(g['params']) != len(wanted) or any(a is not b for a, b in zip(g['params'], wanted)):
                raise ValueError('AdamW parameter membership differs')

    def state_dict(self):
        raise RuntimeError('diagnostic optimizer state is never checkpointed')

    def load_state_dict(self, state):
        raise RuntimeError('diagnostic optimizer never resumes from a checkpoint')

    def step(self):
        if not self.instrument:
            return super().step()
        started = time.monotonic()
        self.finalize_gradients()          # idempotent: train_update already finalized via gradients()
        gradients = {}
        for name, _, shadow in self.pairs:
            f = family(name)
            gradients[f] = gradients.get(f, 0.) + _sumsq(shadow.grad)
        if self._snapshot is None:
            self._snapshot = [shadow.detach().clone() for _, _, shadow in self.pairs]
        else:
            for buffer, (_, _, shadow) in zip(self._snapshot, self.pairs):
                buffer.copy_(shadow.detach())
        before = time.monotonic()
        super().step()
        after = time.monotonic()
        self.last_instrumentation = self._record(gradients)
        self.last_instrumentation['seconds'] = dict(pre_step=before - started, post_step=time.monotonic() - after)

    def _record(self, gradients):
        clip_limits = dict(mean_shared=self.mean_clip, variance=self.variance_clip)
        clip = {}
        for key, limit in clip_limits.items():
            total = float(self.last_clip_norms[key])
            coefficient = min(1., limit / (total + 1e-6))
            clip[key] = dict(pre_clip_norm=total, max_norm=limit, clipped=total > limit, coefficient=coefficient)
        groups = {}
        per = {}
        lora = {}
        steps = sorted({int(s['step']) for s in self.state.values()})
        for (name, _, shadow), old in zip(self.pairs, self._snapshot):
            f = family(name)
            d2, o2, n2, dmax, moved = _delta_stats(shadow, old)
            entry = per.setdefault(f, dict(tensors=0, elements=0, update_sumsq=0., old_sumsq=0., new_sumsq=0.,
                                           update_max_abs=0., moved_elements=0))
            entry['tensors'] += 1; entry['elements'] += shadow.numel(); entry['update_sumsq'] += d2
            entry['old_sumsq'] += o2; entry['new_sumsq'] += n2; entry['update_max_abs'] = max(entry['update_max_abs'], dmax)
            entry['moved_elements'] += moved
            if f.endswith('_A') or f.endswith('_B'):
                layer, which = name.split('.')[2], name.rsplit('.', 1)[1]
                lora.setdefault((layer, which[0]), {})[which[2]] = (shadow.detach(), old)
        rate_of = {}
        for group, names in self.group_names.items():
            for n in names:
                rate_of[family(n)] = self.rates[group]
        clip_of = lambda f: 'variance' if f == 'variance' else 'mean_shared'
        for f, e in per.items():
            update, old_norm, new_norm = math.sqrt(e['update_sumsq']), math.sqrt(e['old_sumsq']), math.sqrt(e['new_sumsq'])
            post = math.sqrt(gradients.get(f, 0.))
            coefficient = clip[clip_of(f)]['coefficient']
            lr = rate_of[f]
            groups[f] = dict(
                tensors=e['tensors'], elements=e['elements'], learning_rate=lr, clip_group=clip_of(f),
                gradient_norm_post_clip=post, gradient_norm_pre_clip_derived=post / coefficient if coefficient > 0 else None,
                parameter_norm_before=old_norm, parameter_norm_after=new_norm, update_norm=update,
                relative_update=relative_update(update, old_norm, new_norm),
                update_rms=update / math.sqrt(e['elements']), update_rms_over_lr=update / math.sqrt(e['elements']) / lr,
                update_max_abs=e['update_max_abs'], update_max_abs_over_lr=e['update_max_abs'] / lr,
                moved_fraction=e['moved_elements'] / e['elements'],
                zero_initialized_before=old_norm == 0)
        adapters = None
        if lora:
            q2 = k2 = 0.; prod_q2 = prod_k2 = 0.; worst = (0., None)
            for (layer, which), parts in sorted(lora.items()):
                (a_new, a_old), (b_new, b_old) = parts['A'], parts['B']
                delta = lowrank_delta_norm(b_new, a_new, b_old, a_old)
                total = lowrank_norm(b_new, a_new)
                if which == 'q':
                    q2 += delta ** 2; prod_q2 += total ** 2
                else:
                    k2 += delta ** 2; prod_k2 += total ** 2
                if delta > worst[0]:
                    worst = (delta, '%s.%s' % (layer, which))
            adapters = dict(
                scale='alpha/rank = 1', effective_delta_w_norm_q=math.sqrt(q2), effective_delta_w_norm_k=math.sqrt(k2),
                effective_w_norm_after_q=math.sqrt(prod_q2), effective_w_norm_after_k=math.sqrt(prod_k2),
                largest_layer_delta_w_norm=worst[0], largest_layer=worst[1],
                delta_b_norm=math.sqrt(per.get('Q_B', {}).get('update_sumsq', 0.) + per.get('K_B', {}).get('update_sumsq', 0.)),
                definition='||(B\'A\' - BA)||_F per layer and projection, exact via the rank-16 Gram identity, '
                           'combined in quadrature; zero-initialized B makes ||BA|| = 0 before the first update')
        return dict(clip=clip, clip_semantics='once per update on the accumulated normalized gradient',
                    families=groups, lora=adapters, optimizer_steps=steps,
                    rate_groups={g: dict(learning_rate=self.rates[g], families=sorted({family(n) for n in names}))
                                 for g, names in self.group_names.items()},
                    definitions=dict(pre_clip_derived='post-clip family norm / clip coefficient of its clip group',
                                     relative_update='||dp|| / max(||p_old||, ||p_new||)',
                                     update_rms_over_lr='Adam-normalized step: ~1 on the first AdamW step'))


# ---------------------------------------------------------------- measurement

def summarize(mu, rho, target, valid, available, products, variance_floor=VARIANCE_FLOOR):
    """Per asset/horizon summaries (float64, CPU) of [n,N,H] arrays; invalid cells never enter arithmetic."""
    mu = np.asarray(mu, dtype=np.float64); rho = np.asarray(rho, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool); available = np.asarray(available, dtype=bool)
    cells = np.broadcast_to(available[..., None], mu.shape)
    nonfinite_mu = int((~np.isfinite(mu) & cells).sum()); nonfinite_rho = int((~np.isfinite(rho) & cells).sum())
    safe_rho = np.where(cells & np.isfinite(rho), rho, 0.).astype(np.float32)
    import torch
    from .mean_variance import variance_from_rho
    variance = variance_from_rho(torch.from_numpy(safe_rho), variance_floor).numpy().astype(np.float64)
    y = np.where(valid, np.nan_to_num(np.asarray(target, dtype=np.float64)), 0.)
    m = np.where(valid, np.nan_to_num(mu), 0.)
    v = np.where(valid, variance, 1.)
    r2 = np.where(valid, (y - m) ** 2, 0.)
    point = .5 * r2
    uncertainty = np.where(valid, .5 * (np.log(v) + r2 / v), 0.)
    n = valid.sum(axis=0)
    def per(values, reducer='mean'):
        out = {}
        for j, p in enumerate(products):
            row = []
            for k in range(values.shape[2]):
                sel = valid[:, j, k]
                if not sel.any():
                    row.append(None); continue
                x = values[:, j, k][sel]
                row.append(float(x.mean()) if reducer == 'mean' else float(x.min()) if reducer == 'min'
                           else float(x.max()) if reducer == 'max' else float(np.sqrt((x ** 2).mean())))
            out[p] = row
        return out
    total = int(n.sum())
    floor_hits = (variance <= variance_floor * (1 + FLOOR_PROXIMITY)) & valid
    return dict(
        valid_cells=total, valid_cells_by_asset_horizon={p: n[j].tolist() for j, p in enumerate(products)},
        point=float(point.sum() / total) if total else None, uncertainty=float(uncertainty.sum() / total) if total else None,
        point_by_asset_horizon=per(point), uncertainty_by_asset_horizon=per(uncertainty),
        residual_rms_by_asset_horizon=per(np.sqrt(r2), 'rms'), target_rms_by_asset_horizon=per(y, 'rms'),
        predicted_mean_by_asset_horizon=per(m), predicted_mean_rms_by_asset_horizon=per(m, 'rms'),
        predicted_variance_mean_by_asset_horizon=per(v), predicted_variance_min_by_asset_horizon=per(v, 'min'),
        predicted_variance_max_by_asset_horizon=per(v, 'max'),
        variance_floor=variance_floor, floor_proximity=FLOOR_PROXIMITY,
        cells_at_variance_floor=int(floor_hits.sum()),
        minimum_variance_minus_floor=float((v[valid] - variance_floor).min()) if total else None,
        nonfinite=dict(mean=nonfinite_mu, rho=nonfinite_rho), finite=nonfinite_mu == 0 and nonfinite_rho == 0,
        note='fit-only; standardized target units; uncertainty may be negative; not a forecast evaluation')


def _targets(sets, origins):
    target = np.zeros((len(origins), len(sets.products), len(C.HORIZONS)), dtype=np.float32)
    valid = np.zeros(target.shape, dtype=bool); available = np.zeros(target.shape[:2], dtype=bool)
    for start in range(0, len(origins), M.MAX_BATCH_ORIGINS):
        b = sets.batch('fit', origins[start:start + M.MAX_BATCH_ORIGINS])
        stop = start + len(b['origin'])
        valid[start:stop] = b['target_valid'] & b['input_available'][..., None]
        target[start:stop] = np.where(valid[start:stop], b['targets'], 0.)
        available[start:stop] = b['input_available']
    return target, valid, available


def _predictions_sha(mu, rho):
    return hashlib.sha256(np.ascontiguousarray(mu, dtype=np.float32).tobytes()
                          + np.ascontiguousarray(rho, dtype=np.float32).tobytes()).hexdigest()


def measure(model, sets, origins, *, registry_keys=P.PAIR_REGISTRY, device='cpu', check=_noop, synchronize=_noop,
            clock=time.monotonic, keep=False):
    """Deterministic same-example measurement; read-only on weights, optimizer, sampler, RNG and modes."""
    import torch
    origins = [int(o) for o in origins]
    if not origins or len(set(origins)) != len(origins):
        raise ValueError('nonempty duplicate-free origins required')
    modes = {name: m.training for name, m in model.named_modules()}
    state = rng_state()
    grad_enabled = torch.is_grad_enabled()
    mus, rhos = [], []
    try:
        model.eval()
        with torch.no_grad():
            check(); synchronize(); started = clock()
            for origin in origins:
                check()
                inputs = P.arm_inputs(sets.batch('fit', [origin]), CONTEXT, registry_keys, device)
                mu, rho = model(inputs['features'], inputs['asset_ids'], inputs['input_available'])
                mus.append(mu.detach().float().cpu().numpy()[0]); rhos.append(rho.detach().float().cpu().numpy()[0])
                del inputs, mu, rho
            synchronize(); seconds = clock() - started
    finally:
        for name, m in model.named_modules():
            m.train(modes[name])
        restore_rng(state)
        torch.set_grad_enabled(grad_enabled)
    mu, rho = np.stack(mus), np.stack(rhos)
    target, valid, available = _targets(sets, origins)
    result = dict(origins=len(origins), origins_sha256=P._array_sha(origins), mode='eval/no_grad',
                  predictions_sha256=_predictions_sha(mu, rho), seconds=seconds,
                  **summarize(mu, rho, target, valid, available, sets.products))
    if not result['finite']:
        raise FloatingPointError('nonfinite prediction in a diagnostic measurement')
    return (result, (mu, rho)) if keep else result


class AccumulationRecorder:
    """Read-only forward hook: the training-mode predictions of each microstep (6 values, CPU)."""

    def __init__(self, sets, origins):
        self.sets, self.origins = sets, [int(o) for o in origins]
        self.target, self.valid, self.available = _targets(sets, self.origins)
        self.mu, self.rho, self.handle = [], [], None

    def __enter__(self):
        return self

    def attach(self, model):
        def hook(_module, _args, output):
            mu, rho = output
            self.mu.append(mu.detach().float().cpu().numpy()[0]); self.rho.append(rho.detach().float().cpu().numpy()[0])
        self.handle = model.register_forward_hook(hook)
        return self

    def __exit__(self, *_exc):
        if self.handle is not None:
            self.handle.remove(); self.handle = None

    def summary(self, fit_objective):
        if len(self.mu) != len(self.origins):
            raise RuntimeError('accumulation recorder saw %d forwards for %d microsteps' % (len(self.mu), len(self.origins)))
        mu, rho = np.stack(self.mu), np.stack(self.rho)
        result = summarize(mu, rho, self.target, self.valid, self.available, self.sets.products)
        result.update(mode='training (accumulation forward at the pre-update parameters; backbone eval)',
                      origins=len(self.origins), origins_sha256=P._array_sha(self.origins),
                      trainer_fit_objective=fit_objective,
                      consistency_max_abs=max(abs(result['point'] - fit_objective['point']),
                                              abs(result['uncertainty'] - fit_objective['uncertainty'])),
                      consistency_note='float64 recomputation from captured float32 predictions vs the trainer sums')
        if not result['finite']:
            raise FloatingPointError('nonfinite training-mode prediction')
        return result


# ---------------------------------------------------------------- reset proof

def reset_record(model, optimizer, rng_before):
    import torch
    return dict(
        rng_sha256_before_construction=rng_before, rng_sha256_after_construction=rng_sha256(),
        initial_trainables_sha256=P._optimizer_fingerprint(optimizer),
        model_equals_cpu_masters=T._masters_match(optimizer),
        optimizer_state_empty=not optimizer.state, optimizer_microsteps=optimizer.timings['microsteps'],
        pending_microsteps=optimizer.pending_microsteps, valid_cells=optimizer.valid_cells,
        gradients_absent=all(p.grad is None and s.grad is None for _, p, s in optimizer.pairs),
        forward_hooks=sum(len(m._forward_hooks) for m in model.modules()),
        param_groups=[dict(group=g['group_name'], lr=g['lr'], weight_decay=g['weight_decay'], betas=list(g['betas']),
                           eps=g['eps'], parameters=len(g['params'])) for g in optimizer.param_groups],
        trainable_names_sha256=hashlib.sha256('\n'.join(n for n, _, _ in optimizer.pairs).encode()).hexdigest(),
        sampler=dict(position=0, rule='plan batches; no cursor carried between branches'),
        training_mode=model.training, grad_enabled=torch.is_grad_enabled())


RESET_KEYS = ('rng_sha256_before_construction', 'rng_sha256_after_construction', 'initial_trainables_sha256',
              'optimizer_state_empty', 'optimizer_microsteps', 'pending_microsteps', 'valid_cells', 'gradients_absent',
              'forward_hooks', 'trainable_names_sha256', 'sampler', 'training_mode', 'grad_enabled')


# ---------------------------------------------------------------- admission

def sequence_estimate():
    update = CONTINGENCY * T.UPDATE_SECONDS_ESTIMATE[ARM]
    evaluation = CONTINGENCY * EVALUATION_SECONDS
    instrumentation = CONTINGENCY * INSTRUMENTATION_SECONDS
    per_update = evaluation + update + instrumentation + 2 * evaluation
    branch = CONSTRUCTION_SECONDS + RESET_PROOF_SECONDS + evaluation + UPDATES_PER_BRANCH * per_update
    between = DESTROY_SECONDS + CONTINGENCY * FROZEN_CHECK_SECONDS
    return dict(parts=dict(per_update=per_update, branch=branch, between_branches=between),
                total=2 * branch + between,
                basis='prior measurements x %.2f contingency; estimate, not a benchmark' % CONTINGENCY)


def admit(need, deadline, clock):
    left = deadline - clock()
    return dict(required_seconds=need, seconds_left=_finite(left), admitted=left >= need)


# ---------------------------------------------------------------- the diagnostic

def run_diagnostic(*, sets, plan, build_model, release, report, commit, config=None, device='cpu', check=_noop,
                   synchronize=_noop, clock=time.monotonic, deadline=math.inf, frozen_check=None,
                   frozen_reference=None, memory_window=None, build_optimizer=None):
    """Branches A then B, two updates each, with same-example measurements; never retried or checkpointed."""
    import torch
    config = check_config(diagnostic_config() if config is None else config)
    if plan.get('config_sha256') != P.digest(config) or plan.get('schema') != PLAN_SCHEMA:
        raise ValueError('diagnostic plan is bound to a different config')
    build_optimizer = build_optimizer or (lambda model, scale: DiagnosticSetAdamW(model, rate_scale=scale))
    report.update(plan_sha256=P.digest(plan), config_sha256=P.digest(config), kind=KIND, label=LABEL,
                  branches={}, stop_reasons=[], scratch_updates=0, promotion=False, pilot_progress=False,
                  checkpoints_written=0)
    commit()                                         # the frozen plan is bound before any measurement
    estimate = sequence_estimate()
    # Branch A must fit to start; B is admitted later from A's measured duration. The full projection
    # is recorded so an incomplete outcome is visible in advance; nothing is shortened to fit.
    report['admission'] = dict(admit(estimate['parts']['branch'], deadline, clock), estimate=estimate,
                               complete_comparison_projected=admit(estimate['total'], deadline, clock)['admitted'],
                               rule='start only if branch A (two updates and measurements) fits')
    commit()
    if not report['admission']['admitted']:
        report['stop_reasons'].append('insufficient_budget_for_branch_A')
        return _finish(report, commit)
    initial_rng = rng_state()
    reference = None
    measured_update = None
    stop = False
    for index, (name, scale) in enumerate(BRANCHES):
        branch = report['branches'].setdefault(name, dict(rate_scale=scale, learning_rates=rates(scale),
                                                          status='pending', updates=[], completed_updates=0))
        if index:
            per_update = (CONTINGENCY * measured_update if measured_update is not None else estimate['parts']['per_update'])
            need = (CONSTRUCTION_SECONDS + RESET_PROOF_SECONDS + CONTINGENCY * EVALUATION_SECONDS
                    + UPDATES_PER_BRANCH * per_update + (CONTINGENCY * FROZEN_CHECK_SECONDS if frozen_check else 0.))
            branch['admission'] = admit(need, deadline, clock)
            commit()
            if not branch['admission']['admitted']:
                branch['status'] = 'not_admitted'
                report['stop_reasons'].append('branch_%s:insufficient_budget' % name)
                break
            if frozen_check is not None:
                t = clock(); value = frozen_check()
                report['frozen_between_branches'] = dict(sha256=value, seconds=clock() - t,
                                                         unchanged=value == frozen_reference)
                commit()
                if value != frozen_reference:
                    raise RuntimeError('frozen base changed between branches')
        release()
        restore_rng(initial_rng)
        before = rng_sha256()
        branch['status'] = 'constructing'; commit()
        t = clock(); model = build_model(RANK); optimizer = build_optimizer(model, scale)
        branch['construction_seconds'] = clock() - t
        if model.config.adapter_rank != RANK or tuple(model.registry.keys) != tuple(sets.registry_keys):
            raise ValueError('diagnostic model must be the rank-8 pair model')
        optimizer.progress_callback = lambda _: check()
        if [g['lr'] for g in optimizer.param_groups] != [rates(scale)[g['group_name']] for g in optimizer.param_groups]:
            raise RuntimeError('branch learning rates differ from the plan')
        t = clock(); proof = reset_record(model, optimizer, before); proof['seconds'] = clock() - t
        branch['reset'] = proof
        if not (proof['model_equals_cpu_masters'] and proof['optimizer_state_empty'] and proof['gradients_absent']
                and proof['forward_hooks'] == 0 and proof['pending_microsteps'] == 0):
            raise RuntimeError('fresh branch state required')
        if reference is not None:
            equal = {k: proof[k] == reference[k] for k in RESET_KEYS}
            groups_equal = [dict(g, lr=None) for g in proof['param_groups']] == [dict(g, lr=None) for g in reference['param_groups']]
            branch['reset_equality'] = dict(fields=equal, param_groups_except_lr_equal=groups_equal,
                                            all_equal=all(equal.values()) and groups_equal)
            if not branch['reset_equality']['all_equal']:
                branch['status'] = 'failed_reset_equality'; commit()
                raise RuntimeError('branch reset equality failed: ' + repr(equal))
        else:
            reference = proof
        model.train(); model.backbone.eval()
        commit()
        window = memory_window() if memory_window is not None else None
        branch['status'] = 'measuring_initialization'
        branch['monitor_initial'], init_predictions = measure(
            model, sets, plan['monitor']['origins'], registry_keys=sets.registry_keys, device=device, check=check,
            synchronize=synchronize, clock=clock, keep=True)
        if index == 0:
            report['initial_monitor_predictions'] = branch['monitor_initial']['predictions_sha256']
            initial_predictions = init_predictions
        else:
            errors = [float(np.max(np.abs(a - b))) for a, b in zip(initial_predictions, init_predictions)]
            branch['initial_prediction_equality'] = dict(
                max_abs=errors, values_equal=all(e == 0 for e in errors),
                bytes_equal=branch['monitor_initial']['predictions_sha256'] == report['initial_monitor_predictions'])
        commit()
        for u, record in enumerate(plan['batches'], 1):
            per_update = (CONTINGENCY * measured_update if measured_update is not None else estimate['parts']['per_update'])
            entry = dict(update=u, origins_sha256=record['origins_sha256'], admission=admit(per_update, deadline, clock))
            branch['updates'].append(entry); commit()
            if not entry['admission']['admitted']:
                entry['status'] = 'not_admitted'
                report['stop_reasons'].append('branch_%s:update_%d:insufficient_budget' % (name, u)); stop = True
                break
            started = clock()
            entry['subset_before'] = measure(model, sets, record['subset']['origins'], registry_keys=sets.registry_keys,
                                             device=device, check=check, synchronize=synchronize, clock=clock)
            commit()
            model.train(); model.backbone.eval()
            entry['status'] = 'accumulating'; state = entry.setdefault('accumulation_state', {}); commit()
            recorder = AccumulationRecorder(sets, record['origins'])
            reserve = CONTINGENCY * (INSTRUMENTATION_SECONDS + 2 * EVALUATION_SECONDS)
            try:
                with recorder.attach(model):
                    result = T.train_update(model, optimizer, sets, record['origins'], CONTEXT,
                                            registry_keys=sets.registry_keys, device=device, check=check,
                                            synchronize=synchronize, clock=clock, deadline=deadline,
                                            reserve_seconds=reserve, state=state)
            except P.InsufficientBudget as error:
                entry.update(status='discarded_insufficient_budget', estimate=error.record, optimizer_stepped=False,
                             gradients_discarded=bool(state.get('gradients_discarded')))
                report['stop_reasons'].append('branch_%s:update_%d:insufficient_budget_during_accumulation' % (name, u))
                stop = True
                break
            except BaseException as error:
                entry.update(status='failed', error_type=type(error).__name__, error=str(error),
                             optimizer_stepped=bool(state.get('optimizer_stepped')),
                             gradients_discarded=state.get('gradients_discarded'))
                branch['status'] = 'failed'; commit()
                raise
            if (result['origins'] != record['count'] or result['valid_cells'] != record['valid_cells']
                    or result['valid_cells_by_asset_horizon'] != record['valid_cells_by_asset_horizon']
                    or result['optimizer_steps_after'] != [u]):
                raise RuntimeError('update %d did not consume the planned origins/cells or step once' % u)
            report['scratch_updates'] += 1
            if report['scratch_updates'] > config['scratch_updates_maximum']:
                raise RuntimeError('scratch update cap exceeded')
            entry.update(status='committed_in_memory', trainer=result, instrumentation=optimizer.last_instrumentation,
                         accumulation=recorder.summary(result['fit_objective']))
            commit()
            entry['subset_after'] = measure(model, sets, record['subset']['origins'], registry_keys=sets.registry_keys,
                                            device=device, check=check, synchronize=synchronize, clock=clock)
            entry['monitor_after'] = measure(model, sets, plan['monitor']['origins'], registry_keys=sets.registry_keys,
                                             device=device, check=check, synchronize=synchronize, clock=clock)
            entry['same_example'] = dict(
                subset_point_before=entry['subset_before']['point'], subset_point_after=entry['subset_after']['point'],
                subset_uncertainty_before=entry['subset_before']['uncertainty'],
                subset_uncertainty_after=entry['subset_after']['uncertainty'],
                note='same origins, same labels/masks, eval mode; before = pre-update parameters')
            entry['status'] = 'completed'; entry['seconds'] = clock() - started
            measured_update = entry['seconds']
            branch['completed_updates'] = u
            commit()
        if window is not None:
            branch['memory'] = window()
        branch['status'] = 'completed' if branch['completed_updates'] == UPDATES_PER_BRANCH else 'incomplete'
        commit()
        # ---- destroy the branch's trainables, optimizer (moments, snapshot) and recorder.
        t = clock()
        refs = [weakref.ref(model), weakref.ref(optimizer)]
        model = optimizer = recorder = None
        release(); gc.collect()
        if any(r() is not None for r in refs):
            raise RuntimeError('destroy incomplete: branch model/optimizer still referenced')
        branch['destroy_seconds'] = clock() - t
        commit()
        if stop:
            break
    return _finish(report, commit)


def _finish(report, commit):
    done = {n: (report['branches'].get(n) or {}).get('completed_updates', 0) for n, _ in BRANCHES}
    complete = all(v == UPDATES_PER_BRANCH for v in done.values())
    report['comparison'] = dict(
        status='complete' if complete else 'incomplete', completed_updates=done,
        reasons=list(report['stop_reasons']),
        label=('complete: both branches finished both updates with every measurement' if complete else
               'INCOMPLETE: completed measurements are preserved; no A/B conclusion beyond the observed same-example '
               'pairs; no smaller batch, deadline extension or partial-update substitution'))
    report['status'] = 'passed' if complete else 'stopped_incomplete'
    commit()
    return report
