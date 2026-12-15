"""Bounded full-model update-stability diagnostic v3 of the BTC/ETH pair trainer: branches B and C.

An adaptation of the reviewed v2 diagnostic (crypto_predictor/pair_diagnostic.py, imported unchanged; its
signed bytes are bound by live v2 receipts). Only the branch rates, the added CPU-side summaries and the
pre-specified (self-attested, hash-frozen; not preregistered) decision rule differ; plan inputs, objective, optimizer,
clipping, normalization, detach paths, precision, measurement protocol, reset proof and admission are v2's.

  arm        d_joint_qk_lora8 (joint position-free set + rank-8 Q/K LoRA), NF4/BF16 frozen backbone, FP32
             trainables, microbatch 1, effective batch 256, plain AdamW, existing clipping, no warm-up/cap
  rates      A = authoritative trainer rates (crypto_predictor/highres_memory.py ADAMW_PRESET, consumed by
             SetGPUAccumulatedCPUAdamW): encoder 3e-4, mean 3e-4, variance 1e-4 (A is NOT run here)
             B = 0.1 x A (IEEE double): 2.9999999999999997e-05 / 2.9999999999999997e-05 / 1e-05 (v2 branch B)
             C = 0.1 x B (IEEE double): 3e-06 / 3e-06 / 1.0000000000000002e-06 (= 0.01 x A up to 1 ulp)
  order      B then C, each from the ORIGINAL seed-7 scratch initialization with identical optimizer, RNG and
             sampler state; both consume the v2 batches (086a54ea..., 800a2d69...) in the same order
  measure    v2 protocol: fixed 32-origin FIT monitor at init and after each update; 32-origin training subset
             of each update immediately before and after it (eval mode, no_grad, deterministic); training-mode
             accumulation loss of the full batch recorded separately; primary diagnostic = identical-example
             POINT loss; uncertainty loss reported separately and never used for the outcome
  decision   DECISION_CRITERIA (fixed before any v3 result; bound into config and frozen plan by digest),
             with explicit incomplete / invalid / inconclusive outcomes

Nothing here is a forecasting result, pilot progress, a pilot initialization, a promotion or an arm
selection; no checkpoint is written; at most two complete scratch updates per branch.
"""
from __future__ import annotations

import copy
import gc
import math
import time
import weakref

import numpy as np

from . import pair_diagnostic as D
from . import pair_diagnostic_v3_instrument as I
from . import pair_preflight as P
from . import pair_trainer as T
from .asset_set_optim import SetGPUAccumulatedCPUAdamW
from .highres_memory import ADAMW_PRESET

SCHEMA = 'pair_diagnostic_v3_config_v1'
PLAN_SCHEMA = 'pair_diagnostic_v3_plan_v1'
FROZEN_SCHEMA = 'pair_diagnostic_v3_frozen_plan_v1'
KIND = 'scratch_update_stability_diagnostic_v3_effective_batch_256'
LABEL = ('fit-only scratch update-stability diagnostic v3: branches B (0.1x approved rates) and C (0.1x B = 0.01x '
         'approved), two complete 256-set updates each from the original seed-7 initialization; not pilot progress, '
         'not a forecast evaluation or arm selection, never promoted, never a pilot initialization')
ARM = D.ARM
CONTEXT, RANK = D.CONTEXT, D.RANK
UPDATES_PER_BRANCH = D.UPDATES_PER_BRANCH
EFFECTIVE_BATCH = D.EFFECTIVE_BATCH
MONITOR_ORIGINS = D.MONITOR_ORIGINS
SUBSET_ORIGINS = D.SUBSET_ORIGINS
EXPECTED_BATCH_SHA256 = D.EXPECTED_BATCH_SHA256
VARIANCE_FLOOR = D.VARIANCE_FLOOR
FAMILIES = D.FAMILIES
PLAN_DOCUMENT = 'docs/PAIR_DIAGNOSTIC_V3_PLAN.md'
DIAGNOSTIC_SOURCES = ('crypto_predictor/pair_diagnostic_v3.py', 'crypto_predictor/pair_diagnostic_v3_instrument.py',
                      'scripts/pair_diagnostic_v3.py', 'tests/test_pair_diagnostic_v3.py', PLAN_DOCUMENT)
# Exact reviewed scope a v3 PASS receipt and the frozen plan bind: the v3 files plus every reused v2 source.
SOURCES = DIAGNOSTIC_SOURCES + tuple(s for s in D.SOURCES if s not in DIAGNOSTIC_SOURCES)

# ---------------------------------------------------------------- rates (authoritative source, asserted)

RATE_SOURCE = dict(
    path='crypto_predictor/highres_memory.py', symbol="ADAMW_PRESET['learning_rates']",
    consumer=('crypto_predictor/asset_set_optim.py SetGPUAccumulatedCPUAdamW: native torch AdamW param_groups '
              'lr = ADAMW_PRESET rate of the group (encoder / mean / variance)'),
    recorded=('runs/pair-diagnostic-v2/actual-diagnostic/manifest.json branches.A.learning_rates and '
              'branches.A.reset.param_groups (encoder 173, mean 2, variance 2 parameters)'),
    rate_groups=dict(encoder='encoder.*, asset_embedding.* (identity), token_norm.*, attention.adapters.* (Q/K LoRA)',
                     mean='head.mean_head.*', variance='head.variance_head.*'))
AUTHORITATIVE_A_RATES = {'encoder': 0.0003, 'mean': 0.0003, 'variance': 0.0001}
BRANCHES = (('B', (0.1,)), ('C', (0.1, 0.1)))      # chained multipliers applied to A in IEEE double
NOMINAL_SCALE_OF_A = {'B': 0.1, 'C': 0.01}
EXPECTED_RATES = {'B': {'encoder': 2.9999999999999997e-05, 'mean': 2.9999999999999997e-05, 'variance': 1e-05},
                  'C': {'encoder': 3e-06, 'mean': 3e-06, 'variance': 1.0000000000000002e-06}}
SCRATCH_UPDATES_MAXIMUM = UPDATES_PER_BRANCH * len(BRANCHES)


def rates(branch):
    """Per rate group learning rates of a branch: A x each chained multiplier (IEEE double), asserted."""
    multipliers = dict(BRANCHES).get(branch)
    if multipliers is None:
        raise ValueError('only branches B and C exist in v3')
    if ADAMW_PRESET['learning_rates'] != AUTHORITATIVE_A_RATES:
        raise RuntimeError('authoritative trainer rates changed; v3 plan is void')
    result = dict(ADAMW_PRESET['learning_rates'])
    for multiplier in multipliers:
        result = {group: float(rate * multiplier) for group, rate in result.items()}
    if result != EXPECTED_RATES[branch]:
        raise RuntimeError('branch rate arithmetic differs from the recorded values')
    return result


def rate_arithmetic():
    """Recorded multiplier arithmetic: products, ratios, the 1-ulp C vs 0.01 x A difference, fp32 decay."""
    import numpy as _np
    a, b, c = AUTHORITATIVE_A_RATES, rates('B'), rates('C')
    groups = {}
    for g in a:
        direct = float(a[g] * 0.01)
        groups[g] = dict(A=a[g], B=b[g], C=c[g], B_over_A=b[g] / a[g], C_over_B=c[g] / b[g], C_over_A=c[g] / a[g],
                         C_equals_B_times_0_1=c[g] == float(b[g] * 0.1), A_times_0_01=direct,
                         C_minus_A_times_0_01_ulps=(c[g] - direct) / math.ulp(direct),
                         fp32_decay_factor_is_one=bool(_np.float32(1. - c[g] * ADAMW_PRESET['weight_decay']) == 1.),
                         B_fp32_decay_factor_is_one=bool(_np.float32(1. - b[g] * ADAMW_PRESET['weight_decay']) == 1.))
    ratios = {n: dict(encoder_over_variance=r['encoder'] / r['variance'], mean_over_variance=r['mean'] / r['variance'],
                      encoder_over_mean=r['encoder'] / r['mean']) for n, r in (('A', a), ('B', b), ('C', c))}
    return dict(groups=groups, group_ratios=ratios,
                rule='C = (A x 0.1) x 0.1 in IEEE double, i.e. exactly 0.1 x B; it may differ from A x 0.01 by 1 ulp',
                weight_decay=ADAMW_PRESET['weight_decay'],
                decay_note=('decoupled decay multiplies FP32 masters by fp32(1 - lr x 1e-4); at B and C this factor '
                            'rounds to exactly 1, so decay is numerically inactive in both branches (unchanged '
                            'preset, recorded; it was already inactive in v2 branch B)'))


# ---------------------------------------------------------------- v2 evidence reused (read-only, bound by sha256)

V2_REFERENCE = dict(
    manifest='runs/pair-diagnostic-v2/actual-diagnostic/manifest.json',
    manifest_sha256='cba475cb188e1efc11c08d1ffc2959c463eb2b1c934e18c38eb31ac5c67d0e4b',
    dry_run='runs/pair-diagnostic-v2/dry-run.json',
    dry_run_sha256='4633e209da9aecc936c61f4ede6fda4fd6ea345f7f90cc91276157f92e9b8111',
    plan_sha256='b99a86fa3a4ef6fdc44ed81b00dff20c7dd54a1341cbaf66c20bbc803a690521',
    config_sha256='7b0a9f72b33ad899bf8b9f8d2f307c037f836d34e3e7d44d5c5c2c9d07bafdd1',
    branch='B', learning_rates=EXPECTED_RATES['B'], learning_rates_A=AUTHORITATIVE_A_RATES,
    monitor_initial=dict(point=1.1428562287417119, uncertainty=1.1428562287417119,
                         predictions_sha256='6178da2191e84f995e63136d244343c13c4d6b2920f5ac4a7d0cb1d17bedfcb5'),
    updates=[
        dict(update=1, valid_cells=1532,
             subset_before=dict(point=1.0554946803754464, uncertainty=1.0554946803754464,
                                predictions_sha256='e2f80d6a3dbefcf6acf535c10b7de4a2a77a0d08763e22e48730376a178750a7'),
             subset_after=dict(point=6.021365600979398, uncertainty=5.979054101565326,
                               predictions_sha256='482743fbb7e8ec8cfdf18354d5bc47ea59f6f59d904309400b2343542dae4143'),
             monitor_after=dict(point=5.295316712231678, uncertainty=5.263588977873858,
                                predictions_sha256='458984d6ab1028cf30ca20f9e32560a77e67cffffc03e4e77f2ecc735c8bbfab'),
             clip_norms=dict(mean_shared=152.63534545898438, variance=17.720964431762695),
             fit_objective=dict(total=2.5173617862359507, point=1.2586808931179754, uncertainty=1.2586808931179754)),
        dict(update=2, valid_cells=1526,
             subset_before=dict(point=5.384517719531385, uncertainty=5.351445966374437,
                                predictions_sha256='79b229e9d12f0f0d9c1cc8972007d796d560c13b741bea9d158fca8fa1b610a3'),
             subset_after=dict(point=0.8130141924892706, uncertainty=0.8108112603127641,
                               predictions_sha256='c8c878c5eb269fc2e5d849ad1d14eb78e6a4c5524c17649114b6ced7fe93433b'),
             monitor_after=dict(point=1.578750076790412, uncertainty=1.567022707097328,
                                predictions_sha256='bd6e016f8101e50e9add8fcfff49c5511cf659a87ed12201d7de508d1e35abac'),
             clip_norms=dict(mean_shared=515.7535400390625, variance=115.98809051513672),
             fit_objective=dict(total=11.235525409894876, point=5.634850706514532, uncertainty=5.600674684251003))],
    use=('reproduction check of branch B only (same code path, rates, init, batches); never a fitting, selection or '
         'threshold input; the v2 A/B results were known when the criteria were written (disclosed)'))


def reference_from_manifest(manifest):
    """The V2_REFERENCE fields as read from the v2 manifest (for the launcher's read-only equality check)."""
    b, a = manifest['branches']['B'], manifest['branches']['A']
    pick = lambda m: dict(point=m['point'], uncertainty=m['uncertainty'], predictions_sha256=m['predictions_sha256'])
    return dict(learning_rates=b['learning_rates'], learning_rates_A=a['learning_rates'],
                plan_sha256=manifest['plan_sha256'], config_sha256=manifest['config_sha256'],
                monitor_initial=pick(b['monitor_initial']),
                updates=[dict(update=u['update'], valid_cells=u['trainer']['valid_cells'],
                              subset_before=pick(u['subset_before']), subset_after=pick(u['subset_after']),
                              monitor_after=pick(u['monitor_after']), clip_norms=u['trainer']['clip_norms'],
                              fit_objective=u['trainer']['fit_objective']) for u in b['updates']])


# ---------------------------------------------------------------- decision criteria (fixed before any v3 result)

DECISION_CRITERIA = dict(
    version='pair_diagnostic_v3.1_criteria',
    status=('self-attested: written by the producing session before any v3 result exists and frozen by content '
            'hash (config, frozen plan, sources, plan document) before execution; NOT externally preregistered'),
    primary=dict(
        metric=('identical-example eval-mode POINT loss (0.5 x squared standardized error, mean over the valid cells) '
                'of the update-1 training subset = the first 32 origins (permutation positions 0-31) of update batch 1, '
                'the same origins, labels and valid-cell mask in both branches; L_before = that loss at the original '
                'initialization (immediately before update 1), L_after = that loss immediately after update 1; '
                'S1 = L_after / L_before per branch; excess E = S1 - 1 (relative change of the subset point loss)'),
        severe_ratio=2.0, improvement_ratio=0.95, clear_reduction=0.5, no_reduction=0.8,
        reduction=('r = E_C / E_B = (S1_C - 1) / (S1_B - 1): the fraction of B\'s relative same-example increase '
                   'that remains at C'),
        edge_cases=('S1 is undefined when L_before = 0 -> invalid (gate primary_ratio_defined); r is computed ONLY '
                    'when S1_B >= 2, so its denominator E_B >= 1 is never near zero or negative; if S1_B < 2 no r is '
                    'computed and the outcome is inconclusive_b_not_severe; E_C < 0 (C lowers its own subset loss) '
                    'gives r < 0, which counts as r <= 0.5; no clipping, absolute-value or smoothing of r is applied; '
                    'the monitor ratio M1 uses the same definitions on the 32 monitor origins (positions 512-543) '
                    'with L_before = the monitor loss at initialization'),
        thresholds_status=('2.0, 0.95, 0.5 and 0.8 (and the tolerances 1e-4, 1e-6, 2e-2) are experiment-specific '
                           'heuristics fixed before any v3 result; they are not universal guarantees or statistical '
                           'tests and carry no significance level')),
    gates=['comparison complete: both branches committed both updates with every measurement',
           'branch C reset equality all_equal and initial monitor predictions byte-equal to branch B',
           'update-1 inputs identical across branches: subset-before prediction bytes, accumulation losses and '
           'trainer fit objective exactly equal (forward only); clip-call pre-clip norms equal within relative 1e-6 '
           '(backward reductions; v2 observed exact equality)',
           'every measurement, optimizer record and summary finite; derived pre-clip totals consistent with the clip '
           'call (relative 1e-4)',
           'frozen base unchanged between branches and at the end (real session)',
           'exactly 4 committed scratch updates, 0 checkpoints, planned origins/cells consumed (enforced in-run)'],
    reproduction=dict(rule=('branch B reproduces v2 branch B: "bitwise" (all recorded prediction hashes and clip norms '
                            'equal), "numerical" (hashes differ, every recorded point/uncertainty loss, clip norm and '
                            'fit objective within relative 1e-4) or "differs"'), tolerance=1e-4,
                      consequence='"differs" makes the outcome inconclusive_b_not_reproduced (still a valid record)'),
    outcomes=[
        ['incomplete', 'admission/budget stop ONLY (insufficient overall budget before the load, a branch or update '
                       'not admitted, or an unaffordable accumulation discarded) with final status stopped_*; '
                       'completed measurements preserved; no conclusion'],
        ['invalid', 'any terminal failure (exception, guard/watchdog or host stop, integrity mismatch, precheck '
                    'failure), a cleanup failure, a failed gate, an undefined primary ratio, final status failed, or '
                    'a manifest whose final status is not passed/stopped_* or that lacks a final-stage decision '
                    '(non-Exception exit, hard kill); no conclusion'],
        ['inconclusive_b_not_reproduced', 'B did not reproduce v2 B; no rate conclusion'],
        ['inconclusive_b_not_severe', 'S1_B < 2: the overshoot concern is not reproduced at B; no rate conclusion'],
        ['smaller_update_supported', 'S1_B >= 2 and r <= 0.5 and S1_C < 2: severe same-example deterioration at B '
                                     'supports an overshoot concern and the 10x smaller update reduces it below '
                                     'severe; supports a smaller-update hypothesis only'],
        ['overshoot_supported_reduction_partial', 'S1_B >= 2 and r <= 0.5 and S1_C >= 2: the smaller update reduces '
                                                  'but does not remove severe deterioration'],
        ['not_explained_by_step_size', 'S1_B >= 2 and r >= 0.8: a 10x smaller update barely changes the deterioration; '
                                       'the smaller-update hypothesis is not supported (mechanism not established)'],
        ['inconclusive_intermediate_reduction', 'S1_B >= 2 and 0.5 < r < 0.8']],
    order=('final status failed or not passed/stopped_* -> invalid; comparison incomplete -> incomplete; then gates, '
           'then reproduction, then the B severity check, then the primary rule; first match wins'),
    reading_rule=('the outcome of record is manifest.decision with stage "final" (outcome_of_record); a manifest '
                  'whose status is failed or running, or that has no final-stage decision, is read as invalid; the '
                  'in-run decision (decision_in_run) is kept for reference only'),
    secondary=dict(
        monitor=('the fixed FIT monitor (identical origins at every state): M1 = monitor point after update 1 / at '
                 'init; the primary rule applied to M1 gives a separate monitor label; concordance is reported; the '
                 'monitor never changes the primary outcome (training-subset improvement and fit-monitor behaviour '
                 'are distinguished)'),
        update_2=('S2 = update-2 subset point after/before; M2 = monitor point after update 2 / at init; each labelled '
                  'improved (<= 0.95), severe (>= 2) or neutral; descriptive only'),
        uncertainty='uncertainty-loss ratios reported separately with the same definitions; never used for an outcome',
        accumulation=('training-mode accumulation losses (pre-update parameters, full 256-origin batch) are reported '
                      'separately from the deterministic eval-mode measurements and never used for an outcome')),
    claims=('no outcome is evidence of convergence, calibration, stability of any training policy or forecasting '
            'skill; two updates per branch may be insufficient and an inconclusive outcome is a valid result; one '
            'seed, fit data only, non-independent monitor, host reliability unresolved. AdamW first-step '
            'disclosure: the first AdamW step is approximately lr*g/(|g|+eps), approximately invariant to the clip '
            'coefficient (eps breaks exact invariance), and decay is numerically inactive at B and C; with the same '
            'init, batch and gradient, the update-1 parameter change of C is therefore only APPROXIMATELY 0.1 x that '
            'of B along nearly the same direction. Floating-point AdamW updates need not be exactly proportional '
            '(fp32 rounding of each element, eps, and elements whose change rounds to zero); the C/B first-update '
            'ratio is measured and reported per rate group (first_update_ratio, descriptive tolerance 2e-2), not '
            'guaranteed. S1_C is then approximately a loss evaluation along the B update-1 direction at about one '
            'tenth of its length. A substantial reduction (r <= 0.5) is a plausible heuristic expectation if the '
            'loss changes gradually along that direction, but nothing guarantees it, and it is not assumed: '
            'smaller_update_supported mainly indicates that the same-example excess shrinks with step length along '
            'that direction (consistent with overshoot), not anything about rate-dependent moment dynamics; '
            'not_explained_by_step_size (r >= 0.8) would be the more surprising and informative result. All '
            'thresholds are experiment-specific heuristics, not universal guarantees. Absolute same-example losses '
            '(before, after and deltas, point primary, uncertainty separate) are reported for every set and state; '
            'the ratio is never reported alone. Reproduction also requires the update-2 values of B to match v2 '
            'although S1 uses update 1 only (conservative, pre-fixed)'))

OUTCOME_NAMES = tuple(name for name, _ in DECISION_CRITERIA['outcomes'])

STOP_RULES = (
    'before the lock: any binding mismatch (frozen plan, sources, QA receipt, dry-run, authorization, wrapper bytes, '
    'approvals, route/identity) refuses the launch; prior v3 launch evidence refuses it (no automatic retry)',
    'under the lock: the same static bindings are rechecked; a mismatch writes child-precheck-failure.json and exits',
    'Phi-4 direct-I/O verification mismatch or error: terminal failure before any load; no retry, no buffered fallback',
    'insufficient overall budget before load: stopped_not_admitted (no CUDA work)',
    'device guard: whole-device use above 11,100 MiB or telemetry older than 3 s stops the session (terminal)',
    'post-load 600 s watchdog and 1,500 s overall schedule (host SIGTERM at terminate_at); no extension',
    'v2 admission rule unchanged: branch B starts only if it fits, C only if its measured projection fits, each update '
    'only if it fits; an unaffordable accumulation is discarded and never stepped; the comparison is then incomplete',
    'nonfinite loss, gradient or prediction; reset-equality failure; frozen-base change; planned-cell mismatch; '
    'scratch-update cap exceeded: terminal failure with the record preserved',
    'never: retry, relaunch, smaller batch, partial-update substitution, deadline or watchdog extension, checkpoint')

LIMITS = dict(postload_seconds=P.POSTLOAD_SECONDS, overall_seconds=P.OVERALL_SECONDS,
              maximum_total_device_mib=P.MAXIMUM_TOTAL_DEVICE_MIB, freshness_seconds=P.FRESHNESS_SECONDS,
              spare_mib=P.SPARE_MIB, launches=1, retries=0, watchdog_extension=False,
              admission='crypto_predictor/pair_diagnostic.py sequence_estimate/admit (v2 rule, unchanged)')

INTEGRITY = dict(
    retained=['Phi-4 files: crypto_predictor.weights_direct.verify_official_weights_direct in the GPU child before '
              'the load (O_DIRECT, aligned reads, fail closed, no buffered fallback, unchanged manifest policy)',
              'BTC/ETH stores: evidence mode with the full-verify receipt (unchanged)',
              'frozen-base fingerprint after load, between branches and at the end (unchanged)'],
    not_attested=('the direct-read verification attests only bytes returned by kernel-accepted O_DIRECT reads before '
                  'the load; Phi3Model.from_pretrained then reads the shards buffered (page cache, safetensors mmap); '
                  'that load was NOT attested in v2 and is not attested here; the frozen-base fingerprint proves only '
                  'in-run invariance; "loaded weights equal the manifest" must not be claimed'),
    unresolved_prerequisite=('host integrity: the 2026-10-26 cached-vs-direct read disagreement on Phi-4 shard 3 is '
                             'unexplained; the user accepted that risk (2026-10-28) but no check ties the buffered '
                             'load to the manifest; BTC/ETH uncached re-verification evidence is the 2026-10-28 dd '
                             'iflag=direct record (runs/pair-diagnostic-v1/reverify-2026-10-28/reverify.json) while '
                             'the stores are opened buffered; renewing it is a user decision; no new hashing campaign '
                             'was performed for v3'),
    integrity_checks_changed=False)


# ---------------------------------------------------------------- configuration

def diagnostic_config(*, effective_batch=EFFECTIVE_BATCH, monitor_origins=MONITOR_ORIGINS,
                      subset_origins=SUBSET_ORIGINS, test_only=False):
    base = D.diagnostic_config(effective_batch=effective_batch, monitor_origins=monitor_origins,
                               subset_origins=subset_origins, test_only=test_only)
    config = copy.deepcopy(base)
    replaced = ('schema', 'kind', 'label', 'branches', 'branch_order', 'rate_rule', 'optimizer', 'interpretation',
                'scratch_updates_maximum', 'measurements')
    config.update(
        schema=SCHEMA, kind=KIND, label=LABEL,
        branches=[dict(name=n, multipliers_of_A=list(m), nominal_scale_of_A=NOMINAL_SCALE_OF_A[n],
                       learning_rates=rates(n)) for n, m in BRANCHES],
        branch_order=[n for n, _ in BRANCHES],
        rate_rule=('A = authoritative pair-trainer rates (not run); B = 0.1 x A, C = 0.1 x B per rate group (IEEE '
                   'double products, group ratios preserved); weight decay, betas, eps, clipping, objective, batches, '
                   'initialization and order otherwise identical; no grid, schedule, warm-up or update cap'),
        rate_source=copy.deepcopy(RATE_SOURCE), authoritative_rates_A=dict(AUTHORITATIVE_A_RATES),
        optimizer=dict(base['optimizer'], backend=('SetGPUAccumulatedCPUAdamW via pair_diagnostic.DiagnosticSetAdamW '
                                                   '(v3 chained-rate subclass; only lr differs)')),
        scratch_updates_maximum=SCRATCH_UPDATES_MAXIMUM,
        measurements=dict(base['measurements'], v3_additions=dict(
            primary='identical-example eval-mode point loss; uncertainty reported separately',
            predictions=('predicted-mean spread across origins (std/min/max per asset-horizon, pooled, within-cell), '
                         'residual bias, target spread, pooled variance summaries'),
            prediction_change='RMS/max |d mu| and d variance between measurements of the same origins',
            optimizer=('per rate group pre-/post-clip gradient norms, clip-call consistency, update norms, RMS '
                       'update / lr, moved fraction, finiteness; all CPU-side from the v2 record'),
            device='no device tensor created or copied by the additions')),
        decision_criteria_sha256=P.digest(DECISION_CRITERIA),
        v2_inheritance=dict(v2_config_schema=base['schema'], v2_config_sha256=P.digest(base), replaced_keys=list(replaced)),
        interpretation=DECISION_CRITERIA['claims'])
    return config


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


def _v2_config(config):
    return D.diagnostic_config(effective_batch=config['effective_batch_sets'],
                               monitor_origins=config['monitoring']['origins'],
                               subset_origins=config['training_subset']['origins'], test_only=config['test_only'])


# ---------------------------------------------------------------- frozen inputs: exactly the v2 plan inputs

def build_plan(sets, config=None, *, expected_batch_sha256=None, expected_v2_plan_sha256=None):
    """The v2 plan (IDs, UTC timestamps, valid-cell counts; no labels) re-bound to the v3 config."""
    config = check_config(diagnostic_config() if config is None else config)
    base = D.build_plan(sets, _v2_config(config), expected_batch_sha256=expected_batch_sha256)
    v2_sha = P.digest(base)
    if expected_v2_plan_sha256 is not None and v2_sha != expected_v2_plan_sha256:
        raise ValueError('rebuilt v2 plan differs from the recorded v2 plan (plan_sha256)')
    plan = copy.deepcopy(base)
    plan.update(schema=PLAN_SCHEMA, config_sha256=P.digest(config), kind=KIND,
                branch_order=[n for n, _ in BRANCHES], learning_rates={n: rates(n) for n, _ in BRANCHES},
                v2_plan=dict(sha256=v2_sha, schema=base['schema'],
                             rule=('batches, monitor, subsets, overlap and eligibility are the v2 plan entries '
                                   'unchanged; only schema, config binding, kind, branch order and rates differ')))
    return plan


def check_plan(sets, plan, config=None, *, expected_batch_sha256=None, expected_v2_plan_sha256=None):
    actual = build_plan(sets, config, expected_batch_sha256=expected_batch_sha256,
                        expected_v2_plan_sha256=expected_v2_plan_sha256)
    if not isinstance(plan, dict) or P.digest(actual) != P.digest(plan):
        raise ValueError('recomputed diagnostic plan differs from the frozen plan')
    return P.digest(actual)


validate_batches = D.validate_batches


# ---------------------------------------------------------------- optimizer: v2 diagnostic AdamW, chained rates

class ChainedRateSetAdamW(D.DiagnosticSetAdamW):
    """v2 DiagnosticSetAdamW with the v3 branch rates (B or C) and the CPU rate-group summary added.

    The v2 constructor accepts only its own two scales, so the identical construction steps are repeated
    here with rates(branch): the unchanged production constructor, then each native group's lr set to the
    branch rate and validated by the inherited v2 check (decay, betas, eps, foreach, membership). Step,
    normalization, clipping and the v2 per-family record are inherited unchanged.
    """

    def __init__(self, model, *, branch, instrument=True):
        self.branch = branch
        self.rate_scale = NOMINAL_SCALE_OF_A[branch] if branch in NOMINAL_SCALE_OF_A else None
        self.rates = rates(branch)
        SetGPUAccumulatedCPUAdamW.__init__(self, model)
        for group in self.optimizer.param_groups:
            group['lr'] = self.rates[group['group_name']]
        self._validate_native(self.param_groups)
        self.instrument = bool(instrument)
        self.last_instrumentation = None
        self._snapshot = None
        self._family_group = I.family_rate_groups(self.group_names, D.family)

    def metadata(self):
        result = super().metadata()
        result.update(diagnostic_branch=self.branch, diagnostic_multipliers_of_A=list(dict(BRANCHES)[self.branch]))
        return result

    def _record(self, gradients):
        record = super()._record(gradients)
        record['rate_group_summary'] = I.rate_group_summary(record, self.rates, self._family_group)
        record['finiteness'] = I.record_finiteness(record, gradients)
        return record


# ---------------------------------------------------------------- measurements

def measure(model, sets, origins, **kwargs):
    """v2 deterministic measurement plus the v3 prediction summary; returns (record, (mu, rho), valid)."""
    result, predictions = D.measure(model, sets, origins, keep=True, **kwargs)
    target, valid, _ = D._targets(sets, [int(o) for o in origins])
    result['v3'] = I.prediction_summary(predictions[0], predictions[1], target, valid, sets.products, VARIANCE_FLOOR)
    if not result['v3']['finite']:
        raise FloatingPointError('nonfinite prediction summary')
    return result, predictions, valid


class AccumulationRecorder(D.AccumulationRecorder):
    """v2 read-only training-mode recorder plus the v3 prediction summary of the captured predictions."""

    def summary(self, fit_objective):
        result = super().summary(fit_objective)
        result['v3'] = I.prediction_summary(np.stack(self.mu), np.stack(self.rho), self.target, self.valid,
                                            self.sets.products, VARIANCE_FLOOR)
        return result


def _ratio(after, before):
    return None if before is None or after is None or before == 0 else after / before


def _delta(after, before):
    return None if before is None or after is None else after - before


def same_example_record(entry, monitor_initial, monitor_previous):
    sb, sa, ma, acc = entry['subset_before'], entry['subset_after'], entry['monitor_after'], entry['accumulation']
    return dict(
        mode='eval/no_grad, deterministic (modes and RNG restored)',
        subset=dict(origins_sha256=sb['origins_sha256'], valid_cells=sb['valid_cells'],
                    point_before=sb['point'], point_after=sa['point'], point_delta=_delta(sa['point'], sb['point']),
                    point_ratio=_ratio(sa['point'], sb['point']),
                    uncertainty_before=sb['uncertainty'], uncertainty_after=sa['uncertainty'],
                    uncertainty_delta=_delta(sa['uncertainty'], sb['uncertainty']),
                    uncertainty_ratio=_ratio(sa['uncertainty'], sb['uncertainty'])),
        monitor=dict(origins_sha256=ma['origins_sha256'], valid_cells=ma['valid_cells'],
                     point_initial=monitor_initial['point'], point_previous=monitor_previous['point'],
                     point_after=ma['point'], point_delta_from_initial=_delta(ma['point'], monitor_initial['point']),
                     point_delta_from_previous=_delta(ma['point'], monitor_previous['point']),
                     point_ratio_to_initial=_ratio(ma['point'], monitor_initial['point']),
                     point_ratio_to_previous=_ratio(ma['point'], monitor_previous['point']),
                     uncertainty_initial=monitor_initial['uncertainty'],
                     uncertainty_previous=monitor_previous['uncertainty'], uncertainty_after=ma['uncertainty'],
                     uncertainty_delta_from_initial=_delta(ma['uncertainty'], monitor_initial['uncertainty']),
                     uncertainty_delta_from_previous=_delta(ma['uncertainty'], monitor_previous['uncertainty']),
                     uncertainty_ratio_to_initial=_ratio(ma['uncertainty'], monitor_initial['uncertainty'])),
        accumulation=dict(mode='TRAINING-mode accumulation forward at the pre-update parameters (not an eval '
                               'measurement; full 256-origin batch)',
                          point=acc['point'], uncertainty=acc['uncertainty'], valid_cells=acc['valid_cells']),
        note='before = pre-update parameters; identical origins, labels and masks within each set')


# ---------------------------------------------------------------- the diagnostic

def _noop(*_args, **_kwargs):
    return None


def run_diagnostic(*, sets, plan, build_model, release, report, commit, config=None, device='cpu', check=_noop,
                   synchronize=_noop, clock=time.monotonic, deadline=math.inf, frozen_check=None,
                   frozen_reference=None, memory_window=None, build_optimizer=None, v2_reference=None):
    """Branches B then C, two updates each, v2 measurement protocol; never retried or checkpointed."""
    config = check_config(diagnostic_config() if config is None else config)
    if plan.get('config_sha256') != P.digest(config) or plan.get('schema') != PLAN_SCHEMA:
        raise ValueError('diagnostic plan is bound to a different config')
    build_optimizer = build_optimizer or (lambda model, branch: ChainedRateSetAdamW(model, branch=branch))
    report.update(plan_sha256=P.digest(plan), config_sha256=P.digest(config), kind=KIND, label=LABEL,
                  decision_criteria_sha256=P.digest(DECISION_CRITERIA), branches={}, stop_reasons=[],
                  scratch_updates=0, scratch_updates_attempted=0, promotion=False, pilot_progress=False,
                  pilot_initialization=False, checkpoints_written=0)
    commit()                                         # the frozen plan is bound before any measurement
    estimate = D.sequence_estimate()
    report['admission'] = dict(D.admit(estimate['parts']['branch'], deadline, clock), estimate=estimate,
                               complete_comparison_projected=D.admit(estimate['total'], deadline, clock)['admitted'],
                               rule='start only if branch B (two updates and measurements) fits (v2 rule)')
    commit()
    if not report['admission']['admitted']:
        report['stop_reasons'].append('insufficient_budget_for_branch_B')
        return _finish(report, commit, v2_reference)
    initial_rng = D.rng_state()
    reference = None
    measured_update = None
    stop = False
    for index, (name, multipliers) in enumerate(BRANCHES):
        branch = report['branches'].setdefault(name, dict(
            multipliers_of_A=list(multipliers), nominal_scale_of_A=NOMINAL_SCALE_OF_A[name], learning_rates=rates(name),
            status='pending', updates=[], completed_updates=0))
        if index:
            per_update = (D.CONTINGENCY * measured_update if measured_update is not None else estimate['parts']['per_update'])
            need = (D.CONSTRUCTION_SECONDS + D.RESET_PROOF_SECONDS + D.CONTINGENCY * D.EVALUATION_SECONDS
                    + UPDATES_PER_BRANCH * per_update + (D.CONTINGENCY * D.FROZEN_CHECK_SECONDS if frozen_check else 0.))
            branch['admission'] = D.admit(need, deadline, clock)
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
        D.restore_rng(initial_rng)
        before = D.rng_sha256()
        branch['status'] = 'constructing'; commit()
        t = clock(); model = build_model(RANK); optimizer = build_optimizer(model, name)
        branch['construction_seconds'] = clock() - t
        if model.config.adapter_rank != RANK or tuple(model.registry.keys) != tuple(sets.registry_keys):
            raise ValueError('diagnostic model must be the rank-8 pair model')
        optimizer.progress_callback = lambda _: check()
        if [g['lr'] for g in optimizer.param_groups] != [rates(name)[g['group_name']] for g in optimizer.param_groups]:
            raise RuntimeError('branch learning rates differ from the plan')
        t = clock(); proof = D.reset_record(model, optimizer, before); proof['seconds'] = clock() - t
        branch['reset'] = proof
        if not (proof['model_equals_cpu_masters'] and proof['optimizer_state_empty'] and proof['gradients_absent']
                and proof['forward_hooks'] == 0 and proof['pending_microsteps'] == 0):
            raise RuntimeError('fresh branch state required')
        if reference is not None:
            equal = {k: proof[k] == reference[k] for k in D.RESET_KEYS}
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
        branch['monitor_initial'], init_predictions, monitor_valid = measure(
            model, sets, plan['monitor']['origins'], registry_keys=sets.registry_keys, device=device, check=check,
            synchronize=synchronize, clock=clock)
        if index == 0:
            report['initial_monitor_predictions'] = branch['monitor_initial']['predictions_sha256']
            initial_predictions = init_predictions
        else:
            errors = [float(np.max(np.abs(a - b))) for a, b in zip(initial_predictions, init_predictions)]
            branch['initial_prediction_equality'] = dict(
                max_abs=errors, values_equal=all(e == 0 for e in errors),
                bytes_equal=branch['monitor_initial']['predictions_sha256'] == report['initial_monitor_predictions'])
        previous_monitor, previous_record = init_predictions, branch['monitor_initial']
        commit()
        for u, record in enumerate(plan['batches'], 1):
            per_update = (D.CONTINGENCY * measured_update if measured_update is not None else estimate['parts']['per_update'])
            entry = dict(update=u, origins_sha256=record['origins_sha256'], admission=D.admit(per_update, deadline, clock),
                         counted=False)
            branch['updates'].append(entry); commit()
            if not entry['admission']['admitted']:
                entry['status'] = 'not_admitted'
                report['stop_reasons'].append('branch_%s:update_%d:insufficient_budget' % (name, u)); stop = True
                break
            started = clock()
            entry['subset_before'], subset_before, subset_valid = measure(
                model, sets, record['subset']['origins'], registry_keys=sets.registry_keys, device=device, check=check,
                synchronize=synchronize, clock=clock)
            commit()
            model.train(); model.backbone.eval()
            entry['status'] = 'accumulating'; state = entry.setdefault('accumulation_state', {})
            report['scratch_updates_attempted'] += 1
            commit()
            recorder = AccumulationRecorder(sets, record['origins'])
            reserve = D.CONTINGENCY * (D.INSTRUMENTATION_SECONDS + 2 * D.EVALUATION_SECONDS)
            try:
                with recorder.attach(model):
                    result = T.train_update(model, optimizer, sets, record['origins'], CONTEXT,
                                            registry_keys=sets.registry_keys, device=device, check=check,
                                            synchronize=synchronize, clock=clock, deadline=deadline,
                                            reserve_seconds=reserve, state=state)
            except P.InsufficientBudget as error:
                entry.update(status='discarded_insufficient_budget', estimate=error.record, optimizer_stepped=False,
                             gradients_discarded=bool(state.get('gradients_discarded')), counted=False)
                report['stop_reasons'].append('branch_%s:update_%d:insufficient_budget_during_accumulation' % (name, u))
                stop = True
                break
            except BaseException as error:
                stepped = bool(state.get('optimizer_stepped'))
                entry.update(status='failed', error_type=type(error).__name__, error=str(error),
                             optimizer_stepped=stepped, gradients_discarded=state.get('gradients_discarded'),
                             counted=False, parameters_possibly_changed=stepped)
                branch['status'] = 'failed'; commit()
                raise
            if (result['origins'] != record['count'] or result['valid_cells'] != record['valid_cells']
                    or result['valid_cells_by_asset_horizon'] != record['valid_cells_by_asset_horizon']
                    or result['optimizer_steps_after'] != [u]):
                raise RuntimeError('update %d did not consume the planned origins/cells or step once' % u)
            report['scratch_updates'] += 1
            if report['scratch_updates'] > config['scratch_updates_maximum']:
                raise RuntimeError('scratch update cap exceeded')
            entry.update(status='committed_in_memory', counted=True, trainer=result,
                         instrumentation=optimizer.last_instrumentation)
            commit()                                 # the step is recorded as counted before any summary can fail
            entry['accumulation'] = recorder.summary(result['fit_objective'])
            commit()
            entry['subset_after'], subset_after, _ = measure(
                model, sets, record['subset']['origins'], registry_keys=sets.registry_keys, device=device, check=check,
                synchronize=synchronize, clock=clock)
            entry['monitor_after'], monitor_after, _ = measure(
                model, sets, plan['monitor']['origins'], registry_keys=sets.registry_keys, device=device, check=check,
                synchronize=synchronize, clock=clock)
            entry['prediction_change'] = dict(
                subset=I.prediction_change(subset_before, subset_after, subset_valid, sets.products, VARIANCE_FLOOR),
                monitor_from_previous=I.prediction_change(previous_monitor, monitor_after, monitor_valid, sets.products,
                                                          VARIANCE_FLOOR),
                monitor_from_initial=I.prediction_change(init_predictions, monitor_after, monitor_valid, sets.products,
                                                         VARIANCE_FLOOR))
            entry['same_example'] = same_example_record(entry, branch['monitor_initial'], previous_record)
            previous_monitor, previous_record = monitor_after, entry['monitor_after']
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
    return _finish(report, commit, v2_reference)


def _finish(report, commit, v2_reference):
    done = {n: (report['branches'].get(n) or {}).get('completed_updates', 0) for n, _ in BRANCHES}
    complete = all(v == UPDATES_PER_BRANCH for v in done.values())
    report['comparison'] = dict(
        status='complete' if complete else 'incomplete', completed_updates=done,
        reasons=list(report['stop_reasons']),
        label=('complete: both branches finished both updates with every measurement' if complete else
               'INCOMPLETE: completed measurements are preserved; no B/C conclusion beyond the observed same-example '
               'pairs; no smaller batch, deadline extension or partial-update substitution'))
    report['decision_in_run'] = evaluate(report, v2_reference=v2_reference, require_frozen_final=False)
    report['decision'] = copy.deepcopy(report['decision_in_run'])      # replaced by the final-stage decision
    report['status'] = 'passed' if complete else 'stopped_incomplete'
    commit()
    return report


# ---------------------------------------------------------------- decision (fixed rule; evaluated, never tuned)

CLIP_IDENTITY_TOLERANCE = 1e-6


def _close(a, b, tolerance):
    return a is not None and b is not None and abs(a - b) <= tolerance * max(abs(b), 1e-30)


def reproduction_check(branch, reference, tolerance=DECISION_CRITERIA['reproduction']['tolerance']):
    """Branch B against the recorded v2 branch B (hashes exact; numbers within a relative tolerance)."""
    if reference is None:
        return dict(status='not_applicable', note='no v2 reference supplied (CPU double / test)')
    pairs, numbers = [], []
    def compare(label, actual, expected):
        pairs.append((label, actual.get('predictions_sha256') == expected['predictions_sha256']))
        for key in ('point', 'uncertainty'):
            numbers.append((label + '.' + key, actual.get(key), expected[key]))
    compare('monitor_initial', branch.get('monitor_initial') or {}, reference['monitor_initial'])
    updates = branch.get('updates') or []
    for expected in reference['updates']:
        u = expected['update']
        actual = updates[u - 1] if len(updates) >= u else {}
        for key in ('subset_before', 'subset_after', 'monitor_after'):
            compare('update_%d.%s' % (u, key), actual.get(key) or {}, expected[key])
        trainer = actual.get('trainer') or {}
        for group, value in expected['clip_norms'].items():
            numbers.append(('update_%d.clip.%s' % (u, group), (trainer.get('clip_norms') or {}).get(group), value))
        for key, value in expected['fit_objective'].items():
            numbers.append(('update_%d.fit_objective.%s' % (u, key), (trainer.get('fit_objective') or {}).get(key), value))
    exact = all(ok for _, ok in pairs) and all(a == b for _, a, b in numbers)
    close = all(_close(a, b, tolerance) for _, a, b in numbers)
    worst = max((abs(a - b) / max(abs(b), 1e-30) for _, a, b in numbers if a is not None), default=None)
    return dict(status='bitwise' if exact else 'numerical' if close else 'differs',
                hashes_equal={k: v for k, v in pairs}, numbers_compared=len(numbers), max_relative_difference=worst,
                differing=[k for k, a, b in numbers if not _close(a, b, tolerance)], tolerance=tolerance)


def _category(ratio, criteria):
    if ratio is None:
        return None
    return 'severe' if ratio >= criteria['severe_ratio'] else 'improved' if ratio <= criteria['improvement_ratio'] else 'neutral'


def _rule(s_b, s_c, criteria):
    """The primary rule applied to a pair of same-example ratios; returns (label, r)."""
    if s_b is None or s_c is None:
        return None, None
    if s_b < criteria['severe_ratio']:
        return 'inconclusive_b_not_severe', None
    r = (s_c - 1.) / (s_b - 1.)
    if r <= criteria['clear_reduction']:
        label = 'smaller_update_supported' if s_c < criteria['severe_ratio'] else 'overshoot_supported_reduction_partial'
    elif r >= criteria['no_reduction']:
        label = 'not_explained_by_step_size'
    else:
        label = 'inconclusive_intermediate_reduction'
    return label, r


def _entry(branch, u):
    updates = (branch or {}).get('updates') or []
    entry = updates[u - 1] if len(updates) >= u else {}
    return entry if entry.get('status') == 'completed' else None


def _all_finite(report):
    for branch in report['branches'].values():
        records = [branch.get('monitor_initial')]
        for entry in branch.get('updates') or []:
            if entry.get('status') != 'completed':
                continue
            records += [entry['subset_before'], entry['subset_after'], entry['monitor_after'], entry['accumulation']]
            inst = entry['instrumentation']
            if not inst['finiteness']['all_finite'] or not all(g['finite'] for g in inst['rate_group_summary']['groups'].values()):
                return False
            if not all(c['finite'] for c in entry['prediction_change'].values()):
                return False
        for r in records:
            if r is None or not r.get('finite') or not (r.get('v3') or {}).get('finite'):
                return False
    return True


def _clip_consistent(report):
    return all(c['consistent'] for b in report['branches'].values() for e in b.get('updates') or []
               if e.get('status') == 'completed'
               for c in e['instrumentation']['rate_group_summary']['clip_consistency'].values())


FIRST_UPDATE_RATIO_TOLERANCE = 2e-2      # descriptive only; never a gate or an outcome input


def absolute_losses(report):
    """Absolute identical-example losses and changes for every set and state (point primary, uncertainty separate)."""
    result = {}
    for name, branch in (report.get('branches') or {}).items():
        initial = branch.get('monitor_initial') or {}
        record = dict(monitor_initial=dict(point=initial.get('point'), uncertainty=initial.get('uncertainty'),
                                           valid_cells=initial.get('valid_cells')), updates=[])
        for entry in branch.get('updates') or []:
            same = entry.get('same_example')
            if entry.get('status') != 'completed' or not same:
                continue
            record['updates'].append(dict(
                update=entry['update'], mode='eval/no_grad (identical origins, labels and masks)',
                subset={k: same['subset'][k] for k in ('origins_sha256', 'valid_cells', 'point_before', 'point_after',
                                                       'point_delta', 'uncertainty_before', 'uncertainty_after',
                                                       'uncertainty_delta')},
                monitor={k: same['monitor'][k] for k in ('origins_sha256', 'valid_cells', 'point_initial',
                                                         'point_previous', 'point_after', 'point_delta_from_previous',
                                                         'point_delta_from_initial', 'uncertainty_initial',
                                                         'uncertainty_previous', 'uncertainty_after',
                                                         'uncertainty_delta_from_previous',
                                                         'uncertainty_delta_from_initial')},
                accumulation_training_mode=dict(same['accumulation'])))
        result[name] = record
    b, c = result.get('B'), result.get('C')
    if b and c:
        pairs = []
        for ub, uc in zip(b['updates'], c['updates']):
            pairs.append(dict(update=ub['update'],
                              subset_point_after=_delta(uc['subset']['point_after'], ub['subset']['point_after']),
                              monitor_point_after=_delta(uc['monitor']['point_after'], ub['monitor']['point_after']),
                              subset_uncertainty_after=_delta(uc['subset']['uncertainty_after'],
                                                              ub['subset']['uncertainty_after']),
                              monitor_uncertainty_after=_delta(uc['monitor']['uncertainty_after'],
                                                               ub['monitor']['uncertainty_after'])))
        result['C_minus_B'] = pairs
    result['note'] = ('absolute losses in standardized-target units; deltas are after minus before; point is primary, '
                      'uncertainty separate; ratios (S, M, r) are derived from these values and never reported alone')
    return result


def first_update_ratio(b, c):
    """Measured C/B update-1 parameter-change norm per rate group (descriptive; not exact by construction)."""
    eb, ec = _entry(b, 1), _entry(c, 1)
    if eb is None or ec is None:
        return None
    gb = eb['instrumentation']['rate_group_summary']['groups']
    gc_ = ec['instrumentation']['rate_group_summary']['groups']
    ratios = {g: (gc_[g]['update_norm'] / gb[g]['update_norm']
                  if gb[g].get('update_norm') and (gc_.get(g) or {}).get('update_norm') is not None else None)
              for g in gb}
    return dict(update_norm_ratio=ratios, nominal=0.1, tolerance=FIRST_UPDATE_RATIO_TOLERANCE,
                within_descriptive_tolerance={g: (r is not None and abs(r - .1) <= FIRST_UPDATE_RATIO_TOLERANCE * .1)
                                              for g, r in ratios.items()},
                note='floating-point AdamW updates need not be exactly proportional; descriptive only, never a gate')


def evaluate(report, *, v2_reference=None, require_frozen_final=True):
    """Apply DECISION_CRITERIA to a report (pure function of recorded values)."""
    criteria = DECISION_CRITERIA['primary']
    branches = report.get('branches') or {}
    b, c = branches.get('B'), branches.get('C')
    complete = (report.get('comparison') or {}).get('status') == 'complete'
    gates = dict(comparison_complete=complete)
    if complete:
        b1, c1 = _entry(b, 1), _entry(c, 1)
        gates.update(
            reset_equality=(c.get('reset_equality') or {}).get('all_equal') is True,
            initial_predictions_equal=(c.get('initial_prediction_equality') or {}).get('bytes_equal') is True,
            update1_inputs_identical=(
                b1['subset_before']['predictions_sha256'] == c1['subset_before']['predictions_sha256']
                and b1['accumulation']['point'] == c1['accumulation']['point']
                and b1['accumulation']['uncertainty'] == c1['accumulation']['uncertainty']
                and b1['trainer']['fit_objective'] == c1['trainer']['fit_objective']
                and set(b1['trainer']['clip_norms']) == set(c1['trainer']['clip_norms'])
                and all(_close(c1['trainer']['clip_norms'][k], v, CLIP_IDENTITY_TOLERANCE)
                        for k, v in b1['trainer']['clip_norms'].items())),
            all_finite=_all_finite(report), clip_consistency=_clip_consistent(report),
            scratch_updates=report.get('scratch_updates') == SCRATCH_UPDATES_MAXIMUM
            and report.get('checkpoints_written') == 0)
        between = report.get('frozen_between_branches')
        final = report.get('frozen_base')
        gates['frozen_between_branches'] = (between.get('unchanged') is True) if between is not None else (
            False if require_frozen_final else None)
        gates['frozen_final'] = (final.get('unchanged') is True) if final is not None else (
            False if require_frozen_final else None)
    failed = sorted(k for k, v in gates.items() if v is False)
    reproduction = reproduction_check(b or {}, v2_reference) if complete else dict(status='not_evaluated')
    metrics = {}
    for name, branch in (('B', b), ('C', c)):
        m = {}
        for u in (1, 2):
            entry = _entry(branch, u)
            if entry is None:
                continue
            same = entry['same_example']
            m['S%d' % u] = same['subset']['point_ratio']
            m['M%d' % u] = same['monitor']['point_ratio_to_initial']
            m['S%d_uncertainty' % u] = same['subset']['uncertainty_ratio']
            m['M%d_uncertainty' % u] = same['monitor']['uncertainty_ratio_to_initial']
            m['accumulation_point_%d' % u] = same['accumulation']['point']
            m['S%d_category' % u] = _category(m['S%d' % u], criteria)
            m['M%d_category' % u] = _category(m['M%d' % u], criteria)
        metrics[name] = m
    primary, r = _rule(metrics.get('B', {}).get('S1'), metrics.get('C', {}).get('S1'), criteria)
    monitor_label, r_monitor = _rule(metrics.get('B', {}).get('M1'), metrics.get('C', {}).get('M1'), criteria)
    if complete and primary is None:
        gates['primary_ratio_defined'] = False                       # e.g. a zero before-loss (practically unreachable)
        failed = sorted(set(failed) | {'primary_ratio_defined'})
    if not complete:
        outcome = 'incomplete'
    elif failed:
        outcome = 'invalid'
    elif reproduction['status'] == 'differs':
        outcome = 'inconclusive_b_not_reproduced'
    else:
        outcome = primary
    return dict(
        absolute_losses=absolute_losses(report), first_update_ratio=first_update_ratio(b, c),
        criteria_version=DECISION_CRITERIA['version'], criteria_sha256=P.digest(DECISION_CRITERIA),
        stage='final (after the end-of-run frozen-base check)' if require_frozen_final else
              'in-run (frozen-final gate not yet evaluated)',
        outcome=outcome, interpretation=dict(DECISION_CRITERIA['outcomes']).get(outcome),
        gates=gates, failed_gates=failed, reproduction=reproduction, metrics=metrics,
        primary=dict(label=primary, r=r, E_B=None if metrics.get('B', {}).get('S1') is None else metrics['B']['S1'] - 1.,
                     E_C=None if metrics.get('C', {}).get('S1') is None else metrics['C']['S1'] - 1.),
        monitor=dict(label=monitor_label, r=r_monitor, concordant_with_primary=(monitor_label == primary)
                     if monitor_label is not None and primary is not None else None,
                     note='fit-monitor behaviour; never changes the primary outcome'),
        claims=DECISION_CRITERIA['claims'])


FINAL_STATUSES = ('passed', 'stopped_incomplete', 'stopped_not_admitted')


def no_conclusion(outcome, reason, *, stage='final'):
    if outcome not in ('incomplete', 'invalid'):
        raise ValueError('no-conclusion records are incomplete or invalid only')
    return dict(criteria_version=DECISION_CRITERIA['version'], criteria_sha256=P.digest(DECISION_CRITERIA),
                stage=stage, outcome=outcome, failed_gates=[reason],
                interpretation=dict(DECISION_CRITERIA['outcomes']).get(outcome), claims=DECISION_CRITERIA['claims'])


def finalize_decision(report, reason=None):
    """Session-level mapping (frozen reading rule): a failed or unfinished status is invalid, never incomplete."""
    status = report.get('status')
    decision = report.get('decision') or {}
    final = str(decision.get('stage', '')).startswith('final')
    if status not in FINAL_STATUSES:
        if not (final and decision.get('outcome') == 'invalid'):
            report['decision'] = no_conclusion('invalid', reason or 'final_status_%s' % status)
            if decision.get('outcome') is not None:
                report['decision']['superseded_outcome'] = decision['outcome']
    elif not final:
        report['decision'] = no_conclusion('invalid', 'no_final_stage_decision')
    return report['decision']


def outcome_of_record(manifest):
    """Read a finished manifest under the frozen reading rule (hard kill / non-Exception exit -> invalid)."""
    if not isinstance(manifest, dict):
        return 'invalid'                                             # no manifest (or not a record) -> invalid
    decision = manifest.get('decision') or {}
    if manifest.get('status') not in FINAL_STATUSES or not str(decision.get('stage', '')).startswith('final'):
        return 'invalid'
    outcome = decision.get('outcome')
    return outcome if outcome in OUTCOME_NAMES else 'invalid'


# ---------------------------------------------------------------- frozen plan content

def frozen_plan(*, config, plan, sources, plan_document, v2_reference_record, binding_set):
    """Machine-readable frozen plan: everything the launch must match, built only from code and inputs."""
    check_config(config)
    if plan.get('config_sha256') != P.digest(config):
        raise ValueError('plan is bound to a different config')
    return dict(
        schema=FROZEN_SCHEMA, kind=KIND, label=LABEL, binding_set=binding_set,
        config_sha256=P.digest(config), plan_sha256=P.digest(plan), v2_plan_sha256=plan['v2_plan']['sha256'],
        batch_origins_sha256=[b['origins_sha256'] for b in plan['batches']],
        monitor_origins_sha256=plan['monitor']['origins_sha256'],
        subset_origins_sha256=[b['subset']['origins_sha256'] for b in plan['batches']],
        branch_order=[n for n, _ in BRANCHES], learning_rates=dict(A=dict(AUTHORITATIVE_A_RATES), **plan['learning_rates']),
        rate_source=copy.deepcopy(RATE_SOURCE), rate_arithmetic=rate_arithmetic(),
        decision_criteria=copy.deepcopy(DECISION_CRITERIA), decision_criteria_sha256=P.digest(DECISION_CRITERIA),
        stop_rules=list(STOP_RULES), limits=dict(LIMITS), integrity=copy.deepcopy(INTEGRITY),
        sources=dict(sources), plan_document=dict(plan_document), v2_reference=v2_reference_record,
        preregistration=DECISION_CRITERIA['status'],
        excluded=['no rate grid, warm-up, update cap, new optimizer or architecture',
                  'not built to close the R1 unmoved-weight residual (documented, open, not a blocker)',
                  'no pilot update, pilot initialization, checkpoint, development scoring or holdout access'])
