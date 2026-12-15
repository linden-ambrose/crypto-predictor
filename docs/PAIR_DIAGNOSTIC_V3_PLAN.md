# Pair diagnostic v3: bounded update-stability experiment (branches B and C), plan v3.2

Final code task `pair-diagnostic-v3-code-r4` (QA task `pair-diagnostic-v3-code-r4-qa`); earlier boundaries are listed
in §14 (model role, routed opus/high). **Code and plan only.** Nothing has been
run on a GPU. There is no launch authorization. The decision criteria in section 6 were fixed in this text
and in `crypto_predictor/pair_diagnostic_v3.py` (`DECISION_CRITERIA`) before any v3 result existed. They are
**self-attested** by the producing session and frozen by content hash before execution. They are **not**
externally preregistered. The v2 A/B results (`docs/QA_PAIR_DIAGNOSTIC_V2_ARTIFACTS.md`) were known when the
criteria were written.

## 1. Question

v2 showed that one AdamW update from the original scratch initialization raises the same-example fit point
loss by about 11x at the approved rates (A) and by about 5.7x at 0.1x (B). Does a further 10x smaller first
update (C = 0.1 x B = 0.01 x A) reduce that same-example deterioration? Same model, data, objective and
protocol. Only the step size differs.

- **Severe same-example deterioration at B** supports an overshoot concern.
- **A lower rate that reduces it** supports a smaller-update hypothesis.

Neither outcome is evidence of convergence, a stable training policy, calibration or forecasting skill. Two
updates per branch may be insufficient, and "inconclusive" is a valid result.

**AdamW first-step disclosure.** The first AdamW step is approximately lr·g/(|g|+eps). It is approximately
independent of the clip coefficient (eps breaks exact invariance), and decay is numerically inactive at B and C.
Both branches start from the same init and see the same batch and gradient, so C's update-1 parameter change is
only **approximately** 0.1 x B's, along nearly the same direction.
- Floating-point AdamW updates need not be exactly proportional: each element is rounded in fp32, eps enters
  differently at each element, and some element changes round to zero.
- The C/B first-update ratio is therefore measured, not assumed. It is reported per rate group
  (`decision.first_update_ratio`, nominal 0.1, descriptive tolerance 2e-2 relative). It is never a gate. The CPU
  double gives about 0.1 within 2%; that is a fixture result, not a guarantee.
- S1_C is thus approximately a loss evaluation along the B update-1 direction at about one tenth of its length.
  A substantial reduction (r ≤ 0.5) is a plausible heuristic expectation if the loss changes gradually along that
  direction. Nothing guarantees it, and the plan does not assume it.
- `smaller_update_supported` mainly indicates that the same-example excess shrinks with step length along that
  direction, which is consistent with overshoot. It says nothing about rate-dependent moment dynamics.
  `not_explained_by_step_size` (r ≥ 0.8) would be the more surprising and more informative result.
- All thresholds and tolerances are experiment-specific heuristics fixed before any result. They are not
  universal guarantees or statistical tests. They are unchanged by this note.

Out of scope:
- The R1 unmoved-weight residual (`docs/PAIR_UPDATE_R1_REPORT.md`) is documented and open, but it is not a
  blocker. This experiment is not built to close it.
- The R1 warm-up and update-cap policy is not adopted. There is no rate grid, no new optimizer and no
  architecture change.

## 2. What is reused unchanged and what changes

Every reused file is imported without edits. These are the v2 diagnostic and launcher, the trainer, the
preflight helpers, `weights_direct`, `highres_probe`, `gpu_job` and every model, optimizer and data module. The
signed v2 receipts stay valid.

| Item | v3 |
|---|---|
| Arm | `d_joint_qk_lora8` (joint position-free set, rank-8 Q/K LoRA), NF4/BF16 frozen backbone, FP32 trainables |
| Optimizer | `SetGPUAccumulatedCPUAdamW` through `pair_diagnostic.DiagnosticSetAdamW`. Plain AdamW: weight decay 1e-4, betas (0.9, 0.999), eps 1e-8, foreach False |
| Clipping | Existing clip, once per update on the valid-cell-normalized gradient. Two groups: `mean_shared` = 1 and `variance` = 1 |
| Objective | `set_mean_variance_loss`. Point term is 0.5 x squared standardized error. Variance branch is detached. Uncertainty weight 1, variance floor 1e-4 |
| Normalization | Each microstep loss x its valid cells, summed, then divided by the update's total valid cells. Valid = `target_valid AND input_available` |
| Batching | Microbatch 1, effective batch 256, two complete updates per branch |
| Precision and paths | Unchanged (activation checkpointing, SDPA, detach paths) |
| Changed | Branch rates (B, C) and branch names/order. Added CPU-side summaries (section 5). Decision record. Frozen-plan and v2-reference bindings. Run directory and task IDs. Launcher `open_sets`: the artifact index falls back to the shared checkout when the checkout lacks it (a worktree); the store opener sha-checks it against the approved digest, and main-checkout behaviour is unchanged |

New files:
- `crypto_predictor/pair_diagnostic_v3.py`: config, rates, plan, optimizer subclass, run loop, decision rule
  and frozen-plan content.
- `crypto_predictor/pair_diagnostic_v3_instrument.py`: CPU-only reductions.
- `scripts/pair_diagnostic_v3.py`: launcher.
- `tests/test_pair_diagnostic_v3.py`.
- This document.

The run loop follows `pair_diagnostic.run_diagnostic` line by line. The v2 function hard-codes branches A and
B, so it is adapted rather than called.

## 3. Learning rates (authoritative source, asserted in code and tests)

The authoritative per-group rates come from `crypto_predictor/highres_memory.py`, `ADAMW_PRESET['learning_rates']`.
`SetGPUAccumulatedCPUAdamW` consumes them as native torch AdamW `param_groups` lr. They are recorded in
`runs/pair-diagnostic-v2/actual-diagnostic/manifest.json` under `branches.A.learning_rates` and
`branches.A.reset.param_groups`. The rate groups are:
- **encoder**: `encoder.*`, `asset_embedding.*`, `token_norm.*`, `attention.adapters.*`
- **mean**: `head.mean_head.*`
- **variance**: `head.variance_head.*`

| Group | A (not run) | B = A x 0.1 | C = B x 0.1 |
|---|---|---|---|
| encoder | 0.0003 | 2.9999999999999997e-05 | 3e-06 |
| mean | 0.0003 | 2.9999999999999997e-05 | 3e-06 |
| variance | 0.0001 | 1e-05 | 1.0000000000000002e-06 |

- All products are IEEE double. B is bit-identical to v2 branch B (`pair_diagnostic.rates(0.1)`).
- C is exactly 0.1 x B. For encoder and mean it is 1 ulp above A x 0.01 (2.9999999999999997e-06); for
  variance it is equal. This is recorded in `rate_arithmetic()`.
- The group ratios (encoder/variance, mean/variance, encoder/mean) are bit-identical in A, B and C.
- Decay is numerically inactive at B and C. The decoupled decay factor fp32(1 - lr x 1e-4) rounds to exactly 1 in
  both branches. It was already inactive in v2 B. The preset is unchanged, and the fact is recorded rather than
  corrected.

## 4. Inputs, branches and resets

**Inputs.** They are exactly the v2 plan entries. `build_plan` calls `pair_diagnostic.build_plan` and requires its
digest to equal the recorded v2 `plan_sha256` `b99a86fa…0521`.
- Update 1: seed-7 epoch-0 fit permutation [0:256] (`086a54ea…`, 1,532 valid cells).
- Update 2: permutation [256:512] (`800a2d69…`, 1,526 valid cells).
- Monitor: [512:544], 32 fit origins, 192 valid cells. It is disjoint from the training origins, but label
  windows overlap, so it is not independent.
- Subsets: the first 32 origins of each update batch.
- Everything is fit-only (< 2024-07-01). There is no development, calibration, validation or holdout scoring.

**Branches.** B runs first, then C. Each branch is built as follows:
- RNG is restored to one snapshot, then `torch.manual_seed(7)` runs immediately before construction.
- The optimizer is fresh, the sampler position is 0 and no checkpoint is used.

**Reset proof (v2 `reset_record`).** Before C is compared, its record must equal B's on these fields:
- RNG hashes before and after construction
- initial trainables hash
- empty moments, no gradients, no hooks, no pending microsteps
- sampler position
- modes
- param groups, apart from lr

Two further identity checks follow:
- The initial monitor predictions must be byte-equal.
- The update-1 inputs must be identical across branches: subset-before predictions, accumulation loss, fit
  objective and clip-call norms (decision gate).

**Isolation.**
- The frozen-base fingerprint is taken after load, between branches and at the end.
- Each branch's model and optimizer are destroyed and weakref-checked.
- Outputs go to `runs/pair-diagnostic-v3/actual-diagnostic/manifest.json`, with separate `branches.B` and
  `branches.C` records.
- v1 and v2 run directories and QA reports are refused as v3 inputs or outputs. The v2 manifest and dry-run
  are only read, and only after an sha256 check.

**Budget.** There are at most two complete scratch updates per branch, four in total, with a hard cap. None of
them counts toward a pilot or initializes one. The optimizer refuses `state_dict` and `load_state_dict`, and no
checkpoint is written.

## 5. Measurements (identical-example; train mode and eval mode kept separate)

These are the measurements per branch:
- **At initialization:** the fixed monitor.
- **For each update:**
  - the update's subset immediately before and immediately after the update;
  - the training-mode accumulation record of the full batch;
  - the trainer and optimizer records;
  - the monitor after the update.

Measurement modes:
- **Eval:** eval mode, `no_grad`, with modes and every RNG state restored. This is v2 `measure`.
- **Accumulation:** a read-only forward hook in training mode, at the pre-update parameters, over the full
  256-origin batch. It is labelled `TRAINING-mode` in `same_example.accumulation` and is never used for an
  outcome.

Recorded at initialization and after each update:
- Fixed monitor loss, and the same-batch subset loss before and after. Point and uncertainty are recorded
  separately. **Point is primary.**
- Valid-cell counts per asset and horizon.
- Predicted-mean spread: std, min and max per asset and horizon, a pooled value and a within-cell value.
- Residual bias and target spread.
- Predicted-variance summaries per cell and pooled, plus variance-floor proximity.
- Finiteness.
- Prediction change on identical origins: RMS/max |dμ| and the change in variance, for the subset and for the
  monitor (both from the previous state and from initialization).

Optimizer record:
- **Inherited from v2:** clip-call pre-clip norms and coefficients; per-family post-clip gradient norms;
  derived pre-clip norms; update norms, max, RMS/lr, relative change and moved fraction; LoRA ‖ΔW‖.
- **Added:** per rate group pre-clip and post-clip gradient norms and update magnitudes; a clip-consistency
  check (relative 1e-4); finiteness of gradients, masters and updates.

The added instrumentation is lightweight and CPU-only. It reads values the v2 code already holds (CPU
accumulators, the v2 CPU master snapshot and predictions of 32 x 2 x 3 cells). It creates no device tensor, no
extra encoder copy and no gradient dump. A CPU test shows it does not change trainables, moments, RNG, logs or
modes.

## 6. Decision criteria (fixed now; `DECISION_CRITERIA`, version `pair_diagnostic_v3.1_criteria`)

**Primary metric (precise definition).**
- **Quantity:** the identical-example eval-mode **point** loss (0.5 x squared standardized error, mean over the
  valid cells) of the update-1 training subset.
- **Subset:** the first 32 origins (permutation positions 0–31) of update batch 1. The origins, labels and
  valid-cell mask are the same in both branches.
- **Loss values:** L_before is the subset loss at the original initialization, immediately before update 1.
  L_after is the subset loss immediately after update 1.
- **Ratio and excess:** S1 = L_after / L_before, per branch. E = S1 − 1 is the relative change of the subset point
  loss.
- **Reduction:** r = E_C / E_B = (S1_C − 1) / (S1_B − 1). It is the fraction of B's relative same-example increase
  that remains at C.
- **Monitor ratio:** M1 uses the same definitions on the 32 monitor origins (positions 512–543), with L_before
  equal to the monitor loss at initialization.

**Edge cases (stated before any result; the outcome logic is unchanged).**
- If L_before = 0, S1 is undefined and the outcome is `invalid` (gate `primary_ratio_defined`).
- r is computed **only** when S1_B ≥ 2. Its denominator E_B is then ≥ 1, so it is never near zero or negative.
- If S1_B < 2, no r is computed and the outcome is `inconclusive_b_not_severe`.
- If C lowers its own subset loss (E_C < 0), r is negative, which counts as r ≤ 0.5. No clipping, absolute value
  or smoothing is applied to r.

**Thresholds** (2.0, 0.95, 0.5 and 0.8, plus the tolerances 1e-4, 1e-6 and 2e-2) are experiment-specific
heuristics fixed before any v3 result. They are not universal guarantees and carry no significance level.

**Absolute values are always reported.** The ratio is never reported alone. `decision.absolute_losses` records,
for both branches:
- the monitor point and uncertainty at initialization;
- for each update:
  - the training subset's point and uncertainty before and after, with deltas (after − before);
  - the monitor's point and uncertainty before the update and after it, with deltas from the previous state and
    from initialization;
  - valid-cell counts and origin hashes;
  - the separate training-mode accumulation losses;
- per update, the C − B differences of the after values.

Point loss is primary and uncertainty loss is separate. The same deltas are in each update's `same_example`
record.

**Gates.** If any gate fails, the outcome is `invalid`.
- The comparison is complete.
- C reset equality holds and the initial monitor predictions are byte-equal.
- The update-1 inputs are identical across branches. Subset-before prediction bytes, accumulation losses and the
  fit objective must be exactly equal (forward only). Clip-call pre-clip norms must agree within relative 1e-6
  (backward reductions; v2 observed exact equality).
- Everything is finite and clip-consistent.
- The frozen base is unchanged between branches and at the end.
- There are 4 committed scratch updates and 0 checkpoints.

**Reproduction.** Branch B is compared with recorded v2 B:
- `bitwise`: every prediction hash and number is equal.
- `numerical`: hashes differ, but every number is within relative 1e-4.
- `differs`: otherwise. The outcome is then `inconclusive_b_not_reproduced`.

**Outcomes.** The rules are applied in order, and the first match wins.

| Outcome | Rule |
|---|---|
| `invalid` | Final status `failed`, or not passed/stopped_* (any terminal failure: exception, guard, watchdog or host stop, integrity or precheck mismatch; a cleanup failure; a non-Exception exit or hard kill), or no final-stage decision |
| `incomplete` | Admission/budget stop only: insufficient overall budget before the load, a branch or update not admitted, or an unaffordable accumulation discarded (status `stopped_*`) |
| `invalid` | A gate failed, or the primary ratio is undefined (zero before-loss) |
| `inconclusive_b_not_reproduced` | Reproduction is `differs` |
| `inconclusive_b_not_severe` | S1_B < 2 |
| `smaller_update_supported` | S1_B ≥ 2, r ≤ 0.5 and S1_C < 2 |
| `overshoot_supported_reduction_partial` | S1_B ≥ 2, r ≤ 0.5 and S1_C ≥ 2 |
| `not_explained_by_step_size` | S1_B ≥ 2 and r ≥ 0.8 |
| `inconclusive_intermediate_reduction` | S1_B ≥ 2 and 0.5 < r < 0.8 |

**Secondary results.** These are reported and never change the outcome.
- The monitor ratio M1 (monitor point after update 1 divided by its value at initialization) is put through the
  same rule. The result is a separate fit-monitor label, with a concordance flag. This keeps training-subset
  improvement distinct from fit-monitor behaviour.
- S2 and M2 (update 2, and the monitor relative to initialization) are labelled improved (≤ 0.95), severe (≥ 2)
  or neutral.
- Uncertainty-loss ratios and training-mode accumulation losses are reported separately.

The rule is a pure function (`evaluate`) of recorded values.
- It runs in-run (kept as `decision_in_run`, stage `in-run`) and again after the final frozen-base check
  (`decision`, stage `final`). Both are recorded.
- Session-level mapping (`finalize_decision`, in the child's `finally`): a final status other than `passed` or
  `stopped_*` makes `decision` `invalid`, whatever was computed before. A terminal failure records `invalid`. Only
  an admission/budget stop records `incomplete`.
- Reading rule (`outcome_of_record`): the outcome of record is `decision` with stage `final`. A manifest whose status
  is `failed` or `running`, or that lacks a final-stage decision (for example after a hard kill), is read as
  `invalid`.
- Its digest is bound into the config, the frozen plan and the authorization.

**Reporting note.** Reproduction also requires B's update-2 values to match v2 within relative 1e-4, although S1
uses update 1 only. This conservative choice is fixed now and must be mentioned when the result is reported.

## 7. Stop rules (the future session)

1. **Before the lock.** A mismatch in any of these refuses the launch: frozen plan, sources, QA receipt,
   dry-run, authorization, wrapper bytes, approvals, route or identity. Existing v3 launch evidence also refuses
   it. There is no automatic retry.
2. **Under the lock.** The same static bindings are checked again. A mismatch writes
   `child-precheck-failure.json` and exits.
3. **Phi-4 direct-I/O verification.** A mismatch or error is a terminal failure before any load. There is no
   retry and no buffered fallback.
4. **Overall budget.** If too little budget is left before the load, the status is `stopped_not_admitted`.
5. **Device guard.** Whole-device use above 11,100 MiB, or telemetry older than 3 s, stops the session.
6. **Time caps.** The post-load watchdog is 600 s and the overall schedule is 1,500 s, with the host sending
   SIGTERM at `terminate_at`. Neither is extended.
7. **Admission (v2 rule, unchanged).**
   - B starts only if it fits.
   - C starts only if its projection from B's measured update time fits.
   - Each update starts only if it fits.
   - An unaffordable accumulation is discarded and never stepped. The comparison is then `incomplete`.
8. **Terminal failures, with the record preserved:**
   - a nonfinite loss, gradient or prediction;
   - a reset-equality failure;
   - a frozen-base change;
   - a planned-cell mismatch;
   - exceeding the scratch-update cap.
9. **Never:** retry, relaunch, use a smaller batch, substitute a partial update, extend a deadline or the
   watchdog, or write a checkpoint.

## 8. Expected runtime and memory (estimate, not a benchmark)

The v2 run had the same structure: one load, two branches, two 256-origin updates each and the same
measurements. Its figures were:
- verification 81.5 s and load 91.4 s;
- post-load 410.0 s (branch windows 197.6 s and 185.1 s; updates 91–102 s each);
- overall 598.7 s;
- sampled peak 10,276 MiB, against a cap of 11,100 MiB.

What v3 adds, and its expected cost:
- **Step size.** Lower rates do not change the work per update.
- **Frozen-plan recomputation.** Plan rebuild, hashing of 37 source files and reading the 2 MB v2 manifest.
  This takes about 1–3 s each time, once before the lock and once under it.
- **CPU summaries.** A few milliseconds per measurement.
- **Device memory.** There is no new device allocation.

Expected v3 figures:

| Quantity | Expected | Cap | Headroom |
|---|---|---|---|
| Post-load | 410–430 s | 600 s | ≈ 170 s |
| Overall | 600–640 s | 1,500 s | ≈ 860 s |
| Peak device memory | ≈ 10,276 MiB (unchanged) | 11,100 MiB | ≈ 820 MiB |

The v2 admission estimate is unchanged: full pre-load estimate 671.6 s, branch 241 s, comparison 500.25 s. Both
branches and every diagnostic are therefore expected to fit. If C's measured projection does not fit, the
admission rule labels the result `incomplete` rather than extending anything.

## 9. Integrity

**Retained unchanged.**
- In the GPU child, before the load, `weights_direct.verify_official_weights_direct` checks all 8 Phi-4 files.
  It uses O_DIRECT, fails closed and has no buffered fallback.
- The BTC/ETH stores are opened in evidence mode with the full-verify receipt `dba46564…`.
- The frozen-base fingerprints are kept.
- No integrity check is revised or bypassed.

**Not attested (disclosed).**
- The direct-read verification attests only the bytes that kernel-accepted O_DIRECT reads returned before the
  load.
- `Phi3Model.from_pretrained` then reads the shards buffered, through the page cache and safetensors mmap. That
  load was not attested in v2 and is not attested here.
- The frozen-base fingerprint proves only that nothing changed during the run.
- "Loaded weights equal the manifest" must not be claimed.

**Unresolved prerequisite.**
- On 2026-10-26, a cached read and a direct read of Phi-4 shard 3 disagreed. That host-integrity discrepancy is
  still unexplained.
- The user accepted the risk (2026-10-28), but no check ties the buffered load to the manifest.
- The BTC/ETH uncached re-verification record is dated 2026-10-28
  (`runs/pair-diagnostic-v1/reverify-2026-10-28/reverify.json`, dd `iflag=direct`). The stores are still opened
  buffered.
- Whether that record must be renewed is a user decision.
- No new full-file hashing campaign was run for v3.

## 10. Bindings: reused and requiring renewal

**Reused unchanged** (valid only while their bytes are unchanged):

| Binding | Value |
|---|---|
| Weights manifest and prior verification | `weights/phi4/download-manifest.json`, `runs/phi4-nf4-feasibility/manifest.json` |
| Full-verify | `dba46564…` |
| Preflight manifest | `d664eee3…` |
| Stop receipt | `runs/ltc-highres/stop-receipt.json` `e93ce677914eb76e05510efe927a9134508843fe1f027f3ede3b2caf85b23e7b` |
| Host boundary | `b055d4ff…` |
| Scoped router config | `d5f77ccc…` |
| Key wrapper | `49a419ac…` |
| Existing byte-bound approvals | trainer, preflight and v2 code tasks |
| Status approvals (`pair_preflight.STATUS_APPROVALS`) | `multiasset-sync-adapter-v1`, `asset-set-model-v1`, `asset-set-probe-code-v1`, `asset-set-checkpointed-v1`, `asset-set-memory-probe-code-v1`, `asset-set-allocation-code-v1` |
| v2 manifest | `cba475cb…` (B reference) |
| v2 dry-run | `4633e209…` (plan `b99a86fa…`, config `7b0a9f72…`) |

**Require renewal** (they are new for v3; none of the v2 ones can be reused):
1. Router task `pair-diagnostic-v3-code-r4` (`CODE_TASK_ID`), approved and byte-bound to
   `.worktrees/pair-diagnostic-v3` (4 code files). The final IDs are named in the launcher in advance, because
   any code edit invalidates earlier approvals. The superseded v3 IDs `pair-diagnostic-v3-code`, `-code-qa`,
   `-code-r2`, `-code-r2-qa`, `-code-r3` and `-code-r3-qa` are in `PRIOR_TASK_IDS`, like the v1/v2 IDs. A receipt or
   GPU-task dependency that names one of them is refused.
2. An independent QA task `pair-diagnostic-v3-code-r4-qa` (`QA_TASK_ID`), run by a distinct actor, and its PASS receipt
   `runs/pair-diagnostic-v3/code-qa-receipt.json`. The receipt binds all 37 `SOURCES`, including this document.
   Its report path must not be a v1 or v2 QA report.
3. Byte-exact integration into the main checkout.
4. A dry-run from the main checkout, which writes `frozen-plan.json` first and then `dry-run.json`.
5. A new GPU task `pair-diagnostic-v3-gpu`: systems-owned, depending on the code task.
6. An operator record.
7. `gpu-authorization.json` with schema `pair_diagnostic_gpu_authorization_v3`, plus the v2-style
   `key_wrapper_actual_behaviour` and `user_authorization` fields.
8. **Fresh user authorization.** The single v2 launch authorization has been consumed.
9. Host approval.
10. At launch, new route, identity, launch, process, execution and cleanup records.

Any code change after the QA PASS needs renewed review and a new freeze.

## 11. Proposed commands (do not run before sections 10.1–10.9 are complete)

```
# main checkout, CPU only, after QA PASS and byte-exact integration (overseer creates runs/pair-diagnostic-v3/)
CUDA_VISIBLE_DEVICES= .venv-backbone/bin/python scripts/pair_diagnostic_v3.py dry-run \
    --frozen-plan runs/pair-diagnostic-v3/frozen-plan.json --report runs/pair-diagnostic-v3/dry-run.json --with-double
# one launch, systems role, after authorization (the reviewed key wrapper execs the launcher)
.venv-backbone/bin/python runs/pair-trainer-v1/with_key.py \
    /home/linde/Desktop/crypto-predictor/.venv-backbone/bin/python \
    /home/linde/Desktop/crypto-predictor/scripts/pair_diagnostic_v3.py launch
```

The launcher passes `scripts/gpu_job.py --nonblocking -- .venv-backbone/bin/python scripts/pair_diagnostic_v3.py run`
under the shared `.gpu.lock`.

## 12. Implementation risks reviewed on CPU (tiny fixture; mechanics only)

| Risk | Test |
|---|---|
| Actual per-group rates; multiplier arithmetic (1 ulp, ratios, inactive decay) | `test_rates_are_the_authoritative_preset_chained_by_exact_tenths`, `test_optimizer_groups_carry_the_branch_rates_and_inherit_everything_else` |
| Config identical to v2 except declared keys | `test_config_keeps_every_v2_field_except_the_declared_replacements` |
| Unchanged baseline behaviour (v3 B is bitwise v2 B; read-only instrumentation; production gradient) | `test_v3_branch_b_is_bitwise_the_v2_branch_b_and_instrumentation_is_read_only` |
| Normalization and masking | `test_valid_cell_normalization_and_masking_are_the_production_ones_at_rate_c`, `test_measurement_is_read_only_deterministic_and_counts_valid_cells` |
| Diagnostic reductions | `test_rate_group_summary_equals_direct_cpu_reductions`, `test_prediction_summary_and_change_reductions_respect_the_mask` |
| Same inputs as v2 | `test_plan_is_the_v2_plan_rebound_to_the_v3_config`, `test_real_plan_reproduces_the_recorded_v2_inputs_exactly`, `test_v2_reference_constants_equal_the_bound_v2_evidence` |
| State resets | `test_branches_b_then_c_share_init_and_batches_and_differ_only_in_rate`, `test_rng_disturbance_after_branch_b_does_not_reach_branch_c`, `test_reset_equality_failure_stops_before_branch_c_is_compared` |
| Interrupted-update accounting | `test_unaffordable_accumulation_is_discarded_not_counted_and_labelled_incomplete`, `test_interrupted_updates_are_never_counted_and_a_post_step_failure_is_marked`, `test_branch_c_not_admitted_keeps_b_and_is_incomplete` |
| Decision rule, gates, reproduction, absolute-loss reporting, r edge cases (v3.1) | `test_absolute_losses_and_deltas_are_reported_for_both_branches`, `test_ratio_definition_edge_cases_are_stated_and_applied`, `test_primary_rule_outcomes_and_boundaries`, `test_gates_reproduction_and_secondary_labels`, `test_decision_criteria_are_fixed_constants_bound_by_digest` |
| Outcome mapping of failures, first-step disclosure, in-run and final decisions, undefined ratio, post-step summary failure (QA r2) | `test_session_failures_map_to_invalid_and_only_budget_stops_to_incomplete`, `test_child_terminal_and_non_exception_exits_record_invalid`, `test_first_step_disclosure_is_in_the_frozen_claims_and_thresholds_are_unchanged`, `test_in_run_decision_is_kept_beside_the_final_one`, `test_undefined_primary_ratio_is_invalid`, `test_summary_failure_after_the_step_leaves_the_update_marked_counted` |
| Launcher (frozen plan, bindings, prior-evidence refusal, launch and child) | the `test_*frozen*`, `test_static_bindings_*`, `test_forged_*`, `test_launch_*`, `test_child_*` and `test_v1_and_v2_*` tests |

## 13. Remaining review conditions

1. **Independent code QA by a distinct actor.** It should cover:
   - the adapted run loop against `pair_diagnostic.run_diagnostic`;
   - the decision thresholds, which must be judged before any result exists;
   - the reproduction tolerance;
   - the launcher diff against the v2 launcher.
2. **Main-checkout dry-run.** It must show:
   - `frozen_plan.content_sha256` and the `dry-run` bindings;
   - 37 sources;
   - `cuda_initialized: false` and `gpu_output_absent: true`;
   - the double complete with reset equality;
   - `prior_v3_launch_evidence: []`;
   - batch shas `086a54ea…` and `800a2d69…`, and v2 plan `b99a86fa…`.
3. **The authorization carries:**
   - the integrity disclosure from section 9;
   - the v2 conditions C1 (`key_wrapper_actual_behaviour`) and C2 (report path);
   - a statement that the BTC/ETH re-verification evidence was accepted or renewed.
4. **Claims stay within section 6.** That means:
   - no forecasting, convergence or policy claim;
   - no "loaded weights equal the manifest";
   - results conditional on host reliability;
   - one seed, fit only, and a non-independent monitor.
5. **The R1 residual stays open.** It is a documented non-blocker for this diagnostic. Promotion rules about
   missing gradients still apply to any later pilot.

## 14. Version history

Earlier plan texts are archived byte-exact by the overseer. The quoted passages below and the full sha256 values
identify them.

- **v3 (code task `pair-diagnostic-v3-code`).** Plan sha256
  `6428e807166dd083e690413d33fa40acdb998d3500a30f2cecd2f240bdf504d9`, archived as
  `docs/archive/PAIR_DIAGNOSTIC_V3_PLAN.v3.2026-10-29.md`. QA PASS_WITH_CONDITIONS (`docs/QA_PAIR_DIAGNOSTIC_V3.md`).
- **v3-r2 (`pair-diagnostic-v3-code-r2`).** Plan sha256
  `8a8dd61580f5518a9bf85b087ac8c1ad492679c9298198c393e38f4c3112ff6b`, archived as
  `docs/archive/PAIR_DIAGNOSTIC_V3_PLAN.r2.2026-10-29.md`; criteria version
  `pair_diagnostic_v3_criteria_v1`. It applied QA R1/R2/M1–M7: failure-outcome mapping, the first-step disclosure,
  the explicit stop receipt and status approvals, the kept in-run decision, the undefined ratio as invalid,
  "pre-specified" wording, the declared `open_sets` fallback, the update-2 reproduction note and the summary
  ordering.
- **v3.1 (`pair-diagnostic-v3-code-r3`).** Plan sha256
  `9679fed96c43aa38734e0ff5e998ea9e638404990b42e7769dcc43a7550cacaf`; review PASS_WITH_CONDITIONS. Criteria version `pair_diagnostic_v3.1_criteria`. Narrow
  correction; no threshold or outcome rule changed:
  1. The r2 claim that a locally smooth loss implies r ≤ 0.5, and that C's first update is exactly 0.1 x B along
     the identical direction, is replaced. The new text says floating-point AdamW updates need not be exactly
     proportional; the C/B ratio is approximate, measured and reported (`first_update_ratio`); r ≤ 0.5 is only a
     heuristic expectation; and all thresholds are experiment-specific heuristics. The change is in §1, in
     `DECISION_CRITERIA['claims']` and in the tests.
  2. r, S1, the subsets and the edge cases are defined precisely in §6 and `DECISION_CRITERIA['primary']`. The
     existing rules already covered every edge case (r is computed only when S1_B ≥ 2; L_before = 0 is invalid;
     negative r counts as ≤ 0.5), so no logic changed.
  3. Absolute same-example losses and deltas for the subsets and the monitor, at initialization and after each
     update, for both branches, plus C − B differences, are recorded (`decision.absolute_losses` and the
     `same_example` deltas).
  4. This version history was added.

  The r2 §1 passage that was replaced, verbatim:

  > **AdamW first-step disclosure.** The first AdamW step is about lr·g/(|g|+eps). It does not depend on the clip
  > coefficient, and decay is numerically inactive at B and C. Both branches start from the same init and see the
  > same batch and gradient, so C's update 1 is exactly 0.1 x B's update along the identical direction (the CPU test
  > confirms the update-norm ratio 0.1 within 2%). S1_C is therefore a one-dimensional loss evaluation at one tenth of
  > the B step. For any locally smooth loss, r ≤ 0.5 is the expected result. `smaller_update_supported` thus mainly
  > confirms that the excess scales with step length (overshoot along that direction); it says nothing about
  > rate-dependent moment dynamics. The informative signal is r ≥ 0.8 (`not_explained_by_step_size`). The thresholds
  > are unchanged by this note.

  The r2 claims sentence that was replaced (`DECISION_CRITERIA['claims']`, r2), verbatim: "the first AdamW step is
  about lr*g/(|g|+eps), invariant to the clip coefficient, and decay is numerically inactive at B and C, so the
  update-1 change of C is 0.1 x that of B along the identical direction (same init, batch and gradient); S1_C is
  therefore a one-dimensional loss evaluation at one tenth of the B step, and for any locally smooth loss r <= 0.5
  is the expected result: smaller_update_supported mainly confirms that the excess scales with step length
  (overshoot along that direction), not anything about rate-dependent moment dynamics; r >= 0.8
  (not_explained_by_step_size) is the informative signal."

  The r2 primary-metric paragraph of §6 said: "S1 = the eval-mode point loss of the update-1 training subset after
  update 1, divided by the same loss before update 1, per branch. Excess E = S1 - 1. Reduction r = E_C / E_B."

- **v3.2 (`pair-diagnostic-v3-code-r4`; this text).** Criteria are unchanged (`pair_diagnostic_v3.1_criteria`). No
  logic or threshold changed. The changes are:
  1. `CODE_TASK_ID` and `QA_TASK_ID` are now the final router tasks `pair-diagnostic-v3-code-r4` and
     `pair-diagnostic-v3-code-r4-qa`. They bind the QA receipt, the byte-bound approval, the GPU-task dependency, the
     dry-run binding set and the authorization.
  2. The superseded v3 IDs (`pair-diagnostic-v3-code`, `-code-qa`, `-code-r2`, `-code-r2-qa`, `-code-r3`,
     `-code-r3-qa`) are added to `PRIOR_TASK_IDS` and refused as the v1/v2 IDs are.
  3. `outcome_of_record(None)` or any non-record now returns `invalid`.
  4. This history now gives full plan hashes and points to the archived v3 and r2 texts.
