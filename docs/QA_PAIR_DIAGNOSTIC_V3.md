# QA: pair diagnostic v3 code (branches B and C)

Task `pair-diagnostic-v3-code-qa` (review_of `pair-diagnostic-v3-code`; routed opus/high), independent reviewer
(distinct actor from the producer). Review only. No GPU (CUDA_VISIBLE_DEVICES empty throughout), no network, no
secrets read, no weight reads or hashing, no launch, no edits to producer files, receipts, manifests or `runs/`
evidence.

**Verdict: PASS_WITH_CONDITIONS.** Two required conditions, both text/outcome-mapping fixes that must be made
before the freeze (R1, R2). Minor items M1 to M7 are recommended.

## Producer files (sha256; identical before and after this review)

| File | sha256 |
|---|---|
| crypto_predictor/pair_diagnostic_v3.py | 04443eb19afb4e0f995b894da8e82b07bab905684e39ff20f9101f45784430dd |
| crypto_predictor/pair_diagnostic_v3_instrument.py | f1d6fb88ce625af7c668a828240c5c0ec660debf90abad670a71c3ca7feb9457 |
| scripts/pair_diagnostic_v3.py | 2247ce69faf212e9ba6f085ef397f0d560125a3a7873e1e818580369dba2e58c |
| tests/test_pair_diagnostic_v3.py | ce9bc069903e184d3bbe1ec5d1486ceae4f8e37af01366964d56563240dcf078 |
| docs/PAIR_DIAGNOSTIC_V3_PLAN.md | 6428e807166dd083e690413d33fa40acdb998d3500a30f2cecd2f240bdf504d9 |

The producer worktree contains only these 5 untracked files. All reused modules come from the main checkout. The
32 source hashes in `runs/pair-diagnostic-v2/code-qa-receipt.json` all still match the main checkout, so the v2
code is unchanged and v3 imports it without edits.

## How it was checked

- I built a scratch tree outside every worktree. It contains root `crypto_predictor/`, `scripts/`, `tests/` and
  `config/` without `__pycache__`, overlaid with the 5 producer files.
- Read-only copies of the immutable evidence the tests need were placed in the scratch tree: full-verify,
  host boundary, scoped config, stop receipt, preflight manifest, key-wrapper bytes, artifact index, the v2
  manifest and dry-run, and `weights/phi4/download-manifest.json`. That last file is JSON only; no weight file
  was read. The BTC/ETH store was symlinked read-only.
- Tests were run with `.venv-backbone` python and pytest from root `.venv` (appended to `sys.path`).
- `tests/test_pair_diagnostic_v3.py` and `tests/test_pair_diagnostic.py`: **79 passed, 0 skipped**. The skip-prone
  real-evidence tests were exercised: the real plan reproduces the v2 inputs, and the v2 reference constants
  equal the bound v2 manifest.
- `scripts/pair_diagnostic_v3.py dry-run --with-double` ran on CPU in the scratch tree, with outputs in the
  scratchpad. Result:
  - status passed, `cuda_initialized: false`, `gpu_output_absent: true`, `prior_v3_launch_evidence: []`;
  - 37 sources;
  - batches `086a54ea…` and `800a2d69…` (1,532 and 1,526 cells), monitor 192 cells, v2 plan `b99a86fa…`;
  - the double completed: reset equal, initial predictions byte-equal, 4 scratch updates, every in-run gate true;
  - frozen-plan content sha256 `747a792f8cd9e9c624ed4defea97a986233940d68006fefedfb982510a5df5dd`. The content
    has no absolute paths, so a byte-exact main-checkout integration should reproduce it. This is informational
    only and is not an attestation.

## Findings by review item

### 1. Numeric rates (correct)

`highres_memory.ADAMW_PRESET['learning_rates']` = encoder 3e-4, mean 3e-4, variance 1e-4. The v2 manifest
`branches.A.learning_rates` and `branches.A.reset.param_groups` hold the same values (173, 2 and 2 parameters).
I recomputed the arithmetic independently in IEEE double:

- B = A × 0.1 = 2.9999999999999997e-05 / 2.9999999999999997e-05 / 1e-05. This is bit-equal to `D.rates(0.1)` and
  to v2 `branches.B`.
- C = B × 0.1 = 3e-06 / 3e-06 / 1.0000000000000002e-06.
- The ulp note is correct. For encoder and mean, C is +1 ulp from A × 0.01 = 2.9999999999999997e-06. For
  variance, C equals A × 0.01.
- The group ratios are bit-identical in A, B and C (2.9999999999999996).
- The fp32 decay factor 1 − lr·1e-4 rounds to 1.0 at B and at C, so decay is numerically inactive. This is recorded
  and the preset is unchanged.

`rates()` asserts both the preset and the expected values. `run_diagnostic` asserts each param group's lr against
the plan, and `reset.param_groups` records the actual lr.

### 2. Code path identical to v2 except declared deltas (yes)

I diffed the v3 module against `pair_diagnostic.run_diagnostic`. The loop is line-for-line v2. The only
differences are these declared deltas:
- branch names and multipliers;
- `measure` keeps the predictions and adds the CPU `v3` summary;
- `counted` / `scratch_updates_attempted` / `parameters_possibly_changed` flags;
- `prediction_change`;
- a restructured `same_example` record;
- the decision in `_finish`.

`ChainedRateSetAdamW` repeats the v2 constructor steps (production constructor, lr override, inherited
`_validate_native`). It adds summaries only in `_record`, after `super().step()`. `step`, normalization and
clipping are inherited.

The launcher diff of `run`/`launch` against v2 is limited to:
- run-dir and task IDs;
- frozen-plan and v2-reference bindings;
- the integrity strings;
- the decision records;
- `decision_outcome` in the cleanup receipt.

There is one undeclared delta, `open_sets` index fallback (M5). It is safe.

Bitwise baseline equality: `test_v3_branch_b_is_bitwise_the_v2_branch_b_and_instrumentation_is_read_only` shows
that v3 B, v2 B and uninstrumented B produce identical trainables, moments, RNG, logs and modes. It also shows
that production and C share the same update-1 gradient and clip norms.

### 3. Normalization, resets, isolation, accounting, frozen base, instrumentation (adequate)

- **Normalization.** Valid-cell normalization and masking are the production ones. The test compares accumulated
  gradients with the pooled-mean gradient on a mixed-validity origin at rate C and rejects ×cells and ÷cells.
- **Resets.** Before each branch the RNG is restored to one snapshot, then `manual_seed(7)` runs inside
  `build_model`. The optimizer is fresh. The v2 `RESET_KEYS` and the param groups except lr must be equal. The
  initial monitor bytes must be equal. A post-construction RNG disturbance does not reach C (test).
- **Admission and interrupted updates.** An unaffordable accumulation is discarded, never stepped and not counted,
  and the result is `incomplete`. A failure during accumulation is not counted. A post-step failure is marked
  `parameters_possibly_changed` and is not counted. C not admitted gives `incomplete` with B preserved. All are
  tested.
- **Frozen base and destruction.** The frozen-base fingerprint is taken after load, between branches and at the
  end. The weakref destroy check is unchanged.
- **Instrumentation.** It is CPU numpy/torch-CPU arithmetic on values v2 already holds. There is no `.cuda`, no
  new device tensor and no extra encoder copy, and the v2 CPU master snapshot is reused. Its read-only behaviour
  is tested.

### 4. Decision rule and freeze mechanics (logic correct; text/code mismatches → R1, R2)

**Primary rule.** S1 = subset point after/before for update 1, E = S1 − 1, r = E_C/E_B, evaluated only when
S1_B ≥ 2 (so E_B ≥ 1 > 0).
- Boundaries: S1_B = 2 counts as severe; r = 0.5 is a clear reduction; r = 0.8 is no reduction; 0.5 < r < 0.8 is
  intermediate.
- Negative r (C improves) maps to `smaller_update_supported`.
- `overshoot_supported_reduction_partial` requires S1_B ≥ 3, which is consistent.
- Order: incomplete, then gates → invalid, then reproduction `differs`, then B not severe, then the primary rule.
  It matches §6, and the boundary cases are parametrized in the tests.

**Gates.**
- Update-1 identity is exact for forward quantities. The trainer's `fit_objective` has only the keys
  total/point/uncertainty, as confirmed in the v2 manifest.
- Clip norms must agree within relative 1e-6.
- The frozen gates are `None` in-run and are required in the final stage.
- Reproduction: bitwise, numerical (1e-4) or differs, applied to all recorded B values for both updates.

**Freeze and bindings.**
- The frozen plan is written by code after the static checks and before the CPU double executes. It is
  exclusive, and an existing file is reused only when its content is identical.
- It holds the criteria, rates and their arithmetic, the config, plan, 37 sources, the plan document, the v2
  reference, limits and integrity.
- The launcher recomputes it before the lock (`verify_frozen_plan` inside `static_bindings`). The child recomputes
  it under the lock and compares `P.digest(bound)` with `bindings_sha256` in the launch record.
- The authorization binds the frozen-plan file and content sha and the criteria sha.
- Forged criteria, rates, sources and dry-runs are refused before any route or process (tests).

**Disclosure.** "Self-attested, NOT externally preregistered", with the v2 A/B results known when the criteria
were written, appears in the criteria, the plan header and the frozen plan's `preregistration`.

### 5. Launch path (unchanged; estimates plausible)

- `gpu_job.py --nonblocking` runs under the shared `.gpu.lock`, with `DeviceGuard(11,100 MiB, 3 s)`, the
  `GuardedWatchdog` 600 s post-load, the 1,500 s schedule with host SIGTERM, and the v2 `sequence_estimate`/`admit`.
- `full_estimate()` equals v2's (671.6 s; branch 241 s; total 500.25 s).
- Existing launch evidence refuses a relaunch. There is no retry.
- The v2 figures were checked against the v2 manifest:
  - verify 81.5 s, load 91.4 s, post-load 410.0 s;
  - windows 197.6 s and 185.1 s; updates 102.3/92.6 and 91.9/91.4 s;
  - execution wall 598.7 s;
  - sampled peak 10,775,166,976 B = 10,276 MiB.
- v3 adds no device allocation. It adds about 0.03 s for the frozen-plan recompute and about 0.4 s for batch
  validation (measured on CPU in scratch), plus milliseconds of summaries.
- The estimate of 410–430 s post-load, 600–640 s overall and about 10,276 MiB is plausible and conservative.

### 6. Bindings to renew and integrity prerequisite (complete; no overclaim; M1)

- §9 states that the direct-read verification does not attest the later buffered `from_pretrained` load, and that
  "loaded weights equal the manifest" must not be claimed. The manifest also records `load_attestation` and
  `weights_verification_scope`.
- The shard-3 discrepancy (2026-10-26) is described as unexplained, with the risk accepted by the user on
  2026-10-28, which matches STATUS.
- The BTC/ETH re-verification record exists at the stated path. The plan says the stores are still opened buffered
  and that renewing the record is a user decision.
- §10 lists the renewals: code task, QA receipt, integration, dry-run, GPU task, operator, authorization v3, fresh
  user authorization (the v2 one is consumed), host approval and launch records. The list is complete. Two entries
  are vague (M1).

### 7. Failure paths (covered; one outcome-mapping gap → R1)

These failure paths are covered: precheck failure, direct-I/O failure, budget stop before load, guard/watchdog
`TimeoutError`, host SIGTERM (`HostTermination` is an `Exception`), reset-equality failure, frozen-base change,
planned-cell mismatch, update-cap overrun, and nonfinite loss/gradient/prediction (the trainer raises on a
nonfinite or missing gradient before the step). Every path preserves the record and has no retry.

## Required conditions (before the freeze; renewed review of the delta)

**R1. The frozen outcome text and the code must map failures identically.**

The mismatches:
- `DECISION_CRITERIA` `incomplete` says "admission/budget stop **or terminal failure before any update**", and
  plan §6 says "budget stop or failure before completion". The launcher, however, records `invalid` for every
  terminal failure, including a direct-I/O mismatch before any update. Plan §6 prose ("A terminal failure records
  invalid") agrees with the code, not with the table.
- A cleanup error in `run()`'s `finally` sets `status='failed'` but leaves the computed outcome in place. The
  frozen `invalid` text says "the session failed".
- A non-`Exception` exit or a watchdog hard kill can leave no final decision, or only the in-run one.

Required fix:
- Make the text say: `incomplete` = admission/budget stop only; `invalid` = any terminal failure, a cleanup
  failure, or a manifest whose final status is not passed/stopped_*.
- Set `decision` to `invalid` whenever the final status is `failed`.
- State that a manifest without a final-stage decision is read as `invalid`.

**R2. Add the AdamW first-step disclosure to the claims, before the freeze.**

- The first AdamW step is about lr·g/(|g|+eps). It is invariant to clipping, and decay is inactive.
- So C's update 1 is 0.1 × B's update along the identical direction. The CPU test confirms the update-norm
  ratio is 0.1 within 2%.
- S1_C is therefore a one-dimensional loss evaluation at one tenth of the B step. For any locally smooth loss,
  r ≤ 0.5 is the expected result.
- `smaller_update_supported` therefore mainly confirms that the excess scales with step length (overshoot along
  that direction). It is not evidence about rate-dependent moment dynamics. The informative signal is r ≥ 0.8.
- Thresholds stay unchanged. Only the interpretation text changes. Add this to plan §1/§6 and to
  `DECISION_CRITERIA['claims']`, then re-freeze.

## Minor conditions (recommended)

- **M1.** §10: replace "Stop receipt: current sha" and "Status approvals: as listed" with explicit values. These are
  `runs/ltc-highres/stop-receipt.json` with its sha, and the six `STATUS_APPROVALS` task IDs.
- **M2.** Keep the in-run decision (for example `decision_in_run`) instead of overwriting it with the final one.
  §6 says both stages are recorded.
- **M3.** `_ratio` returns `None` on a zero baseline, which gives an outcome that is not in `OUTCOME_NAMES`. Map it
  to `invalid`. This is practically unreachable.
- **M4.** The module docstring says "pre-registered (self-attested, hash-frozen)". Prefer "pre-specified" so it
  cannot be read as preregistration.
- **M5.** Declare the `open_sets` artifact-index fallback to the shared root as a launcher delta. It is safe because
  the index is sha-checked against the approved digest, and main-checkout behaviour is unchanged.
- **M6.** Reproduction also requires the update-2 values of B to match within 1e-4, although S1 uses update 1 only.
  This is a conservative pre-fixed choice and needs no change, but it should be mentioned when the result is
  reported.
- **M7.** If `recorder.summary` raises after `scratch_updates` was incremented, the entry still shows
  `accumulating`/`counted: False`. The failure is terminal and invalid either way; the record is just less clear.

## Not reviewed / limits

- No GPU, timing or numerical behaviour of the real model was exercised. CPU double results are mechanics only.
- The R1 unmoved-weight residual stays open. It is not a blocker here and is not addressed by this design.
- This review is not launch authorization.
