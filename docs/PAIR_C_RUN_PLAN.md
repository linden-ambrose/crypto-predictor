# Pair C-rate run: fresh-start 12-update scratch run at v3 branch-C rates (plan v1, 2026-11-01)

Preparation only. Nothing here is authorized to run. Code: `crypto_predictor/pair_c_run.py` (constants,
config, stop rules, window, monitor), `scripts/pair_c_run.py` (dry-run, launch, run) and
`tests/test_pair_c_run.py`. Record corrections are in
[PAIR_RECORD_CORRECTIONS_2026-11-01.md](PAIR_RECORD_CORRECTIONS_2026-11-01.md). Router tasks are fixed in
advance: code `pair-c-run-code-r2`, QA `pair-c-run-qa-r2`, GPU `pair-c-run-gpu`. The launcher's
`CODE_TASK_ID`/`QA_TASK_ID` and the frozen-plan `task_ids` carry these values.

## 1. Purpose and limits

The question is whether the joint rank-8 Q/K-LoRA arm `d_joint_qk_lora8` trains without runaway for 12
complete 256-set updates at the v3 branch-C rates. The run starts fresh from the seed-7 scratch
initialization on real BTC/ETH fit inputs. Development (dev) point loss is reported at updates 0, 4, 8 and
12, against a CPU zero-return comparator on the identical population.

Limits:
- C is a stability candidate from one two-update diagnostic. It is not a proven best rate, and this run does
  not produce a forecasting model.
- One seed, 12 updates and 3,072 distinct fit origins: 6.4% of the 48,173 fit origins, with no repetition.
- The run supports no convergence, skill, calibration, rate-choice or twelve-asset claim, and it has no
  comparison arm.
- It is a scratch research run: never promoted, never a pilot initialization and not pilot progress.
- Splits: fit is before 2024-07 and dev is Q3 2024. Calibration, validation and the final holdout are never
  read.

## 2. Exact configuration

- **Model.** `CheckpointedAssetSetPhi4Model`, joint position-free set of 2 tokens, NF4/BF16 frozen Phi-4 at
  revision `2db69c1c…`, FP32 trainables, activation checkpointing. LoRA on Q/K at rank 8, alpha 8, dropout 0;
  V is exactly zero.
- **Unchanged from the reviewed trainer.** Objective `set_mean_variance_loss` (point = 0.5 × squared
  standardized error; variance branch detached; variance floor 1e-4); valid-cell-weighted normalization;
  fit-only preprocessing; microbatch 1; effective batch 256; seed 7 with `torch.manual_seed(7)` immediately
  before model construction.
- **Optimizer.** Plain AdamW: betas (0.9, 0.999), eps 1e-8, weight decay 1e-4 (decoupled; numerically
  inactive at C, as recorded in v3). Separate clipping at 1.0 for the mean_shared and variance groups. No
  scheduler, warm-up, update cap, rate sweep or architecture change.
- **Rates.** The rates are v3 branch C exactly: `pair_diagnostic_v3.rates('C')` = (`ADAMW_PRESET` × 0.1) × 0.1
  in IEEE double. Code asserts them against `EXPECTED_RATES` and `V3.EXPECTED_RATES['C']`.

**Rate groups.** Membership is read from the optimizer (`SetGPUAccumulatedCPUAdamW` grouping via
`set_parameter_groups`). It is checked by name rule in every run and by count against the real-model
membership recorded in the v3 manifest. Any conflict stops the run before update 1 (`stopped_integrity`).

| Group | Rate | Tensors | Elements | Members (tensors / elements) |
|---|---|---|---|---|
| encoder | 3e-06 | 173 | 105,974,784 | encoder 10 / 100,629,504; identity (asset_embedding) 1 / 10,240; token_norm 2 / 10,240; Q_A 40 / 1,638,400; Q_B 40 / 1,638,400; K_A 40 / 1,638,400; K_B 40 / 409,600 |
| mean | 3e-06 | 2 | 15,363 | head.mean_head |
| variance | 1.0000000000000002e-06 | 2 | 15,363 | head.variance_head |

The identity embeddings, token norm and all LoRA adapters are in the encoder group, as the brief assumed; no
conflict was found. The trainable total is 106,005,510 parameters, of which 5,324,800 are LoRA.

**Optimizer class.** `CRateCheckpointAdamW` subclasses `ChainedRateSetAdamW('C')`.
- The v2/v3 CPU instrumentation is inherited unchanged.
- Strict save and reload are re-enabled under C-rate validation. The class's metadata carries the C rates.
- The production A-rate optimizer refuses these checkpoints, and this optimizer refuses A-rate or foreign
  state (`test_c_rate_checkpoints_reload_strictly_and_are_refused_across_optimizers`).

> **Disclosed inaccuracy.** `pair_trainer.check_config` forces the saved trainer config to equal
> `trainer_config()`. Its `optimizer` field states `ADAMW_PRESET` (A rates 3e-4/3e-4/1e-4). That text is
> stored in every checkpoint's progress (`config`, `bindings.objective`), in `latest.json`/`best.json`
> (`bindings.objective.optimizer`; the pointers carry no C rates, only `config_sha256`) and, as the inherited
> preset field, in the optimizer metadata (`memory_backend.preset`, next to `preset_note`). It **is wrong for
> this run**. A silent wrong-rate resume is still refused: `load_resume` needs the C-run `config_sha256`, the
> metadata must match the C optimizer, and every native group must carry its C rate (tested). The
> true C rates are recorded in four places:
> - the C-run config (`learning_rates`, `optimizer`);
> - `progress.lineage[].limits`, together with `c_run_config_sha256` and the note
>   `trainer_config_optimizer_field: inaccurate`;
> - the optimizer metadata (`memory_backend.learning_rates`);
> - the native `param_groups` of the saved optimizer state.

## 3. Schedule, sampler and v3 batch reproduction

- **Sampler.** `pair_trainer.fit_order`: `SynchronizedSets.epoch_order('fit', seed=7, epoch=0)`, a PCG64
  permutation without replacement. Update u consumes `permutation[(u-1)·256 : u·256]`. The permutation sha256
  is `78b61e4a…`.
- **Updates 1 and 2** are asserted equal to v3's recorded origin sets. `build_schedule` runs against the real
  adapter in the dry-run and again in the launcher: update 1 `086a54ea…` (1,532 valid cells), update 2
  `800a2d69…` (1,526).
- **Updates 3–12** continue the permutation. Origin sha256 prefixes and valid cells: `eb3e9da2` 1534,
  `0a822824` 1534, `5ff4e852` 1534, `bd1774c0` 1534, `646fe29b` 1534, `0b00a57d` 1530, `88c07eab` 1536,
  `cd7beeb3` 1534, `311a7a68` 1534, `5a2e5b4b` 1532. Every update has 512 asset presentations; the full hashes
  are in the frozen plan. Each run checks every consumed update against the frozen hash.
- **Dev evaluation** runs at updates 0, 4, 8 and 12 on all 2,205 eligible dev origins (sha256 `eb0227e5…`,
  12,858 valid cells), using `pair_trainer.evaluate_development` (streamed, microbatch 1).
- **Checkpoints** come from `run_window`. A checkpoint is written after each dev evaluation, as `latest`, and
  as `best` when it improves. A window-end `latest` commit is added only if updates remain uncommitted, which
  happens only after an admission stop. The reachable maximum is 4 files (a complete run, or an admission stop
  after a dev boundary); 5 is the safe upper bound used by the code. About 1.27 GB each (5.1 GB; 6.4 GB bound). The child refuses to start with less than 12.7 GB free.
- **Budget rationale.** 12 updates (~1,048 s) + 4 full-dev evaluations (~453 s, extrapolated) + 4 checkpoints
  need ~2,014 s with the 1.25 contingency and finalization: inside the 2,400 s post-load window, and ~2,630 s
  worst case inside the 3,000 s overall cap. The overseer fixed the number before any result of this run.
- **Update-0 commit.** `run_window` evaluates and commits the initialization automatically
  (`ckpt-u0000-e1.pt`, about 12 s). It is kept, so the exact initial state is preserved with no
  special-casing.
- **Fresh start.** v3 kept no training checkpoint. Nothing is resumed or reconstructed from v3 summaries. The
  seed-7 initialization is asserted equal to the v3/trainer initialization (`9a67e694…`) before update 1.
- **Selection.** The existing trainer selection picks the lowest pooled dev point loss, requires a strict
  improvement and breaks ties toward the earliest. It **treats the initialization as a candidate**. If no
  trained state beats update 0, `best.json` names `ckpt-u0000-e1.pt` and the report says
  `initialization_is_best: true`, meaning no trained state had a lower pooled dev point loss. The report also
  gives `trained_best_derived`: the lowest of updates 4/8/12, earliest on ties. That figure is report-only and
  never a pointer.

## 4. Resume and checkpoint contract

**Stored in each checkpoint:**
- trainables (encoder, identities, token norm, heads, Q/K LoRA);
- complete native AdamW moments and step counts on the CPU, plus the optimizer metadata with the C rates;
- torch, NumPy, Python and CUDA RNG states;
- preprocessing, target scales and the frozen-base fingerprint;
- the trainer progress record: sampler permutation hash and cursor, committed update, presentation and
  valid-cell counters, update and dev histories, and best-selection state;
- the bindings (assets, architecture, objective, normalization, index, backbone, schedule, config,
  sources) and the window lineage with the C-run limits.

**Publication.** Each checkpoint is an exclusive immutable file published by hard link. Then `latest.json`
is written, then `best.json`, each as atomic durable JSON. `latest` is the resume source; `best` never
resumes.

**Tested on the CPU double:**
- commit and strict `load_resume` into a fresh C-rate optimizer;
- refusals by and of the A-rate optimizer, and of a forged lr or parameter order;
- an interrupted save, which leaves no file and the old pointer authoritative;
- a resume after SIGTERM at the last dev boundary.

**Not tested.** GPU strict reload of this configuration (C-rate optimizer, 12-update progress) has no
coverage. The trainer's GPU verification covered the A-rate optimizer at update 1 only. No in-window reload
is planned.

## 5. Stop criteria (`STOP_CRITERIA`, version `pair_c_run_stop_v1`, frozen by hash)

**Hard safety stops.** The window ends, committed state is preserved and the outcome is `stopped_*`:
- `stopped_nonfinite`: a non-finite objective, gradient, CPU master or update, clip norm, dev forecast, NLL
  or prediction summary, including the fit-forward loss check `valid predictions and targets must be finite`
  (non-finite available input features, `available features must be finite`, are a data defect and end as
  `failed`);
- `stopped_guard`: more than 11,100 MiB whole-device use, or telemetry older than 3 s;
- `stopped_deadline`: a deadline reached inside work;
- `stopped_host_sigterm`: host SIGTERM;
- `stopped_admission`: an admission refusal;
- `stopped_integrity`: an integrity, binding, frozen-fingerprint, schedule-hash or membership failure;
- `stopped_runaway`: a runaway (rules below).

**Runaway rules.** These are experiment-specific heuristics, not statistical tests. They were calibrated on
the recorded v3 values, which were known when the rules were written:

| Rule | Threshold | Baseline (recorded) | Calibration |
|---|---|---|---|
| Fit objective point of update u ≥ 2 (training mode, state after u−1 steps, its own batch) | > 2.5 × this run's update-1 value | v3 init on batch 1: 1.2586808931179754 | B u2 5.635 = 4.48× → stop; C u2 1.086 = 0.86× → no stop |
| mean_shared pre-clip norm of update u ≥ 2 | > 3.0 × this run's update-1 value | v3: 152.63534545898438 | B u2 515.75 = 3.38× → stop; C u2 122.15 = 0.80× → no stop |
| Pooled dev point at update 4/8/12 | > 2.0 × max(dev point at update 0, zero-return 0.33730761623193123) | dev u0 is measured in-run | B's u1 fit-monitor ratio was 4.63×, C's 1.007×; fit monitor ≠ dev, so this is by analogy only |

Other v3 baselines, recorded and checked against the v3 manifest `3417f555…`: monitor init 1.1428562; C
subset 1.0555 → 0.4430 (u1) and 1.1315 → 0.4562 (u2); C monitor after 1.1509 / 1.1085; B subset after u1
6.0214 (5.70× damage).

**CPU zero-return dev comparator.** The comparator is deterministic. It was measured on 2026-11-01, and the
dry-run and launcher recompute it.
- Pooled point loss: **0.33730761623193123** over 12,858 cells.
- BTC: 0.34386 / 0.33744 / 0.31863. ETH: 0.33280 / 0.35145 / 0.33849 (3 / 24 / 168 h).
- Valid cells per asset × horizon: 2,205 / 2,184 / 2,040.
- Trained and comparator results use identical origins, canonical targets, masks and reductions. Each dev
  record asserts this (`identical_population`).

**Mechanics.**
- Fit and gradient rules see the state after u−1 steps, so detection lags by at most one update. Dev rules
  act at dev boundaries.
- A stop is raised from the `run_window` commit callback. The last committed checkpoint is preserved, which
  for a dev-rule stop is the boundary just evaluated. The manifest and progress are preserved too. The
  runaway in-memory state after a fit or gradient stop is not saved.
- **Not stops**: dev not below zero-return, no improvement over the initialization, non-monotone dev, any
  cell worse than zero-return, any uncertainty movement. The window completes and these are reported as
  results.
- No opportunistic evaluation, rate change, extension, retry or pruning during the window.

**Hard-exit paths.** The watchdog thread can exit with `os._exit`. In that case the in-process manifest is not
finalized. What remains:
- the last durable `manifest.json` commit, at status `running` and at most one phase old;
- `progress.json` (watchdog phase marker; see corrections);
- `loading-snapshot.json`;
- `timeout.json` (exit 124) or `guard-failure.json` (exit 125, with the cached last telemetry and phase);
- committed checkpoints and pointers;
- `gpu-job.log`, `gpu.execution.json` (exit code) and the cleanup receipt.

The host reading rule (`outcome_of_record`) classifies these exits:

| Evidence | Outcome |
|---|---|
| `timeout.json` | `stopped_watchdog_timeout` |
| `guard-failure.json` | `stopped_guard` |
| manifest missing or still `running` | `invalid_unfinished` |
| any other manifest | its final status |

## 6. Runtime estimates (separate items) and caps

Items marked "measured" come from `runs/pair-diagnostic-v3` (v3) and `runs/pair-trainer-v1/actual-verification`
(trainer).

| Item | Basis | Seconds |
|---|---|---|
| Pre-lock checks, lock, child precheck, host receipt | measured: v3 wall 582.34 − post-load 402.02 − verification − load | 15.0 |
| Phi-4 direct-I/O verification | measured v3 | 81.9 |
| Load | measured v3 (trainer 83.6) | 83.5 |
| Frozen fingerprint after load | measured v3 | 6.6 |
| Construction | measured v3 | 1.5 |
| 12 updates | measured v3 C 87.37 s/update incl. instrumentation (trainer 85.5/83.5 without) | 1,048.4 |
| 4 full-dev evaluations | **EXTRAPOLATION**: trainer 256-origin slice 13.13 s → 0.0513 s/origin × 2,205 | 452.5 |
| 4 checkpoints (u0, 4, 8, 12) | measured trainer save 11.1 + sha 0.75 (12.2 constant) | 48.8 |
| Final frozen fingerprint | measured v3 | 6.6 |
| Destroy / cleanup / reload | none in-window (destroy 0.6 measured; reload 10.3 NOT planned) | — |
| Child exit, host shutdown, receipt reserves | reviewed constants | 30 + 8 + 12 |

- **Totals.** Post-load is 1,564 s raw. With the 1.25 contingency on training, dev, checkpoints and the final
  fingerprint it is 1,954 s, plus the 60 s finalization reserve, for 2,014 s before the watchdog. The overall
  expected total is about 1,855 s.
- **Proposed caps, confirmed.** Post-load **2,400 s** leaves 386 s beyond the contingency. Overall
  **3,000 s** covers the pre-load estimate (180 s) plus the post-load cap plus the host reserves (2,630 s),
  leaving 370 s for slower verification or load. 2,400 s is about 1.19× the contingency-inflated need, so a
  lower cap would leave too little room for the dev extrapolation. Higher caps are not needed, because the
  whole schedule is admitted up front.
- **Window mechanics** are a narrow, versioned change.
  - `schedule()`, `validate_schedule()` and `work_deadline()` in `pair_c_run.py` use the reserve arithmetic of
    `pair_preflight.schedule`.
  - `window_watchdog_class()` subclasses the reviewed `GuardedWatchdog`. It is built with 600 s, which
    satisfies the reviewed `validate_budget ≤ 600`, and then has `seconds` set to `POSTLOAD_SECONDS`. It
    refuses any other value or anything above `POSTLOAD_CEILING_SECONDS` (2,400). It overrides only
    `__init__`.
  - Guard polling, the loading snapshot, the timeout and guard-failure receipts and `os._exit(124/125)` are
    inherited unchanged. No reviewed source is modified, and other jobs are unaffected.
- **Admission.**
  - Before the load: the full estimate (2,125 s) must fit before the child deadline, and disk space must be
    available.
  - After the load: the whole schedule (1,947 s) must fit before the work deadline. The work deadline is the
    earlier cap minus the 60 s finalization reserve and 8.3 s for the final fingerprint.
  - Within the window, `run_window` refuses an update or evaluation that cannot complete with its checkpoint
    before the work deadline, and discards an unaffordable accumulation. There is no extension and no retry.

**QA should verify (watchdog).**
1. The subclass defines only `__init__` (tested).
2. `arm()` gives deadline = loaded + 2400 (tested).
3. `_expire` writes `timeout.json` with `postload_budget_seconds` 2400 and calls `os._exit(124)` (tested with
   `os._exit` faked).
4. A guard failure on the watchdog thread writes `guard-failure.json` and calls `os._exit(125)` (tested).
5. `scripts/probe_asset_set.py` and `scripts/highres_probe.py` bytes are unchanged and still bound by the v3
   source scope.
6. The launcher passes exactly `C.POSTLOAD_SECONDS`.
7. The 11,100 MiB cap, 3 s freshness and 512 MiB spare are unchanged.

## 7. Integrity statement

- The launcher runs the existing integrity checks unchanged:
  - Phi-4 direct-I/O verification (`weights_direct.verify_official_weights_direct`: O_DIRECT, fail closed, no
    buffered fallback, no retry) in the GPU child before the load; a failure gives `stopped_integrity`;
  - BTC/ETH stores opened in evidence mode with the full-verify receipt `dba46564…`;
  - the frozen-base fingerprint after load, at every checkpoint and at the end;
  - the frozen plan, sources, QA receipt, dry-run, authorization, wrapper bytes, approvals, route and
    identity.
  
  The launcher stops on any mismatch.
- BTC/ETH evidence reuse is limited to the recorded 2026-10-28 direct-read verification (`reverify.json`
  `86a69358…`: 36 stat identities and the manifest bindings). It is reused **only** while file identities and
  manifests are unchanged. The launcher checks this by stat/identity comparison and by comparing the 36
  recorded expected sha256 values with the current `weights/phi4/download-manifest.json` and store
  `metadata.json` payload values, with exact coverage (JSON only; an added check that weakens nothing), with
  no new full hashing. That record's own `all_pass` is false (see corrections).
- Direct-read matches do not attest the later buffered `from_pretrained` load. An unchanged frozen-base
  fingerprint proves consistency during execution, not equality to the official weights.
- The user-accepted host-reliability risk is carried explicitly. There is no new hardware investigation and
  no bypass.
- The v3 dry-run batch validation (`V3.validate_batches`) has no C-run counterpart. The in-run checks fail
  closed instead: finite available features, the frozen origin hash of every update, and binding equality of
  the sampler and dev population.

## 8. Frozen-plan hashing and bindings

**Hashing.** The dry-run freezes the plan before the CPU double executes anything:
`runs/pair-c-run/frozen-plan.json`, schema `pair_c_run_frozen_plan_file_v1`.
- `content_sha256` is the sha256 of the canonical JSON of the content: sorted keys, `(',', ':')` separators,
  no NaN (`pair_preflight.digest`).
- The content holds the config with its digest, the trainer config digest, the rates and expected groups,
  the 12-update schedule with origin hashes, the zero-return baseline, the stop criteria with digest, the v3
  baselines, the window, the estimates, the integrity statement, the checkpoint contract, the disclosures,
  the sha256 of all 42 `SOURCES` (including this plan and the corrections document), the binding set and the
  task IDs.
- The launcher recomputes everything before and under the lock. Any difference, a source byte included,
  refuses the launch.

**Reused unchanged** (valid only while their bytes are unchanged):
- full-verify `dba46564…`; preflight manifest `d664eee3…` (arm-d peak + 512 MiB spare under the cap);
- stop receipt `e93ce677…`; host boundary `b055d4ff…`; scoped router config `d5f77ccc…`;
- key wrapper `49a419ac…`; v3 manifest `3417f555…` (read-only baseline); reverify `86a69358…`;
- byte-bound approvals of the preflight, adapter, trainer, v2 and v3 code tasks;
- the `pair_preflight.STATUS_APPROVALS`.

**Require renewal** (none of the v3 records can be reused):
1. Router approval of `pair-c-run-code-r2`, byte-bound to `.worktrees/pair-c-run`
   (`crypto_predictor/pair_c_run.py`, `scripts/pair_c_run.py`, `tests/test_pair_c_run.py`).
2. An independent `pair-c-run-qa-r2` by a distinct actor, and its PASS receipt
   `runs/pair-c-run/code-qa-receipt.json`, binding all 42 `SOURCES` with `open_conditions []`.
3. Byte-exact integration into the main checkout.
4. A main-checkout dry-run that writes `frozen-plan.json`, then `dry-run.json`.
5. The systems-owned GPU task `pair-c-run-gpu`, depending on `pair-c-run-code-r2`.
6. An operator record, `gpu-operator.json`.
7. `gpu-authorization.json`, schema `pair_c_run_gpu_authorization_v1`, with every
   `expected_authorization()` field. That includes the accurate `key_wrapper.behaviour`, the new
   `host_approval` wording, the caps and the rates.
8. Fresh user authorization (section 10).
9. Host approval. Record how it happened.
10. New route, identity, launch, process, execution and cleanup records at launch.

Any code edit after the PASS needs renewed review and a new freeze. No old authorization is renewed.

## 9. Commands

```
# main checkout, CPU only, after QA PASS and byte-exact integration (overseer creates runs/pair-c-run/)
CUDA_VISIBLE_DEVICES= .venv-backbone/bin/python scripts/pair_c_run.py dry-run \
    --frozen-plan runs/pair-c-run/frozen-plan.json --report runs/pair-c-run/dry-run.json --with-double
# one launch, systems role, after authorization (the reviewed key wrapper execs the launcher)
.venv-backbone/bin/python runs/pair-trainer-v1/with_key.py \
    /home/linde/Desktop/crypto-predictor/.venv-backbone/bin/python \
    /home/linde/Desktop/crypto-predictor/scripts/pair_c_run.py launch
```

The launcher then runs `scripts/gpu_job.py --nonblocking -- .venv-backbone/bin/python scripts/pair_c_run.py run`
under the shared `.gpu.lock`. Outputs go only to `runs/pair-c-run/actual-run`. Production checkpoints 39/352,
earlier arms' runs and `runs/pair-trainer-v1` are never touched.

## 10. Authorization text needed next (for the user)

> I authorize ONE bounded launch of the fresh-start pair C-rate run (`pair-c-run-gpu`) after the code QA
> PASS (`pair-c-run-qa-r2`), byte-exact integration, main-checkout dry-run and fresh bindings:
> - arm `d_joint_qk_lora8`, at rates encoder 3e-06, mean 3e-06 and variance 1.0000000000000002e-06;
> - exactly 12 complete 256-set updates from the seed-7 initialization, with dev evaluation at updates 0, 4,
>   8 and 12;
> - retained scratch checkpoints (latest and best; 4 files reachable, at most 5) under `runs/pair-c-run/actual-run`.
>
> Limits: 2,400 seconds post-load and 3,000 seconds overall including cleanup, replacing the reviewed
> 600 / 1,500 seconds for this one window only; 11,100 MiB whole-device cap;
> three-second telemetry freshness; the predefined stop criteria (`pair_c_run_stop_v1`). Launch once through
> `scripts/gpu_job.py` and `.gpu.lock`, with the key wrapper bound by sha256 and its accurate behaviour text.
>
> Use the 2026-10-28 BTC/ETH evidence only while file identities and manifests are unchanged; keep all
> integrity checks and stop on any mismatch. The buffered-load uncertainty and the host-reliability risk stay
> explicit.
>
> No retry, extension, rate change, extra update or evaluation, calibration/validation/holdout access,
> promotion, pilot progress or pilot initialization. Preserve all artifacts and failures.
>
> Host approval: the launch command goes through the host permission system, and the mechanism is recorded as
> it actually happens. An automatic policy accept is NOT claimed to be an interactive approval; I decide
> whether it counts as normal host approval.

## 11. Interpretation limits

- A completed window shows only that 12 C-rate updates did or did not trip the predefined runaway rules, and
  how the pooled and per-cell dev point loss compares with the initialization and with zero-return at four
  states.
- One seed. The v3 AdamW first-step disclosure applies: the first step is about lr × sign(g), so clipping
  barely bounds it. Dev origins have overlapping label windows.
- Uncertainty diagnostics (NLL, variance, floor fraction) are reported separately and never used for
  selection.
- No claim that the loaded weights equal the manifest.

## 12. Open conditions

1. GPU resume of this configuration is untested (CPU only).
2. Full-dev time is extrapolated. If it is badly wrong, admission stops the run (`stopped_admission`), and
   nothing is extended.
3. The admission of the update before each dev boundary (4, 8 and 12) does not reserve that dev evaluation.
   Under an unexpectedly tight deadline, that update can be committed without its dev evaluation, recorded as
   `stopped_admission`.
4. Runaway thresholds are heuristics set with the v3 results known.
5. The sampled telemetry (every 0.1 s) can miss brief spikes. v3 peaked at 10,341 of 11,100 MiB. The added
   dev recorder and the CPU snapshot are host-side or tiny.
6. `progress.json` is the watchdog's loading marker and looks stale (see corrections).
7. Whether an automatic permission-policy accept counts as "normal host approval" is a user decision.
