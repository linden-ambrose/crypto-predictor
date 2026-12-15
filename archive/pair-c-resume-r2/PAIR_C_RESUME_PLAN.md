# Pair C-rate continuation: committed update 12 -> 24 (plan v1 r2, 2026-11-01, preparation only)

**MEMORY ADMISSION IS BLOCKED.** On the measured basis of this exact configuration, the C-run sampled
whole-device peak is 11,107,565,568 B = 10,593.0 MiB. Adding the 512 MiB spare gives 11,105.0 MiB, which is above
the unchanged 11,100 MiB cap by 5.0 MiB. The 507.0 MiB headroom does not qualify. The arithmetic is exact (no rounding),
and no code reduction is credited without a measurement (section 4).

A launch is possible only if the user explicitly authorizes the in-window measured-admission rule (section 4.4),
which is a NEW admission policy, not a stricter version of the reviewed one. Declining it means no launch.
Everything else is prepared. GPU resume of this configuration is **UNTESTED**: all tests use CPU fixtures.

Code: `crypto_predictor/pair_c_resume.py` (R), `scripts/pair_c_resume.py` (launcher), `tests/test_pair_c_resume.py`.
Task IDs are fixed in advance (revision r2): code `pair-c-resume-code-r2`, QA `pair-c-resume-qa-r2`, GPU
`pair-c-resume-gpu`.

## 1. Purpose and limits

- This is one bounded continuation of the reviewed C-rate run from its committed update-12 state. It runs 12
  further complete 256-set updates (13–24) of `d_joint_qk_lora8` and a full dev evaluation at updates 16, 20
  and 24.
- Everything is continued, not restarted: the saved without-replacement sampler (permutation `78b61e4a…`, cursor
  3,072; updates 13–24 consume positions 3,072–6,144), the AdamW moments, the step counters (12), the RNG, the
  dev history and the best-selection state.
- These stay unchanged: model, per-group C rates, objective, BF16/NF4 precision, clipping, batch 256 and
  microbatch 1.
- Dev is the same canonical population: 2,205 origins and 12,858 cells. The zero-return comparator is
  0.33730761623193123.
- The report gives these separately, each pooled and per asset × horizon: initialization (u0 0.9585, not
  re-evaluated), update 12 (0.6335, not re-evaluated), the continued states 16/20/24, the best and latest
  states, and zero-return.
- No calibration, validation or holdout access. No promotion, pilot progress or pilot initialization. No
  forecasting claim: u12 is above zero-return in every cell.
- Production checkpoints 39/352 and all earlier runs are preserved. `runs/pair-c-run` is a protected, read-only
  input. Outputs go only to `runs/pair-c-resume/actual-run`, plus the launcher evidence files in
  `runs/pair-c-resume/`.

## 2. Exact configuration (`run_config()`, schema `pair_c_resume_config_v1`)

- **Trainer config.** The reviewed `pair_trainer.trainer_config`:
  - arm d, updates 24, dev `[0,4,8,12,16,20,24]`, checkpoint every 4, effective batch 256, seed 7, epoch 0;
  - kind `pair_c_resume_scratch_c_rate_effective_batch_256`.
- **Parent contract.** `pair_c_run.trainer_config()` must still digest to `af33c5d2…` (run config `cddca8c3…`).
  The parent record (`R.PARENT`) is bound by sha256: pointer `9c63c406…`, best `25dd8e41…`, manifest `990be296…`,
  frozen plan `a27a427e…` (content `a326249b…`), cleanup receipt `8b482927…`, and checkpoint `ckpt-u0012-e4.pt`
  `1aba59f1…`, 1,272,328,371 B.
- **Rates.** `pair_c_run.rates()`: encoder 3e-06, mean 3e-06, variance 1.0000000000000002e-06. Groups hold
  173/2/2 tensors.
- **Optimizer.** `ResumeCRateAdamW`, a loading-only subclass of the reviewed `CRateCheckpointAdamW`.
  Construction, step, save and `metadata()` are inherited byte for byte.
- **Run directory.** `runs/pair-c-resume/actual-run`. The window is named `pair-c-resume-window-1`.

## 3. Resume contract and the compatibility fix

**What the reviewed code enforces.**
- `load_resume` reads only a latest pointer and checks its bindings against the given binding, including
  `config_sha256` against the given config and the checkpoint bytes sha256.
- `load_set_checkpoint` checks these, in order:
  - the model metadata, preprocessing and frozen fingerprint;
  - trainable names, shapes and finiteness, and the RNG topology;
  - `memory_backend == optimizer.metadata()`, then `_validate_native(saved=True)`, then moment completeness.
    A truly fresh state (empty moments, 0 microsteps) is accepted.
  - Only then does it copy the weights and load the optimizer and RNG.
- `validate_progress` rebuilds counters, sampler, dev history and best state from the schedule, and checks
  `check_config` and the config digest.
- `check_step_count` follows.

**Why the parent cannot load under a 24-update config.** The config digest and the `sources` binding differ.
The stale A-rate text sits in every trainer config, because `check_config` forces `OPTIMIZER`
(`bindings.objective.optimizer`). The inherited `memory_backend.preset` is part of the metadata the loader
compares. Editing either text orphans the parent.

**Not made: the reviewed text fix.** A fix of the text itself would need a reviewed change of
`pair_trainer.check_config`/`OPTIMIZER`. It was deliberately NOT made. The new u16/u20/u24 checkpoints therefore
still carry the stale A-rate text. Only the lineage `OPTIMIZER_DESCRIPTION` corrects it.

**Fix (smallest, versioned, no reviewed file changed).**
1. The text is kept byte-identical. It is never read for rates. `OPTIMIZER_DESCRIPTION`
   (`pair_c_resume_optimizer_description_v1`) states the true rates, groups, counts and source of truth, and
   lists the stale fields. It is bound into the config, the frozen plan and the lineage limits of every new
   checkpoint.
2. **Pre-mutation inspection.**
   - Pointer: bytes sha, role, name, path inside the parent output, checkpoint sha, progress, bindings and
     config digests, window, kind, frozen fingerprint, no pending dev.
   - Checkpoint, memory-mapped (`torch.load(mmap=True)`) after its sha256: progress digest, frozen
     fingerprint, and `inspect_optimizer_state`.
   - The rates come from the native `param_groups`: exact float equality, so there is no rounding. Also
     checked: group names and order, 173/2/2 tensors, parameter ids 0..N-1 in group order, decay, betas, eps,
     foreach, execution options, complete moments, every step exactly 12, microsteps exactly 3,072, and
     metadata carrying the C rates.
   - The real u12 checkpoint passes all of this (test reads it read-only).
3. **The reviewed `load_resume`, under the parent config and bindings** (`C.BINDING_SOURCES` hashed now; they
   must equal the parent's 35 recorded hashes). `ResumeCRateAdamW` adds two checks:
   - `_validate_native(saved=True)` checks the exact counts before any model mutation;
   - `load_state_dict` re-runs the inspection before the optimizer changes, so a fresh or partial moment state
     is refused.
   - Some refusals inside the reviewed loader (provenance, preprocessing, trainable state, CUDA RNG topology)
     raise a plain ValueError, which classifies as `failed` (terminal, exit 1), not `stopped_integrity`. They
     still fail closed, and the sha-bound pre-inspection catches most of these cases first.
4. **RNG.** The live torch, NumPy, Python and CUDA RNG digests must equal the checkpoint's.
5. **Lineage.** `begin_window` adds the lineage entry and carries the parent `best.json` into the new output.
   Then `rebind` runs: only `config`, `sources`, `kind`, `label` and `config_sha256` change. Every other binding
   key must be equal, so the stale objective text is identical. `validate_progress` then runs under the
   continuation config.
6. **Startup checks before update 13.** Any failure gives `stopped_integrity`, with nothing trained or
   committed.
   - steps [12], CPU masters equal model, live rates and counts, microsteps 3,072, RNG digests;
   - sampler 3,072 with order `78b61e4a…`, presentation counters, dev history `[0,4,8,12]` with none pending;
   - update 13 is the next scheduled batch;
   - restored per-group parameter norms equal the manifest's u12 `parameter_norm_after`
     (126.52655157015134 / 0.9978005609696798 / 0.9373494241790711; relative tolerance 1e-9; exact on the
     double);
   - a finite eval-mode probe forward on the last origin of the permutation, which no update consumes. No
     parent probe was saved, so this checks finiteness only and claims no equality.
7. **No repeated evaluation.** The restored progress has `pending_dev false`, so `run_window` starts with
   update 13. The update-0 evaluation and commit never repeat. The monitor refuses any in-window boundary ≤ 12.
8. **Best selection continues.** The carried best is u12 at 0.6335264888795332. Selection requires strict
   improvement, and ties keep the earliest.
   - `best.json` keeps pointing at the parent checkpoint in the read-only `runs/pair-c-run` unless a continued
     state is lower.
   - "Best continued (16/20/24)" is reported separately and is never a pointer.

**CPU-tested (double).**
- Parent 12 → resume 24 completes. Its u24 optimizer fingerprint (masters and moments) is **bitwise equal to an
  uninterrupted 24-update run**.
- Refusals: pointer, checkpoint or progress sha, frozen fingerprint, parent sources, production A-rate
  optimizer, plain C optimizer, counts, microsteps, norms, RNG, rebinding of a non-rebound key.
- Forged-state refusals: A-rate lr, a variance lr off by one ulp, group order, parameter order, decay, amsgrad,
  empty, partial or wrong-step moments, metadata.
- Pre-mutation refusal leaves the model untouched. Ties and worse states keep the carried best. A
  without-evaluation commit is labelled unevaluated. The parent files are bytewise unchanged.

**Untested.** The GPU strict reload of this C-rate u12 checkpoint, the CUDA RNG restore on the device, and its
timing. Also untested on live telemetry: `ConsumptionLagGuard` and the `MemoryAdmission` rule with the real
`ProcessTelemetry` (tested only with fakes and an offline replay).

## 4. Memory

### 4.1 Rule actually enforced so far

- `scripts/pair_trainer.validate_preflight_evidence` was reused unchanged by the C-run launcher. It is a static
  pre-launch check: the preflight arm-d peak (`d664eee3…`) + 512 MiB ≤ 11,100 MiB.
- At runtime, only the 11,100 MiB DeviceGuard cap applies. There is no per-launch re-measurement.
- This resume launcher does NOT run `validate_preflight_evidence`: its basis is superseded by the measured C-run
  peak.

### 4.2 Arithmetic (`admission_arithmetic`, exact integers)

| Basis | Peak | + spare | Cap | Margin | Result |
|---|---|---|---|---|---|
| Preflight arm d (`d664eee3…`), superseded (QA D1) | 10,231.0 MiB (10,727,981,056 B) | 10,743.0 | 11,100 | +357.0 | passes |
| **C run, same configuration (`990be296…`)** | **10,593.0 MiB (11,107,565,568 B)** | **11,105.0** | 11,100 | **−5.0** | **BLOCKED** |
| Admission limit | ≤ 10,588 MiB (11,102,322,688 B) | 11,100 | 11,100 | 0 | — |

### 4.3 Where the peak occurred

The evidence is the 12,774 telemetry samples.
- **Before training (dev 0):** total-minus-free is 9,692–9,713 MiB.
- **After update 1:** a plateau of 10,407–10,456 MiB through training and dev 4/8/12. Its margin to the
  10,588 MiB admission limit is 132 MiB.
- **Torch:** peak allocated 9,323,415,040 B (8,891.5 MiB), peak reserved 9,783,214,080 B (9,330.0 MiB). The
  driver gap (total − free − used) is a constant 459–460 MiB.
- **The peak** is an alternating 8-sample pattern over ~1.1 s at about 1,256–1,257 s after load, in the middle
  of the update-10 accumulation. Samples 9888–9895 read 10,437 / 10,551 / 10,437 / 10,551 / 10,437 / 10,555 /
  10,437 / 10,593 MiB. That is up to +171 MiB over the 10,422 MiB level before and after it.
- **Reading.** This excursion is not caching-allocator growth: final reserved equals peak reserved
  (9,783,214,080 B), the allocator quota was never reached, and the level returned to 10,422 MiB. It is non-allocator memory: either an in-process non-PyTorch allocation or another process
  on this desktop GPU, which shows 395–428 MiB with no compute process. Which one is unproven.

**Candidate reductions, evaluated from code (none credited):**

| Candidate | Effect on this peak | Reason |
|---|---|---|
| `empty_cache` after dev / fingerprint | not credited | the plateau is the training reserve and was unchanged across dev phases; it does not touch the transient |
| CPU snapshots (sampled weights, instrumentation snapshot, checkpoint dicts) | none on device | host memory only (v2/v3 instrumentation is CPU-only) |
| gradient dtype / accumulation buffers | excluded | native FP32 `.grad` accumulation is the reviewed semantics |
| dev prediction recorder | negligible | 9 float64 [2,3] accumulators |
| `expandable_segments` (reserved − allocated = 439 MiB) | not credited | allocator/environment change; unmeasured interaction with the load and the quota |

### 4.4 Proposal (needs explicit user authorization): in-window measured admission (`MemoryAdmission`)

- **When it is checked.** The rule is: sampled whole-device peak since load + 512 MiB ≤ 11,100 MiB. It is
  checked at:
  - A0, after the strict reload and startup checks, before update 13;
  - A1, after update 13;
  - A2, after the dev-16 checkpoint;
  - every later boundary, except immediately before a pending dev evaluation. That boundary is evaluated and
    committed first.
- **On a breach.** `stopped_admission`: committed checkpoints are kept and uncommitted updates are discarded. At
  window end a breach is recorded, not a stop.
- **Nature.** This is a NEW measured admission policy, not a stricter version of the reviewed static one. It
  admits a launch whose only measured basis fails, and it enforces the spare only retrospectively, at
  boundaries.
  - Between boundaries the GPU can run with less than 512 MiB spare, guarded only by the 11,100 MiB cap, for up
    to one update (~91–114 s) or one dev evaluation plus its checkpoint (~135–170 s).
  - A breach at window end is recorded, not a stop.
  - The old static `validate_preflight_evidence` check is not run by this launcher.
- **Consequence.** The C run itself would have stopped after update 10 under this rule. A recurrence of a
  similar excursion stops the continuation at its next boundary.
  - With one excursion per 1,651 s observed and a 132 MiB plateau margin, an early `stopped_admission`, possibly
    with nothing new committed, is a realistic outcome.
- **What does not change.** The 11,100 MiB hard guard is unchanged.
- **How it is enabled.** The launcher refuses unless `gpu-authorization.json` names
  `memory_admission.mode = in_window_measured_v1`. The mode `blocked` records a decision not to launch:
  declining means no launch.

## 5. Guard: the 2.97 s non-drain (QA D2)

**Evidence** (C-run manifest `990be296…`).
- 22 samples, 711–732 (received 7.34–10.18 s after load), were all consumed at 10.30 s. That is a 3.03 s drain
  gap and a maximum consumption lag of 2.965 s. Elsewhere the lag stayed ≤ 0.45 s (drain gaps ≤ 0.57 s).
- The external worker kept publishing every ~0.135 s (receive gaps ≤ 0.48 s). The host and the telemetry
  directory were responsive.

**Location (corrects the QA attribution to the fingerprint).**
- `run_experiment`'s admission read the clock at load + 7.354 s (work deadline − `seconds_left`). The 6.85 s
  fingerprint therefore ended by then; it ran ~0.4–7.27 s while the watchdog thread drained every ~0.1 s.
- The gap covers the admission `commit()` (a manifest `durable_json` with fsync), then `release()`, which runs
  `gc.collect()`, `torch.cuda.empty_cache()` and `tighten()`. It ended at `tighten()`'s `guard.fresh` drain.
- The memory signature agrees: total-minus-free dropped by 362 MiB (the `empty_cache` frees) between the samples
  received at 10.18 s and 10.31 s, just before that drain.

**Channels.**
- (a) Sample freshness: the worker was unaffected.
- (b) Consumption: `DeviceGuard.check` → `ProcessTelemetry._drain` (RLock, file reads), from the main-thread
  `check()` calls and the `GuardedWatchdog._wait` thread, which polls every 0.1 s.
- (c) Responsiveness: both consumers need the GIL.

**Conclusion.**
- Most likely cause: one GIL-holding call inside `release()`. A full `gc.collect()` holds the GIL for its whole
  traversal and finalization. On CPU, a 5 ms poller is starved for the full collection (tested);
  `empty_cache` may also hold the GIL.
- Excluded: lock contention (the main thread was not draining) and slow file I/O (the worker wrote the same
  directory on cadence).
- Not proven: which sub-step took ~3 s. The same `release()` stayed ≤ 0.47 s in v2, v3 and the trainer
  verification.

**Change (defensive, labelled).**
- `ConsumptionLagGuard`, a DeviceGuard subclass, fails closed when any sample is consumed more than 3 s after
  receipt. It is sticky.
  - On the main thread this raises MemoryLimit → `stopped_guard`.
  - On the watchdog thread it writes `guard-failure.json` and calls `os._exit(125)`; this path is unchanged.
- `guarded_release` runs a guard check before and after each sub-step (`gc_collect`, `cuda_empty_cache`,
  `tighten`) and records each duration. This localizes the step if the stall recurs.
- Unchanged: the 3 s limit, the 11,100 MiB cap, 0.1 s polling, the receipts and `os._exit(124/125)`.
- On a stall above 3 s, the main thread and the watchdog may race. The result is either `stopped_guard` in the
  manifest or `guard-failure.json` with exit 125. Both fail closed, and `outcome_of_record` maps both to
  `stopped_guard`.

**What it does not do.** No in-process mechanism can enforce the cap while the GIL is held; that would need an
out-of-process guard, which is a systems change not proposed here. The C run (2.965 s) would not have tripped
the new guard. A recurrence above 3 s stops the window, possibly before update 13. A fresh sampler is not
timely enforcement.

## 6. Window (caps for this window only)

| Item | Measured (C run unless noted) | This window, raw | × 1.25 |
|---|---|---|---|
| Pre-lock / host overhead | 27.55 s (1,849.43 − 1,650.96 − 81.60 − 89.32) | 27.6 | — |
| Phi-4 direct-I/O verification | 81.60 s | 81.6 | — |
| Load | 89.32 s | 89.3 | (admission 111.7) |
| Frozen fingerprint after load | 6.85 s | 6.9 | — |
| Release + construction | 4.73 s (derived from telemetry; includes the 3.03 s stall) | 4.7 | — |
| Parent sha256 + mmap inspection | 0.78 s hash (C-run file hash) + **2.0 s unmeasured** | 2.8 | 3.5 |
| Strict reload | **10.28 s, trainer A-rate u1 reload (label; C-rate u12 unmeasured)** | 10.3 | 12.8 |
| Carried best-pointer hash | 0.78 s | 0.8 | 1.0 |
| Startup checks | 5.0 s allowance | 5.0 | 5.0 |
| 12 updates | 1,097.55 / 12 = 91.46 s | 1,097.6 | 1,371.9 |
| 3 full-dev evaluations | 486.23 / 4 = 121.56 s | 364.7 | 455.8 |
| 3 checkpoints | 12.42 s (u4/u8/u12 save + sha) | 37.3 | 46.6 |
| Final fingerprint | 6.85 s | 6.9 | 8.6 |
| Other (commits, monitor) | 2.33 s C-run residual | 2.3 | 2.3 |
| **Post-load** | C run 1,650.96 s | **1,539.1** | **1,919.1** (+60 finalization = 1,979.1) |
| **Overall** | C run 1,849.93 s | **≈1,848** | worst within caps 2,648.5 |

**Caps.**
- Post-load 2,400 s and overall 3,000 s, unchanged from the C run. The reviewed `WindowGuardedWatchdog` is
  reused as is; it accepts only 2,400.
- Margins: 420.9 s post-load and 351.5 s overall within caps.
- Unchanged: the reserve structure (child exit 30, shutdown 8, receipt 12, finalization 60), the 11,100 MiB
  cap, 3 s freshness and the launcher (`scripts/gpu_job.py` with `.gpu.lock`).

**Admission.**
- Before load: full estimate 2,090.8 s.
- Before construction: the whole continuation, 1,907.5 s.
- Inside `run_window`: refuse an update or evaluation that cannot finish with its checkpoint.
- No automatic retry or extension.

**Disk.**
- 3 new checkpoints at 16, 20 and 24, each about 1.27 GB, plus at most one unevaluated window-end commit.
- Requirement 2 × 4 × 1,272,328,371 = 10.18 GB. 711 GB was free at the C run.
- The parent's 4 checkpoints (5.2 GB) are preserved.

## 7. Stop criteria (`pair_c_resume_stop_v1`, frozen by hash)

Hard stops are the `pair_c_run_stop_v1` list plus:
- resume or startup failure → `stopped_integrity`;
- consumption lag > 3 s → `stopped_guard`;
- the authorized memory rule → `stopped_admission`.

Runaway thresholds are unchanged; the references are resume-aware:
- **Fit.** Update u ≥ 13: fit point > 2.5 × the u12 value 0.9113783167721339, i.e. > 2.278.
- **Pre-clip.** mean_shared pre-clip > 3.0 × 117.98859405517578, i.e. > 353.97.
- **Dev.** Dev 16/20/24: pooled point > 2.0 × max(u12 dev 0.6335264888795332, zero-return 0.3373), i.e. > 1.267.
  The C-run initialization rule (1.917) is also evaluated and is weaker.

**Why u12 and not u1.** The u12 state is where the continuation starts, and it is bound in the checkpoint. u1
measured the seed-7 initialization (fit 1.259, pre-clip 152.6). Within the C run, updates 2–12 stayed within
1.00–1.19 × (fit) and 0.86–1.17 × (pre-clip) of u12. Update 13 measures the restored state itself.

**Never:** retry, extension, extra update or evaluation, re-evaluating u0 or u12, sampler restart, moment reset,
or rate change.

## 8. Integrity statement

- **Checks that run.**
  - Phi-4 direct-I/O verification in the child before the load: O_DIRECT, fail closed, no buffered fallback.
  - BTC/ETH stores in evidence mode with the full-verify receipt `dba46564…`.
  - The Oct 28 record `86a69358…`, by stat identity and recorded-hash vs current-manifest comparison only. Its
    own `all_pass` is false. There is no new hashing campaign.
  - The frozen-base fingerprint after load, inside the strict reload, at every checkpoint and at the end.
  - The post-load fingerprint must equal the parent's `363820540a83…` before the reload. This is a
    cross-window consistency check.
  - The parent checkpoint sha256 `1aba59f1…` and the parent record hashes.
  - Stat identities of the parent output, before launch and in the cleanup receipt.
- **What is not claimed.** Direct-read verification does not attest the buffered `from_pretrained` load. The
  fingerprint proves consistency, not equality to the official weights. The accepted host and load-integrity
  uncertainty stays explicit.
- **Secrets.** Keys are read only by the reviewed host wrapper, never in the child environment.

## 9. Frozen plan and bindings to renew

- **Freezing.** The dry-run freezes `runs/pair-c-resume/frozen-plan.json` (`pair_c_resume_frozen_plan_file_v1`)
  before the CPU double runs. Its content binds:
  - the config and parent evidence, including the inspected u12 optimizer and RNG digests;
  - the 24-update schedule, whose first 12 equal the parent frozen plan;
  - zero-return, the stop criteria, the memory and guard records, window and estimates;
  - integrity, the sources (`R.SOURCES` = these 4 files plus all C-run sources) and the binding set.
- **Rechecks.** The launcher recomputes all of this before the lock and again under it.
- **Renewals needed:**
  1. Router approval of `pair-c-resume-code-r2`, byte-bound to `.worktrees/pair-c-resume`.
  2. Independent `pair-c-resume-qa-r2` and a PASS receipt `runs/pair-c-resume/code-qa-receipt.json` binding
     `R.SOURCES`.
  3. Byte-exact integration.
  4. Main-checkout dry-run (the double must report `equals_uninterrupted` and `refusals_ok`).
  5. The systems task `pair-c-resume-gpu`, depending on the code task.
  6. `gpu-operator.json`.
  7. `gpu-authorization.json` (`pair_c_resume_gpu_authorization_v1`, every `expected_authorization()` field,
     including `memory_admission.mode`).
  8. User authorization (section 11), then host approval.

## 10. Commands

```
# main checkout, CPU only, after QA PASS and byte-exact integration (runs/pair-c-resume/ exists, overseer-created)
CUDA_VISIBLE_DEVICES= .venv-backbone/bin/python scripts/pair_c_resume.py dry-run \
    --frozen-plan runs/pair-c-resume/frozen-plan.json --report runs/pair-c-resume/dry-run.json --with-double
# one launch, systems role, only after the authorization below (the reviewed key wrapper execs the launcher)
.venv-backbone/bin/python runs/pair-trainer-v1/with_key.py \
    /home/linde/Desktop/crypto-predictor/.venv-backbone/bin/python \
    /home/linde/Desktop/crypto-predictor/scripts/pair_c_resume.py launch
```

The launcher then runs `scripts/gpu_job.py --nonblocking -- .venv-backbone/bin/python scripts/pair_c_resume.py run`
under `.gpu.lock`.

## 11. Authorization text needed next (for the user)

> I authorize ONE bounded launch of the pair C-rate continuation (`pair-c-resume-gpu`), after QA PASS
> (`pair-c-resume-qa-r2`), byte-exact integration, a main-checkout dry-run and fresh bindings:
> - strict resume from `runs/pair-c-run/actual-run/ckpt-u0012-e4.pt` (sha256 `1aba59f1…`), read-only;
> - 12 further complete 256-set updates (13–24) of `d_joint_qk_lora8` at encoder 3e-06, mean 3e-06 and variance
>   1.0000000000000002e-06, continuing the saved sampler, moments, steps and RNG;
> - full dev evaluation at updates 16, 20 and 24, with no re-evaluation of updates 0 or 12;
> - retained scratch checkpoints under `runs/pair-c-resume/actual-run`. `best.json` there may keep pointing at the
>   parent u12 checkpoint in the read-only `runs/pair-c-run`.
>
> Limits: 2,400 s post-load and 3,000 s overall for this window; 11,100 MiB whole-device cap; three-second
> telemetry freshness, also enforced on guard consumption; stop criteria `pair_c_resume_stop_v1`. Launch once
> through `scripts/gpu_job.py` and `.gpu.lock`.
>
> **Memory (explicit decision required):** I note that launch-time admission is BLOCKED: the measured peak
> 10,593 MiB + 512 MiB spare is 11,105 MiB, above 11,100 MiB. The old static preflight check is not run.
> I [do / do not] authorize the in-window measured-admission rule `in_window_measured_v1`. I understand that:
> - it is a NEW measured admission policy, not a stricter version of the reviewed one;
> - it stops at the next boundary whenever the sampled peak since load + 512 MiB exceeds 11,100 MiB, checked
>   first before update 13;
> - between boundaries the GPU can run with less than 512 MiB spare, guarded only by the 11,100 MiB cap, for up
>   to one update or one dev evaluation plus its checkpoint;
> - a breach at window end is recorded, not a stop;
> - an early `stopped_admission`, possibly with nothing new committed, is a realistic outcome;
> - "do not" means no launch.
>
> Keep all integrity checks and stop on any mismatch. The buffered-load uncertainty and the host-reliability
> risk stay explicit. No retry, extension, rate change, extra update or evaluation, calibration, validation or
> holdout access, promotion, pilot progress or pilot initialization. Preserve the parent run and all artifacts.
> Host approval is recorded as it actually happens.

## 12. Remaining blockers

1. Memory admission is BLOCKED (section 4) unless the user authorizes `in_window_measured_v1`.
2. Code QA, approval, integration, dry-run and authorization are not yet done.

## 13. Open conditions

1. GPU strict reload of the C-rate u12 checkpoint, CUDA RNG restore and its timing are untested. The 10.28 s
   reload figure is an A-rate trainer measurement.
2. The 2.0 s parent-inspection allowance is unmeasured.
3. The stall's sub-step (gc.collect vs empty_cache) is unproven. The lag guard can stop the window early. The lag
   guard and the in-window memory rule are untested on live GPU telemetry.
4. The excursion's source (in-process non-PyTorch memory or another process) is unproven. The in-window rule
   can stop the window at any boundary.
5. The update before a dev boundary can be committed without its evaluation under a tight deadline. It is
   labelled unevaluated.
6. Runaway thresholds are heuristics fixed with the C-run values known.
7. Whether an automatic permission-policy accept counts as normal host approval is a user decision.
