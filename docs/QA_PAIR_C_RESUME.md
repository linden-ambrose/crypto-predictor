# QA: pair C-rate continuation u12 -> u24, preparation (`pair-c-resume-qa`, review of `pair-c-resume-code`)

Verdict: **PASS_WITH_CONDITIONS**. Conditions C1 and C2 must be fixed and re-reviewed before a PASS receipt is
written. `verify_qa` requires `open_conditions == []`. The advisories (A1–A9) do not block.

- **Reviewer:** an independent Claude Code QA subagent, distinct from the owner.
- **Date:** 2026-11-01.
- **Scope:** preparation only. No GPU, launch, network, staging or commit. No secret was read or printed.
- **Where things ran:** in the scratch tree
  `/tmp/claude-1000/-home-linde-Desktop-crypto-predictor/7fb51195-ef91-41d0-9f45-25f60874ebc5/scratchpad/qa-resume-tree`.
  It holds a copy of the root code. `data/`, `weights/` and the needed `runs/*` are symlinked read-only.
  `CUDA_VISIBLE_DEVICES` was empty.

## Subject (root bytes, equal to `.worktrees/pair-c-resume`; `cmp` checked)

| File | sha256 |
|---|---|
| crypto_predictor/pair_c_resume.py | cb5c4a97f0f0fd116bf7502e567b12eed15d1909ba1c58bcab8abe8a7b453cb4 |
| scripts/pair_c_resume.py | 159a504a2c5c13868de68204d2757a16f4936a2dd62a460454cac16c2383b8be |
| tests/test_pair_c_resume.py | 14dd82b1235e0239cac0234d41e19cb4fa6c941788da4d69aa3b23df07322dc6 |
| docs/PAIR_C_RESUME_PLAN.md | 99ae246c3147623af0d1c69fed21f4d4d13ace4fe1cdc4fa1a0e4f43f51f8cf1 |

**Reused reviewed sources.**
- All 42 `source_hashes` in `runs/pair-c-run/code-qa-receipt.json` (C-run PASS, `pair-c-run-code-r2`) equal the
  current root bytes. There are 0 mismatches.
- `set(pair_c_run.SOURCES)` equals the receipt keys.
- `R.SOURCES` is these 4 files plus the 42, which makes 46. `R.PARENT_BINDING_SOURCES` lists 35 files. These equal
  the 35 `bindings.sources` names in the parent `latest.json`.
- No existing file is modified.

## Tests and runs (CPU)

1. **`tests/test_pair_c_resume.py`: 25 passed, 0 skipped, 31.5 s.**
   - Command:
     `PYTHONPATH=<tree>:<tree>/tests .venv-backbone/bin/python <runpytest> -q -p no:cacheprovider tests/test_pair_c_resume.py --basetemp=<scratch>`
     (pytest is taken from `.venv` site-packages).
   - The real-evidence tests ran; none skipped.
2. **Dry-run with the CPU double, outside the GPU output: `passed` in 179.8 s, `cuda_initialized` false.**
   - Command: `scripts/pair_c_resume.py dry-run --frozen-plan <scratch>/qa-resume-dry/frozen-plan.json --report <scratch>/qa-resume-dry/dry-run.json --with-double`.
   - The double completed with `resumed_from_update` 12 and updates 13–24.
   - Dev ran at 16/20/24, and the checkpoints are u16-e5, u20-e6 and u24-e7.
   - `schedule_equal`, `equals_uninterrupted`, `refusals_ok` and `startup_checks_passed` are all true.
   - The verdict is BLOCKED (−5.0 MiB). Zero-return recomputes to 0.33730761623193123 over 12,858 cells and 2,205
     origins.
   - The schedule runs from position 3,072 to 6,144 with 6,144 distinct origins.
   - The frozen plan content is `ba2ddf74…`. It is QA scratch only and is not a launch artifact.
3. **Real-checkpoint probe** (`scratchpad/qa_resume_real.py`). It reads `runs/pair-c-run/actual-run` read-only, with
   an mmap/CPU load. Mutations were made only in memory or in scratch copies, and those copies were deleted.
4. **Offline replay** of the 12,774 recorded C-run telemetry samples through `ConsumptionLagGuard` and
   `MemoryAdmission`.
5. **Parent untouched.** `find runs/pair-c-run -type f` gave 40 files. Size, mtime and inode were identical before
   the tests and after all of the runs above.

## 1. RESUME: the stale text, validation before mutation, and restore. Sound.

**Real u12 checkpoint** (`inspect_parent_checkpoint`, sha-bound and memory-mapped; 0.97 s on a warm cache): **passes**.
- `param_groups` lr are exactly `[3e-06, 3e-06, 1.0000000000000002e-06]`, checked by `==` and `repr`.
- Group counts are 173/2/2 in group order `encoder, mean, variance`, with parameter ids 0..176.
- There are 177 moments, every step is 12, and microsteps are 3,072.
- Sampler: position 3,072 of 48,173, order `78b61e4a…`. Dev history is [0, 4, 8, 12], `pending_dev` is false, and
  best is u12 at 0.6335264888795332.
- The CUDA RNG is present (1 device).
- Restored group norms computed from the saved trainables equal the manifest u12 `parameter_norm_after`.
  - The relative difference is **0.0** for all three groups, so the 1e-9 tolerance cannot cause a false stop.

**Refused (in memory, on the real state):**
- A-rate lr;
- variance lr 1e-06 (one ulp off);
- a dropped moment;
- one step = 11, or all steps = 13;
- microsteps 3,071;
- a fresh (empty) state;
- group order swapped;
- parameter order swapped;
- one tensor moved between groups (172/3/2);
- metadata at an A rate;
- moment dtype float64.

**Refused (scratch copies):**
- a flipped byte, refused by sha/size;
- a re-saved sampler cursor of 3,328 with the sha updated, refused by the progress digest;
- a dropped moment with the sha updated;
- an A-rate lr with the sha updated.

**Ordering.**
- The reviewed `load_set_checkpoint` copies weights (`p.copy_`) *before* `optimizer.load_state_dict`. So
  `ResumeCRateAdamW.load_state_dict`'s re-inspection guards the optimizer, not the model.
- The model is protected by the earlier sha-bound mmap inspection of the same bytes, by `_validate_native(saved=True)`
  with exact counts (tested: weights untouched), and by `load_resume`'s re-hash.
- The plan's wording ("before the optimizer changes") is accurate.

**Stale text.**
- Rates are never read from `trainer_config.optimizer`, `bindings.objective.optimizer` or `memory_backend.preset`.
  Live rates come from `C.rates()`, and the saved lr equal them exactly.
- `startup_checks` re-checks the live lr after the load. The torch load overwrites group hyperparameters with the
  saved values, which were validated before.
- No silent wrong-rate resume, moment reset or acceptance of foreign, partial, A-rate or fresh state was found.

**Restore.** Each item below is restored and then checked by tests and/or code:
- weights and adapters, moments, steps [12];
- RNG (torch, NumPy, Python, CUDA), with digests compared after the reload;
- sampler and counters (`validate_progress`);
- dev history and best (`_selection`), and lineage.

**Rebinding.**
- `rebind` requires every `BINDING_KEYS` entry except `config`/`sources` to be digest-equal. That includes
  `objective`, which carries the identical stale text.
- Only `kind`, `label`, `config_sha256`, `bindings` and `bindings_sha256` change (tested).
- It runs after the parent was validated under its own config and the 35 recorded source hashes. Then
  `validate_progress` runs under the 24-update config.

**No repeated update-0/12 evaluation.** The restored `pending_dev` is false, and the monitor refuses any boundary ≤ 12.

**Best-selection continuity.** It uses the strict `<` in `run_window`, and ties keep the earliest. The tie/worse test
keeps `best.json` on the parent u12 file, which is read-only.

**Startup checks** all run before A0 and before update 13. Any failure gives `stopped_integrity` with nothing
committed.

**Bitwise check.** The CPU double's u24 masters and moments are bitwise equal to an uninterrupted 24-update run.

## 2. SCHEDULE / EVAL: correct

- Updates 13–24 consume permutation positions 3,072–6,144. The first 12 origin hashes equal the parent frozen plan
  (`build_schedule(parent_origins=…)`).
- `startup_checks` checks that update 13 is the next scheduled batch. `evaluate_update` checks each update against
  the frozen hashes.
- Dev runs only at 16/20/24, on the identical canonical population (2,205 / 12,858 /
  `eb0227e5…`). The trainer refuses an omitted origin or cell.
- Zero-return is recomputed on CPU in the dry-run, and again under the lock through `verify_frozen_plan`.
- The summary reports these separately: initialization (u0, not re-evaluated), u12 (not re-evaluated), the continued
  16/20/24 states, the selection of record, the report-only lowest continued state, latest with its evaluated flag,
  and zero-return. Each is pooled and per asset × horizon.
- Only the fit and dev splits are read. No calibration, validation or holdout path exists.

## 3. MEMORY: BLOCKED is the honest verdict; the proposal is acceptable only with fixed wording (C1, C2)

**Arithmetic, re-derived from `manifest.json` (`990be296…`).**
- `device_guard.sampled_peak_conservative_bytes` = 11,107,565,568 B = 10,593.0 MiB.
- 10,593.0 + 512 = 11,105.0 > 11,100. The margin is −5.0 MiB, and the 507.0 MiB headroom does not qualify.
- The admission limit is 10,588 MiB = 11,102,322,688 B.
- The preflight basis is 10,727,981,056 B = 10,231.0 MiB.
- The C-run launcher enforced only `scripts/pair_trainer.validate_preflight_evidence`, a static check on that
  superseded basis. That is confirmed.
- No headroom is claimed, no reduction is credited, and no numerical, allocator or optimizer semantics change.
  `guarded_release` keeps `gc.collect`, `empty_cache` and `tighten` in the reviewed order.

**Transient claims, checked against the samples.**

Supported:
- The peak is in update 10. On the reconstructed timeline it is about 32 s into the 92.8 s update.
- Torch peak allocated is 9,323,415,040 B and peak reserved is 9,783,214,080 B.
- The driver gap is 459–460 MiB.
- The pre-transient and post-transient level is 10,422 MiB.

Partly supported:
- The "not PyTorch cache" reading holds.
  - The best evidence is that final `reserved_bytes` equals `peak_reserved_bytes` (9,783,214,080). Reserved therefore
    never exceeded its end value, while the post-transient level equals the pre-transient level.
  - The allocator quota (9,890 MiB) was never reached, so the allocator's release-on-allocation-failure path was not
    triggered.
  - The plan's stated reason, "reserved only grows without `empty_cache`", is incomplete: the allocator also frees
    cached blocks on an allocation failure.

Not accurate (see C2):
- **The peak is an oscillation, not one block.** Samples 9888–9895 (1,255.98–1,257.04 s) alternate:
  10,437 / 10,551 / 10,437 / 10,551 / 10,437 / 10,555 / 10,437 / 10,593.
- **The plateau tops out at 10,456 MiB, not 10,436.** After update 1 the plateau runs 10,407–10,456 MiB:
  - 10,456 at 528.3 s, during dev 4;
  - 10,437–10,449 at several other times.
  - So the observed margin of the plateau to the 10,588 limit is **132 MiB**. The replay of pre-transient samples gives
    peak 10,456, admitted, margin +132.
- **Dev 4/8/12 sit on the plateau.** Measured: 10,414–10,456, 10,407–10,418 and 10,407. Only dev 0 (before
  training: about 9,692–9,713) is lower.
  - This contradicts the reduction-table claim "dev sits ~700 MiB below the plateau". That claim is also inside the
    frozen `MEMORY` record.

**`in_window_measured_v1`: what it does.**

The check:
- It runs at A0 (after the reload and startup checks), before every update from 14 on, and after every checkpoint
  commit.
- It skips the commit right before a pending dev evaluation.
- It tests the sampled total-minus-free peak since load + 512 MiB ≤ 11,100 MiB.
- On a breach it raises `stopped_admission`. Committed checkpoints are kept and uncommitted updates are discarded.
- At window end a breach is recorded, not a stop.

Why it cannot be skipped silently:
- The launcher refuses unless the authorization names this mode, so there is no launch path without the rule.
- If there is no post-load sample, the result is `admitted=False` (fail closed).
- The replay of the real samples gives a breach at −5.0 MiB.

**Judgement.**
- This is not a stricter version of the reviewed static rule *on the honest basis*. It is a new admission policy.
  - It admits a launch whose only measured basis fails.
  - It enforces the spare retrospectively at boundaries.
  - Between boundaries the device may run with less than 512 MiB spare, guarded only by the 11,100 MiB hard cap. That
    can last up to one update (about 91–114 s), or one dev evaluation plus its checkpoint (about 135–170 s).
  - At window end a breach is not a stop.
- That is legitimate only as an explicit, informed user decision, which the plan does require.
- The plan's phrase "it does not waive or round the spare" overstates this (C1).
- Practically, the C run had one such excursion in 1,651 s and the plateau margin is only 132 MiB. A recurrence would
  stop the window early, possibly with nothing new committed. The user should see that before deciding (A7).

## 4. GUARD: reconstruction supported; the change is defensive and does not weaken anything

**Reconstruction, from `manifest.json`.** Load is at child deadline − `seconds_to_child_deadline_after_load`.
- Drains ran every 0.10–0.20 s from 0.04 s to 7.27 s after load. That covers the 6.85 s fingerprint, so the
  fingerprint attribution in the earlier artifact QA D2 is correctly superseded.
- Admission read the clock at **+7.354 s** (`work_deadline − seconds_left`). The last drain before the gap was 7.271 s.
- The next drain came at **10.301 s**, a drain gap of 3.030 s.
- **22 samples (711–732, received 7.336–10.175 s) were consumed in that drain.** The plan says "19 samples
  (711–729)". The maximum lag was 2.965 s (sample 711).
- The worker kept a 0.13–0.14 s receive cadence throughout.
- The lag elsewhere in the run is ≤ 0.449 s. The 0.57 s the plan cites is the largest other drain gap.

**New supporting evidence, not used by the owner.** The device-memory signature places the gap inside `release()`:
- total-minus-free was flat at 9,682 MiB until 9.25 s, then 9,693 MiB from 9.375 s;
- it dropped by 362 MiB (`empty_cache` frees) between the samples received at 10.175 s and 10.311 s;
- tighten's applied quota recorded an observed 9,783,214,080 B = 9,330 MiB, which is the post-drop level.
- So the stall ended with `empty_cache`'s frees, followed by `tighten`'s fresh drain.
- The location is supported, not merely plausible. The interval also contains the admission `commit()` (manifest
  `durable_json`), which the plan does not mention (A3).
- The mechanism is honestly "most likely, unproven": either `gc.collect` or the part of `empty_cache` before its
  frees.

**`ConsumptionLagGuard`.**
- It runs `DeviceGuard.check` first, unchanged, then flags any sample consumed more than 3 s after receipt, under its
  own lock. It is sticky because the index does not advance on failure.
- On the main thread this gives MemoryLimit → `stopped_guard`. On the watchdog thread it falls into the unchanged
  `_wait` path: `guard-failure.json` and `os._exit(125)`. The timeout path (124) is untouched.
- It only adds a stop condition; it cannot mask or weaken the cap, validity or staleness checks.

**Replays and false-stop risk.**
- Replay on the real samples: no stop at 3 s (max 2.965 s), and a stop with a 2.9 s bound.
- Maximum benign lag elsewhere:

  | Run | Max benign lag |
  |---|---|
  | C run, outside the stall | 0.449 s |
  | Trainer verification (includes the destroy and strict reload) | 0.406 s |
  | v3 | 0.262 s |
  | v2 | 0.189 s |

- So the false-stop risk is low.
- It is honestly labelled DEFENSIVE (detect-after-the-fact plus localization). `guarded_release` timings localize a
  recurrence.

## 5. WINDOW: the numbers re-derive

**Measured values, checked against the manifest and `gpu.execution.json`:**
- 12 updates 1,097.56 s;
- 4 dev evaluations 486.24 s;
- checkpoints u4/u8/u12 12.26 / 12.67 / 12.33 s (46.01 s including u0);
- verification 81.60 s;
- load 89.32 s;
- fingerprint 6.85 s;
- post-load 1,650.96 s;
- execution wall 1,849.43 s, and cleanup overall 1,849.93 s (both cited correctly);
- pre-lock 27.55 s;
- release + construction 4.73 s;
- reload 10.28 s, which is the trainer verification's A-rate u1 reload and is labelled as such.

**Recomputed from the code:**
- post-load raw 1,539.08 s; with contingency 1,919.13 s; plus 60 s finalization 1,979.13 s; margin 420.87 s against
  2,400 s;
- overall worst case within the caps 2,648.47 s (margin 351.53 s); expected 1,847.55 s;
- sequence admission 1,907.55 s; full estimate before load 2,090.78 s.

**Parent inspection.** I measured 0.97 s for hash plus mmap inspection on CPU with a warm cache. The 2.78 s raw
allowance is adequate.

**Caps and limits.**
- Caps stay at 2,400 / 3,000 s through the reviewed `WindowGuardedWatchdog`, which accepts only 2,400.
- The reserves stay 30 / 8 / 12 / 60 s, and the work deadline is less 1.25 × 6.85 s.

**Disk.** The need is 2 × 4 × 1,272,328,371 = 10.18 GB; 706 GB is free now. At most 4 retained files are possible:
u16/u20/u24 plus one unevaluated end commit, which the cleanup receipt checks.

**Stops.**
- Hard stops are the C-run list plus integrity, lag and admission.
- The runaway references are correct:
  - u12 fit 0.9113783167721339 (pre-update state after 11 steps) and pre-clip 117.98859405517578 match the manifest;
  - u2–u12 / u12 ratios are 1.00–1.19 (fit) and 0.86–1.17 (pre-clip), as stated;
  - the dev rule 2 × max(0.63353, 0.33731) = 1.267 is stricter than the C-run rule of 1.917.
- These are disclosed as heuristics.

**Labelling and retries.** A window-end commit without its evaluation is labelled unevaluated (tested). There are no
retries or extensions, and prior launch evidence makes the launcher refuse.

**Launcher.**
- Wrapper bytes are checked first and its behaviour text is the reviewed accurate text.
- The QA receipt must bind the 46 sources.
- The frozen plan and dry-run are re-verified before and under the lock. Bindings must have the same digest.
- Route, identity and invocation are checked, the authorization must match field by field, and the child environment
  is stripped of secret-bearing names.
- Task IDs `pair-c-resume-code` / `pair-c-resume-qa` / `pair-c-resume-gpu` are consistent in the module, launcher,
  plan and task files.
- Outputs are confined to `runs/pair-c-resume`.
- `runs/pair-c-run` is protected (refused as an output) and its stat identity is compared under the lock and in the
  cleanup receipt.
- `runs/ltc-fast-manual` (production 39/352) stays protected through `CS.PROTECTED_RUN_DIRS`.

## 6. Plan truthfulness

- The commands match the code and the C-run plan §9 shape.
- §11 binds what would run: resume source and sha, rates, updates 13–24, dev 16/20/24, caps, cap, freshness, stop
  version, one launch through `gpu_job.py`, and the memory decision.
- The GPU-untested items are stated: strict reload, CUDA RNG restore, timing.
- The reviewed-file note is in `OPTIMIZER_DESCRIPTION.reviewed_change_not_made`. The plan only implies it (A4).
- Nothing requests or implies launching now.

## Findings

**C1 (medium; condition): the wording of the memory rule and of the authorization.**
- The plan says the rule "does not waive or round the spare" (§4.4, `MEMORY.in_window_proposal.status`), and the
  §11 decision line does not state the cost of choosing it.
- Replace this with a statement that:
  - launch-time admission fails and is replaced by boundary-checked admission;
  - between boundaries the device can run with less than 512 MiB spare (bounded only by 11,100 MiB) for up to one
    update or one dev evaluation plus its checkpoint;
  - a breach at window end is recorded, not a stop;
  - "do not" means no launch, because the launcher refuses mode `blocked`;
  - the static `validate_preflight_evidence` check is not run by this launcher, because it is superseded.
- §11 must carry these points so the user's decision is informed.

**C2 (low–medium; condition, evidence accuracy in records bound by the frozen plan).** Correct these:
- plateau 10,407–**10,456** MiB, and margin to the 10,588 limit **132 MiB**;
- remove "dev sits ~700 MiB below the training plateau": dev 4/8/12 sit on the plateau;
- the peak is an alternating 8-sample pattern;
- the guard batch is 22 samples (711–732), not 19;
- optionally, cite `final reserved == peak reserved` and the unreached quota as the basis for "not allocator".

**Advisories (A1–A9, not blocking).**
- A1. Some refusals inside the reviewed loader (provenance, preprocessing, trainable state, CUDA RNG topology) raise a
  plain ValueError, which classifies as `failed` (terminal, exit 1), not `stopped_integrity`. They still fail closed,
  and the sha-bound pre-inspection catches most cases first. Either wrap them or adjust the §7 wording.
- A2. The test uses a 5 ms poller; the plan says 10 ms.
- A3. The 3.03 s gap also covers the admission `commit()` (`durable_json`, fsync). Mention it, and add the
  memory-signature evidence from section 4.
- A4. State in the plan that the `pair_trainer.check_config`/`OPTIMIZER` text fix was deliberately not made and would
  need a reviewed change. New u16/20/24 checkpoints will still carry the stale A text, corrected only by the lineage
  description.
- A5. List `ConsumptionLagGuard`/`MemoryAdmission` with the live `ProcessTelemetry` as GPU-untested. They were tested
  only with fakes and an offline replay.
- A6. §10 says "overseer creates runs/pair-c-resume/", but it already exists, holding the brief and the task files.
- A7. Tell the user plainly that an early `stopped_admission` is a realistic outcome (one excursion per 1,651 s
  observed; 132 MiB plateau margin).
- A8. On a stall above 3 s, the main thread and the watchdog may race. Either `stopped_guard` (manifest) or
  `guard-failure.json` with exit 125 results. Both fail closed, and `outcome_of_record` maps both to `stopped_guard`.
- A9. `best.json` may keep pointing into `runs/pair-c-run` (read-only). Mention this in the §11 text.

**Bindings to renew after the fixes:**
- re-review of the changed bytes;
- a PASS receipt binding all 46 `R.SOURCES`;
- router approval byte-bound to `.worktrees/pair-c-resume`;
- byte-exact integration;
- a main-checkout dry-run;
- `pair-c-resume-gpu`, the operator and the authorization, with an explicit memory mode;
- user authorization;
- host approval.

**GPU-untested:** strict reload of the C-rate u12 checkpoint, CUDA RNG restore, the reload timing, the lag guard and
the in-window admission on live telemetry. No predictive claim is made.
