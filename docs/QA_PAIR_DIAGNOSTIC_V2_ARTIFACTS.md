# QA: pair diagnostic v2 execution artifacts

Task `pair-diagnostic-v2-gpu-artifact-qa` (review of `pair-diagnostic-v2-gpu`). Reviewer:
claude-code session 7fb51195…, QA subagent. I did not produce, launch or code-review this run. I did not
use the GPU, rerun anything, read `.env`, weight shards or data stores, or edit any file other than this
one. Every number below comes from the frozen artifacts in `runs/pair-diagnostic-v2/`. I recomputed
only file hashes, B/A ratios and set overlaps from the frozen plan.

**Verdict: PASS_WITH_CONDITIONS.** The artifacts show one bounded, scratch-only launch with intact
bindings, caps, telemetry, lock and cleanup. The comparison is complete: both branches finished both
updates and every measurement. The science result is provisional. On the same examples it shows that
the first AdamW update itself raises the fit loss by about 10x at the approved rates and by about 5x at
0.1x. Batch composition therefore does not explain the jump. Rate overshoot is supported but is not
cured by 0.1x, and no arithmetic or sign defect is indicated (one is not excluded). Conditions are listed
in section 7.

## 1. Launch, attribution, bindings and credentials

| Check | Evidence (field) | Result |
|---|---|---|
| Exactly one launch, no retry | `gpu-authorization.json` `launches: 1`, `no_retry: true`; `gpu.execution.json` `no_retry: true`, `exit_code: 0`, `terminated_by_host_deadline: false`; one `gpu-process.json` (pid 2853974); dry-run `v2_layout.prior_v2_launch_evidence: []`; no `child-precheck-failure.json`; single `gpu-job.log` with one 6-shard load; only `actual-diagnostic/` under the run dir | OK |
| Operator | `gpu-operator.json`, `gpu-authorization.operator_agent_id`, `gpu-launch.operator_agent_id`, manifest `invocation.agent_id` all = `…/agent-a8e4c68a4b8823fdc` | OK |
| Identity | `gpu.identity.json`: requested and actual `claude-opus-5-5` / `high`; `model_provenance: api_response_message_model`; `effort_provenance: client_request_params` (effort is request-side only); evidence file sha `4196d5d7…` | OK (note) |
| Route honesty | `gpu.route.json` `source: glide`, `provider: fastino`, `model: glide_v2`, `attempts: 1`, `cache_provenance: null`. Provider suggested `standard` (model confidence 0.12). Local overrides (critical risk, advanced floor) raised it to `effective_execution_tier: advanced` → opus/high, with listed `override_reasons`. `usage_valid: false`, `usage_warning: inconsistent_token_usage` and `cost_verified: false` are disclosed, not hidden | OK |
| Independence | Producer `…/agent-aeabf0591c31307d8`, code QA `…/agent-a83f60b2f91edf697` (receipt `PASS_WITH_CONDITIONS`, `open_conditions: []`), operator `…/agent-a8e4c68a4b8823fdc`: three distinct actors; this review is a fourth | OK |
| Authorization ↔ dry-run | `dry_run_sha256 4633e209…` = sha of `dry-run.json`; `config_sha256 7b0a9f72…` and `plan_sha256 b99a86fa…` are equal in authorization, dry-run, launch and manifest; batch hashes `086a54ea…` / `800a2d69…` = dry-run `plan.batches[*].origins_sha256` = `EXPECTED_BATCH_SHA256` in `crypto_predictor/pair_diagnostic.py`; rates, effective batch 256, 2 updates per branch, 32 monitor origins and 32 subset origins match `dry-run.config` | OK |
| Receipt ↔ sources | `qa_receipt_sha256 3d7bc783…` = sha of `code-qa-receipt.json`; receipt `report_sha256 a64109ea…` = current `docs/QA_PAIR_DIAGNOSTIC_V2.md`. All 32 `source_hashes` are equal to launch `bindings.sources` and to the current bytes in the main checkout (recomputed, 0 mismatches) | OK |
| Other bindings | Recomputed and matching: authorization `27b85ece…`, route `b6c0b26b…`, identity `af55ac2b…`, launch `435c1c0e…` (= manifest `launch_receipt`), key wrapper `49a419ac…`, preflight `d664eee3…`, full-verify `dba46564…`, stop receipt `e93ce677…`, host boundary `b055d4ff…`, scoped router config `d5f77ccc…` | OK |
| Key diagnostic, names only | Launcher env `prohibited_name_count: 2` (`CLAUDE_CODE_MESSAGING_TOKEN`, `FASTINO_API_KEY`), `routing_process.provider_key_present: true` (boolean). Prepared child env and the manifest's observed `child_environment`: `prohibited_name_count: 0`, every known name `false`. `cleanup-receipt.key_wrapper_bytes_unchanged_after_run: true`. No values appear anywhere | OK |
| User/host approval | Authorization `user_authorization` and `host_approval` are conversation records, "not machine-verifiable" (stated in the artifact) | Note |

## 2. Integrity, telemetry, caps, cleanup

| Item | Limit | Actual (field) |
|---|---|---|
| Lock | `.gpu.lock` via `gpu_job.py --nonblocking` | `gpu-job.log` line 1, manifest `lock`; cleanup `lock_reacquired_nonblocking: true` |
| Device cap | 11,100 MiB (11,639,193,600 B) | `device_guard.sampled_peak_conservative_bytes` 10,775,166,976 B = 10,276 MiB (824 MiB below the cap). Peak nvidia `used` 9,816 MiB; torch peak allocated/reserved 9,321,678,336 / 9,667,870,720 B; allocator quota applied and only tightened (fraction 0.8473 → 0.8429) |
| Freshness | 3.0 s | 3,699 samples, `errors: []`, `max_gap_seconds` 0.167, `gaps_over_freshness: 0`, `max_query_seconds` 0.066; telemetry spans load and post-load through `finished_monotonic` |
| Post-load cap | 600 s | `postload_seconds` 410.03 (load 91.45 s; `seconds_before_child_deadline` 854.3) |
| Overall cap | 1,500 s | `gpu.execution.wall_seconds` 598.72; cleanup `overall_wall_seconds` 598.84, `within_overall_cap: true` |
| Orphans | none | cleanup `processes_absent` launcher/diagnostic/telemetry all `true`; `compute_apps.stdout ""`; device used afterwards 372 MiB; telemetry worker `worker_exit_code -15` (deliberate SIGTERM at shutdown) |
| Cleanup | PASS | `cleanup-receipt.status: PASS`, `manifest_status: passed`, `comparison_status: complete`, `manifest_sha256 cba475cb…` = recomputed |
| Scratch only | — | `scratch_only: true`, `promotion: false`, `pilot_updates: 0`, `pilot_progress: false`, `development_scoring: false`, `output_files` = 3 files in `actual-diagnostic/` |
| Checkpoints | 0 | `checkpoints_written: 0`, cleanup `checkpoint_files: []`. I listed files modified 01:55–02:06Z: only the v2 run files and two router cache/inventory files. No `.pt`, `.ckpt` or `.safetensors` file outside the virtual environments was modified after 01:55Z |
| Frozen base | unchanged | `frozen_base.before` = `after` = `frozen_between_branches.sha256` = `363820…`, `unchanged: true` |
| Data/time | fit < 2024-07-01 | Latest planned origin is 1719741600 (2024-06-30T10Z), before `end_exclusive` 1719792000. The 168 h target count is short by about 166 per asset, which is consistent with masking labels that cross the boundary. I inherited this from the approved store and did not re-verify it. `splits_untouched` lists dev, calibration, validation and final holdout (not addressable) |

## 3. Direct weight verification: what it does and does not establish

Fields: `weights_verification.io_mode: direct_O_DIRECT`, `buffered_fallback: false`, `retries: 0`,
`weights_verification_seconds` 81.49. There are 8 `file_checks` (config, index, 6 shards; the shards
total 29,319,042,992 B = `expected_weight_bytes`). Every file shows `bytes_read == size`, `digest_ok`,
`eof_seen`, `metadata_unchanged`, `read_consistent` and `o_direct_in_flags` all true, at about 13.2–13.9 s
per shard. Each file has `short_reads: 2` and a small `overlap_reread_bytes`. Both are diagnostics of the
aligned read loop.

- **Establishes:** before the load, the bytes returned by kernel-accepted O_DIRECT reads of all 8 files
  matched the pinned manifest SHA256s (official LFS hashes for the shards), and size and metadata did not
  change during the reads.
- **Does not establish:**
  - that the page cache was bypassed (the claim is limited to "opened with O_DIRECT and the kernel
    accepted it");
  - that `from_pretrained`'s later buffered, mmap-based load (91.4 s, `gpu-job.log`) read the same bytes.
    That path produced the earlier mismatches and is unverified;
  - that the loaded tensors equal the manifest.

  `frozen_base` proves only that the in-memory base did not change during the run. Branch A reproduces
  the earlier `pair-trainer-v1` scratch run bit for bit (fit totals 2.5173617862359507 / 24.725390646435798
  and pre-clip norms 152.635… / 299.440… / 272.604… all appear in
  `runs/pair-trainer-v1/actual-verification/manifest.json`). That is consistent with the same effective
  weights in both loads, not with certified weights. "Loaded weights equal the manifest" must not be
  claimed (code-QA C3).

## 4. Updates, rates, resets, batches

- **Updates committed:** A 2 and B 2 (`completed_updates`; each update `accumulated_microsteps: 256`,
  `optimizer_stepped: true`, `optimizer_steps` [1] then [2]). `scratch_updates: 4` ≤ 4. Effective batch
  256 origins, 512 asset presentations, normalized by 1,532 valid cells for update 1 and 1,526 for update 2
  (`normalization_valid_cells`).
- **Rates:** A is encoder/mean/variance 3e-4 / 3e-4 / 1e-4. B is 2.9999999999999997e-05 / same /
  1e-05, the exact IEEE products `0.1*rate`. `param_groups` lr values equal these; weight decay 1e-4,
  betas (0.9, 0.999) and eps 1e-8 are identical (`param_groups_except_lr_equal: true`). There is no
  warm-up or schedule.
- **Reset equality:** both branches share `rng_sha256_before_construction` `ed98bcd7…` and
  `after_construction` `27b2c630…`, and both have `initial_trainables_sha256` `9a67e694…`,
  `optimizer_state_empty`, 0 microsteps, `gradients_absent`, 0 hooks and sampler position 0.
  `B.reset_equality.all_equal: true`. Initial monitor predictions are byte-equal
  (`initial_prediction_equality.bytes_equal: true`, `max_abs` 0, sha `6178da21…`), and the frozen base
  is unchanged between branches.
- **Update 1, identical inputs:** both branches have identical pre-clip norms (152.635 / 17.721),
  identical family post-clip gradient norms and identical accumulation loss. B/A update-norm ratios are
  0.1000000 ± 6e-8 for every moving family (LoRA ΔW ratio 0.10000001; token_norm 0.099993), as expected
  for Adam's scale-free first step.
- **Batches:** update batches `086a54ea…` (positions 0–256) and `800a2d69…` (256–512) are identical in
  both branches and equal to `EXPECTED_BATCH_SHA256`. The monitor `f564a4b9…` covers positions 512–544.
  Recomputed overlaps: monitor∩b1 = monitor∩b2 = b1∩b2 = 0. Each subset (`43767029…`, `2dd81c3b…`) is the
  first 32 origins of its batch. All 32 monitor origins lie within 168 h of a training origin
  (`plan.overlap`), so label windows overlap and the monitor is not independent. It is a fixed FIT set.

## 5. Tables (manifest values, rounded to 3–4 significant figures)

Point = 0.5 × squared standardized error. Unc = uncertainty loss. Both are means over 192 valid cells
(32 origins × 2 assets × 3 horizons, every cell valid) for subset and monitor rows. Accumulation rows
cover the full 256-origin batch in training mode at the pre-update parameters. μRMS is the range over
asset × horizon of the predicted-mean RMS (target RMS is about 0.80–1.43). Var gives the predicted
variance as min / mean range / max. Floor = cells within 0.1% of the 1e-4 variance floor. Every row is
finite (nonfinite mean/rho 0/0).

**A, update 1** (lr 3e-4/3e-4/1e-4; clip pre-norm mean_shared 152.6 → coef 0.00655, variance 17.72 → 0.0564)

| Set (state) | Cells | Point | Unc | μRMS | Var | Floor |
|---|---|---|---|---|---|---|
| Accumulation b1 (init) | 1532 | 1.2587 | 1.2587 | 1.04–1.11 | 1 / 1–1 / 1 | 0 |
| Subset b1 before (init) | 192 | 1.0555 | 1.0555 | 0.97–1.11 | 1 / 1–1 / 1 | 0 |
| Subset b1 after | 192 | **11.603** | 11.110 | 3.81–6.69 | 0.989 / 1.038–1.073 / 1.177 | 0 |
| Monitor before (init) | 192 | 1.1429 | 1.1429 | 0.96–1.27 | 1 / 1–1 / 1 | 0 |
| Monitor after | 192 | **11.746** | 11.361 | 3.42–6.55 | 0.980 / 1.026–1.045 / 1.138 | 0 |

**A, update 2** (clip pre-norm 299.4 → 0.00334, variance 272.6 → 0.00367)

| Set (state) | Cells | Point | Unc | μRMS | Var | Floor |
|---|---|---|---|---|---|---|
| Accumulation b2 (after u1) | 1526 | 12.593 | 12.133 | 3.50–6.81 | 0.980 / 1.030–1.058 / 1.160 | 0 |
| Subset b2 before (after u1) | 192 | 11.805 | 11.282 | 3.66–6.62 | 0.991 / 1.037–1.067 / 1.160 | 0 |
| Subset b2 after | 192 | **2.700** | 2.480 | 0.95–3.19 | 0.989 / 1.080–1.095 / 1.313 | 0 |
| Monitor after | 192 | **2.610** | 2.343 | 0.99–3.06 | 0.977 / 1.083–1.096 / 1.308 | 0 |

**B, update 1** (lr 3e-5/3e-5/1e-5; clip identical to A u1)

| Set (state) | Cells | Point | Unc | μRMS | Var | Floor |
|---|---|---|---|---|---|---|
| Accumulation b1 (init) | 1532 | 1.2587 | 1.2587 | 1.04–1.11 | 1 / 1–1 / 1 | 0 |
| Subset b1 before (init) | 192 | 1.0555 | 1.0555 | 0.97–1.11 | 1 / 1–1 / 1 | 0 |
| Subset b1 after | 192 | **6.021** | 5.979 | 3.28–4.64 | 0.998 / 1.005–1.011 / 1.019 | 0 |
| Monitor before (init) | 192 | 1.1429 | 1.1429 | 0.96–1.27 | 1 / 1–1 / 1 | 0 |
| Monitor after | 192 | **5.295** | 5.264 | 2.07–4.31 | 0.998 / 1.005–1.009 / 1.018 | 0 |

**B, update 2** (clip pre-norm 515.8 → 0.00194, variance 116.0 → 0.00862)

| Set (state) | Cells | Point | Unc | μRMS | Var | Floor |
|---|---|---|---|---|---|---|
| Accumulation b2 (after u1) | 1526 | 5.635 | 5.601 | 2.20–4.45 | 0.998 / 1.005–1.010 / 1.020 | 0 |
| Subset b2 before (after u1) | 192 | 5.385 | 5.351 | 2.09–4.71 | 0.999 / 1.006–1.011 / 1.017 | 0 |
| Subset b2 after | 192 | **0.813** | 0.811 | 0.91–1.22 | 0.997 / 1.009–1.012 / 1.028 | 0 |
| Monitor after | 192 | **1.579** | 1.567 | 1.02–1.59 | 0.997 / 1.009–1.012 / 1.032 | 0 |

The per-horizon pattern is the same in every damaged state: the 24 h horizon is worst. For example,
the A u1 subset-after point loss for BTC/ETH is 7.36/21.0/6.84 and 7.10/21.1/6.27 (3/24/168 h).
Subset b2 and the update-2 batch were not measured at initialization (**unavailable**). Accumulation
and trainer sums agree to `consistency_max_abs` ≤ 3.1e-7.

**Parameter updates per family** (update norm ‖Δp‖, relative update ‖Δp‖/max‖p‖, update RMS/lr,
moved fraction). The encoder has 100.6M elements; the Q_A/K_A/Q_B have 1.64M each and K_B has 0.41M.

| Family | A u1 | A u2 | B u1 | B u2 |
|---|---|---|---|---|
| encoder | 2.182 / 2.11% / 0.725 / 1.000 | 1.586 / 1.53% / 0.527 / 1.000 | 0.218 / 0.211% / 0.725 / **0.558** | 0.158 / 0.153% / 0.525 / **0.578** |
| identity | 0.0302 / 1.50% / 0.993 / 1 | 0.0225 / 1.12% / 0.743 / 1 | 0.00302 / 0.150% / 0.993 / 1 | 0.00217 / 0.108% / 0.715 / 1 |
| token_norm | 0.0302 / 0.042% / 0.996 / 1 | 0.0221 / 0.031% / 0.728 / 1.000 | 0.00302 / 0.004% / 0.996 / 1 | 0.00218 / 0.003% / 0.718 / 1.000 |
| Q_A / K_A | 8.6e-7 (decay only; grad 0) | 0.0818 / 0.0691 | 0 / 0 (grad 0, moved 0) | 5.7e-4 / 2.8e-4 |
| Q_B / K_B | 0.195 / 0.120 (rel 1, zero-init) | 0.183 / 0.105 | 0.0195 / 0.0120 | 0.0141 / 0.0087 |
| LoRA ‖ΔW‖ q / k | 0.112 / 0.069 | 0.105 / 0.061 | 0.0112 / 0.0069 | 0.0082 / 0.0050 |
| mean head | 0.0372 / 3.72% / 1.000 | 0.0277 / 2.78% / 0.744 | 0.00372 / 0.372% / 1.000 | 0.00264 / 0.264% / 0.709 |
| variance head | 0.0124 / 1.32% / 1.000 | 0.0092 / 0.98% / 0.743 | 0.00124 / 0.132% / 1.000 | 0.00097 / 0.103% / 0.779 |

Derived pre-clip family norms: encoder 152.2 (A/B u1), 215.6 (A u2), 506.7 (B u2); mean head 11.48,
207.8 and 96.0. `zero_lora_a_gradient_tensors` is 80 in update 1, as expected with zero-initialized B,
and 0 in update 2, so gradients reach LoRA A from the second update on.

## 6. Classification (provisional)

- **Batch composition: ruled out as the explanation of the earlier update-1 → update-2 jump.** On the same
  32 origins, labels and masks, in eval mode, A update 1 raised the point loss from 1.055 to 11.60. On the
  disjoint, fixed monitor set it rose from 1.143 to 11.75. Branch A reproduces the earlier run's 2.52 → 24.73
  jump bit for bit, and the step itself accounts for it. How much composition contributes to the update-2
  batch's own level is not quantified, because b2 was not measured at initialization.
- **Rate overshoot: supported at the approved rates, not resolved by 0.1x.** B's 10x smaller step still
  raised the same-example loss to 6.02 on the subset and 5.30 on the monitor. That is 0.47x (subset) and
  0.39x (monitor) of A's increase, a strongly sublinear response. The first AdamW step moves almost every
  trainable element by about lr: RMS/lr is 0.73–1.0 and identical in A and B, and the B/A ratio is exactly
  0.1. The 0.0066 / 0.056 clip coefficients cannot limit that step, and it changes the 100.6M-element
  encoder by 2.1% (A) or 0.21% (B). One candidate mechanism is the sign-like Adam first step without
  warm-up acting on the encoder input path. It is not established. Warm-up and other rates were not
  tested, and B is **not** shown to be a stable setting: after two updates its monitor loss is 1.58,
  still above the initial 1.14 (A: 2.61).
- **Logic defect: not indicated, not excluded.**
  - Against a defect: identical gradients across branches at update 1, exact rate scaling, accumulation
    consistency ≤ 3.1e-7, all values finite, the variance head far from the floor (≥ 0.977 against
    1e-4), and the expected LoRA gradient onset.
  - Against a sign error: the second updates sharply reduce the same-example loss at both rates
    (A 11.81 → 2.70, B 5.38 → 0.81 on subset b2).
  - Open: about 44% of encoder elements are exactly unchanged in B (moved 0.558 / 0.578). In A they
    move only through the 1-ulp weight-decay rounding. This suggests exactly-zero gradients for those
    elements, and the set varies by batch. The manifest has no per-tensor breakdown (**unavailable**),
    so its cause (unused input columns or a defect) needs an explanation from the model owner.
- **Overall:** "first-update step-size overshoot, not batch composition; not cured by 0.1x; defect not
  indicated", provisional. It is one seed, 2 updates per branch, fit data only, with a non-independent
  monitor, and host reliability is unresolved: earlier buffered-read mismatches were seen, and this
  run's check covered direct reads only. Nothing here measures forecasting skill. A lower fit loss
  after update 2 is not an improvement claim.

## 7. Conditions and observations

- **C1:** Carry the weight-claim limit from section 3. No "loaded weights equal the manifest" statement,
  and every result stays conditional on host reliability.
- **C2:** The classification is provisional. Use it to choose the next reviewed experiment (for example
  warm-up or a smaller first-step design). It is not grounds for changing the rates by itself: any change
  to rates, warm-up or clipping needs its own review and approval, and 0.1x is not validated.
- **C3:** Before any pilot or promotion, the model owner must explain the roughly 44% of encoder elements
  with zero gradient (section 6), given the rule that missing gradients block promotion.
- **C4:** User and host approval, and effort provenance, are conversation or request-side records, not
  machine-verified artifacts. Cite them as such.
- **Observations (no action required):**
  - `progress.json` is stale (`phase: loaded`, `completed_steps: 0`); the manifest is authoritative.
  - The branch `memory` peaks are identical in A and B and may be running maxima. I did not use them.
  - At B rates the decoupled weight-decay factor rounds to 1 in fp32 for zero-gradient elements
    (Q_A/K_A moved 0 in B u1), which is negligible.
  - The route's token-usage inconsistency is disclosed.
