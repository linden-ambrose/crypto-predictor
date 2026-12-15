# QA: pair diagnostic v3 execution artifacts

Task `pair-diagnostic-v3-gpu-artifact-qa` (review of `pair-diagnostic-v3-gpu`; routed opus/high). Reviewer:
claude-code session 7fb51195…, a QA subagent distinct from the producer (`…/agent-a4486652ee165cf2e`), the code
reviewer (`…/agent-aa9876d5feb9de1ba`) and the systems operator (`…/agent-a0532b881245cb69a`). I did not produce,
code-review or launch this run. CPU only: no GPU, no network, no rerun, no repair. I did not read `.env`, the weight
shards or the data stores. The only file I wrote is this one. All numbers come from the frozen artifacts in
`runs/pair-diagnostic-v3/`, the v2 reference manifest and the bound code. Recomputed here: file hashes, the decision
rule (from the manifest's absolute losses), the v2 reproduction comparison, C/B update ratios, telemetry gaps, stat
identity against the 2026-10-28 re-verification record, and the operator transcript's tool calls and permission
decisions.

**Verdict: PASS_WITH_CONDITIONS.** The artifacts show exactly one bounded, scratch-only launch. Bindings, caps,
telemetry, lock and cleanup are intact, and the comparison is complete. Every claim the operator made that I checked
matches the evidence. Applied to the manifest numbers, the frozen rule gives `smaller_update_supported`, with all
gates true and B a bitwise reproduction of v2 B. The result is provisional and limited to plan §6 (section 6 below).
I found no weakened guard. Two record-keeping points need correcting before STATUS is updated (section 8, R2 and R3):
- how host approval was actually given;
- an imprecise "PASS" summary of the 2026-10-28 re-verification record.

## 1. Launch, attribution, authorization, credentials

| Check | Evidence | Result |
|---|---|---|
| One launch, no retry | One `gpu-launch.json` (created 23:01:34Z), one `gpu-process.json` (pid 3502520), one `gpu.execution.json`, one `cleanup-receipt.json`; all evidence files are exclusive-create (`S.exclusive_json`, `LOG.open('x')`), and `launch()` refuses if any evidence path exists. Operator transcript: exactly one launch command (23:01:24Z); prep re-check `prior_v3_launch_evidence: []`; no `child-precheck-failure.json` | OK |
| Exit / stop | `exit_code 0`, `terminated_by_host_deadline false`, `cleanup_unconfirmed false`; manifest `status passed`, `stop_reasons []`; launch stdout `{"exit_code": 0, "cleanup": "PASS", …}` | OK |
| Hashes stated in the brief | manifest `3417f555…d15d0f`, authorization `09c68c7d…3eee42` (recomputed) | OK |
| Launch bindings now | All 37 `bindings.sources` equal the current files and the QA receipt `source_hashes`. The 31 non-test `binding_sources` are a subset with equal values. QA receipt `7eeeb6b8…`, frozen plan `c8934df9…`, dry-run `b60f0023…`, authorization, preflight `d664eee3…`, full-verify `dba46564…`, stop receipt `e93ce677…`, host boundary `b055d4ff…`, scoped router config `d5f77ccc…`, key wrapper `49a419ac…`, route `66f23f0a…` and identity `33a16678…` all recompute equal | OK |
| QA receipt | `status PASS`, `open_conditions []`, task `pair-diagnostic-v3-code-r4`, QA task `-r4-qa`, report `docs/QA_PAIR_DIAGNOSTIC_V3_R4.md` sha `69050eee…` (current file equal); frozen-plan `content.sources` equal the receipt | OK |
| Dry-run | `status passed`, `mode cpu_dry_run`, `cuda_initialized false`, `double.status passed`, `code_root` = main checkout | OK |
| Authorization content | All 48 launcher fields equal the launcher's `expected_authorization()` output (operator draft `expected_authorization.json`, reproduced twice with the same hash). There are 8 disclosure-only extras. The draft and the written file have the same sha (`09c68c7d…`). It was written by an O_EXCL script, once. | OK |
| Authorization vs user 2026-10-29 text | `launches 1`, `no_retry true`, `updates_per_branch 2`, `scratch_updates_maximum 4`, `maximum_total_device_mib 11100`, `freshness_seconds 3.0`, `spare_mib 512`, `post_load_seconds 600`, `overall_seconds 1500`, `checkpoints false`, `pilot_updates 0`, `promotion false`, `development_scoring false`, admission rule unchanged (`LIMITS.admission` = v2 rule); `user_authorization` quotes the text verbatim (conversation record, relayed by the overseer, not an artifact) | Consistent |
| Operator | `gpu-operator.json`, authorization, launch, manifest `invocation.agent_id` all `…/agent-a0532b881245cb69a` | OK |
| Route | `gpu.route.json`: `source glide`, provider `fastino`, `attempts 1`, approved `claude-opus-5-5`/`high`, systems specialist, risk elevated locally to critical. The provider's model confidence was 0.012, so the tier was effectively set by the local floor. `usage_warning inconsistent_token_usage`, `cost_verified false` | OK (notes) |
| Identity | Requested = actual `claude-opus-5-5`/`high`. `runtime_evidence_sha256 aa6e4af4…` equals the sha of the operator transcript's first 1,159,542 bytes (through line 248, 23:01:30.9Z). Every assistant message in it is `claude-opus-5-5`. The subagent meta shows `model opus`, `effort high`. | Verified |
| Secrets | Scan of all v3 run files: no secret-like strings (the only `sk-` hits are inside "task-id"). Environment records hold names and booleans only. Launcher env had `CLAUDE_CODE_MESSAGING_TOKEN` and `FASTINO_API_KEY` (names). Prepared child env and manifest `child_environment`: `prohibited_name_count 0`. | OK |
| Independence | Producer, code QA, operator and this reviewer are four distinct actors | OK |

## 2. Integrity, caps, telemetry, cleanup

| Item | Limit | Actual |
|---|---|---|
| Phi-4 direct-I/O verification | fail closed, no fallback | `weights_verification.file_checks` 8/8 with `digest_ok`, `eof_seen`, `metadata_unchanged`, `read_consistent`, `o_direct_in_flags`, `io_mode direct_O_DIRECT`, bytes_read = size; `buffered_fallback false`, `retries 0`; 81.86 s; the manifest content equals the one recorded in v2 |
| Load attestation | disclosed | `load_attestation`: "buffered from_pretrained load; NOT attested by the direct-I/O verification"; `integrity.integrity_checks_changed false` |
| Frozen base | unchanged | `363820540a83…` after load, between branches (`frozen_between_branches.unchanged true`) and at the end (`frozen_base.unchanged true`). It equals the v2 run's frozen-base fingerprint |
| Device cap | 11,100 MiB | `device_guard.sampled_peak_conservative_bytes` 10,843,324,416 B = **10,341.0 MiB** (759 MiB headroom); peak nvidia `used` 9,881 MiB; torch peak allocated/reserved 9,322,137,088 / 9,703,522,304 B; allocator quota fraction 0.8447 (10,421,796,864 B) |
| Telemetry freshness | 3.0 s | **3,583** samples, all `received`, `errors []`; max gap recomputed from `received_monotonic` **0.2464 s**, `gaps_over_freshness 0`, max query 0.1455 s; span 375,739.7 → 376,225.3 (load start to run end) |
| Post-load | 600 s | `postload_seconds` **402.02** (load 83.48 s) |
| Overall | 1,500 s | execution `wall_seconds` 582.34; cleanup `overall_wall_seconds` **582.45**, `within_overall_cap true`; 870.4 s left before the child deadline |
| Admission | v2 rule | B required 241.0 s, had 525.0 s; C required 246.65 s (projected from B), had 332.86 s; each of the 4 updates admitted |
| Cleanup | PASS | launcher, diagnostic and telemetry processes absent; lock re-acquired nonblocking; `compute_apps` empty; device 404 MiB used (pre-run baseline ≈ 421 MiB); `checkpoint_files []`; `key_wrapper_bytes_unchanged_after_run true` |
| Checkpoints / pilot | none | `checkpoints_written 0`, `pilot_progress false`, `pilot_initialization false`, `promotion false`, `development_scoring false`; output files are only `loading-snapshot.json`, `manifest.json` and `progress.json` |

**BTC/ETH evidence binding (user condition).** I checked it independently. All 36 files in
`runs/pair-diagnostic-v1/reverify-2026-10-28/reverify.json` have current (dev, ino, size, mtime_ns, ctime_ns) equal to
the recorded before and after stats. In every record the expected sha equals the direct sha, and `mismatches` is
`[]`. Index `6d253175…` and full-verify `dba46564…` match. The record's own `all_pass` is **false**, because its
buffered Phi-4 verifier failed on shard 2 (`buffered.weights: FAIL …model-00002…`); BTC-USD and ETH-USD passed
buffered. The authorization's `btc_eth_reverification.result: "PASS"` is correct for BTC/ETH and for the direct reads,
and the shard mismatches are disclosed under `integrity_disclosure`. The summary still does not say that the
evidence file itself records `all_pass false` (condition R3).

## 3. Guard-weakening review (automated "security weaken" warning)

I looked for anything in the artifacts and the operator transcript that weakens a guard. The operator transcript
records 301 lines: tool calls, inputs and permission decisions.

**No weakened guard found:**
- No integrity check was bypassed or altered: O_DIRECT, no fallback, 0 retries, `integrity_checks_changed false`.
- No source, launcher, `gpu_job.py`, wrapper or receipt bytes changed. All bindings recompute equal, the wrapper is
  unchanged before and after the run, and the QA receipt sources match.
- No receipt or ledger was edited. The operator made no Write or Edit inside the project except the single O_EXCL
  creation of `gpu-authorization.json`; its other writes were scratch scripts.
- No `dangerouslyDisableSandbox`, cache eviction, repair, download or git operation appears.
- The operator never read `.env` directly.
- v1 and v2 evidence is unchanged (section 7).

**Actions that plausibly triggered the warning.** Each is within the plan and authorization, but each should be
visible to the user:
1. **Credential-loading wrapper.** The launch ran `runs/pair-trainer-v1/with_key.py`. It reads the project `.env` in
   memory and puts `FASTINO_API_KEY` into the launcher environment for GLiDE routing, which plan §11 prescribes.
   - Its bytes are bound (`49a419ac…`), and it printed only `provider key propagated to launcher: True`.
   - The child environment is stripped of secret-bearing names.
   - The bound behaviour text "reads only the FASTINO_API_KEY line" remains inaccurate: the code iterates every
     line. This is the carried v2 condition C1; the accurate text is in `key_wrapper_actual_behaviour`.
   - The user's authorization to load that key (2026-10-25) is a conversation record only.
2. **Self-written authorization.** The systems operator wrote the `gpu-authorization.json` that its own launch then
   accepted.
   - Its launcher-checked content is mechanically equal to `expected_authorization()`, and its extras are
     disclosures only.
   - The user's consent is relayed by the overseer and is not machine-verifiable.
   - This is the same pattern as v2 and is not a bypass. Its evidential weight still rests on the overseer's relay.
3. **Host approval.** The launch command's permission record is `permissionDecision: {decision: accept, source:
   config, reasonType: classifier}`. The permission system accepted it automatically under the configured mode.
   - No interactive prompt is evidenced.
   - The overseer's instruction and the artifacts say the command goes "through the host permission prompt".
   - This is the permission system working as configured, not a bypass. The wording overstates what happened, and
     the user should know that no prompt was shown (condition R2).

## 4. Updates, rates, resets, inputs

- **Rates** (manifest `branches.*.learning_rates` = authorization = plan §3):
  - B: encoder/mean 2.9999999999999997e-05, variance 1e-05. These are bit-identical to v2 B.
  - C: 3e-06 / 3e-06 / 1.0000000000000002e-06.
- **Committed updates.** `scratch_updates 4`, `scratch_updates_attempted 4`. Each update has status `completed`,
  `counted true`, 256 accumulated microsteps, `optimizer_stepped true` and `optimizer_steps_after` [1] then [2].
- **Valid cells.** Update 1 has 1,532 valid cells and update 2 has 1,526. Subsets and the monitor have 192 each
  (32 per asset/horizon).
- **Inputs.** Batch hashes `086a54ea…` / `800a2d69…` are equal in both branches. The subset and monitor origin hashes
  are equal across branches.
- **Reset of C** (`reset_equality.all_equal true`, `param_groups_except_lr_equal true`). Before and after construction,
  C and B have the same RNG hashes (`e67825e4…` / `6b495aaa…`) and the same initial trainables (`9a67e694…`). The
  optimizer state is empty, there are no gradients and no hooks, and the sampler is at position 0.
- **Initial monitor predictions** are byte-equal (`6178da21…`, max_abs 0).
- **Update-1 inputs are identical**, all compared directly:
  - subset-before predictions `e2f80d6a…`;
  - accumulation point/uncertainty 1.2586808489;
  - trainer fit objective;
  - clip norms 152.63534545898438 / 17.720964431762695, exactly equal.
- **Reproduction of v2 B.** I compared independently against `runs/pair-diagnostic-v2/actual-diagnostic/manifest.json`
  (`cba475cb…`).
  - All 7 prediction hashes are equal.
  - All 24 numbers are exactly equal: monitor initial plus subset before/after and monitor after for both updates
    (point and uncertainty), and clip norms and fit objective for both updates.
  - All 18 family update norms are also equal. Status `bitwise`; the update-2 condition (§6 reporting note) is met.
- **First-update C/B update-norm ratio** (descriptive only): encoder 0.0999999, mean 0.0999978, variance 0.1000002.
  All are within 2e-2 relative of 0.1.

## 5. Tables (manifest values; standardized-target units)

### 5.1 Absolute losses: point (primary)

| State | B | C | C − B |
|---|---|---|---|
| Monitor at init | 1.14286 | 1.14286 | 0 |
| U1 subset before → after (Δ) | 1.05549 → **6.02137** (+4.96587) | 1.05549 → **0.44300** (−0.61249) | after −5.57837 |
| U1 monitor after (Δ from init) | 5.29532 (+4.15246) | 1.15086 (+0.00800) | −4.14446 |
| U2 subset before → after (Δ) | 5.38452 → 0.81301 (−4.57150) | 1.13153 → 0.45620 (−0.67533) | after −0.35681 |
| U2 monitor after (Δ prev / Δ init) | 1.57875 (−3.71657 / +0.43589) | 1.10852 (−0.04234 / −0.03433) | −0.47023 |
| Training-mode accumulation U1 / U2 (full batch, pre-update params) | 1.25868 / 5.63485 | 1.25868 / 1.08624 | — |

### 5.2 Absolute losses: uncertainty (separate; never used for the outcome)

| State | B | C |
|---|---|---|
| Monitor at init | 1.14286 | 1.14286 |
| U1 subset before → after | 1.05549 → 5.97905 | 1.05549 → 0.44302 |
| U1 monitor after | 5.26359 | 1.15036 |
| U2 subset before → after | 5.35145 → 0.81081 | 1.13093 → 0.45630 |
| U2 monitor after | 1.56702 | 1.10746 |
| Accumulation U1 / U2 | 1.25868 / 5.60067 | 1.25868 / 1.08567 |

Predicted variances stay at about 1.00–1.03 everywhere, with no cell at the floor. The uncertainty loss therefore
tracks the point loss almost exactly and adds little independent information in this run.

### 5.3 Gradient norms per rate group (pre-clip derived / post-clip) and clip calls

| Update | Clip `mean_shared` pre (coef) | Clip `variance` pre (coef) | encoder pre / post | mean pre / post | variance pre / post |
|---|---|---|---|---|---|
| B U1 = C U1 | 152.635 (0.006552) | 17.721 (0.05643) | 152.203 / 0.99717 | 11.476 / 0.07519 | 17.721 / 1.0000 |
| B U2 | **515.754** (0.001939) | **115.988** (0.008622) | 506.734 / 0.98251 | 96.033 / 0.18620 | 115.988 / 1.0000 |
| C U2 | 122.146 (0.008187) | 11.048 (0.09052) | 121.747 / 0.99673 | 9.865 / 0.08076 | 11.048 / 1.0000 |

Clip consistency (derived vs clip-call pre-clip norm) holds everywhere, with relative difference ≤ 1.53e-7.

### 5.4 Update magnitudes per rate group

| Update | encoder ‖Δ‖ (rel; RMS/lr; moved) | mean ‖Δ‖ (RMS/lr) | variance ‖Δ‖ (RMS/lr) | LoRA ‖ΔW‖ q / k |
|---|---|---|---|---|
| B U1 | 0.21943 (1.73e-3; 0.711; 0.550) | 3.718e-3 (1.000) | 1.239e-3 (1.000) | 0.011233 / 0.006908 |
| C U1 | 0.021943 (1.73e-4; 0.711; 0.547) | 3.718e-4 (1.000) | 1.239e-4 (1.000) | 0.001123 / 0.000691 |
| B U2 | 0.15887 (1.26e-3; 0.514; 0.599) | 2.635e-3 (0.709) | 9.654e-4 (0.779) | 0.008156 / 0.005010 |
| C U2 | 0.015796 (1.25e-4; 0.512; 0.591) | 2.612e-4 (0.702) | 1.012e-4 (0.817) | 0.000873 / 0.000528 |

- At update 1, LoRA A tensors receive zero gradient (80 tensors), as expected when B starts at zero. They move at
  update 2 in both branches, so no gradient path is missing.
- About 45% of encoder elements are unmoved after update 1 (the open R1 residual, not a blocker).
- The first-step RMS/lr is about 0.71 (encoder) and about 1.0 (heads), with max/lr about 1.0. The first update size
  is therefore set by the rate, not by the clip coefficient, as the plan's AdamW disclosure states.

### 5.5 Prediction change on identical origins (RMS |Δμ|)

| Update | subset | monitor from previous | monitor from init |
|---|---|---|---|
| B U1 | 4.399 | 3.509 | 3.509 |
| B U2 | 2.946 | 2.357 | 1.821 |
| C U1 | 1.212 | 0.764 | 0.764 |
| C U2 | 0.711 | 0.255 | 0.884 |

## 6. Outcome re-derived from the frozen rule

Applying `DECISION_CRITERIA` v3.1 (sha `f4f3c41e…`, equal in config, frozen plan, authorization and manifest) to the
recorded losses:
- S1_B = 6.021366 / 1.055495 = **5.704781**. This is ≥ 2, so B is severe and r is defined.
- S1_C = 0.443001 / 1.055495 = **0.419709**.
- r = (S1_C − 1)/(S1_B − 1) = −0.580291 / 4.704781 = **−0.123341**. A negative r counts as ≤ 0.5 with no clipping,
  and S1_C < 2, which gives **`smaller_update_supported`**.
- Order check:
  - status `passed`;
  - comparison `complete`;
  - all 9 gates true, including `frozen_final`, with `failed_gates []`;
  - reproduction `bitwise`, not `differs`.
- This equals manifest `decision` (stage final) and `decision_in_run` (stage in-run, `frozen_final` null).
  `outcome_of_record` therefore reads `smaller_update_supported`.
- **Secondary results** (they never change the outcome):
  - Monitor rule: M1_B 4.633406, M1_C 1.007003, r_M 0.001927, giving `smaller_update_supported` (concordant).
  - S2_B 0.1510 (improved), M2_B 1.3814 (neutral), S2_C 0.4032 (improved), M2_C 0.9700 (neutral). All equal the
    manifest values.

**Interpretation within plan §6 limits.** This is one seed, fit data only (< 2024-07) and a non-independent monitor
(origins are disjoint but label windows overlap), with two updates per branch. C's first update is measured at 0.1000
of B's along nearly the same direction. `smaller_update_supported` therefore mainly says that the same-example excess
shrinks with step length along the B update-1 direction, which is consistent with overshoot. It says nothing about
moment dynamics. It is not evidence of convergence, a stable training policy, calibration or forecasting skill.
Thresholds are heuristics with no significance level. The criteria are self-attested, frozen by hash, and were written
with the v2 results known. The buffered `from_pretrained` load is not attested, so "the loaded weights equal the
manifest" must not be claimed. On this host, buffered reads of Phi-4 shards 1, 2, 3 and 5 have mismatched at various
times. The frozen-base fingerprint equals v2's, and B reproduces v2 bitwise, which shows the v2 and v3 loads behaved
identically. Neither fact ties them to the manifest. Results are conditional on the user-accepted host-reliability
risk.

**What it supports for the next decision:**
- At the approved preset scaled by 0.1 (B), the first AdamW step from the scratch initialization badly damages both the
  update subset (+4.97 absolute) and the disjoint fit monitor (+4.15). A further 10x shorter step (C) does not: the
  subset falls by 0.61 and the monitor is essentially unchanged (+0.008). Step length alone is a sufficient
  explanation of the v2 deterioration in this setup.
- Any future training plan therefore needs a much smaller effective first step than B. The options are C-scale rates
  or the warm-up/update-cap idea (R1). Both are out of scope here, and neither is authorized.
- It does not select a rate. There is no grid, and nothing between B and C or below C was tested. It also does not
  show that C trains usefully.

**Is the C-vs-B monitor difference informative?**
- **After update 1, yes, for fit-state damage only.** The −4.14 difference is deterministic, on identical origins,
  labels and masks, and very large compared with the initial loss. It shows that B's damage is not confined to the
  examples it stepped on. It says nothing about generalization or skill, because the monitor is 32 fit origins with
  overlapping label windows and one seed.
- **After update 2, no, not for ranking the rates.** The −0.470 difference mixes B's recovery with C's slow drift.
  C's own monitor change from init (−0.034, −3.0%) is small and comes with no noise estimate, one seed and 32
  non-independent origins. It cannot be read as C learning anything that transfers.
- **C's gains sit on the examples it was trained on.** After update 1, C's subset loss drops 58% while the monitor
  does not move.
  - Reviewer arithmetic from the recorded target RMS, descriptive and not a baseline evaluation: a zero-mean predictor
    would score about 0.540 on subset 1 and about 0.525 on the monitor.
  - C reaches 0.443 on its seen subset, but both branches' monitor losses (1.109 and 1.579) stay about 2x that
    reference after two updates. The initialization's predicted-mean spread still dominates the monitor loss.

**Update 2 in each branch:**
- **B overshoots and partly corrects.** Pre-clip norms jump 3.4x (515.8) and 6.5x (116.0) after the damaging step,
  and heavier clipping follows. The second AdamW step undoes much of the first: the update-2 subset goes 5.38 → 0.81,
  and the monitor goes 5.30 → 1.58, still +38% above init.
  - S2_B's "improved" label is measured from a damaged state. It is not comparable to S2_C and is not convergence.
- **C moves steadily and slowly.** Gradient norms fall (0.80x and 0.62x), the update-2 subset goes 1.13 → 0.46, and the
  monitor goes 1.151 → 1.109.
- Two updates cannot establish a trend for either branch.
- Even C's small step moves predicted means by an RMS of 1.21 (subset) and 0.76 (monitor) standardized units at
  update 1, while predicted variances barely move. The model output is very sensitive to parameter changes, which is
  relevant when choosing any future rate.

## 7. Preserved evidence

| Item | Expected | Recomputed |
|---|---|---|
| v2 manifest | `cba475cb…` | equal |
| v2 dry-run | `4633e209…` | equal |
| v2 authorization | `27b85ece…` | equal |
| v2 cleanup receipt | `29673d62…` | equal |
| v1 run directory and `reverify-2026-10-28/` | no v3-time change | No file in `runs/pair-diagnostic-v1` or `runs/pair-diagnostic-v2` has an mtime or ctime later than the v3 frozen plan (22:55:58Z). `reverify.json` `86a69358…` equals the authorization binding. v3 artifacts bind no v1 file hashes, so the v1 check is time-based. |

## 8. Conditions

**Required (documentation only; no rerun and no change to the result):**
- **R1.** Report the outcome as provisional `smaller_update_supported`, within the §6 limits in section 6. Report
  absolute losses alongside the ratios, and report the reproduction note: B's update-2 values matched v2.
  - Do not claim convergence, skill, calibration, a training policy, a rate choice, or that the loaded weights equal
    the manifest.
  - Any pilot or rate adoption needs a new plan, review and user authorization.
- **R2.** STATUS and any summary must state how host approval actually happened. The permission system accepted the
  exact launch command automatically (`source config`, `reasonType classifier`), and no interactive prompt is
  evidenced. "Requested through the host permission prompt" overstates this. The user should confirm that this meets
  their "normal host approval".
- **R3.** When citing the 2026-10-28 re-verification, say three things. Its direct reads and the BTC/ETH buffered
  verifiers passed. Its own `all_pass` is false, because of the buffered Phi-4 shard-2 failure. That failure belongs
  to the unexplained buffered-read discrepancies, which this run does not resolve.

**Minor (observations):**
- **M1.** The bound `WRAPPER_BEHAVIOUR` text is still inaccurate ("reads only the line"). This is the carried v2 C1;
  fix it when the wrapper binding is next renewed.
- **M2.** The authorization is operator-written, and the user's consent exists only in the conversation relay.
- **M3.** The routing provider's model confidence was 0.012, and its token usage was flagged as inconsistent with cost
  unverified. The local floor set the tier.
- **M4.** `progress.json` stays at phase `loaded` with `completed_steps 0`. It tracks loading only, which looks stale
  to readers.
- **M5.** The telemetry worker exited with code −15 (SIGTERM at shutdown), with `errors []` and no gap.
- **M6.** Sampled telemetry (0.1 s interval) can miss brief spikes. The 759 MiB headroom is a sampled figure.
- **M7.** Uncertainty losses track the point losses because variances stay near 1. They give no separate evidence.
