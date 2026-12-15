# QA: pair C-rate run execution artifacts

Router task `pair-c-run-artifact-qa` (review of `pair-c-run-gpu`; routed `claude-opus-5-5`/`high`, risk critical,
`runs/pair-c-run/art-qa.prepare.json`). Reviewer: a Claude Code QA subagent of session `7fb51195…`. It is distinct
from the code owner (`…/agent-a8a1cf30ba22d4d8a`, `pair-c-run-code-r2`), the code reviewer
(`…/agent-adebe5907df6b24d4`, `pair-c-run-qa-r2`) and the GPU operator (`…/agent-a3ac597f81e586cdf`). I did not
produce, review or launch the run.

Scope and method:
- CPU only, read-only. No GPU, launch, network, rerun, repair, staging or commit.
- I did not open `.env`, `ledger.key` or any token file. Credential-related fields appear here as names and
  booleans only.
- I did not re-hash the Phi-4 weights or the data stores.
- This file is the only file I wrote in the project tree. Helper scripts are under
  `/tmp/claude-1000/-home-linde-Desktop-crypto-predictor/7fb51195-ef91-41d0-9f45-25f60874ebc5/scratchpad/art-qa`
  (`.venv-backbone`, `CUDA_VISIBLE_DEVICES=` empty, `-I`, no bytecode).
- What I recomputed:
  - all evidence and source hashes, including the 4 checkpoints, which I hashed in full;
  - the launcher's `expected_authorization()` on the CPU;
  - the frozen-plan `content_sha256` and the `bindings_sha256`;
  - the per-update tables, the stop-rule ratios and the pooled dev values from the per-cell values;
  - telemetry gaps and peak from the 12,774 raw samples;
  - the checkpoint contents: loaded on the CPU, with the optimizer `param_groups`, step counts, RNG, progress
    digests and the seed-7 initialization fingerprint;
  - the operator transcript's tool calls and permission records;
  - file mtimes outside the run directory.

**Verdict: PASS_WITH_CONDITIONS.**
- The artifacts show exactly one bounded, scratch-only launch that completed (`schedule_complete`).
- All 12 updates were committed at the C rates, with dev evaluations at 0/4/8/12 on the matched population.
- Bindings, caps, telemetry, frozen-base consistency, lock and cleanup are intact.
- Every operator claim I checked is confirmed (section 9).
- The conditions are disclosure items for the overseer's STATUS (D1–D6, section 8). None blocks citing the result
  within the limits in section 7.

## 1. Launch, attribution, permission record

| Check | Evidence | Result |
|---|---|---|
| One launch | One file each: `gpu-launch.json` (19:40:45Z), `gpu-process.json` (pid 1060712), `gpu.execution.json`, `gpu-job.log`, `cleanup-receipt.json`; no `child-precheck-failure.json`, `timeout.json` or `guard-failure.json`. The operator transcript (141 lines) has exactly one launch tool call (line 86, 19:40:35.853Z, `with_key.py … scripts/pair_c_run.py launch`, background). The router log has one `prepare` (event 601), one invocation (602) and one outcome (603, 20:12:44Z) for `pair-c-run-gpu`. | OK |
| Exit / outcome | `exit_code 0`, `terminated_by_host_deadline false`, `cleanup_unconfirmed false`; manifest `status completed`; `window.stop_reason schedule_complete`; no `stop` key; cleanup `outcome_of_record completed`. The launch stdout in the transcript reads `{"exit_code": 0, "cleanup": "PASS", "outcome_of_record": "completed", "within_overall_cap": true}` | OK |
| Scratch only, outputs confined | `scratch_only true`, `promotion false`, `performance_claim false`, `pilot_updates 0`, `pilot_initialization false`, `pilot_progress false`. `output_files` = 4 checkpoints, `latest.json`, `best.json`, `loading-snapshot.json`, `manifest.json` and `progress.json`, all under `runs/pair-c-run/actual-run`. Outside `runs/pair-c-run`, `.git`, `.worktrees` and the venvs, the only files modified since 14:40 local are router bookkeeping in `runs/task-router/`: the GPU route cache and inventory (14:40:43–44, = `gpu.route.json` `task_key d4638176…`), and this QA task's routing plus `state.json`/`events.jsonl` (15:12–15:13, after the run). `dry-run-double/` holds the CPU-double outputs from the dry-run (14:37–14:38, before the launch). | OK |
| Historical evidence unchanged | Newest file in each protected directory predates the run: `pair-diagnostic-v1` 10-28, `-v2` 10-28, `-v3` 10-29, `pair-trainer-v1` 10-25, `pair-preflight-v1` 10-25, `ltc-fast-manual` 10-19, `ltc-highres` 10-19, `multiasset-adapter-v1` 10-25. The bound historical receipts recompute equal (section 2). Production checkpoints `runs/ltc-fast-manual/…/training/latest.pt` (update 352) and `best.pt` (update 39) have mtimes of 2026-10-19 15:45 and 09:57. | OK |
| Operator | `gpu-operator.json`, the authorization `operator_agent_id`, the launch, the identity and the manifest `invocation.agent_id` are all `…/agent-a3ac597f81e586cdf`. The operator differs from the producer `a8a1cf30…` and the reviewer `adebe590…` (the launcher's `verify_approvals` also requires reviewer ≠ producer). | OK |
| Route | `gpu.route.json` (`663bf4c9…`): `source glide`, provider `fastino`, `attempts 1`. The provider suggested `standard` (model confidence 0.267). The local floor raised it to advanced and the risk to critical, giving approved `claude-opus-5-5`/`high`, systems, sequential. `usage_warning inconsistent_token_usage`, `cost_verified false`. `gpu.task.json` says `risk high`; the route raised it to critical through local hazards. | OK (notes) |
| Identity | `gpu.identity.json` (`10d99b91…`): requested = actual `claude-opus-5-5`/`high`. `runtime_evidence_sha256 c3285072…` equals the sha of the first 695,257 bytes of the operator transcript (through line 92, 19:40:40.715Z). Every assistant message in the transcript is `claude-opus-5-5`; the meta file shows `model opus`, `effort high`. | Verified |
| Execution permission | Transcript line 87 records the launch command's permission decision as `{decision: accept, source: config, reasonType: classifier}`. That is an automatic policy accept, and no interactive prompt is evidenced; the operator also wrote "No permission prompt was visible to me". `gpu-authorization.json` and `gpu-launch.json` carry the neutral `HOST_APPROVAL` text ("…whether it is accepted interactively or automatically … is shown by the permission record … not machine-verifiable here"). The authorization's `execution_permission_note` says automatic acceptance was authorized as acceptable, with "NO claim of an interactive approval". **No record claims an interactive approval.** The user's 2026-11-01 experiment authorization is a separate file (`user-authorization-2026-11-01.txt`, `4978a490…`, bound by `user_authorization_ref`). It is a relayed conversation record, not machine-verifiable. | Accurate |
| Credentials | Regex scan of every JSON/TXT/LOG/MD file in `runs/pair-c-run` for key-like strings (sk-, ghp_, hf_, AKIA, private-key blocks, Bearer, `NAME=value`) found nothing. `FASTINO_API_KEY` appears only as a name, a boolean or in the wrapper behaviour text. Launcher env had the names `CLAUDE_CODE_MESSAGING_TOKEN` and `FASTINO_API_KEY`. The prepared child env and the manifest `child_environment` show `prohibited_name_count 0`. The wrapper printed only `provider key propagated to launcher: True`. The operator made no tool call that mentions `.env` outside the wrapper. | OK |

## 2. Bindings

- **Sources.** All 42 `bindings.sources` equal the current files, the QA receipt `source_hashes` and the frozen-plan
  `content.sources`. The 35 `binding_sources` are a subset with equal values. The manifest `bindings` equal the
  launch `bindings`, and `bindings_sha256 9de6a1ad…` recomputes.
- **Hashes.** All of the following recompute equal: QA receipt `21ea09a2…` (PASS, `open_conditions []`, report
  `docs/QA_PAIR_C_RUN_R2.md` `bfaa74e0…` current); frozen plan `a27a427e…`, whose `content_sha256 a326249b…`
  recomputes from the canonical JSON; dry-run `8222a518…` (`passed`, `cpu_dry_run`, `cuda_initialized false`, main
  checkout, double completed / `reload_ok` / `production_optimizer_refused`); authorization `367150ac…`; v3
  manifest `3417f555…`; reverify `86a69358…`; preflight `d664eee3…`; full-verify `dba46564…`; stop receipt
  `e93ce677…`; host boundary `b055d4ff…`; scoped router config `d5f77ccc…`; key wrapper `49a419ac…`; route; identity;
  launch `282a7a6f…` (as recorded in the manifest); manifest `990be296…` (as recorded in the cleanup receipt).
- **Authorization.** All **49** fields of the launcher's `expected_authorization()`, recomputed on the CPU now, equal
  `gpu-authorization.json`. This includes:
  - rates 3e-06 / 3e-06 / 1.0000000000000002e-06;
  - the 12 schedule hashes, `updates 12`, `development_updates [0,4,8,12]`, seed 7, `fresh_start`, effective batch
    256, microbatch 1;
  - caps 2,400 / 3,000 s, 11,100 MiB, 3.0 s, 512 MiB, and the reserves;
  - `launches 1`, `no_retry`;
  - checkpoints retained, at most 5;
  - the config `cddca8c3…`, trainer config `af33c5d2…` and stop criteria `c1820ca9…` (both recomputed);
  - `integrity_not_attested`, `host_approval`, and the **accurate** `key_wrapper.behaviour` ("reads every line …
    keeps the LAST FASTINO_API_KEY match …"), equal to `scripts/pair_c_run.WRAPPER_BEHAVIOUR`.

  The 7 extras are disclosure-only: `execution_permission_note`, `integrity_disclosure`, `integrity_unresolved`,
  `operator_agent_id`, `user_authorization`, `user_authorization_ref` and `written_by`. The operator wrote the file
  once (14:40:28 local, through an exclusive-create script), 17 s before the launch record.
- **Data and preprocessing.** `coinbase-usd-own-history-60d-v1`, layout `141387…`, index `6d253175…`, BTC/ETH data,
  preprocessing and manifest hashes, fit-only scaler rule. These are identical in the launch bindings, the manifest
  and every checkpoint.
- **2026-10-28 evidence reuse.** The launch-recorded `reverify` shows `files 36`, `stat_identities_unchanged true`,
  `recorded_hashes_equal_current_manifests true` and `record_all_pass false`, with the buffered Phi-4 shard-2 failure
  disclosed. This follows the corrections document.
- **Wrapper bytes.** Unchanged after the run (`key_wrapper_bytes_unchanged_after_run true`; current sha `49a419ac…`).

## 3. Committed updates, sampler, optimizer, checkpoints

**Updates.** Each of the 12 updates has `partial false`, 256 origins, 512 asset presentations,
`optimizer_steps_after [u]` and `all_finite true`. Its origin hash equals the frozen/authorized schedule; updates 1
and 2 (`086a54ea…`, `800a2d69…`) also equal v3's. The update-1 fit objective and both clip norms are exactly equal to
v3 C update 1. Clip-consistency checks are all `consistent`. "Ratio" is the stop-rule ratio relative to update 1.

| u | origins | valid cells | fit point | fit unc. | fit total | mean_shared pre-clip | variance pre-clip | clipped (ms/var) | fit-pt ratio | pre-clip ratio |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 086a54ea | 1532 | 1.25868 | 1.25868 | 2.51736 | 152.64 | 17.72 | Y/Y | 1.000 | 1.000 |
| 2 | 800a2d69 | 1526 | 1.08624 | 1.08567 | 2.17191 | 122.15 | 11.05 | Y/Y | 0.863 | 0.800 |
| 3 | eb3e9da2 | 1534 | 1.08544 | 1.08432 | 2.16976 | 130.41 | 11.41 | Y/Y | 0.862 | 0.854 |
| 4 | 0a822824 | 1534 | 1.07239 | 1.07063 | 2.14302 | 112.45 | 9.74 | Y/Y | 0.852 | 0.737 |
| 5 | 5ff4e852 | 1534 | 0.95465 | 0.95274 | 1.90739 | 108.48 | 8.40 | Y/Y | 0.758 | 0.711 |
| 6 | bd1774c0 | 1534 | 1.01077 | 1.00793 | 2.01870 | 106.79 | 10.21 | Y/Y | 0.803 | 0.700 |
| 7 | 646fe29b | 1534 | 1.00340 | 1.00036 | 2.00376 | 118.56 | 8.75 | Y/Y | 0.797 | 0.777 |
| 8 | 0b00a57d | 1530 | 0.96243 | 0.95864 | 1.92107 | 101.63 | 9.10 | Y/Y | 0.765 | 0.666 |
| 9 | 88c07eab | 1536 | 0.93221 | 0.92860 | 1.86081 | 106.34 | 7.87 | Y/Y | 0.741 | 0.697 |
| 10 | cd7beeb3 | 1534 | 0.96056 | 0.95615 | 1.91671 | 105.94 | 8.63 | Y/Y | 0.763 | 0.694 |
| 11 | 311a7a68 | 1534 | 0.96341 | 0.95842 | 1.92183 | 138.03 | 8.88 | Y/Y | 0.765 | **0.904** |
| 12 | 5a2e5b4b | 1532 | 0.91138 | 0.90632 | 1.81770 | 117.99 | 8.69 | Y/Y | 0.724 | 0.773 |

**Stop-rule evaluation.** No rule came close.
- The largest fit-point ratio is 0.863 (u2), against a threshold of 2.5.
- The largest mean_shared pre-clip ratio is 0.904 (u11), against 3.0.
- The largest dev ratio is 0.807 (u4: 0.7734 / max(0.9585, 0.3373)), against 2.0.
- No non-finite value occurred anywhere: fit, clip norms, groups, dev point/NLL, and 0 non-finite prediction cells.
- No guard, deadline, admission or integrity stop fired.
- Each fit value is the training-mode objective on that update's own batch. The batches differ, so the fit column is
  not a learning curve.

**Update magnitudes per rate group.** All three groups were finite at every update. The update norms decay smoothly,
and per-element steps stay at lr: the encoder max |Δ| is 3.0–3.1e-06 (lr 3e-06) and the variance max |Δ| is
1.01–1.04e-06 (lr 1e-06).

| u | encoder ‖Δ‖ | enc rms/lr | enc moved | mean ‖Δ‖ | mean rms/lr | variance ‖Δ‖ | var rms/lr | LoRA ‖ΔW‖ q / k (cumulative) |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.02194 | 0.711 | 0.547 | 3.72e-4 | 1.000 | 1.24e-4 | 1.000 | 0.00112 / 0.00069 |
| 4 | 0.01208 | 0.391 | 0.642 | 1.98e-4 | 0.532 | 9.12e-5 | 0.736 | 0.00284 / 0.00172 |
| 8 | 0.00923 | 0.299 | 0.701 | 1.69e-4 | 0.454 | 8.62e-5 | 0.695 | 0.00432 / 0.00260 |
| 12 | 0.00791 | 0.256 | 0.731 | 1.36e-4 | 0.367 | 8.34e-5 | 0.673 | 0.00544 / 0.00326 |

The encoder relative update falls from 1.7e-4 (u1) to 6.3e-5 (u12). The encoder parameter norm stays at
126.5264–126.5266. Between the u0 and u12 checkpoints the total trainable change is ‖θ12−θ0‖ = 0.0958, with max |Δ|
3.6e-05. Per-update wall time was 86.9–94.4 s, 1,097.6 s in total.

**Checkpoints, optimizer and sampler.** I hashed all four files in full and loaded them on the CPU.

| file | sha256 (= manifest and pointers) | updates | sampler position | AdamW step (177 tensors) | dev events | best |
|---|---|---|---|---|---|---|
| ckpt-u0000-e1.pt (424 MB) | 7a820828… | 0 | 0 | none (empty state) | [0] | 0 |
| ckpt-u0004-e2.pt | 1600dd02… | 4 | 1024 | 4 | [0,4] | 4 |
| ckpt-u0008-e3.pt | c9cc6912… | 8 | 2048 | 8 | [0,4,8] | 8 |
| ckpt-u0012-e4.pt | 1aba59f1… | 12 | 3072 | **12** | [0,4,8,12] | 12 |

- **Rates.** The native `param_groups` in every checkpoint are encoder `lr 3e-06` (173 params), mean `3e-06` (2) and
  variance `1.0000000000000002e-06` (2), with betas (0.9, 0.999), eps 1e-8, weight decay 1e-4, decoupled. The
  manifest `rate_groups` show encoder 173 tensors / 105,974,784 elements (encoder 10, identity 1, token_norm 2,
  Q_A/Q_B/K_A 40 each, K_B 40) and mean/variance 2 / 15,363 each, matching plan §2. `memory_backend.learning_rates`
  holds the C rates, with `rate_branch C`. `progress.lineage[0].limits` holds the C rates and `c_run_config_sha256`.
- **Moments, RNG and progress.** The u12 moments are finite. RNG torch, numpy, python and cuda are present in each
  checkpoint. The sampler is seed 7, epoch 0, order `78b61e4a…`, total 48,173. The u12 counters are 3,072 set
  presentations, 6,144 asset presentations and 18,394 valid cells (= the sum of the 12 update counts). Each
  checkpoint's progress update events match the schedule hashes. `pending_dev false` throughout.
- **Initialization.** The u0 checkpoint trainables, fingerprinted in optimizer order, give `9a67e694…` = the expected
  v3/trainer seed-7 initialization (manifest `equal_to_v3_and_trainer true`).
- **Pointers.** `latest.json` and `best.json` differ only in `role`. Both point to `ckpt-u0012-e4.pt` with
  `updates 12`. Their `progress_sha256 29002eaa…` and `bindings_sha256 b2b5dc46…` recompute from the checkpoint's
  progress.
- **Immutability.** The files are mode 0600 with one link each. Each mtime equals its commit time (14:46:06, 14:54:10,
  15:02:33, 15:11:06 local), and the content equals the sha recorded at commit. There are no `.ckpt-*` temporaries,
  and 4 files ≤ the 5 allowed.
- **Dev coverage.** Every committed checkpoint has its scheduled dev evaluation, so no update is unevaluated.
  Updates 1–3, 5–7 and 9–11 are not checkpointed, by design.
- **Stale A-rate text.** The progress `bindings.objective.optimizer.preset` and `memory_backend.preset` still state the
  A rates (3e-4 / 3e-4 / 1e-4). This is disclosed and inaccurate for this run (D4).

## 4. Matched development metrics (dev Q3 2024 only)

**Population.** All four evaluations use the same 2,205 origins (`eb0227e5…`) and 12,858 valid cells, per asset ×
horizon 2,205 / 2,184 / 2,040. The comparator block is byte-identical across evaluations and
`identical_population true`. My pooled recomputation, the cell-weighted mean of the per-cell values, equals the
reported pooled value to within 1.1e-16 at every state, and recomputes zero-return as 0.337307616232 (= plan).

**Pooled point loss (0.5 × squared standardized error):**

| state | pooled | − zero-return | − initialization | ratio to zero-return |
|---|---|---|---|---|
| initialization (u0) | 0.95850 | +0.62119 | — | 2.84× |
| u4 | 0.77341 | +0.43610 | −0.18509 | 2.29× |
| u8 | 0.69027 | +0.35296 | −0.26823 | 2.05× |
| **u12 = best trained = latest = best.json** | **0.63353** | **+0.29622** | **−0.32497** | 1.88× |
| zero-return (CPU) | 0.33731 | — | — | 1.00× |

`selection_of_record`: update 12, `initialization_is_best false`. `trained_best_derived`: update 12.

**Per asset × horizon point loss, with trained minus zero-return in brackets (3 / 24 / 168 h):**

| state | BTC 3h | BTC 24h | BTC 168h | ETH 3h | ETH 24h | ETH 168h |
|---|---|---|---|---|---|---|
| zero-return | 0.34386 | 0.33744 | 0.31863 | 0.33280 | 0.35145 | 0.33849 |
| u0 | 0.92123 (+0.577) | 1.07207 (+0.735) | 0.88388 (+0.565) | 0.87511 (+0.542) | 1.04176 (+0.690) | 0.95280 (+0.614) |
| u4 | 0.81165 (+0.468) | 0.80383 (+0.466) | 0.71775 (+0.399) | 0.77446 (+0.442) | 0.78860 (+0.437) | 0.73779 (+0.399) |
| u8 | 0.71987 (+0.376) | 0.67891 (+0.341) | 0.66368 (+0.345) | 0.70011 (+0.367) | 0.67925 (+0.328) | 0.69819 (+0.360) |
| u12 | 0.65775 (+0.314) | 0.63233 (+0.295) | 0.57711 (+0.258) | 0.66210 (+0.329) | 0.66422 (+0.313) | 0.60129 (+0.263) |

Every cell decreases monotonically from u0 to u12, and every cell stays above zero-return at every state. The stored
`model_minus_zero_return_by_asset_horizon` values equal my recomputed differences.

**Uncertainty diagnostics (separate; never used for selection or stops):**
- Gaussian NLL means: 0.95850, 0.77228, 0.68911, 0.63253.
- Mean predicted variance: exactly 1.0 at initialization, then 1.004, 1.007 and 1.009 (pooled range at u12 0.998 to
  1.020).
- Floor fraction 0.0 in every cell.
- Predicted standardized means: pooled mean −0.248, −0.153, −0.085, +0.145; pooled range [−4.41, 3.56] at u0 and
  [−3.52, 4.75] at u12.

**No calibration, validation or holdout access.** All fit origins fall between 2019-04-29 and 2024-06-01, before
2024-07. The frozen plan lists `splits_untouched: calibration, validation, final holdout (not addressable)`. The only
occurrences of "calibration" in the manifest are in claim-limit or stop-threshold text, and "validation" and
"holdout" do not occur. `gpu-job.log` contains only the lock line and the shard-loading progress.

## 5. Runtime, memory, telemetry, integrity, cleanup

| Item | Plan estimate | Measured | Cap / limit |
|---|---|---|---|
| Phi-4 direct-I/O verification | 81.9 s | 81.6 s | — |
| Load | 83.5 s | 89.3 s | — |
| Frozen fingerprint after load | 6.6 s | 6.85 s | — |
| 12 updates | 1,048.4 s | 1,097.6 s (+4.7%) | — |
| 4 full-dev evaluations | **452.5 s, an extrapolation** (0.0513 s/origin) | **486.2 s (+7.5%)** (120.2 / 119.9 / 121.1 / 125.1 s; 0.0536–0.0559 s/origin) | — |
| 4 checkpoints (save + sha) | 48.8 s | 46.0 s | — |
| Post-load | 1,564 s raw; 2,014 s with contingency | **1,650.96 s** | 2,400 s (749 s margin) |
| Overall (cleanup receipt) | ~1,855 s | **1,849.93 s** (execution record 1,849.43 s) | 3,000 s (1,150 s margin) |
| Admission after load | whole schedule 1,946.9 s | 2,324.4 s left; admitted | — |
| Seconds before the child deadline at finish | — | 1,111.4 | — |

**Memory.**
- `device_guard.sampled_peak_conservative_bytes` is 11,107,565,568 B = **10,593.0 MiB**, leaving 507.0 MiB headroom
  below the 11,100 MiB cap. I recomputed it from the samples.
- The peak occurred about 1,257 s after load, during update 10 by reconstruction from the recorded durations.
- Peak nvidia `used` was 10,134 MiB. Torch peak allocated / reserved was 9,323,415,040 / 9,783,214,080 B.
- Allocator quota fractions were 0.8441, then 0.8405 (tightened only).
- Host max RSS was 5.69 GB.
- The headroom admission record is the preflight arm-d sampled peak, 10,727,981,056 B (10,231 MiB), plus the 512 MiB
  spare. **This run's sampled peak exceeded that basis by 362 MiB, and v3's peak (10,341 MiB) by 252 MiB.** Its
  headroom to the cap (507 MiB) is below the 512 MiB spare. The cap was never exceeded and no guard fired (D1).
- Sampled telemetry can miss brief spikes.

**Telemetry.**
- 12,774 samples, all `received`, sequence contiguous, `errors []`.
- Max acquisition gap, recomputed from `received_monotonic`: **0.480 s**, 0 gaps over 3 s and none over 1 s.
- Max query 0.356 s. The samples span from 89 s before load to the end of the run. The memory window held 11,985
  samples over 1,633 s.
- The main process did not drain the telemetry queue for up to **2.97 s** (`consumer_observed − received`), in one
  episode 7.3–10 s after load, which is inside the post-load frozen-fingerprint interval. v3's maximum was 0.26 s.
  The guard later checked every sample in that episode against the cap, so freshness at each check was respected.
  The cadence of the checks themselves came within about 35 ms of the 3 s bound (D2).

**Integrity.**
- Phi-4 direct reads: `weights_verification.file_checks` 8/8 with `digest_ok`, `eof_seen`, `metadata_unchanged`,
  `read_consistent`, `o_direct_in_flags`, and `bytes_read` = size. `buffered_fallback false`, `retries 0`.
- The manifest content (revision `2db69c1c…`) equals v3's.
- **16 short reads** (2 per file) with overlap re-reads, the same count as v3. These are the reviewed aligned-read
  mechanics, not failures.
- `load_attestation`: "buffered from_pretrained load; NOT attested by the direct-I/O verification".
  `integrity_checks_changed false`. 160 NF4 modules.
- Frozen-base fingerprint `363820540a83…`: after load, in all 4 checkpoints (`frozen_base_sha256`, which matches the
  pointers) and at the end (`frozen_base.unchanged true`). It equals the v2/v3 value.
- This shows in-run consistency only. **It is not evidence that the loaded weights equal the official weights**, and
  the buffered-load uncertainty remains (D3).

**Watchdog.**
- Constructed with 600 s, `seconds 2400`, ceiling 2400, class `WindowGuardedWatchdog`. It never fired: no
  `timeout.json` or `guard-failure.json`, and exit 0.
- `progress.json` stays at `phase loaded`, `completed_steps 0` (14:43:46). This is the known stale watchdog loading
  marker (plan §12.6; corrections document). Training progress is in the manifest and the pointers.
- `loading-snapshot.json` ends with "loader returned; post-load deadline armed".

**Cleanup.**
- Status `PASS`. Launcher, run (1060725) and telemetry processes are absent; I also checked `ps` now and found none.
- The lock was re-acquired nonblocking, `compute_apps` is empty, and the device shows 395 MiB used after the run.
- `checkpoint_temporaries []`, the pointers are consistent, `within_overall_cap true`.

## 6. Other anomalies

1. The `latest.json`/`best.json` bindings record `backbone.observed_revision null`, `revision_verified false`. This is
   inherited trainer binding behaviour, and the revision is attested only through the direct-read manifest
   (`2db69c1c…`). Informational.
2. The route provider's model confidence was 0.267, and the effective tier came from the local floor. The route also
   carries `usage_warning inconsistent_token_usage`. Informational.
3. In the operator transcript, some tool-use entries appear twice (once timed, once replayed in API request blobs).
   The authorization and operator files were each created once by an exclusive create; their mtimes and hashes
   confirm this.

## 7. Interpretation limits

Supported:
- At the C rates, the fresh-start joint Q/K-LoRA arm ran 12 complete 256-set updates without tripping any runaway,
  non-finite, guard or integrity rule.
- Every stop ratio stayed far from its threshold (≤ 0.90 of a 2.5× / 3.0× / 2.0× rule).
- The pooled dev point loss fell from 0.9585 (initialization) to 0.6335 (u12), monotonically in every cell. **It
  remains above the zero-return comparator (0.3373) in every cell at every state.** At u12 it is 1.88× zero-return,
  +0.296.
- Clipping was active at every update in both groups (mean_shared pre-clip norms 101.6–152.6 against a max norm of
  1.0).

Not supported:
- No skill, forecast, convergence, rate-choice, calibration, uncertainty-quality or twelve-asset claim.
- One seed, 12 updates and 3,072 of 48,173 fit origins (6.4%). There is no comparison arm.
- Dev origins have overlapping label windows, so cells are not independent.
- The improvement is consistent with the model moving away from a poor initialization: initial standardized means up
  to ±4.4 against zero-return. It does not show the model beating a trivial forecast.
- "Clipping active" does not mean clipping bounded the steps. With AdamW the per-element step stays at about lr
  (max |Δ| ≈ lr in every group; the u1 mean/variance rms/lr ≈ 1.0, the v3 first-step disclosure).
- The fit-objective column compares different batches and is not a learning curve.
- The u12 checkpoint is scratch: never promoted, never a pilot initialization, and not a resume source without a
  separately reviewed path. GPU strict reload of this configuration remains untested (plan §12.1).
- A further dev decline is not a forecast.

## 8. Conditions (disclosures for the overseer's STATUS; none blocks citing the result)

- **D1 (memory margin).** The sampled peak, 10,593 MiB, exceeded the preflight admission basis (10,231 MiB) by
  362 MiB, leaving 507 MiB below the cap (less than the 512 MiB spare). Any longer or modified run needs a re-based
  memory admission, not this preflight record alone.
- **D2 (guard cadence).** For one roughly 3 s interval during the post-load fingerprint, telemetry was not drained:
  2.97 s against the 3 s freshness bound, compared with 0.26 s in v3. There was no violation. The systems role should
  note it before reusing the window.
- **D3 (integrity).** Direct reads attest only pre-load bytes, and the buffered `from_pretrained` load is unattested.
  The fingerprint shows in-run consistency, not official-weight equality. The 2026-10-28 record's own
  `all_pass false` and the host-reliability risk remain.
- **D4 (stale text).** The A-rate optimizer text remains in the checkpoints and pointers. The true rates are in the
  native `param_groups`, `memory_backend.learning_rates` and `lineage.limits`.
- **D5 (permission).** The launch was permitted automatically (`accept / config / classifier`), with no interactive
  approval. Whether this counts as normal host approval is the user's decision.
- **D6 (results).** The u12 result is above zero-return in every cell, with the limits in section 7. `progress.json`
  is a stale loading marker.

## 9. Operator claims checked

| Claim | Finding |
|---|---|
| exit 0, completed (`schedule_complete`), cleanup PASS | confirmed |
| wall 1,849.9 s of 3,000; post-load 1,651.0 s of 2,400 | confirmed (cleanup 1,849.93 s; execution 1,849.43 s) |
| 12 updates committed | confirmed (checkpoint step 12, sampler 3,072) |
| dev 0.95850 / 0.77341 / 0.69027 / 0.63353 vs 0.33731 | confirmed, and recomputed from the per-cell values |
| best trained = u12, initialization not best | confirmed |
| 4 checkpoints; latest and best → `ckpt-u0012-e4.pt` | confirmed (all 4 files fully hashed) |
| peak ~10,593 of 11,100 MiB | confirmed (10,593.0 MiB) |
| 12,774 samples, max gap 0.48 s | confirmed (0.480 s); drain lag 2.97 s not mentioned (D2) |
| clipping every update, pre-clip ~101–153 | confirmed (101.63–152.64) |
| 8 Phi-4 files direct-verified; 16 short reads | confirmed |
| frozen fingerprint unchanged `363820540a83…` | confirmed (load, 4 checkpoints, end) |
| `progress.json` stale `loaded` marker | confirmed (known, disclosed) |

## 10. Key evidence hashes (sha256 prefixes, recomputed)

`gpu-launch.json` 282a7a6f…; `gpu.route.json` 663bf4c9…; `gpu.identity.json` 10d99b91…; `gpu-process.json`
d1dc3c52…; `gpu.execution.json` e0dcadb1…; `gpu-job.log` d10156b0…; `cleanup-receipt.json` 8b482927…;
`gpu-authorization.json` 367150ac…; `gpu-operator.json` 2f61e6e1…; `code-qa-receipt.json` 21ea09a2…;
`frozen-plan.json` a27a427e…; `dry-run.json` 8222a518…; `user-authorization-2026-11-01.txt` 4978a490…;
`gpu.task.json` 4e41cf63…; `actual-run/manifest.json` 990be296…; `latest.json` 9c63c406…; `best.json` 25dd8e41…;
`progress.json` 0d199edc…; `loading-snapshot.json` 34e6da23…; the checkpoints are in section 3.
