# QA: pair-trainer GPU verification artifacts (`pair-trainer-gpu-verify-v1-qa`)

Reviewer: independent `qa` (claude-code:7fb51195…/agent-a5cbdd3a54a1c2323). It is distinct from operator a588fad5…, ad04f6f4… and ac422113…. Date 2026-10-26.
Scope: the artifacts of the single launch `pair-trainer-gpu-verify-v1`, plus the two new proposal sections (root `docs/ASSET_SET_PAIR_PILOT_PROPOSAL.md`, sha256 `57a82074df310db81a27ba092b73e1c9475c02e268053e182e00e95a4afdf0e6`).
Constraints kept: no GPU rerun, CUDA_VISIBLE_DEVICES empty, no Phi-4 load, router `status` only.

**Outcome: PASS_WITH_CONDITIONS.** The verification is valid. The conditions concern the proposal text and one provenance record.

## Findings
1. **Medium: the proposal contradicts itself on arm order.** "Order c, b, d … LoRA is not conditional" conflicts with Sequencing step 4: "(d) only if (b) or (c) shows a usable signal".
2. **Medium: the status wording is stale.** Sequencing step 3 marks the verification "done" while artifact QA was pending. The preflight section still asks for a "≤128 origins" dev-throughput approval, which the 256-origin authorized measurement has superseded.
3. **Medium: an optimizer-stability signal is not disclosed.** This is a fit-only training diagnostic, not a score.
   - The update-1 objective (initial weights) was 2.517 and the update-2 objective (after one AdamW step) was 24.725.
   - Pre-clip norms rose from mean/shared 152.6 and variance 17.7 to 299.4 and 272.6.
   - One step at 3e-4 roughly multiplied the fit loss by 10. Pilot approval should see this. Any change of rates needs separate review and must not use dev outcomes.
4. **Medium (provenance): with_key.py loads `.env`.** AGENTS.md forbids loading secrets unless the user authorized it. The script's docstring claims user authorization for GLiDE routing, but no artifact records that authorization. The script was also written at 23:45:29, after the authorization at 23:44:57, and is bound by neither the QA receipt nor the authorization.
   - The script itself is acceptable. It prints only `provider key propagated to launcher: <bool>`, never writes the value, and execs the launcher.
   - The GPU child gets `child_environment()`, which drops every name containing KEY, TOKEN, SECRET, PASSWORD or CREDENTIAL (code `scripts/pair_trainer.py:250`, Popen `env=`). This is verified from code only: there is no list of the child's environment names, only a declarative string.
5. **Low: wording and number nits.**
   - "Supports the same extrapolation for c/b": the d match does not test c/b. The text does say they are untested.
   - Streaming reduction was 0.25–0.37 s, not "0.3–0.4".
   - Full-dev linear extrapolation gives d 113.1 s and b 89.0 s; the text says 114 and 90 (rounded up, conservative).
   - 11 checkpoints at measured save plus hash (11.8 s) take 130 s, not 122.
   - The d window cap of 3.6 h is about 1.3× 2.77 h (1.25× gives 3.46 h).
   - "1.27 GB" is decimal (1.18 GiB).
   - Code-QA attempt 1's report outcome was PASS_WITH_CONDITIONS with launch blocker C1. The text calls it "recorded failed".
6. **Informational: GLiDE route metadata.** It has `usage_valid=false` (inconsistent_token_usage) and `cost_verified=false`.

## Checks run (all passed unless listed above)
- **One launch.** The router shows one route, one invocation and one outcome event, and `launch()` refuses when prior evidence exists. Launcher pid 469450, child 469464 (manifest and progress), telemetry worker 469875. The cleanup receipt shows all three absent, the lock reacquired, no compute apps, and 376 MiB used, the same as the pre-run baseline.
- **Receipts cross-check.** Manifest, launch, route, identity, execution and cleanup hashes agree with each other. `bindings_sha256` recomputes. Launch and manifest bindings are identical. All 27 sources equal current bytes and the QA receipt. Dry-run, authorization, preflight, full-verify, stop-receipt, host-boundary and scoped-config hashes all match their files.
- **Route.** `source: glide`. claude-opus-5-5/high in the route, identity and router invocation.
- **Limits.**
  - Wall time: overall 415.5 s of 1500; post-load 262.4 s of 600.
  - Telemetry: recomputed from 2515 contiguous samples, max receive gap 0.437 s, none over 3 s.
  - Peak memory: total − free = 10,754,195,456 B = 10,256.0 MiB, against a cap of 11,639,193,600 B. Headroom is 844 MiB, and the peak plus 512 MiB spare fits.
- **Admissions.** The constants are 1.25 × {85.4, 12.2, 10.8} plus 3, 5 and 10.
  - Sequence: 275.5 required, 533.4 left.
  - Resume: 1.25 × (85.531 + 10.8 + 12.2) + 6.5 = 142.16 required, 431.6 left.
  - Dev: d 102.4 = 1.25 × 0.32 × 256; c 27.92 = 1.25 × 13.134 + 11.5; b 24.66. All admitted.
- **Origins.** Recomputed on CPU from the read-only stores with `epoch_order(seed 7, epoch 0)`:
  - Order sha matches `78b61e4a…` (48,173 origins).
  - Positions 0–256 give `086a54ea…` and 256–512 give `800a2d69…`, with 256 distinct origins each and no overlap.
  - Valid cells 1532 and 1526 equal the normalization counts. The plan sha `06cb02ba…` recomputes. The check origin is in neither update.
- **Checkpoints.** Loaded on CPU one at a time; file hashes equal the manifest.
  - Each has 177 fp32 CPU masters (106,005,510 elements) and complete exp_avg/exp_avg_sq.
  - AdamW steps are {1} and then {2}.
  - Moment algebra holds: in checkpoint 1, (m/0.1)² = v/0.001 (relative error 1.9e-7); checkpoint 2 follows the AdamW recursion from checkpoint 1 (3.1e-7). So checkpoint 2 continues checkpoint 1's moments.
  - Gradient path: in checkpoint 1 only the 80 LoRA-A tensors have zero moments, as expected with B = 0. In checkpoint 2 all 177 are nonzero, and nothing is non-finite.
  - Each holds torch/numpy/python/CUDA RNG states, the sampler, counters and bindings. Progress digests recompute (`74124ddf…`, `7e426d0d…`).
  - Checkpoint 2 records 2 updates, position 512, 512 sets, 1024 asset presentations and 3058 cells. `latest.json` points to checkpoint 2.
  - Frozen base `363820540a83…` is unchanged. Promotion and pilot_progress are false, and the labels are correct.
- **Strict reload.** Every check is true. Predictions were exactly equal (max_abs 0.0), and the result is labelled as a tolerance check. The destroy step is proved by weakrefs.
- **Dev timing.** d, c and b used the same slice `fc9b2d97…`, recomputed as the first 256 eligible dev origins (2024-07-01 to 07-11), inside the dev window Q3 2024. Warm-up was 16, valid cells 1536, `scores_recorded` false, and optimizer_updates 0. No calibration, validation or holdout data were read.
- **Secrets.** No "fastino" or "api_key" string appears in the manifest, latest, checkpoints, log or dry run. Secret-marker names appear only as policy text. `.env` was not read in this review.
- **Isolation.** No repo file outside `runs/pair-trainer-v1/` and the router state has an mtime after launch, except the proposal. `data/` and the LTC runs are untouched.
- **Proposal numbers (correct).**
  - 85.5 / 83.5 s updates; mean 84.49 s, so 8,450 s for 100 updates.
  - Load 83.6 + 53.2 + 6.4 ≈ 143 s.
  - Totals: d 9,965 s = 2.8 h; c 7,580 s = 2.1 h; b 7,625 s = 2.1 h. Sum 7.0 h; 8.7 h with 25% on train and dev time.
  - Coverage 25,600 / 48,173 = 0.531; one epoch ≈ 188.2 updates.
  - Checkpoint disk ≈ 14 GB per arm; peak 10,256 MiB.
  - The text makes no bitwise, pilot-progress or twelve-asset claim.

## Key hashes (sha256)
manifest `b1d21d57cda2bba55dbea76a03a879c6c92d031bae347c37c81d4503ed97c485`; ckpt-u0001 `fd88aa37e146e4e60b270a616ba1ddb65293d10f0af799d67585b178827ab126`; ckpt-u0002 `f9dba9b04297b7359430d04837c993d7a89a6609491cd34270f41ef7b769bffe`; latest `aefe98547c84dc6a2680447d238ea0b0df667eaf359ba123f73ad4465d05d8bb`; gpu-launch `d9f249ca045b783f65c14a977b33b4e3ed739b53e71b215ade324f05d2080468`; route `cdd1fd71c0ab6215da0dfaa216cb45f73da15b93c9c0cd08a067dbacd456a2e4`; identity `87e1700c5601717fc75d87f8d2f8a2bac69b314273330c813ee4e3d62731ac35`; execution `148b0b360ec244d99d22a16a81cd2f192aa36b5904e12353b6295ea71e9af285`; cleanup `bd173d87ef89fcd13929b39514228053509e5a4c1ec1bc24031d047f01087b4e`; with_key.py `49a419ac24094df2bd10d794845560048ab960e95860d97b14aed29f314c0f95`.

## Closeable conditions
- **C1 (finding 1).** Reconcile the arm order and conditionality in one place.
- **C2 (finding 2).** Mark step 3 as "executed; artifact QA PASS_WITH_CONDITIONS" and mark the ≤128-origin text as superseded.
- **C3 (finding 3).** Disclose the update-1 to update-2 fit-objective and gradient-norm rise as a fit-only stability diagnostic and a pilot risk.
- **C4 (finding 4).** The overseer records where the user authorized loading `FASTINO_API_KEY` from `.env` for GLiDE routing, and binds with_key.py's sha in the next authorization.

Finding 5 is optional editorial work. Any edit to the proposal needs a narrow re-review of the changed text only. No rerun is needed.
