# QA: pair preflight GPU artifacts (`multiasset-pair-preflight-gpu-v1-qa`)

Reviewer: independent `qa` agent `claude-code:7fb51195-ef91-41d0-9f45-25f60874ebc5/agent-af084755271d7dbac`. It is distinct from operator `a5183bc6…`, producer `a03c353a…` and reviewers `a893a80c…`, `abc61efc…` and `ae61f15f…`. This review ran no GPU work and initialized no CUDA. It made no routing writes (only `status`), changed nothing under `runs/`, and made no commits. The checkpoints were loaded on CPU one at a time with the project's `weights_only=False`; `weights_only=True` rejects the NumPy RNG state.

## Outcome: PASS_WITH_CONDITIONS
The run artifacts are valid and consistent. The conditions concern the proposal text and the bookkeeping of the superseded directory.

## Findings
1. **Medium: the proposal's route claim is wrong.** It says "Route/actor: GLiDE live". The recorded route says otherwise: `gpu.route.json` and the single router `route` event (22:42:30Z) show `source: fallback:no_key` and `rejection_reason: credential_unavailable`, which is the deterministic local policy. The model and effort (claude-opus-5-5/high, risk raised to critical) match the identity and invocation. This also conflicts with the brief's "live-GLiDE route"; the recorded fallback route governs.
2. **Medium: the window arithmetic does not close for arm d.** 25 × 85.43 s = 35.6 min. With the stated +25% contingency that is 44.5 min, which exceeds "≤ 40 min wall" before adding the measured 2.53 min of load, verification and fingerprinting, plus saves, the dev slice and cleanup. Arms c and b come to 32.8/33.2 min with contingency, which fits only if the unmeasured dev slice takes under about 4 min.
3. **Low: `superseded-v1/SHA256SUMS` is incomplete.** Four of its five entries verify. `gpu-operator.json` (3b4bc7f0…) is listed but missing; the root copy has identical bytes. The three stale `dry-run-v2-double/*.pt` files (45d070c2…, 3cd1a5b6…, e6dfe249…) are not listed.
4. **Low: some wording is imprecise.**
   - "about 6.0 h" recomputes to 5.89 h.
   - "≈ 6 h … for 100 updates each" is a three-arm total.
   - "(b) and (d) start from (c)'s shared trainables": d ran first. All three arms share the seed-7 initialization (e9ebd547…), and the initial forecasts of c and b equal d's.
   - The estimate leaves out a residual of 0.62–0.67 s per update, which is under 1%.
5. **Info.**
   - `progress.json` is the loader's heartbeat and was never updated after load (`loaded`, 0 steps).
   - The identity's transcript hash cannot be re-derived because the transcript is still growing.
   - No recorded hash was found for LTC manual `latest.pt` (352).

## Checks run (all passed unless stated)
- **One launch.** There is one route, one invocation and one outcome event. The pids are launcher 327353, child 327367 (the same in the manifest and progress.json) and telemetry worker 327821 (exit −15 from `terminate()`). None is alive, and `.gpu.lock` has no holder.
- **Receipts and bindings.**
  - The launch, manifest and execution receipts carry identical schedules. `bindings_sha256` recomputes. The route, identity, launch, manifest and checkpoint hashes cross-match.
  - Monotonic times run: opened 28903.03, child 28906.44, first sample 28970.04, load end 29059.25, finish 29192.55, end 29195.38. Wall time is 292.35 s (limit 1500 s); post-load time is 133.29 s (limit 600 s).
  - These match current bytes: all 23 code sources, scoped config d5f77ccc…, QA receipt 5459114c…, authorization afee5909…, dry run d47a232d…, reference 3bf7ab89… (with its provenance and source), full-verify, stop receipt and host boundary. The root proposal now differs (9fdb30ad…), as expected after the results were added; the `-rev` copy is still d476ec21….
- **Plan, recomputed on CPU from read-only stores.** The seed-7 epoch-0 permutation has 48,173 origins (order 78b61e4a…). Its first 32 equal the plan and are distinct, all before 2024-07-01. The plan, config and data digests match.
- **Limits.**
  - Cap: 11,639,193,600 B.
  - Telemetry: 1630 contiguous samples, maximum gap 0.361 s, none over 3 s.
  - Peak of total − free: 10231.0 MiB, leaving 869 MiB of headroom.
  - Admissions satisfy the rules: for d, 533 s ≥ 180 s and 10400 MiB + 512 MiB ≤ cap; for c and b, the prior peak + 512 MiB ≤ cap and the time left covers the prior arm + 60 s.
  - Allocator quotas only tightened. Cleanup found no compute apps.
- **Per configuration (order d, c, b).**
  - 32 microsteps on 32 unique origins, 192 valid cells, one committed update.
  - The file SHA equals the manifest and the cleanup receipt.
  - The recomputed optimizer fingerprint matches; step = 1 and 32 microsteps are counted.
  - Sampler state: fit/7/0 at position 32 of 48173. The plan and config hashes in progress match, and preprocessing equals the binding.
  - The frozen base 3638205… is unchanged. Strict reload gives 0.0 difference.
  - The promotion, pilot-update and performance-claim flags are false, and the labels are present.
  - Arm d has 5,324,800 LoRA parameters, with B nonzero after the step.
- **Proposal numbers.**
  - Every table cell matches the manifest (MiB = 2²⁰).
  - The estimates 85.43/63.06/63.66 s and accumulations 82.34/60.47/61.02 s reproduce from first + 255 × steady + fixed.
  - 25,600/48,173 = 0.5314. The Q/K-LoRA arm costs 1.355× the frozen arm. 11 saves × 20.8 s = 3.8 min.
  - There is no pilot-update, batch-256, skill or twelve-asset claim.
- **Production checkpoints untouched.**
  - LTC manual `best.pt` aa269776… matches the recorded best 39. The reference continuation `latest.pt` 254cb7cf… and `best.pt` match the recorded values. The manual `latest.pt` is 9c398b8c…, last modified 2026-10-19.
  - Nothing in the LTC, reference, `asset-set-*`, data, weights, index, `evidence/` or `superseded-v1/` directories is newer than the launch. In `multiasset-adapter-v1`, only this QA task's `qa6.*` routing files are newer.

## Key hashes
- manifest `d664eee3beac5c196fc7b95da410d46bd6efdd38ee42df2d2f9d03429f8a535d`
- gpu-launch `e0143e01ea870cb72681deded4aba4dfa28dae4148ce9149281e52e384e2e897`
- gpu.route `49baf97a9577d7dcd7d84ae80cc006518515e41e0a4c20dedffee036f8d9a578`
- gpu.identity `35c09f526554d0be902eca1702310c1e47f0885e380b829e06b414c4d0fa593e`
- gpu.execution `788ecf933158632af1ba9bad4d3c7fd8dbcd01e69b09c70f137eeae30c0d0bb4`
- cleanup `295a7e59db08458af10444041e671fda82bb497ded0ec141718359bda478d793`
- d `b4d8d4afc3f5df1e42130a75ab42e9a0672c212bf94d59cc12119cab82d8ccd1`
- c `2f0e2be67a01428de938667b638e37372d24f1fd2db12c63f1b063b0c5587699`
- b `55f19a10b3f670cc3e7f32e112f415bdce489ceb4c143ce6814ffd1af4efcaf4`
- proposal (root) `9fdb30ad34ff113262ec1e4af189d43e6a2783a9e1771836e3b8f4c09ca04c0b`

## Closeable conditions
- **C1:** Replace "GLiDE live" with "deterministic local route (`fallback:no_key`), claude-opus-5-5/high".
- **C2:** Close the window arithmetic. For example, use at most 20 updates per window for d (35.6 min with contingency), or raise the cap. Then restate the total.
- **C3:** Write a new supplementary record (do not edit `SHA256SUMS`) that explains `gpu-operator.json` and lists the three stale double-checkpoint hashes.
- **C4:** Fix the wording issues in Finding 4.

C1, C2 and C4 change only the proposal. Re-reviewing that text diff is enough; no rerun is needed.
