# QA: BTC/ETH pair preflight code

**Verdict: PASS_WITH_CONDITIONS** (2026-10-25 UTC). Task `multiasset-pair-preflight-code-v1-qa`.
This is an independent `qa` review of the producer's scope. CPU only: no CUDA, no Phi-4 load,
no gpu_job, no routing commands. No producer files were edited.

## Reviewed snapshot (unchanged before and after review)

| File | sha256 |
|---|---|
| crypto_predictor/multiasset_sets.py | `0cb4080b6eaf118a1a159bd1bb69e46e16f284b54c000bd74628166984d4d6d9` |
| tests/test_multiasset_sets.py | `ca83167f345c9649f98696a63a1bc2d89efece98d526ad1611a014a811c3be47` |
| crypto_predictor/pair_preflight.py | `7b469ce79c017933da46575205c03aaf384a4496b4d0b73a421aca3b71188d42` |
| scripts/pair_preflight.py | `b381e3736c6c808176d3dcf566460e2ca73445c4dbec8274ddc1041c3830c562` |
| tests/test_pair_preflight.py | `5816ab0222c2f4e58914876b8f1cfd4d1fe42a38a92fa695035eff089161b76d` |
| docs/ASSET_SET_PAIR_PILOT_PROPOSAL.md | `ba9bbc1afa6ab8f0719f3d7e8aac077b5862a76693811fa49a61a55b0001365a` |

The reused guards are unchanged:
- the shared lock through `gpu_job --nonblocking` and `require_launcher_lock`;
- `ProcessTelemetry` and `DeviceGuard` (11,100 MiB, 3 s);
- `GuardedWatchdog`, which polls the guard every 0.1 s and hard-exits on expiry.

The child runs in the same order as the reviewed allocation probe. I found no temporal
leakage, no synthetic throughput input, no holdout path and no way to promote or overwrite a
production checkpoint.

## Findings

1. **Medium (condition): the launcher has no formal-approval or route binding (decision 7).**
   `verify_qa` (`scripts/pair_preflight.py:72-81`) accepts any hand-written JSON that has
   `status: PASS`, matching hashes and a report hash. It does not check the task ID or the
   reviewer actor, and it does not query the router. The `approved_probe_once.py` pattern does
   check `router.status(...)['independently_approved']` and records the route and identity.
   **Condition:** before `launch`, the overseer or systems must confirm router approval of
   this QA task (distinct actor). They must also route and record `multiasset-pair-preflight-gpu-v1`
   and its invocation. Only then should they write `gpu-authorization.json` and the receipt.
2. **Medium (condition): (c) and (d) may never be admitted, and unadmitted arms get no estimate.**
   - On the reused N2 reference, one update took 4.67 s for 2 microsteps and 3.95 s for 1.
     That puts a microstep at roughly 0.7–1.5 s, so 256 microsteps take about 180–380 s.
   - Arm admission (`pair_preflight.py:482`) requires the full time of the previous arm
     (update, checkpoint, dev timing) plus 60 s, inside 540 s.
   - The likely outcome is that only (b) completes, or that (b) stops with an estimate.
     `estimates()` (`:590-616`) covers only completed or partial arms.
   - The behaviour is fail-safe and the spec allows it, but only one launch is allowed.

   **Condition:** the overseer accepts this outcome before launch. Post-run estimates for
   unadmitted arms must be labelled as extrapolations from (b) plus the reference.
3. **Low (decision 6): the reference is durable only while `.worktrees/systems` exists.** It
   is bound by sha256 (`pair_preflight.py:60-61,211`), so a missing or changed file fails
   closed. Keep that worktree intact until the launch.
4. **Low: a forged dry-run passes `bindings()`.** The test itself uses plan `{'x':1}`
   (`tests/test_pair_preflight.py:249-261`). The child catches it in `check_plan`
   (`scripts/pair_preflight.py:212`), before CUDA but after taking the lock, so the single
   launch is spent. Authorize only a `dry-run.json` produced by the documented command from
   the main checkout.
5. **Low: a direct `run` permanently blocks the launch.** `run()` creates `OUTPUT`
   (`scripts/pair_preflight.py:193`) before the lock check (`:207`). This fails closed.
6. **Low: the per-checkpoint frozen fingerprint is not compared with `frozen_before`**
   (`pair_preflight.py:439-450`). The before/after comparison (`scripts/pair_preflight.py:319-322`)
   runs only on normal completion. The backbone is `requires_grad=False` and is not held by
   the optimizer, so the risk is low.
7. **Low: the overall cap can be exceeded slightly.** The host waits 1490 s plus 8 s
   (`:423-427`). The read-only cleanup receipt can then add up to about 20 s of `nvidia-smi`
   calls. The GPU job itself is gone by about 1498 s.
8. **Informational: judgement of the disclosed design decisions.**
   - **(1) 600 s / 1500 s.** Correct. 600 s is the reviewed `validate_budget` maximum, so the
     stricter limit wins.
   - **(2) Pair registry IDs 0, 1.** Correct.
     - The strict checkpoint requires scales for every registry key
       (`asset_set_checkpoint.py:65`).
     - The scales map key to store order. Check B9 confirms each one equals the store's
       fit-only scale.
     - Reversed, canonical 12-key and swapped-ID inputs are rejected (B4–B6).
     - The model and pair registries are asserted equal (`pair_preflight.py:520`).
     - These checkpoints cannot load into canonical-registry models (fail-closed).
   - **(3) Reshape from [1,2] to [2,1].** Interpretable as a pooled, shared-weight ablation
     with no cross-asset attention. Single-token attention is trivial. Pairing is preserved
     (B1).
     - All 256 update origins and 128 dev origins have both assets available, so no
       all-masked singleton set occurs.
     - In the pilot, 4 fit origins would produce one. It is handled by
       `asset_set_checkpointed.py:59` and excluded from the loss.
   - **(4) Clipping at 1.0.** Same for every arm and disclosed (proposal:93-94). Acceptable;
     it is not a learning-rate change.
   - **(5) Arm admission.** It only adds checks: the guard, the watchdog and the allocator
     quota are untouched. It is fail-closed on `None`, float or NaN values and exact at the
     cap boundary (C1–C6). The update projection stops before the optimizer step and calls
     `zero_grad`. The (d) admission uses the (c) peak without the reference's 41 MiB LoRA
     delta; this is within the spare.
9. **Informational: other properties.**
   - **Data and scope.** Inputs, masks and IDs do not change when labels are perturbed (B3).
     The dev slice is a deterministic linspace, disjoint from fit, with no loss or metric.
   - **Sampler.** The sampler state, RNG state and complete AdamW state are checkpointed.
     The strict reload is verified after deliberate corruption.
   - **Checkpoints.** The write is exclusive (hard-link plus `FileExistsError`, D5). No LTC
     39/352 path is referenced.
   - **Proposal figure.** I could not reproduce "CPU AdamW about 10.2 s per update"
     (proposal:111) from the N2 reference, which records cumulative `cpu_optimizer_seconds`
     of 2.77 s over 2 updates.

## Checks run

- **Focused tests** (exact command from the brief, `.venv-backbone`,
  `CUDA_VISIBLE_DEVICES=`): **77 passed, 0 skipped**, 21 s.
- **CPU dry-run** (from this worktree, report in the scratchpad): passed in 2.2 s with
  `cuda_initialized=false`.
  - Config `e21536f4e8fc146616bdbfca576cc3d34e99b509201984653b53c72cfe4abf80`.
  - Plan `92811ad160becd761c3ef90c34ab11f8c1a0835fb43026843afbc34b2a0cd2b1`.
  - Report sha256 `2afae208…2b42`.
  - Population: fit 48173 eligible, 3 maturation-only exclusions and 0 future-dependent;
    update valid cells 1532; dev 2205 eligible; slice valid cells 744.
- **Dry-run with `--with-double`:** passed in 12.7 s with all 3 arms completed. (b)
  initialization equals (c), and the (d) shared trainables equal (c). Each arm had 1532 valid
  cells.
- **Adversarial CPU checks:** 28/28 passed, with `qa_preflight_adversarial.py` (sha256 `9f3df1a3…0bf4`).
  - Plan tamper detection.
  - Registry and ID forgery.
  - Duplicate origins.
  - Holdout rejection.
  - Admission edge cases.
  - Altered or symlinked reference and full-verify receipt.
  - Refusal to overwrite a checkpoint.
- **Code trace:** every failure path in `run()` and `run_arms()` sets `promoted=False` and
  records `terminal_failure_no_retry`.

Scratchpad evidence:
`/tmp/claude-1000/-home-linde-Desktop-crypto-predictor/7fb51195-ef91-41d0-9f45-25f60874ebc5/scratchpad/`
(`preflight_tests.log`, `qa-dryrun-plain.json`, `qa-dryrun-double.json`, `qa_preflight_adversarial.log`).
