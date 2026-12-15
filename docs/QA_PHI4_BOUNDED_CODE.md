# Fixed Litecoin Phi-4 entrypoint independent QA

Outcome: **PASS**, final revision reviewed 2026-10-13. Initial blocking process-cleanup finding was corrected and independently rechecked before this PASS. This is code/entrypoint approval only; training artifacts remain independently unreviewed.

QA task: `ltc-phi4-bounded-code-review`; producer task: `ltc-phi4-bounded-entrypoint`. Reviewer `/root/phi4_bounded_qa` is distinct from producer `/root/phi4_bounded_systems`. Actual and requested reviewer identity: STANDARD `gpt-6.1-sol`, medium effort, independently recorded in root `runs/phi4-bounded/code-review.identity.json`, runtime session `01a13768-c9a7-7043-a807-e165ad9df634`. Actual producer identity is recorded separately in `implementation.identity.json`. Current user's NEW exact fixed-entrypoint developer-admission/code/results exception applies, `runs/phi4-bounded/review-exception.json`; global floors remain unchanged. No advanced identity claimed.

Final SHA256 scope:

| File | SHA256 |
| --- | --- |
| `crypto_predictor/phi4_bounded.py` | `54267d657d186e80354853f14e2c1bd691baae2af9b31cd2087c2c310b9fdaed` |
| `tests/test_phi4_bounded.py` | `d85adccd6144c7876c06ad929ebb068fd6701eec31eee274b447850dcd3554db` |
| Root ignored `runs/phi4-bounded/approved_training_once.py` | `f7b2da0d22c1d1d3e7d4bbd52feb5645a3cbfdeb86fd750ffe6682b3d24ca244` |

All reviewer commands ran in `/home/linde/Desktop/crypto-predictor/.worktrees/router-qa`; root bridge/evidence were read by absolute path. Exclusive changed output is this report. No GPU, broad suite, implementation edits, paid calls, additional agents, or shared status edits.

## Acceptance findings

- Fixed Plan is seed7, microbatch2, effective256, 52 updates, fit13119 once, full development at13/26/39/52, checkpoints every completed update. The 63-row last window uses32 microsteps. The reviewed engine computes the denominator from actual valid cells and weights each microbatch's valid-cell mean by its contribution. Independent final63-row gradient comparison with155 valid cells matched full-batch gradients (maximum absolute difference `7.450580596923828e-08`).
- Selection is exclusively completed full-development point loss. `selected_checkpoint` rejects unselected, nonfinite, missing development-event, and wrong-identity payloads. Calibration/validation cannot select a checkpoint. Timeout remains incomplete even if selected-checkpoint evaluation succeeds. An independent injected third-update timeout retained committed latest update2 and the bitwise unchanged selected best update1.
- The3300-second worker watchdog starts before heavy Torch/engine imports and remains armed until durable final evidence. The fixed host bridge includes launcher startup/imports in its external budget. The2100-second train/development deadline includes optional shadow work and checkpoints; work deadline reserves60 seconds for finalization. Prediction checks every microbatch, including separate Q4 calibration then H1 validation and serialization parity. No holdout scoring path exists.
- Scoring restores only a completed dev-selected state. Q4 calibration factors must be finite/positive before the matched4176 H1 validation origins are evaluated; complete records are required before evaluation is reported completed. Partial evaluation cannot make an incomplete training pass successful. Fit8 serialization probes do not consume holdout data.
- Optional first-checkpoint shadow runs the same next sampler window twice using continuous and checkpoint-restored custom parameters, Adam, Python/NumPy/Torch/CUDA RNG. It compares model/optimizer/RNG, records tolerance1e-6 and separately counts2 shadow updates/examples/microsteps; `finally` restores original live custom/Adam/RNG/module modes and clears gradients. CPU snapshots exclude the frozen backbone. Published sampler/checkpoint counters remain unchanged. CPU tests verify restoration on success and injected failure; actual CUDA equivalence remains untested until the authorized run records it.
- `_source_gate` independently passed against the existing reviewed profile, checking seven reviewed source files and intact frozen fingerprints. Old data-approval configuration, cache provenance, eligible partition counts, small-prediction hash/data version, matched baseline validation timestamps, canonical launcher lock, and current conservative micro2 headroom checks remain enforced before training. Frozen fingerprints and memory evidence are recorded; incomplete frozen-integrity verification is explicitly marked unverified.

## Blocking finding and correction

Original bridge hash `e24f12a6554ad54172bf47fe82d10af53263b3def6b6b7ef4a4b9e864af42072` waited only2 seconds after SIGTERM before SIGKILLing the launcher. Existing `run_locked_command` starts its child in a separate session and allows5 seconds before its final group SIGKILL. A CPU-only child ignoring SIGTERM survived the bridge's early launcher SIGKILL (launcher exit-9): a real orphan path. Original finding is also preserved in root `runs/phi4-bounded/code-review-initial-finding.json`.

The overseer changed only the ignored bridge: wait3290 seconds, then SIGTERM and grace7 seconds. Existing launcher cleanup remains unchanged. Affected independent CPU reproduction used the actual `run_locked_command`, resistant child, launcher separate session, and AST-extracted final bridge timeouts. Child was absent after cleanup; launcher exit143; cleanup5.024 seconds. `3290+7=3297`, leaving3 seconds within the3300 external budget for receipt persistence. This removes the demonstrated premature-launcher-kill race. As with other host deadlines, pathological uninterruptible kernel tasks cannot be proven killable by this CPU test.

One intermediate harness assertion failed because the first corrected-check harness did not propagate `run_locked_command`'s return code with `sys.exit`; it expected143 while its harness returned0. The corrected harness propagates the return code and passed; this was a test-harness issue, not an additional implementation finding.

## Commands and results

Exact full inline command bodies and outputs are preserved in the reviewer's runtime transcript identified by `code-review.identity.json`. No ambiguous producer-only test claim is used below.

1. `sha256sum crypto_predictor/phi4_bounded.py tests/test_phi4_bounded.py` plus root absolute bridge hash: final hashes above. Relevant files were reread after the bridge correction; source/test hashes unchanged.
2. `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /home/linde/Desktop/crypto-predictor/.venv/bin/python -m pytest -q tests/test_phi4_bounded.py`: exit0, **13 passed in2.41s**. Includes shadow restoration/failure, partial valid targets, per-chunk deadline, selected gate, calibration order/no holdout,3300 watchdog, fixed CLI, wrapper load clock/incomplete status/committed evidence. Producer13-check log is separately reused at root `runs/phi4-bounded/implementation-tests.log`. Initial attempt with `.venv-backbone/bin/python` exited1 because that environment lacks pytest; no dependencies installed.
3. `.venv/bin/python` inline independent CPU gradient/checkpoint check (actual command sets OMP/OPENBLAS threads1): deterministic Tiny forward;63 rows, varying missing valid cells;32 `_micro` calls compared with one `mean_variance_loss(...).backward()`. Exit0,155 cells, gradient max absolute7.450580596923828e-08. Same command injected `BudgetExpired` on microstep3 after two completed development events; exit0, latest2/best1 preserved, best hash unchanged.
4. `.venv/bin/python` inline `_source_gate(Path('/home/linde/Desktop/crypto-predictor'))`: exit0; verified `learned_train.py`, `ltc_mean_variance.py`, `ltc_pilot.py`, `mean_variance.py`, `phi4_model.py`, `phi4_schedule.py`, `real_features.py` against reviewed profile evidence.
5. `python3` inline CPU process-tree check: initial2-second bridge policy reproduced surviving child, exit0 with explicit reproduction output. Final bridge AST yielded `[3290,7]`; corrected test exited0, resistant child absent, launcher143, cleanup5.024 seconds. Temporary scripts/processes were cleaned; no GPU job was created.

Prior loss/data/engine/profiling QA remains reused for unchanged components, including `docs/QA_PHI4_SCHEDULE.md`. Relevant edits after these hashes require renewed affected review. No predictive performance, CUDA resume equivalence, successful training result, or experiment promotion is established by this PASS.
