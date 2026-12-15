# Litecoin memory11100 full-run attempts: no completed fit

Outcome: **second and final admitted attempt failed during weight preflight**. Bridge exit 1; runner manifest status `incomplete`, `full_comparison_complete=false`. No third launch, source/weight edits, rehash investigation or budget extension was performed. This report supersedes the current-results handoff only; the unchanged first-attempt report remains archived at main `docs/LTC_HIGHRES_MEMORY11100_ATTEMPT1.md` and its original runtime artifacts remain intact.

## Attempt 2: exact blocker

```text
ValueError: Phi4 weights fingerprint mismatch: model-00006-of-00006.safetensors
```

The existing reviewed verifier rejected the sixth official weight shard during full current SHA256/size/official-LFS checking. The saved exception identifies the shard but does not distinguish which individual comparison failed or retain its newly computed digest. No claim of diagnosed disk corruption or cause follows. Official model loading and all training/calibration/validation operations were never reached.

Runner preflight elapsed **58.776588s**; host bridge elapsed **61.68865s** (overseer-observed). Only `manifest.json` exists in the retry run directory; no latest/best checkpoint, predictions or optimizer-update evidence was committed. Independent final telemetry validation passed, with the original integrity error preserved. Sampled conservative whole-device peak was **716MiB**, **preload/background telemetry only**, not measured training memory or evidence of accumulated-update feasibility.

The terminal sample query lasted 0.031150s. Request/receive timestamps and acquisition uncertainty are retained in the manifest. There is no retry memory-cap or hard-deadline receipt; this failure was not stale telemetry, CUDA OOM or an observed 11100 MiB cap exceedance.

## Admission, identity and cleanup

Fresh approved host memory query returned RTX 5070 total 12227 MiB / reported used 253 MiB / actual free 11514 MiB; compute-process query returned no rows. Preload minimum 11100 MiB passed. Maximum conservative total-minus-actual-free usage 11100 MiB and separate 512 MiB safety floor remained unchanged.

Exact admitted command:

```text
/home/linde/Desktop/crypto-predictor/.venv-backbone/bin/python /home/linde/Desktop/crypto-predictor/runs/ltc-highres/memory11100/approved_training_retry_once.py
```

Live GLiDE consumed the existing failed GPU task `ltc-highres-memory11100-training` with `retry_new_evidence`, standard systems sequential execution, requested `gpt-6.1-sol`/medium and observed capabilitystandard, unchanged permissions. Root retains formal approvals, signed route/invocation/runtime evidence and preserved failure1/max2 history. No new scope or failure reset occurred.

Shared-lock canonical launcher PID 36887 / start_ticks `330422`, started `2026-10-15T00:12:54.013832+00:00`, returned exit 1 through the fixed bridge. A final approved host compute-process query exited 0 with no rows, confirming no listed GPU compute process remained. No process was manually preempted.

The retry limits were **6022s training/development** and **8122s overall /8112s child hard stop plus10s cleanup reserve**. The overseer conservatively debited ceil(277.174526)=278s from both originally approved limits. Full seed7/microbatch1/effective256/all 13116 fit/52-update schedule, point-only development 13/26/39/52, no H2 scoring and no tuning remained fixed. There was no attempt to consume a fresh 6300/8400s budget.

## Preserved attempt1

Attempt 1 exited 125 after 277.174526s with stale whole-device telemetry during candidate update 1, durable updates 0 and no checkpoints/forecasts. Actual query latency and the underlying production sampling cause were not retained and remain unknown. The reviewed correction demonstrated a deterministic request-time/receipt-age contract mismatch in CPU fixtures; it did not establish that as the actual production cause. Attempt 2 never reached the phase needed to test sustained corrected telemetry during training.

## Evidence and next decision

Retry run `.worktrees/systems/runs/ltc-highres-memory11100/training-retry/manifest.json`; main `runs/ltc-highres/memory11100/retry/training-job.log`, `training.route.json`, execution/runtime records and budget/source receipts; shared `runs/ltc-highres/live-launcher.json`. Manifest SHA256 `e29518e6e906062913e4b787bf1cf5433bbffdcb4c05059da5ade6b3ace42eba`. Prior failed run `.worktrees/systems/runs/ltc-highres-memory11100/training` remains untouched.

There are **no full-fit metrics, selected checkpoint or forecasting results** to review or promote. The allowed two-attempt execution boundary is exhausted. Overseer owns failure registration and any separately admitted integrity investigation/future user decision; this worker performed no additional investigation and no third launch.
