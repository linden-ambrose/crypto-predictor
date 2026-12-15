# Litecoin full-data run under 11100 MiB: incomplete telemetry failure

Outcome: **incomplete; no committed optimizer update or forecast results**. Recorded 2026-10-14T23:53:27.238022+00:00. The approved fixed bridge completed with exit 125 after the independent runtime watchdog rejected stale whole-device telemetry during the first 256-origin accumulated update. No automatic retry, extension, source change, dimension/precision change or alternate fit was performed.

This failure is **stale telemetry**, not evidence of CUDA OOM or an observed 11100 MiB exceedance. The final hard-exit receipt does not retain the actual sample age, device peak, per-microstep progress, CPU transfer timings or the underlying reason sampling became stale. Those observations are unknown, not zero; they cannot be reconstructed from the saved failure artifacts. The existing successful short probes did not measure this accumulation/CPU-transfer execution path.

## Admission and execution

Fresh supported host queries both exited 0. GPU response was `NVIDIA GeForce RTX 5070, 12227, 236, 11531` MiB (total/reportedused/actualfree); no compute-process rows. Actual free 11531 MiB exceeded the separate preload minimum 11100 MiB. Conservative starting occupancy total−actualfree was 696 MiB, distinct from vendor reported used 236 MiB. The maximum permitted conservative device occupancy remained 11100 MiB including reserved usage; the separate first-update free floor 512 MiB remained unchanged.

The fixed bridge validated current formal memory-adapter/target/runner/source receipts before standing authorized liveGLiDE task admission. Effective execution route `standard`, systems, sequential, model `gpt-6.1-sol`, reasoning `medium`; runtime actualcapabilitystandard, permissionsunchanged. Task `ltc-highres-memory11100-training`. Root retains signed task/identity/approval evidence; the direct assignment boundary record is separate from actual routed GPU-task admission.

Exact launch command:

```text
/home/linde/Desktop/crypto-predictor/.venv-backbone/bin/python /home/linde/Desktop/crypto-predictor/runs/ltc-highres/memory11100/approved_training_once.py
```

Canonical main `scripts/gpu_job.py --nonblocking` held `/home/linde/Desktop/crypto-predictor/.gpu.lock`. Launcher PID 16295, start_ticks `180502`, started `2026-10-14T23:47:54.808659+00:00`. The tool session returned exit 125 and bridge printed exit 125/evidence path; canonical launcher process-group cleanup follows child exit. A final approved read-only compute-process query exited 0 with no rows, confirming no listed GPU compute process remained. No process was manually preempted.

## Preserved actual progress and failure

All six official Phi-4 shards loaded in approximately 75s per the launch log. Durable progress reached:

```json
{
  "phase": "accumulation",
  "durable_updates": 0,
  "candidate_update": 1,
  "origins": 256,
  "elapsed_seconds": 163.18502440299994
}
```

Final watchdog receipt:

```json
{
  "status": "incomplete_memory_cap",
  "error_type": "MemoryLimit",
  "error": "stale whole-device telemetry",
  "progress": {
    "phase": "accumulation",
    "durable_updates": 0,
    "candidate_update": 1,
    "origins": 256
  },
  "full_comparison_complete": false,
  "exit_code": 125
}
```

Only `manifest.json`, `memory-cap.json`, `progress.json` were present in the run directory at producer handoff. There is no `latest.pt`, `best.pt`, calibration file or validation prediction file. First optimizer update completion, CPU Adam moments, full-pass sampler completion, development events, selected-checkpoint replay and final frozen fingerprint parity were not observed durably. Calibration, validation and H2 scoring did not run. No partial fit is presented as the approved full-data comparison.

The intended unchanged schedule was seed7, microbatch1/effective256, all 13116 trainable fit rows/52 updates, point-only complete development at 13/26/39/52, checkpoint each complete update, 6300s training-development and 8400s overall including cleanup. Backend was approved FP32 per-microstep CPU gradient accumulation/nativeCPUAdam, coupled decay .0001 / lr .001 / foreach False, same GPU model parameter identities and frozen official NF4/BF16 Phi-4. CPU numerical parity and reviewed shutdown tests remain implementation evidence; this run adds no claim of sustained GPU memory/transfer feasibility.

## Evidence and next bounded decision

Main log `runs/ltc-highres/memory11100/training-job.log`; route `training.route.json`; shared launcher receipt `runs/ltc-highres/live-launcher.json`; run directory `.worktrees/systems/runs/ltc-highres-memory11100/training`.

Memory receipt SHA256 `def6c2ba1140a8af395fcec7e344fa577cf54df8879ad6a51f79f2c3d6b9ddac`; final manifest SHA256 `def6c2ba1140a8af395fcec7e344fa577cf54df8879ad6a51f79f2c3d6b9ddac`. Reviewed adapter source `highres_memory.py` SHA256 `d974c096b0bd1edd848eadb1a58bb142b3f3ea5738e1e75c906f2769e2403c68`; runner SHA256 `74a60f9cb5a3696184e80ff5845d9a8ae8ae2fe62e720216da48678912c71b9a`. Prior numerical check log `runs/ltc-highres/memory11100/implementation/tests.log`; affected terminal review check log `runs/ltc-highres/memory11100/terminal-correction/tests.log` within the systems worktree.

Next bounded decision belongs to the overseer: preserve this failure and inspect the sampling/scheduling failure with a separately admitted scope before any correction, re-review or newly authorized launch. Do not weaken the 11100 MiB accounting, infer cap exceedance from this receipt, retry automatically or change the approved data/seed/schedule. Independent postrun review remains separate from this producer report.
