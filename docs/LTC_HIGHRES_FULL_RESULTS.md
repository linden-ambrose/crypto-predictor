# Full-data Litecoin history-token run: prelaunch resource blocker

Status: **not launched**. Fresh host GPU admission failed before the fixed training bridge, live training-task route or GPU workload was invoked. There are no full-run predictions or performance results.

Recorded 2026-10-14T23:06:23.121521+00:00. Current targets and runner formal approvals/source receipts were reported valid by the overseer; their existing evidence is reused. No executable source, schedule, precision, optimizer, dimensions or permission policy was changed.

Fresh approved host preflight commands:

```text
nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free --format=csv,noheader,nounits
nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader,nounits
```

Both exited 0. GPU memory response: `NVIDIA GeForce RTX 5070, 12227, 608, 11159` MiB. The compute-process query returned no rows. Actual reported free memory **11,159 MiB** is **142 MiB below** the approved **11,301 MiB** starting requirement. Vendor total minus used is not used as free-memory admission because reserved memory makes those fields nonadditive.

An earlier host memory check reported 11,313 MiB free before the compute-query approval wait. That reading was refreshed after continuation and was not used to launch. A first sandbox compute query could not communicate with the driver; the mandated host escalation succeeded after approval. This was a read-only driver visibility/approval boundary, not a failed GPU experiment or account/model failure.

No training bridge, launcher, GPU optimizer update, checkpoint, calibration, validation, QA prediction replay or holdout scoring was started. No process was stopped or preempted. No automatic retry occurred; saved prior probes and code/data QA remain evidence only.

Next bounded action: overseer/user may resolve the external free-memory condition, then explicitly continue this same approved assignment with a fresh host check. Keep the exact seed7/microbatch1/effective256/all13,116 fit/52-update schedule and 6300/8400-second budgets unchanged. No new routing/provider call occurred in this blocked launch attempt. Actual GPU feasibility of the accumulated nonzero-decay first update remains unmeasured.
