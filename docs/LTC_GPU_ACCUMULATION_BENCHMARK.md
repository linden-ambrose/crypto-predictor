# Real Phi4 native gradient accumulation benchmark

The single approved scratch benchmark completed with exit code 0 and harness
status **PASS**. Native `.grad` accumulation completed the full 256-origin update
in **56.9594s**, versus **198.6083s** for CPU accumulation: **3.48684x throughput**
in this ordered pair, or **248.684% more origins/second** and **71.321% less update
wall time**. It exceeds the predeclared `>=1.05x` throughput gate. Numerical and
memory checks passed. Independent results QA is still required before integration;
production has not been promoted and no production training continued.

## Scope and admission

The systems worker ran exactly one approved bridge invocation from the main
project directory:

```sh
/home/linde/Desktop/crypto-predictor/.venv-backbone/bin/python /home/linde/Desktop/crypto-predictor/runs/ltc-highres/gpu-accumulation/approved_benchmark_once.py
```

The reviewed bridge SHA256 was
`b2f97dd264a91180ac715d079f1ad6d24a339778b98f63be7c2f4a7e540d0d1b`.
It admitted task `ltc-highres-gpu-accumulation-benchmark` through live GLiDE,
retained current guards and effective standard execution, recorded actual
invocation, then invoked the canonical launcher holding
`/home/linde/Desktop/crypto-predictor/.gpu.lock`. No alternative command, retry,
download, weight repair, development evaluation, holdout scoring or long fit ran.
The launcher record spans `2026-10-15T22:38:59.163774+00:00` through
`2026-10-15T22:46:43.159290+00:00` and records exit 0. Process execution completed;
no inference about worker availability or agent quota is needed for this result.

Requested and observed identity were both `gpt-6.1-sol` with `medium` reasoning,
agent `/root/gpu_accumulation_impl`, runtime client `0.163.0`. The genuine runtime
evidence path is
`/home/linde/.codex/sessions/2026/10/15/rollout-2026-10-15T18-17-53-01a141a4-adea-78c1-9635-ba081f668c9f.jsonl`.
Main-project `runs/ltc-highres/gpu-accumulation/benchmark.identity.json` contains
the registered observation. Provider usage was inconsistent and cost unverified;
this report makes no token/cost-savings claim.

## Fixed comparison

Both arms used the actual pinned official `microsoft/phi-4` revision
`2db69c1c3e91a05d2c64a3185acfbaf36f744e25`. All six current weight hashes passed
full official-manifest verification, including shard 1. The loaded model had
exactly 160 observed NF4/double-quant modules with BF16 computation. The GPU was
an RTX 5070 with 12227 MiB total device memory. Environment: PyTorch
`2.7.1+cu128`, CUDA 12.8, bitsandbytes 0.50.2, transformers 4.51.3, accelerate 1.6.0.

The immutable source was committed latest CP27, with SHA256
`44000843118204ce0ce798d5992e9bb788a5df0c7dcab38630ae63548d0dd6d6`.
Each arm independently restored this checkpoint's custom weights, native CPU
AdamW moments, RNG and saved sampler state. The original twelve source hashes,
schedule/data/scaler/alignment/model identity and complete progress history passed
strict validation. Candidate transport changed only through the explicit tested
scratch migration. Each arm ran exactly **one update**, microbatch 1,
effective batch 256, from sampler offset 6912 with 765 valid target cells. The fixed
permutation SHA256 was
`154d0a46ddd867197cfdcec023e344fca0a1d7ebaa2c4773e2a0bc5f83499efb`;
the complete 256-origin window is recorded in the artifact.

FP32 custom parameters, actual-valid-cell loss weighting, masks, model, data,
frozen backbone and CPU shadow AdamW were unchanged. Encoder/mean learning rates
were `3e-4`, variance `1e-4`; decay `1e-4`, betas `(0.9,0.999)`, epsilon `1e-8`,
`foreach=False`, no scheduler or clipping. The baseline used CPU gradient
accumulation. The candidate accumulated directly into native model `.grad`,
transferred once per effective update, and deferred reporting scalars to the
update boundary. Immediate microstep loss/gradient nonfinite checks and telemetry
guards remained active. Both arms had identical CUDA timing instrumentation.

| Measured quantity | CPU accumulation | Native `.grad` accumulation |
|---|---:|---:|
| Complete 256-origin update wall, seconds | 198.608259 | 56.959373 |
| Origins/second | 1.288970 | 4.494432 |
| Forward CUDA event intervals, seconds | 16.126065 | 15.155183 |
| Backward CUDA event intervals, seconds | 33.472438 | 33.149694 |
| Blocking gradient-transfer host timer, seconds | 59.330257 | 0.200154 |
| CPU gradient additions host timer, seconds | 16.147490 | 0.000000 |
| CPU AdamW host timer, seconds | 1.004049 | 0.886540 |
| Updated-weight transfer/synchronization host timer, seconds | 0.041099 | 0.039737 |
| Scratch restore plus transport transition, seconds | 1.456248 | 2.357759 |
| Scratch checkpoint write, seconds | 4.398393 | 4.187082 |
| Update plus restore/transition plus checkpoint, seconds | 204.462900 | 63.504214 |

The update wall includes accumulation, metric reduction, full gradient evidence,
CPU gradient snapshots, optimizer work, weight synchronization and finite/frozen
gradient checks. Restore/transition and checkpoint writes are separate above;
all were included in the post-load budget. The one-time scratch CP27 copy/hash
took 5.915298s. Checkpoint reloads, cross-arm numerical comparison, full backbone
fingerprints and terminal telemetry are also included in the complete post-load
wall below, although they do not have separate timers in this harness.

Host phase timers and CUDA event intervals overlap and **must not be added**.
Blocking GPU-to-CPU transfer timers can include queued GPU work and its
synchronization; CUDA event intervals can include host idle gaps within each
operation. The old 38.81% transfer-plus-addition share is therefore not a pure
PCIe estimate or a removable-time prediction. This benchmark establishes the
observed end-to-end difference for the combined transport/reporting candidate;
it does not separately attribute every saved second to either change.

## Correctness and resource evidence

All accumulated gradient tensors, all custom parameter tensors and all native
AdamW state tensors passed the declared `rtol=2e-5`, `atol=2e-7` cross-arm
comparison. This is a tolerance check, not a claim of exact CUDA equality.
Full gradient comparison occurred in memory during the session; the durable
artifact retains per-parameter gradient norms and the successful comparison
receipt, rather than serializing every accumulated gradient tensor. Both custom
weight and optimizer-state snapshots remain in the scratch checkpoint files for
independent CPU comparison.
Baseline/candidate total-loss reports were respectively
`0.9011225478735827` and `0.9011225975507386`; point and uncertainty reports also
passed the same tolerances. The small reporting difference is consistent with
the documented detached FP32 weighted-metric reduction. Sigma mean/minimum/
maximum and floor count matched; both arms had zero floor-saturated cells.
The full frozen-backbone fingerprints matched exactly before and after both
arms:

```text
dce0a6bae79aecec4085dd026f8a2599022e427b6f2fd5ce811f9f60dd04ecde
```

| Memory evidence, MiB | CPU accumulation | Native `.grad` accumulation |
|---|---:|---:|
| Sampled conservative whole-device peak: total minus actual free | 9826.000 | 10163.000 |
| Peak PyTorch allocated | 8489.334 | 8864.972 |
| Peak PyTorch reserved | 8840.000 | 9192.000 |
| Allocated at arm snapshot | 8105.172 | 8489.201 |
| Reserved at arm snapshot | 8840.000 | 9192.000 |
| Host process RSS high-water observed at arm boundary | 6885.758 | 6885.758 |

Host RSS is the process's cumulative high-water observation at each boundary,
not a separate per-arm allocation peak. Both arms kept 402681880 bytes of CPU
master weights, 402681880 bytes of CPU gradient storage and 805363824 bytes of CPU
AdamW state. The candidate additionally held 402681880 bytes in native model
gradients; baseline model gradients were cleared between microsteps. No second
GPU gradient accumulator was introduced.

The 11100 MiB conservative whole-device cap passed; the candidate sampled peak
had 937 MiB margin to that cap and 2064 MiB actual device-free headroom relative to
the 12227 MiB total. The sampler recorded 2997 successful samples, no errors and a
maximum acquisition duration of 0.229624s within its 2s query bound. Final fresh
telemetry passed after GPU completion; its acquisition began after the terminal
GPU boundary and the final observed receipt age was about 0.031s. Sampling can
miss short spikes; the allocator cap bounds this process only. These limitations
remain part of the result.

Official model loading took 90.159925s and was reported separately from the
post-load budget. All post-load work finished in **307.340603s**, within the
600s cap. Total harness time was 453.081913s, within its 1200s process cap. The
bridge's outer process timeout was also 1200s. No deadline, OOM, telemetry,
nonfinite, missing-gradient or frozen-state failure occurred.

The original production deadline record was preserved unchanged:
`started=5714.359460475`, `train_end=11827.301332973`,
`overall_end=13764.359460475`. This scratch comparison granted no production
training budget. Production has 0 authorized training time; the historical 1941s
unused expired accounting is unchanged. No production sampler advanced.
Post-run SHA256 checks confirmed original latest CP27 and selected best CP26
unchanged; best CP26 remains
`bf327b39b53d306b28267cebb22d78991e51f7fc07b13f4df3cb1434ab6bd3b6`.

Scratch `baseline-scratch.pt` and `native_grad-scratch.pt` are **NONRESUMABLE
comparison artifacts**. They contain post-comparison custom weights but retain
the historical CP27 sampler/progress labels and an explicit benchmark identity;
they must never become latest/best production checkpoints or resume inputs.
`original-cp27.pt` is the verified scratch copy used for both restores.

## Artifacts and next gate

The result is in the systems worktree under
`runs/ltc-highres-gpu-accumulation/benchmark/benchmark.json`, SHA256
`2664d560e6ca5300e6cf4db5d0fafb6409fc06a5ff7f59333cff07ea3009acc3`.
That artifact includes the complete window, original sources, reviewed code
hashes, per-parameter gradient evidence, both arm records, frozen fingerprints,
all raw telemetry and the terminal receipt. Main-project
`runs/ltc-highres/gpu-accumulation/` holds `benchmark-job.log`,
`benchmark-execution.json`, `benchmark.route.json`, `benchmark.identity.json`,
the predeclared `benchmark-acceptance.json` and code QA receipt.

All five independently reviewed implementation/test/design hashes remained
unchanged after execution. Existing scoped CPU evidence remains **84 passed in
9.10s**; it was reused without rerunning tests for this report-only assignment.
The new verification was the single real GPU session and post-run artifact/
source/checkpoint integrity checks. Independent result review is linked as task
`ltc-highres-gpu-accumulation-benchmark-qa` in `benchmark-qa.task.json`, with report
`docs/QA_LTC_GPU_ACCUMULATION_BENCHMARK.md` reserved for that reviewer.

This is one ordered baseline/candidate pair. Cache/order effects, timing noise
and repeatability are not estimated; there is no statistical-significance or
predictive-performance claim. The measured pair passes the practical 5% gate,
subject to independent results QA and overseer integration. Production remains
on its original runner pending that gate.
