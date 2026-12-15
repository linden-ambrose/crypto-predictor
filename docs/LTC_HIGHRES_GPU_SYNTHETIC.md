# Exact high-resolution synthetic GPU probe

Outcome: **completed, systems feasibility only**. Independent artifact review remains required before promotion. No market-data fitting, holdout scoring or predictive-performance claim.

The systems worker launched the approved fixed bridge once, after current formal prerequisite approvals and scoped STANDARD host admission. Canonical main `scripts/gpu_job.py --nonblocking` held `/home/linde/Desktop/crypto-predictor/.gpu.lock`; launcher PID 1863250 / start_ticks 26727299, started 2026-10-14T18:12:43.769263+00:00. Route source GLiDE; bridge exit0. No retry, offload, input reduction, precision alteration or real-mode launch.

Command from main repository:

```text
/home/linde/Desktop/crypto-predictor/.venv-backbone/bin/python /home/linde/Desktop/crypto-predictor/runs/ltc-highres/approved_probe_once.py --mode synthetic
```

Actual official microsoft/phi-4 revision `2db69c1c3e91a05d2c64a3185acfbaf36f744e25` was verified with complete current SHA256 checks, loaded as bare Phi3Model with 160 verified NF4/double-quantized BF16 CUDA modules. Full 100,629,504-parameter encoder retained FP32, input [1,880,10] / flattened 17600; one history token plus learned LTC query, mu/rho [1,3], existing detached variance loss and floor 1e-4. Synthetic unit target scales are diagnostic, not real preprocessing. Complete model/layout/initialization/environment/source metadata and checkpoint configuration are in the manifest.

Four complete Adam steps and one resumed fifth step passed. All recorded custom-parameter gradients were finite and nonzero, including encoder, mean and variance groups; sampled 1024-element parameter-prefix update norms were positive. Full frozen parameter fingerprint matched before/after: `dce0a6bae79aecec4085dd026f8a2599022e427b6f2fd5ce811f9f60dd04ecde`. This proves measured gradient/optimizer feasibility, not forecast skill or full-fit stability.

| Measurement | Actual result |
| --- | --- |
| Backbone load | 85.529s |
| Recorded post-load elapsed | 36.137s, budget 300s |
| First complete step incl checks | 1.218s |
| Mean subsequent step incl checks | 0.218s |
| Four-step examples/sec incl input IO | 2.135 |
| Adam state bytes | 805,363,824 |
| All custom FP32 weights / gradients bytes | 402,681,880 / 402,681,880 |
| Training peak allocated / reserved | 10,429,562,368 / 10,737,418,240bytes |
| Sampled whole-device peak use | 11,439,964,160bytes (10910MiB) |
| Physical samples / sample errors | 872 / 0 |
| Host peak RSS | 5,847,116KiB |
| Checkpoint size / roundtrip+resume+hash time | 1,208,073,773bytes / 4.018s |
| Checkpoint prediction max error | 0.0, atol 1e-4 |
| Restored Adam step counter | 4→5 |

The post-load watchdog covered compute, checkpoint/resume, frozen verification and finalization; there is no timeout receipt. Existing CPU watchdog/launcher tests and actual host SIGTERM drill were prerequisite evidence, not simulated GPU measurements. Microbatch2 was rejected: projected available headroom 898,957,312 bytes below 1,610,612,736 bytes required. The next bounded task may only use microbatch1 unless separately reviewed evidence changes admission.

Checkpoint excludes frozen backbone intentionally and persists all custom state, Adam/RNG, synthetic scales, full layout and source metadata. Checkpoint SHA256 `493f9425d657fc872f0297e64adba5b7ebfed2ecc1692faaab74fc8d48639c4b`. Manifest SHA256 `2563216f13fe35a2953c1790ab385a6f961b2bc410ee8beecee1536a83a383b1`. Retained artifacts `.worktrees/systems/runs/ltc-highres/probe-synthetic/manifest.json`, `custom-checkpoint.pt`, `progress.json`; main launch log `runs/ltc-highres/gpu-synthetic.log`, route `gpu-synthetic.route.json` and launcher receipt `live-launcher.json`. Data and run artifacts remain outside Git.

No real input or full fit was launched. Next bounded milestone: independent substantive artifact handoff, then approved <=300s microbatch1 real-fit-input throughput probe with verified feature-store provenance and fit-only target scales. Overseer owns shared status and promotion.
