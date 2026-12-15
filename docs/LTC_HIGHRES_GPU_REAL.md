# Exact high-resolution real-fit-input GPU throughput probe

Outcome: **completed, bounded systems feasibility and throughput only**. Independent substantive artifact review remains required before promotion. No calibration, development/validation scoring, final-holdout labels/scoring, long fit or predictive-performance claim.

The systems worker launched the reviewed fixed bridge once after the successful synthetic handoff. Source/precision/representation stayed unchanged; no offload, input reduction or retry. Live GLiDE supplied the route, scoped STANDARD host admission and current prerequisite checks preceded execution. Main canonical `scripts/gpu_job.py --nonblocking` held `/home/linde/Desktop/crypto-predictor/.gpu.lock`. Launcher PID 1870075 / start_ticks 26760774, started 2026-10-14T18:18:18.518892+00:00; bridge exit 0.

Command from main repository:

```text
/home/linde/Desktop/crypto-predictor/.venv-backbone/bin/python /home/linde/Desktop/crypto-predictor/runs/ltc-highres/approved_probe_once.py --mode real
```

The official microsoft/phi-4 revision `2db69c1c3e91a05d2c64a3185acfbaf36f744e25` received current full SHA256 verification, bare frozen hidden-state loading, 160 verified CUDA NF4/double-quantized BF16 modules, no vocabulary projection or KV cache. The exact 100,629,504-parameter FP32 encoder consumed [1,880,10] standardized values plus missing flags / flattened 17600, followed by one history token and learned LTC query. Existing mean/variance head and detached variance objective/floor 1e-4 were preserved; gradients flowed through the frozen backbone to the encoder.

The verified main feature store `/home/linde/Desktop/crypto-predictor/data/ltc-history-60d-v1` remained read-only. The probe drew its twelve input batches only from fit partition indices, then resumed once using the final same fit batch. It is not a full fit or representative chronology sweep. Target scales were computed once from eligible fit labels only: `[0.012423992902684968, 0.033891448672334255, 0.08536166727994092]`, label counts `[13110, 13086, 12942]`, eligible fit origins 13119. RMS floor 1e-4; normalized initial population variances `[0.9999972908404373, 0.999987646596065, 0.9999934619864295]`. Full persisted means/stds [880,10], missingness convention, exact layout/splits and source/data payload hashes are in the checkpoint/manifest.

Data version `b5d878af98fd44049d3b96d1c584000e5bf2b383e2f8b0c803712533e3db4a72`; grid data hash `8da23dd011359d2aca4d1ceb58b18d8987fb7d8249b3aa0990af834654658918`; preprocessing hash `ba768a8dd60f8562e8bba3ce6e70b5513e8ed08d56f8008fc44af99b6e94ed4f`; layout hash `e62f4c9fe06977b8818bf40c8d43c688167979ac5246ed74f1226038e5276636`. Fit boundaries are Unix UTC 1672531200 through 1719792000 exclusive with labels maturing strictly before the end. Source publication latency remains assumed close+60 seconds, not measured. Feature cache holdout metadata describes availability only and contains no valid holdout labels. No holdout input batch was used.

All thirteen complete steps passed finite nonzero recorded custom gradients and positive sampled parameter-prefix updates, including encoder, mean and variance groups. Prefix samples contain up to 1024 elements per parameter and do not assert a full-tensor update norm. Full frozen parameter fingerprint matched before/after: `dce0a6bae79aecec4085dd026f8a2599022e427b6f2fd5ce811f9f60dd04ecde`.

| Measurement | Actual result |
| --- | --- |
| Official backbone load | 79.785s |
| Recorded post-load elapsed | 36.791s; hard budget 300s |
| Complete first step incl checks, excluding input IO | 1.256768s |
| Mean subsequent eleven steps incl checks, excluding input IO | 0.213644s |
| Steady examples/sec incl input IO, excluding first step | 4.668 |
| Twelve-step examples/sec incl first step and input IO | 3.321 |
| Thirteen completed examples / recorded full post-load elapsed | 0.353examples/sec |
| Actual Adam state bytes | 805,363,824 |
| All custom FP32 weights / gradients bytes | 402,681,880 / 402,681,880 |
| Training peak allocated / reserved bytes | 10,426,301,952 / 10,917,773,312 |
| Sampled whole-device peak | 11,621,367,808bytes (11083MiB) |
| Physical samples / sample errors | 839 / 0 |
| Final nvidia-smi used / total / free | 11081, 12227, 686MiB |
| Host maximum RSS | 5,823,948KiB |
| Checkpoint bytes / roundtrip+resume+hash time | 1,211,051,821 / 3.960s |
| Checkpoint pipeline bytes/sec / checkpoints/sec | 305,790,452 / 0.252 |
| Checkpoint max prediction error | 0.0; atol 1e-4 |
| Restored Adam step counter | 12→13 |
| Complete resumed step incl checks | 0.219476s |

The watchdog remained active through optimizer steps, checkpoint/reload/resume, final full frozen hash and durable finalization. No timeout receipt exists. Microbatch2 remained **rejected**, projected free 716,505,088 bytes versus 1,610,612,736 bytes required; only microbatch1 has evidence. Tight headroom and a twelve-example window do not establish long-fit stability or throughput at other sequences/batches.

Checkpoint SHA256 `13f13417b0347883b95fc9f590a6fc8632e88f52b54abac15a40f7874effcc70`; manifest SHA256 `3ed4b33dc41d7a61f6c0343378e8db66aadca83110ee83bfc622e7e4338f286d`. Checkpoint intentionally excludes frozen backbone and persists every custom component, Adam and CPU/CUDA RNG, exact provenance/scales/scaler/layout metadata. Artifacts `.worktrees/systems/runs/ltc-highres/probe-real/manifest.json`, `custom-checkpoint.pt`, `progress.json`; main `runs/ltc-highres/gpu-real.log`, `gpu-real.route.json`, `live-launcher.json`. Checkpoint/data/run artifacts remain outside Git.

Systems producer completion is not independent promotion. Next bounded milestone belongs to the overseer: independent actual-artifact handoff and a separately authorized training-budget decision, preserving microbatch1 and all data/leakage/gradient gates. No additional GPU job was launched.
