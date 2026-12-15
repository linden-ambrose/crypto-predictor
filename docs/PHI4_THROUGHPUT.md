# Phi4 training-input throughput profile, 2026-10-13

The single authorized profile completed with exit 0. Official Phi4 loaded once in
147.3724 seconds; the complete post-load profile took 68.2334 seconds, including
warmup, both cases, provenance, frozen fingerprints, checkpoint IO and cleanup.
The configured compute stop was 240 seconds and total watchdog 300 seconds.
No longer fit ran. Profile weights were discarded; these measurements establish
throughput and gradient feasibility, not predictive performance or a selected model.

Task `ltc-phi4-throughput-profile` obtained a genuine GLiDE standard systems route
with requested `gpt-6.1-sol` / `medium`. Observed agent identity was also
`gpt-6.1-sol` / `medium`, agent `/root/phi4_schedule_systems`; the existing thread
continued at the new routed hardware boundary. The exact implementation and
fixed host bridge had independent PASS before launch. The profile results remain
subject to independent result review; standard admission used the user's scoped
exception, with global policy unchanged.

The command executed once, after specific host approval, from the systems worktree:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/linde/Desktop/crypto-predictor/.venv-backbone/bin/python /home/linde/Desktop/crypto-predictor/runs/phi4-schedule/approved_profile_once.py
```

The bridge used canonical `scripts/gpu_job.py --nonblocking`, shared
`/home/linde/Desktop/crypto-predictor/.gpu.lock`, the existing LTC cache and official
weights, profiling effective batch 64, and explicit OLD
`runs/ltc-first-real/scoped-config.json` for the signed data approval.
Command start: `2026-10-13T21:31:24.339478+00:00`; end:
`2026-10-13T21:35:07.886748+00:00`; command wall time 223.5473 seconds. This includes
imports, data preparation, loading and process finalization; it is distinct from
the 68.2334-second post-load interval. Route latency was 1.0378 seconds before
this command interval.

Both steady cases restored identical initial custom parameters and RNG after
separately measured warmup and used fresh Adam state. They processed the same
128 fit row/time IDs in the same permutation, two complete updates at effective
batch 64. No partial accumulation was discarded. Sampling was ordinary approved
fit input; no backbone-output cache, offload, checkpointing, precision, context,
optimizer or target-policy change was used.

| Actual measurement | Microbatch 1 | Microbatch 2 |
| --- | ---: | ---: |
| Warmup examples / Adam updates | 1 / 1 | 2 / 1 |
| Warmup wall seconds | 1.4835 | 0.2532 |
| Warmup forward / backward / Adam seconds | 0.7335 / 0.5304 / 0.1088 | 0.0625 / 0.1550 / 0.0008 |
| Steady committed updates / examples | 2 / 128 | 2 / 128 |
| Steady microsteps | 128 | 64 |
| Steady wall seconds | 25.1504 | 13.1778 |
| Committed examples per steady wall second | 5.0894 | 9.7133 |
| Examples per measured forward+backward second | 5.2158 | 10.0443 |
| Steady forward seconds | 7.7387 | 4.2333 |
| Steady backward seconds | 16.8020 | 8.5102 |
| Steady Adam seconds, two updates | 0.0023 | 0.0014 |
| Steady checkpoint IO seconds, including final latest | 0.1247 | 0.0941 |
| Custom/optimizer/RNG capture seconds | 0.0724 | 0.0733 |
| Unclassified steady wall remainder, seconds | 0.4104 | 0.2655 |
| Allocator peak allocated bytes, warmup+steady | 8,512,736,768 | 8,542,965,248 |
| Allocator peak reserved bytes, warmup+steady | 8,862,564,352 | 8,891,924,480 |
| Sampled peak TOTAL device used bytes | 9,505,013,760 | 9,610,002,432 |
| Minimum sampled device free bytes | 2,832,859,136 | 2,727,870,464 |
| Total-device samples during case | 266 | 134 |

Total-device measurement used CUDA total-minus-free, including other processes
and driver usage. The sampler waited 0.1 seconds between queries; peaks are
sampled observations, not a continuous-memory bound. Overall it collected 529
samples without query errors, with peak total usage 9,610,002,432 bytes and
minimum free 2,727,870,464 bytes.

Microbatch 2 was admitted only after observing microbatch 1: allocator transient
432,507,904 bytes; conservative additional transient bound 1,073,741,824 bytes;
safety margin 1,073,741,824 bytes; required free 2,147,483,648 bytes versus minimum
observed free 2,832,859,136 bytes. No OOM retry or further microbatch sweep occurred.

All first-update trainable gradients were finite and strictly positive in norm,
and custom parameter updates were finite. Selected gradient evidence:

| First steady-update gradient norm | Microbatch 1 | Microbatch 2 |
| --- | ---: | ---: |
| Encoder weight | 0.3159892 | 0.3149402 |
| Mean-head weight | 48.0454140 | 47.7711525 |
| Variance-head weight | 14.1298122 | 13.9785004 |

Encoder, both head families, asset/scale embeddings and readout queries changed
in both steady cases. The full frozen backbone parameter fingerprint matched
before and after:
`dce0a6bae79aecec4085dd026f8a2599022e427b6f2fd5ce811f9f60dd04ecde`.
Initial hash took 13.8129 seconds, final hash 13.8080 seconds, provenance collection
0.0127 seconds, cleanup 0.0018 seconds and finalization 13.8165 seconds.

Forward-only evaluation throughput was measured on eight **fit** inputs, row IDs
0–7: 0.4017 seconds, 19.9145 examples/second. Scaling this training-input proxy to
2,205 development origins gives **110.7232 seconds estimated** for full dev.
No development, calibration, validation or holdout outcome was scored in the
profile. Eight fit inputs cannot establish actual development evaluation timing.

The approved loaded fit grid confirmed **13,119 origins**, hence **52 updates**
for a full epoch at effective batch 256. Profiling effective64 was prespecified
to keep measurement short; its optimizer frequency is not an actual256 run.
Using measured row forward/backward costs plus 52 extrapolated Adam, capture and
checkpoint costs gives 2,520.4093 seconds (42.0068 minutes) for microbatch 1, and
1,310.4992 seconds (21.8417 minutes) for microbatch 2. These are estimates from
128 rows per case, not executed epochs. They exclude load, frozen hashes and dev
cost. The formula also excludes unclassified wall overhead: if its observed
per-row rate persists, add about 42.1 / 27.2 seconds respectively. Directly
scaling committed wall throughput would give 2,577.7 / 1,350.6 seconds, retaining
the profiling64 optimizer/IO frequency rather than correcting to actual256.
No longer-training configuration or budget is authorized by these numbers.

Official model revision:
`2db69c1c3e91a05d2c64a3185acfbaf36f744e25`; NF4/BF16 frozen backbone, float32
separated mean/uncertainty objective, three ordered history tokens then one LTC
query. Adam lr 0.001, weight decay 0.0001, seed 7, no scheduler or clipping.
Approved data version:
`4bd80fb1f99414adab71cd0b93b3aaa4cb6a933c3c718c1e0cb584f3fc28966a`.
Target scales for 3/24/168-hour horizons:
`[0.012419009219736066, 0.033882505129055766, 0.08537959849942896]`.
Signed baseline predictions SHA256:
`3eae4eef52d8b2e2065d2105425adeeee1a5c3bbb2ef22f962739c170c6d0e69`.
Exact fit feature/mask/target/row/time fingerprints and preprocessing statistics
are retained in the summary provenance.

Reviewed source hashes retained unchanged for launch:

| File | SHA256 |
| --- | --- |
| phi4_schedule.py | `9d103e75c4068bd0aa8c15c16c9e14881203f9407ea36536828b2dcab2b8836e` |
| test_phi4_schedule.py | `49094e97c8c9a73bcaf54d31defa8434b9a677a7d6a639be69cd5fd626f76a05` |
| ltc_mean_variance.py | `3707072bc58d7db1f5aacefe2c677e67e8f938dee413ec689ac3089a67f3d646` |
| phi4_model.py | `648b7a89322fc1aaf09162ec8289a886d60ef9470bc38a844e845f1eb22800fb` |
| mean_variance.py | `72bebfbe0602fab84ccc1f16dbc94ad6f62bf4629118d56d80a8fb64fd075ba0` |
| learned_train.py | `dbf9a11611e16ccc8a4a9937ff4f365ab8fef7cd8776fcc8d493b4701bedeb9d` |
| real_features.py | `b8f7eab025e921f15756e7b642adcc940fca061c9afb21d7b09689cecf31c145` |
| ltc_pilot.py | `599d6da8f3ba7a9fc0d9479219bea2f43fa675202cc959bbf26d9a12f73a660f` |

Evidence under main `runs/phi4-schedule/`: `profile.route.json`,
`implementation.identity.json`, `profile-execution.json`, `profile-job.log`,
`profile/progress.jsonl` (post-load/warmup/update/case/finalization milestones),
`profile/audit.json` and `profile/summary.json`.
Summary SHA256:
`dd4ef8e23a3ae8f688bc6ec358b9df5e93c68d003791c9f3e759e844a68d0f61`.

Read-only artifact checks passed for exit/cap, paired rows, two complete updates
per case, every first gradient norm finite and positive, head-family updates,
frozen hash equality and removed profiling scratch weights. There were no
reported profile failures, OOMs or sampler query errors. Actual256 timing, full
epoch/dev timing, hardware checkpoint-resume parity, predictive quality and
longer-run thermal/VRAM behavior remain unmeasured. No source change or second
hardware launch occurred; independent QA and any future user approval are
separate overseer milestones.
