# First fixed real LTC mean/variance experiment

Status: small CPU fit completed; Phi4 GPU fit ended before a complete epoch/checkpoint at the fixed training cap. Results are unreviewed and not promoted. Independent dataset/GPU artifact and approval-consumer prerequisite reviews passed before launch; those reviews do not approve these new results.

## Execution and fixed configuration

One specifically host-approved execution of `runs/ltc-first-real/approved_training_once.py`, with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`, ran small first and then the canonical `scripts/gpu_job.py --nonblocking` launcher. GPU lock: `/home/linde/Desktop/crypto-predictor/.gpu.lock`. No rerun, probe relaunch, tuning, subset change, environment change, or source edit.

Routing request transport UTC 2026-10-13T20:22:39.139948+00:00 to 2026-10-13T20:22:40.129599+00:00; actual HTTP status 200. Effective route gpt-6.1-sol/medium, standard systems, sequential, no escalation. Actor identity reused from the observed consumer worker: `/root/ltc_approval_consumer_systems`. Requested and observed actor model/effort are both `gpt-6.1-sol/medium`, runtime observed UTC `2026-10-13T20:22:16.553Z`; requested and actual identity are recorded separately by Router; actual runtime evidence path `/home/linde/.codex/sessions/2026/10/13/rollout-2026-10-13T16-15-52-01a136e8-3d9c-7042-bb83-fe558b7ed64d.jsonl`. Route-only fields in gpu.route.json precede invocation and may be null.

Provider reported usage: {"input_tokens": 1579, "output_tokens": 0}; reported total 1946, derived total 1579, validity False, warning `inconsistent_token_usage`. Cost and task-local Codex tokens unavailable; no inferred savings.

Seed 7; hidden 32 small model, Adam lr 0.001/wd 0.0001, batch 256, cap 12/patience 3/min_delta 0.0001. Mean loss 0.5*MSE; separate variance objective, standardized variance floor 0.0001, uncertainty weight 1, no shared clipping. Phi4 is frozen official revision, NF4/BF16, three ordered scale tokens plus query, batch 1/accumulation 256, cap 12/patience 3, hard training cap 1800s. Development point loss alone selects checkpoints. Calibration was prespecified true for both, using Q4 2024 only.

Fit precedes July 2024; dev July–September 2024; calibration October–December 2024; validation H1 2025. Final holdout labels/predictions/scores remain untouched. Cache publication assumption is close+60s, not observed historical publication.

Dataset `4bd80fb1f99414adab71cd0b93b3aaa4cb6a933c3c718c1e0cb584f3fc28966a`; saved baseline SHA256 `3eae4eef52d8b2e2065d2105425adeeee1a5c3bbb2ef22f962739c170c6d0e69`. All metrics use the same 4176 complete validation origins. RMS scales fit-only: [0.012419009219736066, 0.033882505129055766, 0.08537959849942896]. Source SHA256 `3707072bc58d7db1f5aacefe2c677e67e8f938dee413ec689ac3089a67f3d646`.

## Small model results

Completed 7 epochs; best development point loss 0.4487151803 at epoch 4, then patience 3. Training 1.976s; runner 5.117s; wrapper end-to-end 5.171s. Trainable parameters 10726; CPU torch 2.6.0+cpu. Calibration factors [1.0265796184539795, 1.1179336309432983, 1.4196199178695679].

Log-return units; NLL is proper Gaussian NLL including the constant, lower is better. NLL/mean sigma unavailable for original quantile baselines. Coverage is nominal 80%; width is full interval width.

| Model | Horizon h | MAE | RMSE | Gaussian NLL | Mean sigma | Coverage | Width |
|---|---:|---:|---:|---:|---:|---:|---:|
| zero_return | 3 | 0.01161722 | 0.01694904 | n/a | n/a | 0.00502874 | 0.00000000 |
| zero_return | 24 | 0.03401053 | 0.04788432 | n/a | n/a | 0.00215517 | 0.00000000 |
| zero_return | 168 | 0.07970071 | 0.10285635 | n/a | n/a | 0.00047893 | 0.00000000 |
| trailing_volatility | 3 | 0.01161722 | 0.01694904 | n/a | n/a | 0.81082375 | 0.03900671 |
| trailing_volatility | 24 | 0.03401053 | 0.04788432 | n/a | n/a | 0.78424330 | 0.11032762 |
| trailing_volatility | 168 | 0.07970071 | 0.10285635 | n/a | n/a | 0.78855364 | 0.29189946 |
| ridge | 3 | 0.01156753 | 0.01697772 | n/a | n/a | 0.80435824 | 0.03540422 |
| ridge | 24 | 0.03424638 | 0.04819974 | n/a | n/a | 0.78544061 | 0.10454340 |
| ridge | 168 | 0.08867127 | 0.11140917 | n/a | n/a | 0.84123563 | 0.31561098 |
| small-seed7-raw | 3 | 0.01163857 | 0.01704919 | -2.63724755 | 0.01302522 | 0.78711686 | 0.03338499 |
| small-seed7-raw | 24 | 0.03468566 | 0.04892127 | -1.49668733 | 0.03507815 | 0.73754789 | 0.08990892 |
| small-seed7-raw | 168 | 0.08877984 | 0.11166251 | -0.65799115 | 0.08131102 | 0.67313218 | 0.20840852 |
| small-seed7-calibrated | 3 | 0.01163857 | 0.01704919 | -2.65146707 | 0.01337143 | 0.79501916 | 0.03427235 |
| small-seed7-calibrated | 24 | 0.03468566 | 0.04892127 | -1.57325482 | 0.03921505 | 0.77322797 | 0.10051221 |
| small-seed7-calibrated | 168 | 0.08877984 | 0.11166251 | -0.77860996 | 0.11543074 | 0.81920498 | 0.29586089 |

Floor-saturation diagnostic uses raw predictions only: standardized variance `(raw_sigma / saved_fit_RMS_scale)**2 <= 1.01*0.0001`. It is a diagnostic definition, not a selected threshold or tuning rule.

| Horizon h | Saturated / n | Fraction | Minimum standardized variance |
|---|---:|---:|---:|
| 3 | 0/4176 | 0.00000000 | 0.67820614 |
| 24 | 0/4176 | 0.00000000 | 0.66958431 |
| 168 | 0/4176 | 0.00000000 | 0.67088476 |

Small point errors are descriptively higher than zero/trailing-volatility at all horizons. Small calibration leaves point predictions unchanged and improves 80% interval coverage in this validation window. No claim of Phi4 improvement or profitability is supported.

Paired comparisons are saved in small/evaluation.json: shared calendar moving blocks 336h, 1000 draws, seed 2026. About 13 two-week blocks; intervals are descriptive. MAE differences below are small-minus-baseline; positive means worse.

| Baseline | Horizon h | MAE difference | 95% block interval |
|---|---:|---:|---|
| zero_return | 3 | 0.00002135 | [-0.00003883, 0.00010552] |
| zero_return | 24 | 0.00067514 | [-0.00024915, 0.00184654] |
| zero_return | 168 | 0.00907913 | [-0.00463933, 0.02490286] |
| ridge | 3 | 0.00007104 | [0.00002116, 0.00014709] |
| ridge | 24 | 0.00043929 | [0.00001692, 0.00100333] |
| ridge | 168 | 0.00010857 | [-0.00279411, 0.00316074] |

## Checkpoint and evidence

Small checkpoint reload mean/sigma parity passed at absolute tolerance 1e-6; stored fit scales and calibration factors accompany trainable parameters. First real training gradients were finite and nonzero in encoder, attention, mean head, and variance head (recorded in manifest).

Small prediction SHA256 `19b67e1baa3c3b37b68199f348c5eee57fd4dd5f01e210f7823d101b9ccf1d3c`; checkpoint SHA256 `c456efbbfd84743d448f7df15ccee0c20153e610d55b83b923d65967a341ed82`. Source hashes for all runner/model dependencies are saved in small/manifest.json.

Artifacts: main `runs/ltc-first-real/{gpu.route.json,provider-attempts.json,small-job.log,small-execution.json,gpu-job.log}` and `small/{audit.json,manifest.json,checkpoint.pt,predictions.jsonl,evaluation.json}`.

## Phi4 outcome

The single launched Phi4 job exited **2** at UTC `2026-10-13T20:55:21.696862+00:00`. Actual error: `TrainingBudgetExceeded` / `incomplete_time_cap` — `Budget ended before a complete epoch/checkpoint; incomplete_time_cap`. No complete epoch/checkpoint was reached. `phi4/` contains only `audit.json` and `failure.json`; no checkpoint, manifest, prediction, calibration result, or validation evaluation was produced. There is no measured Phi4 forecasting comparison or floor-saturation diagnostic. No retry, budget/subset change, or substitute probe was performed.

Prescribed training wall cap remains **1800 seconds**. Wrapper end-to-end runtime was **1948.213s**; runner failure runtime **1948.116s**. These include data/weight verification, loading, and initial frozen fingerprint overhead outside the training timer; the failure artifact does not separately record training elapsed, per-fit start UTC, or microbatch/optimizer-step counts. Do not infer those counts or a complete epoch. Checkpoint shard loading displayed about 80s.

Peak Torch allocated **8800168960 bytes (8.196 GiB)**; peak reserved **9095348224 bytes (8.471 GiB)**. Final nvidia-smi used/total/free was **9396/12227/2371 MiB**, sampled before process exit. Peak host RSS **6014096 KiB**. Memory is observed execution evidence, not a successful-training or predictive-skill claim.

Frozen official Phi4 revision `2db69c1c3e91a05d2c64a3185acfbaf36f744e25`, unchanged NF4 double-quant/BF16 compute, numerical token convention, and batch 1/accumulation 256 budgets were enforced by the approved source. Weight-file verification ran before training. The exception occurs before the final frozen fingerprint comparison and the returned first-gradient/history report, so this failed fit does **not** establish a post-training frozen fingerprint match or expose retained real-fit gradient/optimizer statistics. Independent prior one-step synthetic GPU review is a prerequisite, not evidence of this run completing.

Failure wrapper source SHA256 `3707072bc58d7db1f5aacefe2c677e67e8f938dee413ec689ac3089a67f3d646` matches the approved consumer runner. Preserved artifacts: `runs/ltc-first-real/phi4-execution.json`, `phi4/failure.json`, `phi4/audit.json`, `gpu-execution.json`, and `gpu-job.log`.

The bounded experiment is complete as an attempted fixed comparison, with a completed CPU fit and an explicitly incomplete Phi4 fit. These new artifacts require independent result review; no experiment/model promotion or further GPU launch is authorized by this report.
