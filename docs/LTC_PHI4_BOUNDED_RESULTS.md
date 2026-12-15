# Preliminary bounded Litecoin Phi-4 results

The single recorded job completed 52 optimizer updates over all 13,119 eligible fit origins and selected update52 using development point loss. Saved evaluation is complete on 4,176 matched H1 2025 validation origins. These results are **preliminary and unreviewed**; independent artifact QA is required before promotion. No new GPU job, restart, test suite or data audit was performed while writing this report.

## Stop request failure

**The requested stop did not complete. Training continued after the user requested STOP at 2026-10-13 22:43:29 UTC.** The execution receipt records launch at22:42:50.230541 UTC and normal exit0 at23:22:06.192178 UTC, approximately38m37s after the stop request. The worker attempted a sandbox process listing, which did not expose the host job; no completed supported host SIGTERM or successful stop receipt exists. The subsequent worker account limit prevented completion of the stop action. This completion must not be described as compliance with the stop request. The overseer owns the separate failure incident record. Its latest host read-only process inspection found no Python job active; this report does not independently reassert a live process inspection.

## Fixed configuration and execution

Authorization and schedule are in `docs/experiments/LTC_PHI4_BOUNDED.md`. Recorded live GLiDE source admitted the systems worker at standard gpt-6.1-sol/medium, high risk, sequential execution under the canonical project GPU lock. Requested and observed execution identity remain in routing/runtime records; the task-scoped review exception does not change global policy floors. The host bridge and launcher ran once, with no retry.

Official Phi-4 revision `2db69c1c3e91a05d2c64a3185acfbaf36f744e25`, frozen NF4 with double quantization/BF16 computation, three ordered LTC history tokens plus query. Seed7; microbatch2, effective256; Adam lr.001/decay.0001; variance floor1e-4 and uncertainty weight1. No backbone/offload/batch substitution. Runtime torch2.7.1+cu128/numpy2.2.6; recorded git commit `646722a4a810cba884d4169f720bb7e881c34189` (source hashes below also bind uncommitted files).

Fit January2023–June2024, development July–September2024, calibration October–December2024 and matched validation January–June2025 reuse the approved cache and matured-label masks. H2 2025 remains unscored. The historical close+60-second publication assumption is unobserved. Data version: `4bd80fb1f99414adab71cd0b93b3aaa4cb6a933c3c718c1e0cb584f3fc28966a`.

| Execution measure | Recorded value |
|---|---:|
| Published updates / origins / microsteps | 52 / 13,119 / 6,560 |
| Final window / valid target cells / microsteps | 63 / 188 / 32 |
| Attempted fit origins / uncommitted origins | 13,119 / 0 |
| Training + development, including shadow work | 1,872.5454s / 2,100s cap |
| Overall wrapper time | 2,351.0618s / 3,300s cap |
| Preparation / load | 1.9993s / 117.3144s |
| Initial fingerprint + provenance / final fingerprint | 13.5008s / 13.6138s |
| Development total / selected evaluation | 480.8078s / 330.4102s |

The final window uses its actual188 valid target cells, not a nominal256-row denominator. Published sampler is epoch0/offset13,119 with no pending development. Latest and best checkpoints were retained. No incomplete training or partial evaluation is reported in the saved manifest; that technical completion does not remedy the failed stop.

| Completed development update | Standardized point loss | Uncertainty loss | Total loss |
|---|---:|---:|---:|
| 13 | 1.229621871 | 1.561700065 | 2.791321942 |
| 26 | 0.922879552 | 1.504302547 | 2.427182102 |
| 39 | 0.610263393 | 1.315896347 | 1.926159742 |
| 52 | 0.498970177 | 1.129703317 | 1.628673495 |

All four events improved; best update52 has point loss0.498970177. Calibration and validation did not select the checkpoint. First recorded encoder and both head gradient families were finite and nonzero (encoder.weight0.303467; mean_head.weight52.539455; variance_head.weight21.673929).

## CUDA state and memory evidence

The actual first-update CUDA shadow resume check passed model, Adam and RNG comparisons at atol1e-6/rtol0. It used two separately counted shadow updates,512 shadow origins and256 microsteps in49.5636s, restoring the live custom model, Adam, RNG and modes before published training resumed. It did not increase the published52 updates. Selected-checkpoint prediction parity on eight fixed fit origins had maximum absolute mean and sigma differences0 at tolerance1e-4.

Frozen parameter fingerprints before/after are identical: `dce0a6bae79aecec4085dd026f8a2599022e427b6f2fd5ce811f9f60dd04ecde`. This hash covers frozen named parameters; it is not a claim about arbitrary nonparameter buffers. Actual live CUDA admission required2,147,483,648 bytes free and observed2,596,012,032 bytes before training.

| Memory measure | Bytes | GiB |
|---|---:|---:|
| CUDA allocated peak | 8,540,851,712 | 7.9543 |
| CUDA reserved peak | 9,177,137,152 | 8.5469 |
| Sampled total-device CUDA peak | 9,895,215,104 | 9.2156 |
| CUDA sampled minimum free | 2,442,657,792 | 2.2749 |
| Sampled physical nvidia-smi peak | 9,896,460,288 | 9.2168 |
| nvidia-smi sampled minimum free | 2,924,478,464 | 2.7236 |

CUDA total-device sampling:23,371 samples at nominal.1s; physical nvidia-smi field:2,269 samples at nominal1s. Both recorded no query errors. These are sampled peaks, not guaranteed instantaneous maxima; the physical field uses nvidia-smi, not a direct NVML Python dependency.

## Matched validation measurements

All models use the same4,176 origins and12,528 three-horizon events. Values below are log-return units; widths are the full nominal80% prediction interval. MAE/RMSE are unchanged by sigma calibration. Saved calibration factors for3/24/168h are .287141919/.617434800/1.040800810, fitted only on Q4 2024 calibration.

| Model | MAE 3h | MAE 24h | MAE 168h | RMSE 3h | RMSE 24h | RMSE 168h |
|---|---:|---:|---:|---:|---:|---:|
| Ridge | 0.01156753 | 0.03424638 | 0.08867127 | 0.01697772 | 0.04819974 | 0.11140917 |
| Zero return | 0.01161722 | 0.03401053 | 0.07970071 | 0.01694904 | 0.04788432 | 0.10285635 |
| Trailing volatility | 0.01161722 | 0.03401053 | 0.07970071 | 0.01694904 | 0.04788432 | 0.10285635 |
| Small seed7 | 0.01163857 | 0.03468566 | 0.08877984 | 0.01704919 | 0.04892127 | 0.11166251 |
| Phi-4 seed7 | 0.01237379 | 0.03491297 | 0.07935793 | 0.01774736 | 0.04921996 | 0.10298821 |

| Model/mode | Horizon | Gaussian NLL | Mean sigma | Coverage | Width | Quantile loss | Interval score |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ridge | 3 | n/a | n/a | 0.80435824 | 0.03540422 | 0.00394608 | 0.06054479 |
| Ridge | 24 | n/a | n/a | 0.78544061 | 0.10454340 | 0.01165607 | 0.17845037 |
| Ridge | 168 | n/a | n/a | 0.84123563 | 0.31561098 | 0.02794312 | 0.39493729 |
| Trailing volatility | 3 | n/a | n/a | 0.81082375 | 0.03900671 | 0.00389049 | 0.05862853 |
| Trailing volatility | 24 | n/a | n/a | 0.78424330 | 0.11032762 | 0.01152365 | 0.17565689 |
| Trailing volatility | 168 | n/a | n/a | 0.78855364 | 0.29189946 | 0.02649372 | 0.39630799 |
| Small raw | 3 | -2.63724755 | 0.01302522 | 0.78711686 | 0.03338499 | 0.00391941 | 0.05938943 |
| Small raw | 24 | -1.49668733 | 0.03507815 | 0.73754789 | 0.08990892 | 0.01180345 | 0.18067532 |
| Small raw | 168 | -0.65799115 | 0.08131102 | 0.67313218 | 0.20840852 | 0.02883332 | 0.42110038 |
| Small calibrated | 3 | -2.65146707 | 0.01337143 | 0.79501916 | 0.03427235 | 0.00391699 | 0.05931671 |
| Small calibrated | 24 | -1.57325482 | 0.03921505 | 0.77322797 | 0.10051221 | 0.01171858 | 0.17812913 |
| Small calibrated | 168 | -0.77860996 | 0.11543074 | 0.81920498 | 0.29586089 | 0.02810545 | 0.39926416 |
| Phi-4 raw | 3 | -1.96841135 | 0.05247132 | 0.98994253 | 0.13448940 | 0.00660621 | 0.13631722 |
| Phi-4 raw | 24 | -1.32790384 | 0.07124543 | 0.87931034 | 0.18260939 | 0.01342033 | 0.22804495 |
| Phi-4 raw | 168 | -0.68696820 | 0.12753471 | 0.81776820 | 0.32688462 | 0.02720060 | 0.41922829 |
| Phi-4 calibrated | 3 | -2.48246433 | 0.01506672 | 0.80220307 | 0.03861755 | 0.00424238 | 0.06540244 |
| Phi-4 calibrated | 24 | -1.01532729 | 0.04398941 | 0.75215517 | 0.11274939 | 0.01249667 | 0.20033523 |
| Phi-4 calibrated | 168 | -0.69199660 | 0.13273823 | 0.82806513 | 0.34022178 | 0.02738619 | 0.42479603 |

Raw Phi-4 sigma min/max by3/24/168h: [.03247940,.01591480,.02488995] / [.07226540,.18374152,.40526739]. Saved near-floor fractions in standardized raw variance are [0,0,0]. Calibration does not alter centers or assert a newly trained variance head.

Observed Phi-4 point errors are worse than zero-return, ridge and small-model at3/24h. At168h its MAE is slightly lower than zero-return/trailing-volatility, while RMSE is slightly higher. Saved paired calendar-block MAE delta versus zero-return at168h is−.000342779, descriptive95% CI[−.004434717,.004434441], which spans zero. At3/24h deltas are+.000756564 and+.000902445, with saved descriptive intervals [.000573904,.000944831] and[.000108351,.001647082]. No incremental Phi-4 forecasting benefit is established by these preliminary comparisons.

Raw3h intervals are very wide (coverage.989943); calibration brings3h coverage to.802203 but24h coverage is.752155 and168h.828065. Coverage must be assessed with width and proper scores. Calibrated Phi-4 interval scores are worse than matched trailing-volatility and calibrated small-model values at all three horizons. Its quantile loss is worse than trailing-volatility at all three horizons and small-model at3/24h, but lower than small-model at168h. Gaussian NLL exists only for explicit Gaussian sigma forecasts; it is not invented for ridge or volatility intervals.

The saved shared moving-block comparison uses336-hour blocks,1,000 draws, seed2026 and about12.43 nominal effective blocks. Its descriptive CIs do not establish profitability or independence of overlapping targets. The Phi-4 budget is one seed and one pass, unlike the earlier seven-epoch CPU small-model run; this is not an equal-optimization-budget comparison. No tuning, portfolio backtest, live order or final-holdout scoring was performed.

## Artifact checks and reproducibility

Report checks read only existing execution/progress/manifest/evaluation/log files and computed artifact/source SHA256 values. All current seven reviewed engine/source digests match the recorded profile provenance; the wrapper matches its recorded reviewed digest. No new test suite or GPU action was used. Independent results QA remains outstanding. Full train/dev losses, split/provenance arrays, first gradients and sampled memory summaries remain in the manifest/progress artifacts.

Fixed reproduction command (historical record only; **do not relaunch**):

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/linde/Desktop/crypto-predictor/.venv-backbone/bin/python /home/linde/Desktop/crypto-predictor/runs/phi4-bounded/approved_training_once.py
```

Artifacts are under main `runs/phi4-bounded/` and stay out of Git. Source/bridge binding:

- Wrapper `crypto_predictor/phi4_bounded.py`: `54267d657d186e80354853f14e2c1bd691baae2af9b31cd2087c2c310b9fdaed`.
- Exact engine `phi4_schedule.py`: `9d103e75c4068bd0aa8c15c16c9e14881203f9407ea36536828b2dcab2b8836e`.
- Existing loss/runner `ltc_mean_variance.py`: `3707072bc58d7db1f5aacefe2c677e67e8f938dee413ec689ac3089a67f3d646`.
- Fixed host bridge: `f7b2da0d22c1d1d3e7d4bbd52feb5645a3cbfdeb86fd750ffe6682b3d24ca244`.

| Artifact | SHA256 |
|---|---|
| `training/manifest.json` | `9a277e847c09da47a04fc01dde4c58e2971ad4e9bd23c5bbac3161b22fbe036c` |
| `training/checkpoints/latest.pt` | `2bf28b4815962f6538949bdacc7a2a0571843489307d79a774211c1a622d71cc` |
| `training/checkpoints/best.pt` | `0d082179d98c659b81ddd8b4a85706024c15b754f51663447d59025b93a54277` |
| `training/selected.pt` | `34e08d42242c87aa397152bc93df9f5ff4b5ab92ef1b217cf92b5e611415895f` |
| `training/predictions.jsonl` | `0d2ebf3a010a3c42dcdf254e3004c1d518a1c12e14fc0d4a42bb53e38cef9885` |
| `training/evaluation.json` | `1c8b1e3c2291fc84f6a7f5a91f1989aa22190f2742d504d50601a055bc75bfd2` |
| `training/progress.jsonl` | `5756950f707d13c645bad573c7e76ea2a9a7966abe55086b96a0a5420c39303d` |
| `training-execution.json` | `21db7ef4b1668b80c444f4b755b0c6db913f85633f82b7c6a920d9577ac07c35` |
| `training-job.log` | `6c44d8aa26a256e90df61a77383fbf7db8b6d4741195c06105e4d38409840097` |

Checkpoint hashes attest current saved bytes; this report did not reload checkpoints or recompute forecast metrics. The manifest records approved baseline SHA256 `3eae4eef52d8b2e2065d2105425adeeee1a5c3bbb2ef22f962739c170c6d0e69` and saved small-model comparison SHA256 values. Independent QA must verify checkpoint state, stored predictions and metric reconstruction before accepting the artifact interpretation.
