# Independent QA: partial constant AdamW experiment results

Outcome: **PASS for truthful assessment and provenance of the partial saved artifacts. Forecast comparison INCOMPLETE.** Actual execution exited124 at the5960s train/development cap with27/52 durable updates. Best evaluated checkpoint26 is not a completed full-pass selection. No calibration, validation forecasts, matched-baseline metrics or final-holdout result can be promoted.

## Scope, authority and identity

Task `ltc-highres-constant-adamw-results-qa`, independent review linked to actual `ltc-highres-constant-adamw-training`; isolated worktree `/home/linde/Desktop/crypto-predictor/.worktrees/router-qa`; sole owned file `docs/QA_LTC_CONSTANT_ADAMW_RESULTS.md`. Read actual MAIN/SYSTEMS report and artifacts by absolute paths without copying unowned files after admission. Applicable project instructions and QA role remain applicable. Reused reviewed loss/data/features/model/telemetry/code/repair evidence; no repeated core suite or hardware diagnosis.

Genuine GLiDE recommended `standard/qa/single/none`; logical local advanced floor remains, scoped model `gpt-6.1-sol/medium`, **actual STANDARD review**. Overseer confirmed current actual identity at `2026-10-15T22:03:18.388Z`, genuine session `01a13ff0-3c3a-79a1-ab35-790978619dbf`; signed exact user constant-results STANDARD exception recorded separately. Original route's null actual fields and historical generic exception wording do not replace that observation/authority. Global policy remains unchanged. The original systems operator's account limit prevented further operator work, not completion of the already-running process; no limited worker was respawned.

MAIN is `/home/linde/Desktop/crypto-predictor`; RUN is MAIN `.worktrees/systems/runs/ltc-highres-constant-adamw/training`. Producer report copies are byte-identical at SHA256 `f5d176b486e983ac4026dd7d59ca15a407b3b559bdcab24bff264e478518741a`. Relevant edits invalidate affected review. Router task completion denotes this reporting task completed, not successful completion of the experiment.

## Actual durable progress and development selection

| Item | Independently checked result |
| --- | --- |
| Latest checkpoint | Update27;6912 origins/microsteps;20638 valid cells; selectedfalse |
| Best evaluated checkpoint | Update26;6656 origins;19872 valid cells; selectedtrue |
| Planned population |13116 eligible fit origins,52updates;52.699% origins durable |
| Development events |0,13,26 only;2205origins/6429 valid cells each |
| Point scores |0:0.99275597833375;13:0.5403507466134164;26:0.5241131819805556 |
| Best selection state |26, strict lowest observed dev point score; initialization eligible; selection_completefalse |
| Interrupted candidate |28,249 completed microsteps and250th in progress; not durable progress |

Independently reconstructed eligible fit/dev indices and seed7 permutation from hash-verified small store partitions/masks. Recomputed every committed window's actual valid-cell count, latest/best prefix sums and saved sampler exactly. All27 logged updates use256origins; production tail60origins/178cells was not reached. Latest/best checkpoint logs match updates.json prefixes exactly; development histories match selection.json and agree with saved initial/best score and strict-earliest selection logic.

Recomputed development reduction47.20624268% relative to initialization and standardized pooled RMSE `sqrt(2*point)`,1.40908196→1.02382927. These are development-only standardized half-MSE records, not raw-return/per-horizon validation metrics. Numerical dev inference was **not independently replayed**: this review verifies internal log/checkpoint/source agreement and arithmetic, not regeneration of scores without Phi-4 inference.

Recomputed first5/last5 cell-weighted training point loss0.9545099964/0.4711061839. Window1 point/uncertainty1.0438637725/1.0438679132; window27 0.4759818037/0.4604346101. They concern different training batches and do not establish forecast skill. Training uncertainty surrogate is not measured Gaussian NLL.

All27 events have rates encoder/query/identity0.0003, mean0.0003, variance0.0001; clippingfalse, separate clipping settingsnone and no scheduler. All recorded required group norms are finite/nonzero; QA independently recomputed each group norm from member norms. All sampled parameter-update prefixes are finite/nonzero, but prefixes are not complete tensor-change proofs. Valid-cell sigma summaries have zero floor saturation across20638 observations; last mean1.01905947,min0.71092528,max1.36818862 standardized. No calibration or coverage conclusion follows.

## CPU checkpoint contents and provenance

Loaded only trusted local custom checkpoints with `torch.load(map_location='cpu', weights_only=False, mmap=True)`, one at a time. No Phi-4/backbone construction, CUDA initialization, inference, resume or training occurred. Both contain16 disjoint custom trainable tensors and16 native AdamW states, grouped12encoder/query/identity,2mean,2variance, excluding frozen-backbone keys. All custom weights and every first/second moment element were checked finite in bounded CPU chunks; second moments nonnegative; shapes match parameters; all are CPU FP32. Native steps are exactly27 in latest and26 in best. Presets/betas/epsilon/decay/foreach and constant rates match the approved configuration.

Saved data metadata equals current immutable metadata; source hashes match actual MAIN reviewed source and code receipt. Schedule/config hash and full schedule match; sampler and custom normalization mean/std match exact hash-verified small payloads. Recomputed fit-only RMS scales independently from masked fit targets and matched saved scales at tight double-precision tolerance. No full-feature/backbone audit was repeated. Checkpoint model/layout identity is retained; its source provenance is pinned, not a newly executed model-shape integration probe.

Python/NumPy RNG state structures were accepted by independent local state objects; CPU Torch and saved CUDA RNG bytes have expected CPU uint8 structure, with one saved CUDA device state. CUDA RNG restoration and live CUDA resume parity were not tested. No partial-gradient accumulator is checkpointed. The27-step durable state must not absorb candidate28's249 completed microsteps.

| Checkpoint | Bytes | SHA256 |
| --- | ---: | --- |
| RUN/latest.pt |1211304285| `44000843118204ce0ce798d5992e9bb788a5df0c7dcab38630ae63548d0dd6d6` |
| RUN/best.pt |1211301405| `bf327b39b53d306b28267cebb22d78991e51f7fc07b13f4df3cb1434ab6bd3b6` |

## Time cap, memory and accounting

Host timestamps independently give6118.010095s, exit124. Hard-cap and manifest JSON agree exactly on incomplete_time_cap, durable27/candidate28 and runtime gradient_copy_to_cpu at microstep250. This is the recorded failure cause; no OOM/hash/telemetry failure is indicated. Source gate requires the complete pass and scheduled events before selected reload/calibration/validation/oracle phases. Directory inspection confirms absence of calibration.json, calibration-raw.jsonl, predictions.jsonl, comparison.json and selected-prediction replay receipt. Scoring best26 separately would bypass the approved gate. H2 has no scored artifact.

Committed update seconds sum5303.607129; saved development324.104977; checkpoint counter111.075877. The checkpoint counter omits its own latest save and does not isolate every best/dev write; these counters are not an exhaustive wall-time partition. Throughput recomputed1.303264origins/s overall committed training,1.370560last10. Latest CPU transfer1634.701635s plus accumulation423.682858s is38.8110% of committed training time; optimizer26.428487s and weight transfer1.054241s. Candidate28 has extra noncommitted runtime counters and is excluded.

Sampled conservative total-minus-free peak9881MiB is below11100MiB; NVIDIA used9421MiB is distinct. Independently checked recorded allocated peak8488.889MiB/reserved8866MiB and maxRSS7673044KiB against committed logs. No committed safety failure/sample error; terminal sampled query had no errors. Sampling can miss spikes and does not prove hardware reliability. Postrun-cleanup.json reports empty host compute query and available lock; QA reused that receipt and did not repeat a hardware/lock probe.

Exact saved model-ready deadline offset is152.941872498s; hard-cap elapsed minus5960 gives152.942024403s, differing0.000151905s from watchdog wake delay. The producer's152.942024s is therefore a submillisecond approximation, not exact separate load/fingerprint timing. This immaterial precision detail does not affect cap outcome or budgets.

Original6300/8400 less earlier278+62 left5960/8060. This run exhausts5960train/dev; ceil6118.010095=6119 overall leaves **0train/dev and1941s unused overall accounting allowance**. Current budget head matches the new debit record and preserves earlier snapshots.1941s is not an active wall-clock window or training permission: original checkpoint absolute deadlines have expired. Ordinary resume cannot renew them. A separately authorized continuation budget/deadline amendment is required; no retry, evaluation or new run is performed here.

## Checks actually run and limits

CPU verification command used OMP/MKL threads1 with existing `.venv/bin/python /tmp/ltc-results-review.py`; final exit0, all artifact checks PASS. Read only existing MAIN/SYSTEMS files; temporary summary is `/tmp/ltc-constant-results-independent-qa.json`. Independent standard-library follow-up arithmetic/source-gate checks passed. Report whitespace validation passed; no test suite was needed.

Preserved QA harness corrections: an initial1e-12 loss-addition assertion was too strict for separate FP32 scalar reductions (maximum observed discrepancy1.3141e-8); corrected to1e-6 relative tolerance. A later bookkeeping failure called `.tolist()` on already-list scales after latest tensor checks; corrected serialization and retained hashes immediately. This required a second latest custom-checkpoint hash read; best was hashed once. No backbone weight hash was performed. A model-ready exact-equality assertion was corrected for the0.152ms watchdog delay above. These were QA harness issues, not product/result failures.

Forecast comparison remains **INCOMPLETE**, with no matched-baseline advantage, incremental Phi-4 value, validation skill, profitability or generalization claim. No final frozen-weight fingerprint was reached; per-update frozen trainability/gradient checks are not full-weight equivalence proof. Historical read instability remains unresolved/user-accepted. Hourly-label historical models require canonical target replay and differ in inputs/capacity, preventing architecture-only attribution. A proposed continuation-time estimate is extrapolation, not guaranteed execution or permission. Overseer owns STATUS/integration; no further action follows from this PASS.

## Exact reviewed report and input digests

| Artifact | SHA256 |
| --- | --- |
| `MAIN/data/ltc-history-60d-v1/partitions.npy` | `724999c2cc155eee55a6afc3c65ec1a0d61d34741b7913b6233667eab31538a7` |
| `MAIN/data/ltc-history-60d-v1/validlabels.npy` | `0e059d263f2381e30b808fa737bf8fef6e05b865097f86d21f71ee0351d77868` |
| `MAIN/data/ltc-history-60d-v1/targets.npy` | `0bf0c59362224404057edaf083529b1e29b00ec79a85a3b09efa850da5a4c11a` |
| `MAIN/data/ltc-history-60d-v1/mean.npy` | `3d8de93ec01d0635e2d5ac8498b69fcf57fc109ab99813a554f0880a64d44ce0` |
| `MAIN/data/ltc-history-60d-v1/std.npy` | `9eb213ee08d4ba3d38b97e830a561049f9a4b2ba2b3b5c9aaa130dbbfce2330e` |
| `MAIN/data/ltc-history-60d-v1/fit_counts.npy` | `c18907c2fe15f78fe281212e564907c0f045c1ec72936ffbb7e2157f4ce9b50c` |
| `MAIN/docs/LTC_CONSTANT_ADAMW_RESULTS.md` | `f5d176b486e983ac4026dd7d59ca15a407b3b559bdcab24bff264e478518741a` |
| `MAIN/runs/ltc-highres/constant-adamw/analysis.json` | `de8d0ae786ec9b657aa766ad217e013ae5b742f9f3e49e3a88660297aae76d2d` |
| `MAIN/runs/ltc-highres/constant-adamw/checkpoint-summary.json` | `3d4d9c838a42db60376312105636ef284bb4b5df5b7864cb1d88bfff6ab7a8a8` |
| `MAIN/runs/ltc-highres/constant-adamw/budget-after-run.json` | `ed874d3c53ab2a936302dd0f241a3bd9ec875c9691b0cb3808950b8be32ffaca` |
| `MAIN/runs/ltc-highres/constant-adamw/postrun-cleanup.json` | `e198e1cf391f6fd91033fa2b02d341080c8f28da823168f16ff617c2e7dced1f` |
| `MAIN/runs/ltc-highres/constant-adamw/training-execution.json` | `ded6ea0ce5c2db4c38204d67c35d5f57feb0c8438a959e9102db094f74c0e696` |
| `MAIN/runs/ltc-highres/constant-adamw/training.route.json` | `2b8ac4d50869d1636237d919712decfdde885a5a3ba5349320bcf90e51941f35` |
| `MAIN/runs/ltc-highres/constant-adamw/training.identity.json` | `df88c395dfb1ba39c715e4f187116709bdddea8f75a083f88675059a620f70ac` |
| `MAIN/runs/ltc-highres/constant-adamw/code-receipt.json` | `64defd0e6a8b75a5fc3ad0ecd31fa0bf32169a5d102d17ffbfd0134b643730b1` |
| `MAIN/runs/ltc-highres/constant-adamw/schedule.json` | `0e27b354efcb96c22a30d2e37b75547418f3a515a32210ec26fe0f2bc7639626` |
| `RUN/updates.json` | `30428adf498dbca7cd6fffed1548b4c3c97d3ff2d41010972c43d0a0a8ab97bb` |
| `RUN/selection.json` | `d3c4abd431d5c5e54d7db492fdb9adb4e1b81ed299506f4117eb386cc6018732` |
| `RUN/hard-cap.json` | `980a1f26b62eb203fcebb9ff4e2eecbee4245623f1840b8517982e91f7177f33` |
| `RUN/manifest.json` | `980a1f26b62eb203fcebb9ff4e2eecbee4245623f1840b8517982e91f7177f33` |
| `RUN/progress.json` | `3da204f519f818a447d989b61e8390c47d3e057383e842e054590c8256091f8a` |
| `MAIN/data/ltc-history-60d-v1/metadata.json` | `9e93f0e12eafd4c6ce341b3c3919cd459644a2a2ff0d59fe42f84468bc2b5667` |
| `MAIN/runs/ltc-highres/constant-adamw/results-qa.task.json` | `ebc08ff295d62ee7d594c78dafa5675efa43bb5114b2b3791d86f913f501c988` |
| `MAIN/runs/ltc-highres/ltc-highres-constant-adamw-results-qa.route.json` | `db0412e5df29a86f72c15db89fdb44a64696e9fdabcd496a056fc76330b4f09a` |
| `/tmp/ltc-results-review.py` | `41dbe7dea734f364d82a687b811a3ae9c703bf3e80c00b590d7329ed41983971` |

Checkpoint-bound current source hashes were independently verified as follows:

| Source | SHA256 |
| --- | --- |
| `crypto_predictor/highres_full.py` | `1504a71968973bcb538bb168f5f57439177d612d36cf5b2e6e396b101a6f5002` |
| `crypto_predictor/highres_model.py` | `900e60d9cc17c839ed59951faa75049c3addde3bae297c7205c31eff25525bed` |
| `crypto_predictor/highres_features.py` | `a6f6bde6c279248ba2d29424344f2312d7e9ccdef998b3bfc3f22b5743621993` |
| `crypto_predictor/highres_contracts.py` | `3491b88ba8897abb65557097410cf21d1f965fdb8685aa3865985d103c785113` |
| `crypto_predictor/mean_variance.py` | `72bebfbe0602fab84ccc1f16dbc94ad6f62bf4629118d56d80a8fb64fd075ba0` |
| `crypto_predictor/phi4_schedule.py` | `9d103e75c4068bd0aa8c15c16c9e14881203f9407ea36536828b2dcab2b8836e` |
| `crypto_predictor/ltc_target_comparison.py` | `8416110167b483809269d9ee80b3377c78583c37be696131c0289f3e112a2d21` |
| `crypto_predictor/highres_memory.py` | `43a4387767ee8ee638daf825f19bb82b8f6944afeb5767a8a12a3c3891cae728` |
| `scripts/highres_probe.py` | `792901258e4e5e5fa279b5cd39791576a980db9fe071f5195695d2a7575c113c` |
| `scripts/phi4_probe.py` | `768cea01447f8db7f916af9f60607d6b1f5b88dc8164a2d34c76703ab11679d0` |
| `scripts/gpu_probe.py` | `39db0e27477feedbbb8f6d4f938af9b23d1163f00bdadf6bc306c04165d7d550` |
| `crypto_predictor/systems.py` | `da5cff23bf2caea46df3b72a535cd371533200fef4eed418ae00c8ab0ae12b5a` |

Review completed UTC: 2026-10-15T22:07:19.275468+00:00.
