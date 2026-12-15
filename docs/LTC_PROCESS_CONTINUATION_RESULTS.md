# Completed LTC process-telemetry continuation

The single authorized production continuation completed safely: exit0, full_comparison_complete=true,52 updates over13116 eligible fit origins/39138 valid cells. Selected checkpoint39 completed Q4-only calibration, H1canonical validation and prescribed in-job prediction replay. It does **not** beat the zero-return point baseline on H1at any horizon; improvement versus initialization is not evidence of forecast skill or profitability. H2final holdout remains unscored.

## Provenance and execution

Task `ltc-highres-process-continuation-training`; actual systems operator `/root/telemetry_systems`, actual/requested `gpt-6.1-sol`/medium, client0.163.0, genuine session `01a15141-825d-7d32-b52c-3ac2f54e8cc1`. The effective route was offline `fallback:no_key`, provider attempts0. No API retry, GPU retry, automatic extension, extra probe or scratch promotion occurred.

Current binding/developer-admission STANDARD review authority is recorded separately in `code-review-exception.json`. Same-experiment scientific code/results review authority is the exact existing full-data-plan and constant-AdamW records referenced with hashes in `review-authorization-evidence.json`. These are scoped authorizations; actual STANDARD review is not an advanced model and global floors/policy remain unchanged. Code binding received distinct independent PASS and normal signed registration before the approved fixed host launch.

Fixed entry: `ROOT/.venv-backbone/bin/python ROOT/runs/ltc-highres/process-continuation/approved_training_once.py`; reviewed host SHA256 `c529792d2ff239f1c627ab281dbeb5a62a8efc2550c4ae0b1932f57ca868aee9`. The entry invoked canonical `scripts/gpu_job.py` with shared project `.gpu.lock`, fixed plan and exact five-key code receipt. Original sourceCP27/latest and best26 were the only parents; scratch update30 was never an input. Exact13 core/telemetry dependencies and the separately pinned approved old adapter remained unchanged.

Host wall time 2356.006853s (2026-10-19T03:56:25.704616+00:00 to 2026-10-19T04:35:41.711469+00:00); recorded run elapsed 2349.222756s, model load 87.618709s. NEW limits were2400s train/development,3600s overall,3590s process plus10s cleanup reserve. All phases completed inside those limits. New accumulated training-update time1408.697648s, full DEV time221.079305s, and checkpoint time113.129187s. These are differences from the originalCP27 phase counters; saved cumulative counters include earlier CPU work and must not be mistaken for this window's runtime.

Historical parent deadlines are retained verbatim in continuation lineage: started5714.359460475, train_end11827.301332973, overall_end13764.359460475. The new window began309165.935298041 with overall_end312755.935298041; the completed latest snapshot has train_end=null because no fit/DEVwork remains. This does not authorize another window or credit unused historical time. Prior failed continuation and telemetry scratch artifacts/windows remain separate.

## Checkpoints, gradients and development selection

Seed7, microbatch1, effectivebatch256; native GPU accumulation, unchanged FP32CPUAdamW moments/rates, no clipping/scheduler, unchanged loss/detach/precision/scalers/model. Remaining6204 origins/25 updates28–52 completed exactly. Tail52 contains60 origins/178 valid cells,60 microsteps, cumulative examples13116. Saved required gradient/group norms and update prefixes remain finite/nonzero; prefixes do not prove that every tensor element changed. No backbone gradient was allowed. Both final frozen fingerprints equal `dce0a6bae79aecec4085dd026f8a2599022e427b6f2fd5ce811f9f60dd04ecde`.

| DEV update | Standardized point half-MSE | Selected at that boundary |
| --- | ---: | --- |
| 0 | 0.992755978334 | True |
| 13 | 0.540350746613 | True |
| 26 | 0.524113181981 | True |
| 39 | 0.483056373526 | True |
| 52 | 0.509713479023 | False |

Every DEV event uses all2205 origins/6429 valid cells. Earliest-best rules select39, not final52. Selected39 reduces initialization point loss by51.341882%, but exceeds DEVzero-return0.48104795667502626 by0.00200841685138184 (0.417509% worse). The fixed existing DEVzero comparator `ROOT/runs/ltc-highres/gpu-continuation/dev-zero-baseline.json` uses the same saved training-only scales/population; its arithmetic was reused without another model/data run. Neither initialization reduction nor DEVselection is a held-out skill result.

Original parent hashes after execution match their immutable pins:

- Original latest.pt: `44000843118204ce0ce798d5992e9bb788a5df0c7dcab38630ae63548d0dd6d6`.
- Original best.pt: `bf327b39b53d306b28267cebb22d78991e51f7fc07b13f4df3cb1434ab6bd3b6`.

- New latest.pt: `254cb7cfa473b7f886a06283c21eaab17d30d08688702ccb01b765b67b469696` (52).
- New best.pt: `aa269776f35100c1105be3635bdca6ec73ae50f5b870ca65ddd02721f89db937` (39).

## Matched H1point comparison

All rows below use4176 identical canonical H1validation origin/horizon cells per horizon. MAE/RMSE are log-return units. Raw/calibrated forecasts share point means, so calibration cannot alter point errors. Archived calibrated baselines retain their original calibration provenance. Source comparisons use canonical truth rather than archived original truth; these historical models differ in inputs/capacity/training, so differences are not controlled architecture-only or incremental-Phi4 estimates.

| Horizon h | Model | MAE | RMSE |
| ---: | --- | ---: | ---: |
| 3 | zero_return | 0.01161791 | 0.01695064 |
| 3 | ridge | 0.01156899 | 0.01697957 |
| 3 | trailing_volatility | 0.01161791 | 0.01695064 |
| 3 | small-seed7-calibrated | 0.01163954 | 0.01705100 |
| 3 | phi4-bounded-seed7-calibrated | 0.01237573 | 0.01774920 |
| 3 | highres-phi4-seed7-calibrated | 0.01202089 | 0.01728978 |
| 24 | zero_return | 0.03401729 | 0.04788773 |
| 24 | ridge | 0.03425406 | 0.04820336 |
| 24 | trailing_volatility | 0.03401729 | 0.04788773 |
| 24 | small-seed7-calibrated | 0.03469144 | 0.04892468 |
| 24 | phi4-bounded-seed7-calibrated | 0.03491954 | 0.04922332 |
| 24 | highres-phi4-seed7-calibrated | 0.03484493 | 0.04843410 |
| 168 | zero_return | 0.07970129 | 0.10285592 |
| 168 | ridge | 0.08867096 | 0.11140890 |
| 168 | trailing_volatility | 0.07970129 | 0.10285592 |
| 168 | small-seed7-calibrated | 0.08877904 | 0.11166239 |
| 168 | phi4-bounded-seed7-calibrated | 0.07935731 | 0.10298747 |
| 168 | highres-phi4-seed7-calibrated | 0.08117093 | 0.10331099 |

New highres point MAE and RMSE are worse than zero-return at all three horizons. Compared with ridge and the small model, the new point forecast is worse at3h; other differences vary by metric/horizon and uncertainty remains substantial. The weekly point advantage over those two nonzero baselines does not beat zero-return and does not isolate backbone value.

## Uncertainty and Q4calibration

Calibration used only Q42024:2204 origins/6423 matured cells. It froze per-horizon sigma factors 0.9174103523, 1.0445789469, 1.2721872683. H1validation then produced25056 raw+calibrated records (4176×3×2). No H1factor fitting or H2scoring occurred. Nominal interval coverage is80%; Gaussian NLL can be negative for continuous densities and is not profit. Raw variance-floor saturation was0 at every horizon.

| Horizon h | Variant | Gaussian NLL | Coverage | Mean width | Interval score | Mean sigma |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 3 | raw | -2.63073070 | 77.6820% | 0.03460538 | 0.05978174 | 0.01350136 |
| 3 | calibrated | -2.56974631 | 74.4253% | 0.03174733 | 0.06033006 | 0.01238629 |
| 24 | raw | -1.54192874 | 75.6944% | 0.09295845 | 0.17530872 | 0.03626793 |
| 24 | calibrated | -1.57075662 | 77.0833% | 0.09710244 | 0.17449097 | 0.03788472 |
| 168 | raw | -0.76505739 | 68.7261% | 0.21123784 | 0.38299379 | 0.08241488 |
| 168 | calibrated | -0.83883560 | 79.8611% | 0.26873409 | 0.36960634 | 0.10484716 |

Calibrated coverage74.43%/77.08%/79.86% at3h/24h/168h shows undercoverage at the shorter horizons. Q4calibration worsens3hH1coverage/NLL and improves longer-horizon interval results; this is not uniform calibration success. The degenerate zero-return interval has zero width, so its poor interval score does not establish point skill or useful uncertainty against nondegenerate baselines.

| Horizon h | Comparator | Coverage | Width | Interval score | Gaussian NLL if saved |
| ---: | --- | ---: | ---: | ---: | ---: |
| 3 | ridge | 80.3879% | 0.03540422 | 0.06055237 | not defined/saved |
| 3 | trailing_volatility | 81.0824% | 0.03900671 | 0.05864243 | not defined/saved |
| 3 | small-seed7-calibrated | 79.5019% | 0.03427235 | 0.05932414 | -2.6512753 |
| 24 | ridge | 78.5441% | 0.10454340 | 0.17845312 | not defined/saved |
| 24 | trailing_volatility | 78.4243% | 0.11032762 | 0.17566421 | not defined/saved |
| 24 | small-seed7-calibrated | 77.3228% | 0.10051221 | 0.17813081 | -1.5731559 |
| 168 | ridge | 84.1475% | 0.31561098 | 0.39494448 | not defined/saved |
| 168 | trailing_volatility | 78.8554% | 0.29189946 | 0.39631360 | not defined/saved |
| 168 | small-seed7-calibrated | 81.9205% | 0.29586089 | 0.39927034 | -0.77861193 |

## Paired-block uncertainty

The prescribed paired nonoverlapping UTCcluster bootstrap uses336h blocks, seed7,1000 repetitions, with168h sensitivity saved separately. Differences below are NEWcalibrated minus comparator; lower is better, and point differences equal raw differences. Brackets are95% intervals. Few blocks, one seed and overlapping outcomes limit interpretation; weekly sensitivity does not remove dependence. These intervals are descriptive evidence, not an automated promotion decision.

| h | Comparator | ΔMAE [95%] | ΔMSE [95%] |
| ---: | --- | --- | --- |
| 3 | zero_return | 0.00040298281 [0.00024837635, 0.00057545168] | 1.1612189e-05 [7.2687656e-06, 1.6068245e-05] |
| 3 | ridge | 0.00045189541 [0.00030573896, 0.0006171398] | 1.0630803e-05 [5.5337086e-06, 1.5475681e-05] |
| 3 | trailing_volatility | 0.00040298281 [0.00024837635, 0.00057545168] | 1.1612189e-05 [7.2687656e-06, 1.6068245e-05] |
| 3 | small-seed7-calibrated | 0.00038135125 [0.00024331449, 0.00053865449] | 8.1998464e-06 [4.1592757e-06, 1.2971011e-05] |
| 24 | zero_return | 0.00082763838 [0.00021600833, 0.0015066626] | 5.262799e-05 [-6.4697392e-06, 0.00011275593] |
| 24 | ridge | 0.00059087064 [-0.00066881107, 0.0019750985] | 2.2297926e-05 [-0.00014465881, 0.00017574845] |
| 24 | trailing_volatility | 0.00082763838 [0.00021600833, 0.0015066626] | 5.262799e-05 [-6.4697392e-06, 0.00011275593] |
| 24 | small-seed7-calibrated | 0.00015348899 [-0.0013670046, 0.00166037] | -4.7761934e-05 [-0.00027774313, 0.00013342382] |
| 168 | zero_return | 0.0014696402 [-0.0049782843, 0.0083318349] | 9.3820098e-05 [-0.0014382159, 0.0016719556] |
| 168 | ridge | -0.0075000258 [-0.02340812, 0.006009993] | -0.0017387822 [-0.0069834187, 0.0021402261] |
| 168 | trailing_volatility | 0.0014696402 [-0.0049782843, 0.0083318349] | 9.3820098e-05 [-0.0014382159, 0.0016719556] |
| 168 | small-seed7-calibrated | -0.00760811 [-0.025196652, 0.0077766784] | -0.0017953299 [-0.0077882591, 0.0027042104] |

| h | Nondegenerate comparator | Δinterval score [95%] | ΔGaussian NLL [95%], if defined |
| ---: | --- | --- | --- |
| 3 | ridge | -0.0002223022 [-0.001156872, 0.00075424242] | not defined/saved |
| 3 | trailing_volatility | 0.0016876303 [0.00052453723, 0.0028950805] | not defined/saved |
| 3 | small-seed7-calibrated | 0.0010059265 [0.00022988086, 0.0018942142] | 0.081528947 [0.024260046, 0.1464538] |
| 24 | ridge | -0.0039621483 [-0.013089148, 0.0050219804] | not defined/saved |
| 24 | trailing_volatility | -0.0011732375 [-0.0076449449, 0.0054700736] | not defined/saved |
| 24 | small-seed7-calibrated | -0.0036398427 [-0.013666116, 0.0046067659] | 0.0023992771 [-0.065300169, 0.069664141] |
| 168 | ridge | -0.025338144 [-0.11388916, 0.046580164] | not defined/saved |
| 168 | trailing_volatility | -0.026707258 [-0.067059192, 0.013664168] | not defined/saved |
| 168 | small-seed7-calibrated | -0.029664002 [-0.14495989, 0.056940831] | -0.060223678 [-0.27800088, 0.12340385] |

At3h the new forecast has worse paired point errors than zero/ridge/small and worse interval score than trailing volatility/small. At24h the point MAE difference versus zero is positive while its MSE interval crosses zero; many other24h and168h comparator intervals cross zero. There is no demonstrated consistent forecast advantage, no trading/backtest claim, and no evidence here of net profit or generalization beyond this fixed validation period.

## Memory, telemetry and cleanup

16743 genuine consecutive samples, zero errors. Sampled peak used9820MiB and conservative total-minus-actual-free10280MiB stayed below11100MiB; minimum actual free1947MiB exceeded512MiB. Peak torch reserved was9198MiB. Max query duration0.285842s; max completion gap0.568446s; max observed first-consumer receipt age0.699204s; publication-start→consumer upper bound0.699185s. These are first-consumption observations, not exact maxima at every guard call or exact commit latency. Measurements lie within request/completion intervals and sampling can miss brief spikes. The historical thread-staleness root cause remains unconfirmed.

Final fresh post-GPU query passed. Sampler worker exited-15 under normal SIGTERM; workerPID1647612 and launcherPID1647277 were absent afterward, the canonical shared lock was reacquired/released, and a supported read-only host GPUcompute query returned no rows. No extra GPU run was used for cleanup. Original27/26 hashes were checked once after execution; no post-run official-weight rehash was repeated beyond the prescribed in-job fingerprint.

## Evidence and review boundary

Run artifacts: `runs/ltc-highres-process-continuation/training/{manifest.json,latest.pt,best.pt,updates.json,selection.json,calibration-raw.jsonl,calibration.json,predictions.jsonl,qa-selected-predictions.json,metrics.json,paired-blocks.json,canonical-comparison.jsonl,continuation-window.json}`. Root `runs/ltc-highres/process-continuation/` contains signed routes/identities/code receipt, execution/job log, training-summary.json, training-cleanup.json, frozen hashes and scoped review-authorization evidence. SHA256s of key noncheckpoint artifacts are retained in training-artifact-hashes.json; checkpoint hashes are above. Existing unchanged numerical/telemetry/GPUprobe evidence was reused; only seven focused new-binding tests and the separately reported adversarial binding review preceded production. In-job prescribed prediction replayPASS is independent authored evidence, not a second model-training run.

Independent final artifact/scientific review is separately registered as `ltc-highres-process-continuation-results-qa`; the overseer owns shared STATUS/integration. No live orders were placed and this run authorizes no further training or holdout use.
