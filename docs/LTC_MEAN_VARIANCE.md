# Litecoin accuracy-first mean/variance objective

Implemented and independently approved for the exact loss/head and direct
integration scope. Reviewer is STANDARD gpt-6.1-sol/medium under the user's
explicit task-scoped exception, distinct from the implementation worker.
Global model maps, QA floors, permissions and GPU controls are unchanged.
Formal evidence: runs/ltc-mean-variance/{formal-approval.json,
formal-review-exception.json,integrated-hashes.json}; [review](QA_LTC_MEAN_VARIANCE.md).

## Output and gradient meaning

Select `output_mode="mean_variance"` in NumericalAttentionModel or
Phi4ForecastModel. Heads return standardized `(mu,rho)`; variance_from_rho
produces v=softplus(rho.float())+variance_floor and sigma=sqrt(v).
Mean and variance heads have separate weights. Mean receives differentiable
features through frozen Phi-4; variance receives detached shared features.

Loss in float32, selected valid cells only:

```
e = target.float() - mu.float()
point = 0.5 * e.square()
uncertainty = 0.5 * (log(v) + e.detach().square() / v)
total = masked_mean(point + uncertainty_weight * uncertainty)
```

Empty valid batches and nonfinite valid values are errors. Invalid NaN/Inf
labels/predictions are selected out before arithmetic. No global gradient
clipping couples branches. Variance cannot attenuate mean/encoder gradients.
Initial uncertainty_weight=1.0 and positive standardized variance_floor=1e-4:
minimum raw sigma is0.01 times saved horizon RMS. Variance weights initialize
zero, bias inverse-softplus near empirical centered variance of standardized
matured fit targets. Fixed horizon RMS scales, feature preprocessing and initial
variance use fit data only. Checkpoints retain scales, floor, configuration,
trainable state and preprocessing; frozen backbone weights remain external.

Historical model defaults remain quantile for backward compatibility; old
`crypto_predictor.ltc_pilot small` and quantile checkpoints/artifacts are retained.
The new active experiment entrypoint is `crypto_predictor.ltc_mean_variance`.

## Evaluation and chronology

Saved means and sigmas are converted to original log-return units. Sigma is a
predictive standard deviation, not an interval half-width or guaranteed bound.
Normal80% intervals are mu +/-1.2815515655*sigma. Report mean MAE/RMSE,
Gaussian NLL including its normalizing constant, mean sigma, coverage/width,
and existing proper quantile/interval scores separately from training surrogate.
Calibrated intervals are optional; multiplicative sigma factors fit only October–
December2024, with raw and calibrated outputs separate. No future-price display
or expected-price claim. Baseline Gaussian NLL remains absent when no Gaussian
forecast was specified. Paired336h calendar blocks account for overlapping labels.

Preserve fit before July2024, dev July–September2024, calibration Q4 2024,
validation H1 2025 and untouched final H2 2025. Development POINT loss selects
checkpoints. Identical mature3/24/168h common validation origins and dataset must
match saved baseline records; mismatch rejects the run. No fills or other assets.

Budget/specification: [LTC_MEAN_VARIANCE.md](experiments/LTC_MEAN_VARIANCE.md).
Seed7; fixed optimizer/budget, no sweep. Phi4 batch1/accumulation256 has a1800s
training wall cap; if no full epoch finishes there is no selected checkpoint or
scored result and the failure reports incomplete_time_cap. This may be a practical
runtime limit; do not silently change data/batch/budget to manufacture a comparison.

## Actually verified and current gates

50 focused/relevant legacy checks passed in worker and independent review.
Independent analytic derivatives, extreme masked values and five Adam updates
with uncertainty weights0 versus10000 passed gradient/update invariance checks.
Synthetic heteroscedastic learning is implementation evidence, not Litecoin skill.
Exact integrated source passed23 objective/pipeline tests. No full suite rerun.

The existing real-data producer now has formally registered independent data
approval under the separate user-authorized STANDARD data/GPU artifact exception:
[existing evidence review](QA_LTC_EXISTING_EVIDENCE.md). The completed GPU probe
passed review without relaunch. Scoped signed approval must be consumed with
`--router-config runs/ltc-first-real/scoped-config.json`; default/wrong config
continues to reject mismatched approvals. This narrow consumer fix passed15
focused tests and independent review: [consumer QA](QA_LTC_APPROVAL_CONFIG.md).
The first real small-model run completed; frozen-Phi4 hit its1800s cap before
a complete epoch/checkpoint, so no Phi4 validation result exists.
[Actual outcomes](LTC_FIRST_REAL_RESULTS.md) and [artifact QA](QA_LTC_FIRST_REAL.md)
record this partial comparison; no forecasting promotion or profitability claim
follows. A revised explicitly bounded Phi4 schedule is needed before another run. The original loss-only exception remains separate.
Current one-step GPU evidence is in LTC_MEAN_VARIANCE_GPU.md.

## Reproduction

From repository root, existing environments only:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_mean_variance.py tests/test_ltc_mean_variance.py
.venv/bin/python -m crypto_predictor.ltc_mean_variance --help
```

Independent data approval is now registered. For new authorized reproduction,
use fresh output directories; preserve runs/ltc-resume/baselines:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m crypto_predictor.ltc_mean_variance --cache data/coinbase-ltc --baseline-predictions runs/ltc-resume/baselines/baseline-predictions.jsonl --variant small --router-config runs/ltc-first-real/scoped-config.json --calibrate --output runs/ltc-mv-small-seed7
```

Phi4 runs belong to systems through approved host execution and the shared lock:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv-backbone/bin/python scripts/gpu_job.py --nonblocking -- .venv-backbone/bin/python -m crypto_predictor.ltc_mean_variance --cache data/coinbase-ltc --baseline-predictions runs/ltc-resume/baselines/baseline-predictions.jsonl --variant phi4 --weights weights/phi4 --router-config runs/ltc-first-real/scoped-config.json --calibrate --output runs/ltc-mv-phi4-seed7
```

Optional --calibrate changes only calibration-period fitting, never validation
model selection. GPU probe command/evidence and used output are in its report;
do not rerun against an existing output. No dependencies, drivers or other service
purchases were introduced.
