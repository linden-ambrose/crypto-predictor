# Independent real-pilot QA

The QA worker owns only `tests/test_real*.py`, `tests/verify_real_metrics.py`,
and this report. Implementations were authored by separate data, baseline,
systems, and integration workers. Work was isolated in `.worktrees/pilot-qa`;
CPU checks used one numerical-library thread and no GPU workloads.

## Offline correctness gates

Eighteen new tests passed in 0.49 seconds with:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -p 'test_real*.py' -v
```

The full inherited-plus-pilot suite also passed independently:34 tests in
2.23 seconds via `python -m unittest discover -s tests -v` (CPU only).

Tests use small synthetic/offline fixtures. They verify:

- Raw candle parsing, dense hourly grids, no fill across missing bars, exclusive
  range end, identical/conflicting duplicates, OHLCV validity, raw SHA256 and
  manifest-version/schema/statistics tamper rejection and timezone validation.
- Candle-open to completed-close conversion, explicit close+60s assumed
  publication, alternate constant latency timing, exact log-return endpoints,
  missing origin/endpoint masks, causal trailing-volatility arithmetic,
  finite zero masked features, rejection of partial missing candles/grids.
- Appending and poisoning future candles preserve all earlier features,
  missingness and trailing volatility.
- Poisoning final Jul-Dec2025 inputs, targets, missingness, eligibility and
  volatility changes neither fitted state/calibration nor validation
  predictions/metrics. Poisoning validation does not change fitted state.
- Independent arithmetic reproduces observed-only matured-fit imputation
  means/scales, fit counts and latest endpoints despite masked large sentinels.
- Labels unmatured at the October fit cutoff and January training cutoff are
  excluded, including availability exactly at the cutoff. Changing calibration
  labels changes intervals but leaves coefficients/imputation/scales unchanged.
- Independently recomputed per-asset/horizon and pooled MAE, RMSE, coverage,
  width, interval score and counts; equal event sets across all three baselines;
  forecast and target chronology and ordered finite intervals.

These gates establish implementation correctness, not forecasting value.

## Actual data audit

The 24-hour historical HTTP sample was independently reviewed for BTC-USD
and ETH-USD. Each response had HTTP200, 25 descending six-value OHLCV rows,
including the requested end candle; the exclusive interval retained exactly
24 hourly opens. Raw response hashes matched both sample report and sidecar
request provenance. Prices respected OHLC ranges. This confirms observed API
timestamp/ordering semantics; actual historical publication times remain
unknown, and the 60-second lag is an assumption.

Full-cache audit passed independently across all 220 pages: raw and sidecar
hashes, HTTP200/source provenance, OHLCV validity, repeated-row consistency,
manifest digest, and observed/missing statistics. Expected hourly opens per
asset: 26304; observed:26296; missing:8. Both assets lack opens March4,2023
18:00-20:00 UTC and October25,2025 16:00-20:00 UTC. These gaps stay NaN;
their cause is not inferred. Cached holdout data was audited for provenance
and missingness without computing holdout forecast metrics.

Data version:
`40ac82549ca10016347472311f3376b979a7db92d86ff8adfeaa154b251689c6`.

Actual `runs/coinbase-pilot-reviewed` verification passed for all 77022 saved
validation forecasts: per-asset/horizon and pooled metrics, interval ordering,
same events across baselines, exact target endpoints, label maturation and
training/forecast chronology. No Jul-Dec2025 forecast rows exist in this run;
holdout-evaluation metadata is false. Validation valid counts pooled across
assets:8682 (3h),8640 (24h),8352 (168h), identical across the three models.
Every saved target was independently matched to the exact raw origin and
horizon-endpoint close prices (raw candle open = close timestamp minus3600),
with float32 tolerance. Missing raw candles were never substituted. Every
prediction dataset ID and recorded metadata version matched the raw cache
digest; forecast and label availability matched the configured 60-second lag.

Reproduce independent actual-artifact and raw-cache review:

```sh
.venv/bin/python tests/verify_real_metrics.py runs/coinbase-pilot-reviewed --cache data/coinbase-pilot
```

The first direct script attempt failed because its package import was not
resolvable from `tests/`; the verifier now derives required UTC cutoff dates
independently. The final direct command, including all raw target and dataset
ID crosschecks, passed in 7.10 seconds.

Descriptive pooled MAE for ridge vs zero return:0.0078268 vs0.0078452 (3h),
0.0236034 vs0.0234781 (24h),0.0606010 vs0.0576839 (168h). This does not justify
model promotion or a predictive-value claim. Interval coverage and width were
verified together; no paired time-block inference or trading-cost analysis
was performed.

## GPU review and scope

Read-only diagnostics use inspection commands and preserve failures; they
perform no driver/package changes. The systems-authored readiness probe
requires the canonical inherited GPU lock before device operations, executes
and synchronizes real CUDA matrix multiplication, then a local model forward,
backward and first Adam step. It checks finite encoder gradients/updates,
unchanged frozen backbone, ordered outputs, and records measured memory/time.
Probe uses a small local model, not the unspecified pretrained backbone,
and cannot establish that backbone's memory feasibility.

Stored diagnostic evidence was independently read: sandbox has no NVIDIA
device nodes and `nvidia-smi` exits 9; approved host inspection sees device
nodes and exits 0, identifying RTX5070, driver595.91.07, compute capability
12.0, total12227MiB and query-time free11243MiB. This supports restricted
sandbox device visibility as the original communication limitation; it does
not imply driver failure on the host. Main `.venv` remains CPU-only.

Actual systems-launched `runs/gpu-diagnosis/probe.json` passed independent
evidence review. The canonical main `.gpu.lock` was held through the launcher;
reviewed source rejects direct invocation before CUDA work. Recorded probe
and model SHA256 match final sources; probe source matched main, systems and
QA worktrees after refreshing the stale snapshot. Evidence records UTC time,
Git identity/dirty state, Python, configuration, success criteria and scope.
The matrix-product checksum was independently recomputed on CPU as510720.

Measured readiness:PyTorch2.7.1+cu128, CUDA12.8 build with sm120 support,
RTX5070 compute capability12.0; finite loss1.56099, encoder gradient norm
0.421831, encoder updated, frozen weights unchanged and four first-step Adam
state entries. Complete tiny float32 step took4.423 seconds; peak allocated
16.275MiB, reserved22MiB. Device query after the step reported777MiB used and
10990MiB free, including other desktop/device use. These figures apply only
to input shape1x3x3x4 and `small-local`, with
`external_backbone_tested=false`.

Environment invariance was independently checked using package metadata:
all15 main CPU requirements still match, including torch2.6.0+cpu and null
CUDA build; the requirements file hash matches recorded evidence. All26
separate GPU environment pins match `requirements-gpu.txt`, including
torch2.7.1+cu128 and NumPy2.2.6. QA inspected evidence and metadata only and
launched no GPU jobs. No GPU readiness blocker remains for this bounded
local probe; external-backbone identity and measured feasibility remain open.

No live orders, decision simulator or net-of-cost performance was tested.
BTC/ETH universe is fixed ex ante, but neither broad asset-selection nor
historical survivorship generalization is established. Validation observations
overlap across horizons; reported metrics are descriptive. No models are
promoted on this pilot alone. Final Jul-Dec2025 holdout remains unscored.
