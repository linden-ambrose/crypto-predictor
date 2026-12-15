# LTC cached endpoint alignment and common target comparison

The cached-source audit found no local timestamp, endpoint-selection, or target
formula defect. It found different close prices in the independently fetched
hourly and five-minute Coinbase responses. The upstream reason for this
cross-granularity or snapshot discrepancy is unresolved. Cache verification
does not establish which historical response is the unique trade-level truth.

The proposed comparison uses the verified five-minute store's exact closes at
T and T+h for every model. Existing predictions, intervals, sigma values, and
artifacts remain unchanged. Each copied record retains its original target,
original dataset identifier, file SHA-256 and line number. Independent QA and
the overseer's target decision remain prerequisites for launching the new fit.

## Cached evidence

The audit uses the same 4,176 fully matured 2025H1 origins and 12,528 cells per
model. Exact endpoints must be present and strictly before the validation end.
There is no nearest-price selection, forward fill, averaging, or prediction
rebasing. Comparing saved float32 target hashes against targets independently
recomputed from hourly prices verified all seven existing model variants.

| Horizon | Raw source differences above 1e-12 | Differences above 1e-6 | Maximum raw target difference | Maximum hourly float32 rounding |
| --- | ---: | ---: | ---: | ---: |
| 3h | 261 | 261 | 0.001587121974695297 | 6.089056592273323e-9 |
| 24h | 260 | 260 | 0.0015871219746953803 | 1.3462267689501317e-8 |
| 168h | 251 | 251 | 0.0015871219746947385 | 1.4449546059669416e-8 |

The audit JSON fields ending `gt_1e12` and `gt_1e6` denote absolute differences
greater than **1e-12** and **1e-6**, respectively. Stored canonical targets
recompute exactly from the verified five-minute grid. Float32 rounding is orders
of magnitude smaller than the largest raw-source disagreement.

At 2025-03-13 14:00:00 UTC (1741874400), the hourly candle opens at
1741870800 and closes at **88.28**. The final five-minute candle opens at
1741874100 and closes at **88.14**. Both therefore end at the same timestamp.
All twelve five-minute candles in this hour are present. None of their close
prices equals 88.28. The discrepant values occur in the raw JSON, rather than
being introduced by loaders or float conversion.

The hourly response was received on 2026-10-12 in
`raw/LTC-USD_1741651200_1742515200.json`, SHA-256
`5e9c5aa1f6594d661396590614d1004a9f767fcef717d45cb9ba1adceff2b9d6`.
The five-minute response was received on 2026-10-14 in
`raw/LTC-USD_1741866900_1741938900.json`, SHA-256
`8c4185a312cdda88f7ae3864b24e089a600f2c0eb61d7801ba0ee07a5f02ebf2`.
The bounded audit includes origin and endpoint opens, close timestamps, prices,
adjacent five-minute closes, all twelve hourly component closes, raw rows and
page provenance for the largest three and first two meaningful cases per
horizon. It deliberately omits response headers and cookies.

Hourly data version:
`4bd80fb1f99414adab71cd0b93b3aaa4cb6a933c3c718c1e0cb584f3fc28966a`.
Five-minute data version:
`b5d878af98fd44049d3b96d1c584000e5bf2b383e2f8b0c803712533e3db4a72`.
The complete hourly cache has ten missing hours; the five-minute cache has 180
missing buckets including context. Common-origin endpoints are individually
checked as observed, positive, and finite. Publication at close+60 seconds
remains an explicit assumption.

## API and artifacts

`audit_cached_targets(hourly_cache, five_cache, store_path, output_dir)` verifies
both immutable caches through their existing loaders and the approved feature
store through its integrity-checking loader. It writes `alignment.json`, returning
PASS or FAIL for local correctness. FAIL blocks comparison and fitting. Existing
alignment output is never overwritten.

`canonical_records(prediction_paths, store, alignment_report)` returns copied
legacy forecast records only after checking the passing audit's source, layout,
scaler and population identities, every saved forecast/endpoint/availability
timestamp, duplicates, complete per-model populations, and the original hourly
target hash. It changes only target and comparison provenance fields. The zero
baseline retains its saved zero forecast and interval and its losses are
recomputed against canonical targets.

`metrics(records)` returns `by_model[model_id][str(horizon)]` containing
`canonical_truth` and, when retained, `original_truth` dictionaries with n, MAE,
RMSE, interval score, coverage, and width. Gaussian NLL is computed only when
every record in a model/horizon has explicit finite positive sigma; quantile
intervals never imply Gaussian sigma. The interval alpha is 0.2, matching the
existing 80% intervals. Explicit raw `variance_floor_saturated` flags supply
floor saturation; calibrated sigma is not used to infer raw floor behavior.
Original-source metrics are reported separately, never used as common-truth
comparisons. Mixing canonical targets or model populations raises an error.

`paired_block_differences(records, block_hours=336, seed=7, repetitions=1000)`
uses paired, nonoverlapping chronological time-block resampling of absolute,
squared and interval losses. Gaussian NLL differences require explicit sigma
on both models. All model pairs use the same resampled blocks at each horizon.
Results contain a point difference and percentile 95% interval. Use 168-hour
blocks as a sensitivity check. Unequal final blocks retain their sample sizes;
few blocks and one training seed limit inference. This is a cluster bootstrap,
not an independent-row or moving-window bootstrap.

Read-only real-cache audit and copied comparison artifacts are under
`runs/ltc-highres/full-data-plan/targets/` in the main checkout:

- `alignment.json`: bounded endpoint evidence and cache/store identities.
- `canonical-legacy-predictions.jsonl`: 87,696 copied records, seven variants.
- `legacy-metrics.json`: canonical and original-source results kept separate.

No 2025H2 targets or scores were accessed, generated or compared. Different
historical feature representations and training budgets remain differences
between model experiments; common truth does not make those experiments
controlled architecture ablations. This implementation makes no new predictive
performance claim and launches no GPU job or market-data request.

## Field-validation correction after independent QA

Initial independent QA passed the cached raw-price diagnosis and matching-target
evidence, but rejected record validation: a complete 12,528-cell population
could contain one record whose four timestamps were shifted by 0.5 seconds.
The relative timestamp equations still held, and converting its key to integers
hid the error. This was a comparison-record validation defect, not a raw-cache
or label-formula defect.

The bounded correction requires all timestamp fields and horizon to be
nonboolean integral types before arithmetic or key conversion. An origin must
lie on the hourly UTC grid, forecast time must equal origin+60, the exact
endpoint must equal origin+horizon*3600, and label availability must equal
endpoint+60. Fractional or integral-valued floats, booleans and off-grid origins
are rejected. Regression coverage includes the original complete-population
0.5-second bypass. Public APIs and valid integer-record behavior are unchanged.

The original `targets/alignment.json` and copied real-cache artifacts are
preserved. Their embedded producer hash honestly identifies the initial
implementation that generated them. The correction changes only validation;
the cached-price evidence is reused rather than described as newly produced.
Replaying the 87,696 valid legacy records through the corrected validator
produced byte-identical canonical JSONL and identical metric dictionaries.
The read-only compatibility receipt is
`runs/ltc-highres/full-data-plan/targets-v2/field-validation-compatibility.json`.
It records both producer hashes and verifies that all original artifacts remain
unchanged. The raw cache audit was not rerun and no cache was refetched.

After integration, reproduce in a fresh output directory with:

```sh
.venv/bin/python -m crypto_predictor.ltc_target_comparison \
  --hourly-cache data/coinbase-ltc --five-cache data/coinbase-ltc-5m \
  --store data/ltc-history-60d-v1 --output runs/ltc-highres/full-data-plan/targets-recheck \
  --prediction-path runs/ltc-resume/baselines/baseline-predictions.jsonl \
  --prediction-path runs/ltc-first-real/small/predictions.jsonl \
  --prediction-path runs/phi4-bounded/training/predictions.jsonl
```
