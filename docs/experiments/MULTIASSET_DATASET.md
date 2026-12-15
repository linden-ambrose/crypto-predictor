# Coinbase own-history dataset expansion

Dataset-only milestone; no training or model/embedding changes. Candidates are
LTC/BTC/ETH/BCH/XRP/ADA/DOGE/LINK/SOL/AVAX/DOT/ATOM, exactly Coinbase Exchange USD
spot products. This deliberately selected set is not survivorship-free. Existing
LTC inputs/results and checkpoints39/352 are immutable historical artifacts.

Shared contract: crypto_predictor/multiasset_contracts.py. Ingestion exports
`load_asset_grid(cache_root, product_id)` returning the established HighResGrid
with asset/product/venue/provenance metadata. Registry JSON and acquisition
manifest distinguish observed first candle from verified listing date. Unsupported,
failed and insufficient histories are explicit statuses, never substitutions.
New source requests stop at2025-07-01T00:00:00Z; no final-holdout retrieval/scoring.
Matching verified prior pages may be reused read-only after hash/scope validation.

Forecast origins begin2019-01-01 or later available60-day history. Earliest context
opens at2018-11-01T23:55:00Z (the predecessor close is2018-11-02T00:00Z). Later-listed markets
must accumulate their own complete cache-grid60-day lookback; no invented
prelisting history. Five-minute granularity, hourly origins, exact880 buckets,
10features+10flags,17,600 input dimensions and3/24/168h targets are unchanged.

All assets share fit<July2024, DEV July–September2024, calibrationQ42024 and
validationH12025. Labels mature at endpoint+assumed60s strictly before their
partition cutoff; forecast is origin+60s. DEV has been inspected repeatedly and
is not a fresh test. No H22025 target materialization/scoring in this milestone.

Before bulk: identity and bounded early/late samples, availability limitations,
request/candle/disk/time estimates, reused pages and immutable manifest. Every
actual HTTP attempt (including metadata, failures/retries) consumes the shared
35,000-attempt milestone budget. Existing bounded rate policy applies. If the
estimate exceeds it, publish reduced staged plan and stop before bulk.

Feature building reuses the reviewed underlying FeatureBuilder formulas, with
per-asset chunks/memmaps and bool missing flags. Fit preprocessing only on eligible
fit origins with matured labels; save counts/scales/provenance. No normalized
cross-asset concatenation or GPU feature construction. Exclusions and CPU/RAM/disk
costs must be recorded. Dataset completion is reported separately from executable
implementation completion or partial acquisition.

Future experiment proposal only: compare preserved LTC-only selected39 model with
a shared model trained on eligible expanded assets, evaluated on LTC and each
other asset. Requires a separate reviewed asset-identity/model adaptation and
approved compute budget. Use canonical per-asset targets, matched eligible cells,
asset/horizon and macro metrics, uncertainty scores/coverage and time-block
comparisons preserving cross-asset dependence. Disclose unequal history, compute,
resolution/capacity/asset exposure; no gains or profitability assumed.

## First pooled training proposal (not authorized to launch)

A: preserve the selected Litecoin-only update39 model and archived predictions;
do not substitute latest352. B: one shared encoder/frozen officialPhi4/mean-variance
head model trained across eligible assets, with explicit separately reviewed asset
identity mapping. No existing LTC embedding is silently broadcast to other coins.
Initialize B trainables reproducibly with seed7; disclose that A and B differ in
history, asset exposure and training/selection compute. This is not a controlled
architecture-only comparison or evidence of beneficial transfer.

Initial proposed B budget:52 optimizer updates, effectivebatch256, microbatch1,
same reviewed loss/precision/constant rates, deterministic asset-balanced sampler.
This is a fixed-update pilot, not a complete expanded-dataset epoch. DEV selection
at initialization and updates13/26/39/52, minimum macroasset standardized point
loss, earliest ties; initial checkpoint eligible. No validation peeks or tuning.
Future actual runtime must be estimated/approved after the separate asset-identity
model amendment; dataset-only milestone does not authorize this training.

After selection fit per-asset calibration onQ42024 only. Evaluate B on LTC and
separately each other eligible asset, reporting perasset/horizon MAE/RMSE,Gaussian
NLL,coverage,width,sigma and floor saturation; equal-asset macro summaries retain
individual results. Compare A vs B on LTC using canonical five-minute targets and
identical eligible cells, recomputing preserved A metrics rather than reusing
published scores with different labels. Asset-specific simple baselines provide
comparators for coins never forecast by A. Time-block resampling must preserve
cross-asset dependence and overlapping horizons. H22025 stays untouched until a
separate final-evaluation decision. Repeatedly inspected DEV is not a fresh test.

Preprocessing remains per-asset fit-only here. Pooled normalization, extra seeds,
horizon additions, peer inputs and broad tuning are separate future questions.

## Observed API boundary behavior

The bounded late samples requested a half-open window ending2025-07-01, but
Coinbase returned an end-inclusive candle opening exactly at that boundary.
Raw responses are preserved unchanged with provenance; overflow is counted and
excluded before source-grid/feature/target construction. This is not a claim
that no out-of-scope bytes arrived. No H2-origin features, labels, outcome
analysis or scores are produced. Held-out caches/results remain separate.
