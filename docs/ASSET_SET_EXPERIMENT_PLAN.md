# Later matched asset-set experiment — proposal only

Prerequisites: completed independent dataset QA, actual configuration-specific GPU
feasibility and a separately approved measured training schedule. No run is started
or budget granted by this proposal. Preserve selected39/latest352 and all results.

| Arm | Asset context | Trainable attention |
| --- | --- | --- |
| A independent | Same shared set model applied at N=1 to every available asset | none |
| B joint | One synchronized available-asset set at each origin | none |
| C joint Q/K | Identical synchronized sets | rank8 Q/K only, alpha8/dropout0 |

Use the new position-free path for all three arms, with the same encoder, stable
registry, identities/token normalization, heads, losses, target scales, preprocessing,
base checkpoint/quantization, initialization seed and clipping/AdamW settings.
Arm A is shared across coins but has no cross-asset context. It is not a separate
model fitted for every coin. No arm uses global query tokens or RoPE/asset positions.
C adds5324800 Q/K adapter parameters at full Phi-4 dimensions; disclose this capacity
and compute difference. Initial adapters preserve B's forward when all other
trainables are identical. The preserved LTC-only model is a supplementary historical
comparison, not a controlled attention-only arm because training exposure differs.

Use identical eligible timestamp/asset/horizon validation cells, canonical five-minute
labels and source histories. A processes each asset of the same timestamp independently;
B/C use the complete contemporaneously available set. Inputs are chosen from historical
availability, never future target validity. Target-invalid assets may still provide
context to B/C. Normalize each effective update over actual valid supervised cells;
match supervised exposure and data order across arms where practical. Report input
context exposure, optimizer updates, wall time and asset-specific counts separately.
Do not manufacture equivalent all-to-all context by accumulating independent sets.

All arms use fit beforeJuly2024, developmentJuly–September2024,
calibrationOctober–December2024, validationJanuary–June2025. H2 final holdout remains
unscored. Per-asset bucket/feature normalization and horizon scales are fit-only;
exact endpoint availability purges apply at every cutoff. Development has already
been inspected repeatedly and is not a fresh test. Prespecify initialization eligibility,
evaluation intervals and earliest-tie checkpoint selection using development point
loss only. No validation-dependent tuning, added seeds or model selection.

After selection, fit the prescribed uncertainty calibration only onQ42024 and save
its parameters/provenance separately. Evaluate raw and calibrated predictions once
on the matchedH12025 cells. Report asset/horizon MAE,RMSE,GaussianNLL (separate from
the detached training surrogate), predictive sigma,80% Gaussian central interval
coverage/width and variance-floor saturation. Prespecify saturation tolerance in
standardized units. Give per-asset and macro means; do not weight long-lived coins
as independent evidence merely because they have more history.

Use paired time-block loss differences, resampling common timestamp blocks jointly
across assets with lengths accounting for168h overlapping labels; report sensitivity
and limited effective sample size. Correlated coins and overlapping hourly origins
are not independent observations. The deliberately chosen market set is not a
survivorship-free universe. No profitability, unseen-asset generalization or broader
market transfer follows from forecast metrics. Separate implementation validity,
uncertainty calibration, forecasting skill and incremental contribution of joint
attention/adapters.

A measured schedule must retain the actually demonstrated set size and memory
headroom. IfN12 is untested or fails, obtain approval for a specific remedy rather
than silently replacing the requested architecture or shrinking the comparison.
