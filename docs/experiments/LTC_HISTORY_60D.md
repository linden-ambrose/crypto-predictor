# LTC five-minute history representation v1

This milestone implements inputs and bounded feasibility, not a forecasting fit.
The source is Coinbase Exchange LTC-USD only, granularity 300 seconds. Raw UTC
open timestamps cover 2022-11-01 23:55 inclusive through 2026-01-01 exclusive.
Pre-2023 candles supply context only. Publication at close +60 seconds is an
assumption, not measured historical availability. Existing hourly and
three-summary-token experiments and checkpoints remain separate baselines.

At hourly origin T, disjoint constituent close-time intervals are concatenated
oldest first:

| Block | Close-time interval | Width | Buckets |
|---|---|---:|---:|
| E | (T−1440h,T−720h] | 6h | 120 |
| D | (T−720h,T−168h] | 3h | 184 |
| C | (T−168h,T−72h] | 1h | 96 |
| B | (T−72h,T−24h] | 15m | 192 |
| A | (T−24h,T] | 5m | 288 |

There are 880 buckets and 17,280 constituent closes. A source candle opens
five minutes before its close. The predecessor close at T−1440h is needed for
the earliest return. Boundaries are forecast-relative, never calendar groups.

Feature order is first, last, minimum and maximum adjacent five-minute log
return; sum of valid returns; square root of sum of squared valid returns;
mean log1p(five-minute volume); valid-return count / expected count;
cache-grid history hours capped at bucket duration; mean (high−low)/close.
Returns require both adjacent closes; missing candles never create bridged
returns. Cumulative return is a sum of observed returns even across gaps.
Structural coverage/history fields remain available. Other absent summaries
carry explicit missing flags.

Fit-only per-position/per-feature normalization excludes missing values;
standard deviation at or below 1e-8 becomes 1. Missing standardized values are
zero. Each bucket's ten values precede its ten missing flags, then the next
bucket: [B,880,20] → [B,17600]. No calendar or constant boundary features are
added. Eligibility requires the full cache grid, observed current close and
at least 95% valid adjacent returns across the 60-day window. Exclusions are
reported, not filled. Hashes bind layout, preprocessing and every persisted array.

The FP32 encoder is GELU(Linear(17600,5120)), followed by a residual
Linear(1024,5120)(GELU(Linear(5120,1024)(inner LayerNorm(u)))) and a separate
final LayerNorm. It has 100,629,504 parameters. Input weights use normal
standard deviation .001, residual output weights .00001; biases are zero.
Inner and final normalization parameters are distinct. The learned LTC identity
vector (normal standard deviation .02) is added to history; old scale identities
are absent. The actual backbone input is [history, learned LTC query], length 2.
Causal Phi-4 attention reads the final query. This is attention over two tokens,
not temporal attention over the original 880 positions.

Frozen microsoft/phi-4 revision
`2db69c1c3e91a05d2c64a3185acfbaf36f744e25` remains NF4 double-quantized with
BF16 compute and SDPA. No vocabulary logits or generation cache are requested.
The reviewed float32 mean/variance objective remains unchanged: the mean branch
backpropagates through Phi-4; variance receives detached query features and
detached squared residuals. Softplus variance floor is 1e-4 in standardized
units, uncertainty weight 1; separate clipping groups preserve gradient separation.
Target scales and initial variance are fitted only on eligible fit labels.

Hourly targets remain exact closes at T and T+3/24/168 hours. Fit ends July 2024,
development ends October 2024, calibration ends January 2025, validation ends
July 2025; each label matures before its partition cutoff. H2 2025 is audited
for data availability only. Persisted H2 input rows have no valid targets and
must never be scored or used for model selection.

Features are computed once using indexed causal summaries and 64-row chunks,
then memory mapped. Approximate maximum payload size is 1.16GB, not a copy per
worktree. Full-source hashing validates immutable raw and processed artifacts.

Authorized probes: complete actual encoder/backbone/Adam synthetic step and
checkpoint/reload, then fit-only real inputs for at most 300 seconds after
backbone loading. Microbatch 1 first; 2 only if measured whole-device headroom
passes. No offload, precision change, input shrink, long fit or holdout scoring.
The canonical shared-lock launcher and specifically approved host bridge are
required. A hard deadline and independently tested direct host STOP path are
prerequisites. CPU tests cannot establish actual GPU feasibility.

Future comparison requires approval of a measured schedule. Match eligible
validation origins and target semantics against preserved simple, small-model
and three-summary-token baselines; disclose changed source granularity and the
much larger encoder capacity. Attribute no gains solely to temporal resolution.
Use development-only selection, separate Q4 calibration, paired time blocks,
and an untouched H2 holdout. No profitability claim follows from forecast scores.
