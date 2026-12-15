# Phi-4 numerical token contract

Historical BTC/ETH packing specification; retained for reproducibility. The
active forecasting pilot is Litecoin-only: docs/experiments/LTC_ONLY.md supersedes
this two-asset design for new experiments. Existing memory probes remain fixtures.

`Phi4ForecastModel.forward(features, missingness, context_tokens=16,
asset_ids=None)` wraps the frozen hidden-state component of Microsoft Phi-4.
The caller owns the fixed checkpoint/revision, loading, quantization and device
placement. This token change does not change the backbone or its causal attention.

## Packing and identity

Inputs have shape `[batch, assets, scales, features]`. Each asset/scale cell
produces one hidden-size token: a learned linear projection of numerical values
concatenated with explicit missingness flags, plus asset-identity and
scale-position embeddings. Masked values are replaced by zero before projection;
observed nonfinite values are rejected. A fully missing cell retains its token
and missingness flags.

`context_tokens=None` emits every cell exactly once, without repetition or
padding. Natural context requires between 1 and 64 cells (`assets * scales`);
inputs exceeding 64 cells fail instead of silently dropping history. The cap
counts numerical context only; one query per input asset is appended afterward.
The default remains `16`. Explicit `16`, `32`, and `64` retain the existing memory
probe behavior: cycle the complete flattened cell sequence to that context
length, rejecting budgets shorter than the cell count. Repetition contributes
no additional observations or history.

Packing is asset-major, with scales in the caller's input order. For the real
Coinbase pilot the stable identity vocabulary is **BTC-USD = 0, ETH-USD = 1**.
Real-data callers must supply these IDs explicitly, as `[assets]` or
`[batch, assets]`, aligned with feature rows. A reordered ETH/BTC input therefore
uses IDs `[1, 0]`. The compatibility default `asset_ids=None` assigns row indices;
it cannot infer symbol identity or repair a reordered/subset real-data input.
The same supplied IDs select both the context asset embedding and the readout
query. Outputs follow the input asset order.

The pilot scale order is newest to oldest: the latest 3 hourly returns, the
preceding 21, then the preceding 144, corresponding to cumulative lookbacks
`(3, 24, 168)`. These are disjoint causal historical buckets available at the
forecast origin, not future windows. The wrapper preserves this order and adds
scale indices `0, 1, 2`; it does not sort, timestamp or validate availability.
Within each bucket, `real_features._windows` orders observations oldest to
newest, which defines the first/last return columns. At origin row `t`, the three
return-index ranges are `[t-2, t]`, `[t-23, t-3]`, and `[t-167, t-24]`.
Callers must enforce completed observations, availability cutoffs, causal feature
construction and training-only preprocessing as specified in
`ARCHITECTURE.md` and `DATA_PILOT.md`.

For two assets and three scales, natural mode sends this eight-token sequence:

| Position | Token |
| --- | --- |
| 0 | BTC scale 0: latest 3 hours |
| 1 | BTC scale 1: preceding 21 hours |
| 2 | BTC scale 2: preceding 144 hours |
| 3 | ETH scale 0: latest 3 hours |
| 4 | ETH scale 1: preceding 21 hours |
| 5 | ETH scale 2: preceding 144 hours |
| 6 | BTC identity-linked readout query |
| 7 | ETH identity-linked readout query |

## Attention, gradients and forecasts

All numerical context precedes all readout queries. An all-ones 2D attention
mask marks every token as present; Phi-4 retains its original causal mask.
Every readout can attend all context. Later queries can also attend earlier
queries, so asset-order dependence remains intentional. Identity linkage does
not imply permutation equivariance. Context order also affects causal hidden
states; changing scale order is an architectural change requiring review.

The backbone parameters remain frozen, with `use_cache=False` and hidden states
only. Autograd through the backbone and differentiable dtype casts remains
enabled so numerical encoder, identity/scale embeddings, readout queries and
head can train. No `no_grad` or activation detachment is introduced.

The shared ordered quantile head is unchanged: median, lower 0.1 quantile and
upper 0.9 quantile, each shaped `[batch, assets, 3]` for horizons 3, 24 and
168 hours. Positive softplus offsets enforce interval ordering. Natural context
is a packing option; it establishes neither predictive improvement nor actual
Phi-4 memory feasibility. CPU fake-backbone checks cover wrapper behavior only;
independent QA is required before experiment promotion.
