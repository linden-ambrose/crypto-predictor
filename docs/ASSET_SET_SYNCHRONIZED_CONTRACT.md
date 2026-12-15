# Future synchronized asset-set sampler contract

This document specifies a future sampler for the position-free asset-set experiment.
It does not implement a dataset, sampler, fitting run or evaluation. The current
row-balanced pooled sampler and its checkpoints remain separate experiments.
One token represents one eligible asset's own multiscale history; the transformer
attends across assets at a common forecast origin. This is a changed attention
hypothesis, with no predictive-performance claim.

One item is an hourly UTC forecast origin T and its historically eligible asset
set. The production feature tensor is `[N,17600]`; a batch pads that to
`[B,N,17600]`, with stable registry identities `[B,N]` and an independent boolean
`input_available[B,N]`. Availability uses observations known by T under the
explicit T+60 seconds feature-availability assumption. The assumption requires
separate verification before a forecasting experiment. No future label validity,
future listing survival, current liquidity ranking or future outcome determines
set inclusion. Missing observations retain their masks; they are not observed zeros.

The registry saves exact ordered venue/product keys, for example
`coinbase_exchange:LTC-USD`. A slot has no identity. Permutations move each asset's
features, identity and availability together. Active unknown/duplicate identities
are errors; `-1` is padding only when unavailable. Unavailable features are made
safe before arithmetic, excluded as attention keys and produce finite zero outputs.
All-masked items have zero predictions and cannot create a training update.
The forward pass receives no target mask.

Targets and label-validity masks are `[B,N,3]` for elapsed horizons 3, 24 and
168 hours. Label validity intersects input availability only inside the loss.
Unavailable endpoints are masked without substituting nearby prices. An empty
valid-cell intersection explicitly skips backward and optimizer update. Effective
updates weight losses by actual valid cells, not padded slots, set size or
microbatch count. Mean gradients may flow through the shared frozen transformer;
variance features and residuals are detached under the approved uncertainty
surrogate. Sigma is a predictive standard deviation, not an interval half-width.

Partition by timestamp before expanding assets. Every asset with the same T must
belong to the same chronological partition. Fit/development/calibration/validation
cutoffs and strict label maturation follow the existing approved chronology;
labels must mature strictly before a fitting cutoff. Future timestamps and final
holdout data cannot affect preprocessing, selection, early stopping or scoring.
Target scales and preprocessing are fitted per asset using eligible fit data only,
then saved with their identity and provenance. Sparse-history assets require an
explicit fit-only rule; no rule is inferred or fitted in this implementation task.

Within an epoch, use a seed/epoch permutation without replacement over eligible
fit timestamps. This is timestamp balancing, distinct from pooled row balancing.
Each sampled timestamp reconstructs its own point-in-time asset set. Save sampler
seed, epoch, exact timestamp universe/data version, permutation/cursor and any
partially consumed accumulation window policy. Ordinary checkpoints occur at
cleared update boundaries; a partial window must be rejected unless fully specified
and supported. Resume must reproduce the next timestamp and stochastic state.

A future dataset audit must prove future appends and changed future prices cannot
alter earlier inputs, assets at one timestamp never cross partitions, fit labels
are mature, and unavailable labels never influence context membership. Existing
feature-causality evidence may be reused only while its relevant source and data
contracts remain unchanged. Current synthetic tests check model/checkpoint
mechanics; independent QA and an approved systems probe remain separate gates.
No live orders, data acquisition changes or real training are authorized here.

`validate_set_timestamps` checks hourly origins, equal available asset origins and,
when supplied, availability no later than T+60 seconds. Padded timestamps do not
participate. A tensor-only `forward` cannot attest chronology; future dataset
assembly must invoke this validator and separately establish source causality.
