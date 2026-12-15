# Crypto Prediction Research Architecture

## 1. Objective

Develop and evaluate this pipeline:

Multiscale historical market data
→ trainable Litecoin numerical encoder
→ frozen Microsoft Phi-4 transformer
→ trainable multi-horizon return and uncertainty heads.

The active proof of concept is **LTC-USD only on Coinbase Exchange**. Litecoin
is both the sole forecast target and the sole source of market-data features.
BTC/ETH datasets and reports remain separate historical artifacts. Peer selection,
cross-asset attention and portfolio decision-model training are deferred; existing
implementations are preserved for later comparison. This controlled single-asset
scope asserts neither easier predictability nor successful/unsuccessful transfer.

The selected pretrained backbone is Microsoft Phi-4 14B (14,659,507,200
parameters), on the existing single RTX 5070 with 12 GB VRAM. Preserve this
choice; do not substitute another backbone. Its Ollama Q4_K_M file is 9.05 GB;
training memory must be measured separately from inference/storage footprint.

“8 GB” refers to storage or memory footprint, not 8 billion parameters.
Inspect the exact model, precision, and checkpoint format before
selecting the training configuration.

The pretrained backbone is an experimental hypothesis. Maintain simpler
baselines and require measurable out-of-sample improvements to justify it.

Priorities:
1. Prevent temporal leakage and invalid evaluation.
2. Parallelize independent development and QA.
3. Run short, informative experiments before expensive training.
4. Make every result reproducible.
5. Enforce exclusive access to the GPU.

## 2. Initial Scope

- One exchange and one consistent quote currency.
- Spot trading with long/cash positions for the first simulator.
- LTC-USD only, subject to independently verified Coinbase historical coverage.
- Completed hourly bars as the initial observation grid.
- UTC timestamps throughout.
- Initial forecast horizons: 3, 24, and 168 hours.
- Defer 12 and 720 hours; initial horizons stay 3, 24 and 168.
- 720 hours means 30 elapsed days, not a calendar month.
- These horizons are experimental choices, not established optima.
- No live order execution.

Start with synthetic data to validate implementation, then a small
real-data pilot. Synthetic results are not evidence of predictability.

Separate:
- Observation time.
- Actual information availability.
- Forecast creation time.
- Earliest executable trade time.
- Forecast target endpoint.

## 3. Agent Organization

### Overseer

Owns:
- Project specification.
- Shared interfaces.
- Task board and dependency tracking.
- Integration branch.
- Experiment selection and promotion.
- docs/STATUS.md.

Responsibilities:
- Read this specification before assigning work.
- Define interfaces before parallel implementation.
- Delegate bounded tasks with explicit file ownership.
- Keep independent tasks running concurrently when useful.
- Resolve conflicts and integrate reviewed changes.
- Maintain a working end-to-end baseline.
- Record unsuccessful experiments as well as successful ones.
- Keep final evaluation data untouched during development.
- Never reinterpret a failed QA gate as a pass.

The overseer orchestrates six specialist roles. Roles need not all be
active simultaneously. Respect the configured subagent concurrency cap.

### A. Data and Features Agent

Owns:
- Data ingestion.
- Dataset construction.
- Causal feature engineering.

Deliverables:
- Immutable raw-data snapshots and provenance.
- UTC-aligned market observations.
- Availability timestamps and missingness masks.
- Point-in-time asset eligibility.
- Historical peer selection.
- Training-fold-only preprocessing.
- Reproducible multiscale feature construction.

Audit:
- Duplicate and out-of-order observations.
- Partial candles and stale prices.
- Venue outages and missing intervals.
- Listing, delisting, and symbol changes.
- Unsupported historical coverage.
- Quote-currency changes or anomalies.

Do not select historical assets using today's liquidity rankings.
Do not silently convert unavailable observations to observed zeros.

### B. Baselines and Statistics Agent

Owns:
- Simple forecasting baselines.
- Statistical comparison utilities.

Deliverables:
- Zero-return / last-price point baseline.
- Trailing volatility-conditioned interval baseline.
- Regularized linear model.
- CPU tree-based model.
- Small attention model when justified.
- Horizon-specific performance comparisons.
- Paired, time-block-based uncertainty estimates.

Use equivalent inputs, availability rules, targets, and splits for
comparisons. Distinguish improvements due to features from improvements
due to model architecture.

### C. Model and Representation Agent

Owns:
- Numerical encoders.
- Backbone integration.
- Prediction heads.
- Forecasting losses.

Deliverables:
- Linear projection encoder.
- Small nonlinear encoder alternative.
- One-token-per-asset implementation.
- Multiple-timescale-token alternative.
- Numerical-input-compatible backbone wrapper.
- Frozen-backbone and adapter-tuned configurations.
- Small-model alternative with matching interfaces.

For a causal backbone, append asset query/readout tokens after the
context tokens so outputs can access all available asset histories.
Document attention masking and test asset-order sensitivity.

Do not silently replace pretrained causal attention with bidirectional
attention. Treat that as a separate architectural experiment.

### D. Training and Systems Agent

Owns:
- Training runner.
- GPU job queue.
- Memory profiling.
- Checkpointing.
- Experiment logging.

Deliverables:
- Exclusive GPU worker with a process lock.
- Complete training-step memory probe.
- Checkpoint/resume support.
- Early stopping and bounded run budgets.
- Seed and configuration handling.
- OOM diagnostics.
- Persistence of custom encoder, head, and adapter parameters.

Only this role may launch GPU workloads.
All worktrees must use the same GPU lock path.

### E. Independent QA Agent

Owns:
- Tests.
- Leakage audits.
- Independent result verification.

Responsibilities:
- Derive tests from the specification.
- Review implementations authored by other agents.
- Check gradients, labels, timestamps, and interval behavior.
- Reproduce metrics from stored predictions.
- Verify execution and portfolio accounting.
- Report blocking correctness findings.

The implementation author must not be its sole reviewer.
A passing test suite is necessary but does not establish predictive value.

### F. Decision and Backtest Agent

Owns:
- Forecast-to-position rules.
- Decision model.
- Execution simulator.
- Portfolio evaluation.

Deliverables:
- Simple cost-aware decision baseline.
- Small regularized decision model.
- Long/cash target-weight portfolio simulation.
- Turnover and exposure controls.
- Chronological out-of-sample forecast dataset.

Use prices executable after forecast availability.
Do not assume a fill at the same candle close used to compute features.

Defer derivatives until funding, margin, contract mechanics, liquidation,
and execution assumptions are explicitly modeled.

## 4. Parallel Development Rules

Use isolated git worktrees for concurrent implementation.
Use exclusive ownership even within isolated worktrees.

Each task must specify:
- Hypothesis or implementation objective.
- Owned files.
- Required inputs and outputs.
- Dependencies.
- Acceptance criteria.
- CPU, RAM, and GPU requirements.
- Run or effort budget.

The overseer owns shared interface changes.
Workers propose interface changes rather than changing them independently.

Create worktrees under .worktrees/ where feasible.
Do not assume spawning an agent automatically creates isolation.
Workers must execute commands in their assigned worktree.

Keep datasets and model weights in shared immutable locations.
Do not copy large data or weights into every worktree.

Limit aggregate CPU threads, data-loader workers, and RAM.
Do not let every parallel worker allocate all machine resources.

Recommended first wave:
- Data agent: synthetic fixtures and causal features.
- Model/baselines agent: small runnable predictor and common interfaces.
- Systems agent: hardware inspection, environment, logging, GPU lock.
- QA agent: independent causality and correctness tests.

Activate decision/backtest work once the forecast interface is stable.
Reuse available concurrency slots as tasks finish.

Task states:
READY → ASSIGNED → IMPLEMENTED → REVIEWED → INTEGRATED

Experiment states:
QUEUED → PREFLIGHT → RUNNING → EVALUATED → PROMOTED or REJECTED

## 5. GPU and Memory Policy

A single GPU runs one admitted job at a time.

Development agents should use hosted coding inference or separate
compute. Any local agent inference using this GPU must share its queue.

Before training, inspect:
- Exact GPU and available VRAM.
- Driver and compatible PyTorch/CUDA versions.
- Model identity and parameter count.
- Weight precision and checkpoint format.
- Quantization and numerical embedding support.
- Supported compute dtypes.
- CPU RAM and disk capacity.

An 8 GB model does not imply an 8 GB training footprint.

Initial settings:
- Frozen backbone.
- Supported weight quantization if necessary.
- Trainable numerical encoder and output heads.
- Microbatch size 1.
- Approximately 16–64 tokens initially.
- Gradient accumulation.
- Gradient checkpointing if supported and verified.
- No generation KV cache during training.
- Avoid unnecessary vocabulary logits.
- Add low-rank adapters only after the initial pipeline works.

Run a full forward, backward, and optimizer step.
Include optimizer initialization and representative maximum inputs.

Record:
- Peak allocated VRAM.
- Peak reserved VRAM.
- Total device memory use.
- Step time and throughput.
- Input dimensions and precision.

Leave approximately 1–2 GB of headroom where feasible.
Use measured feasibility rather than a promised memory estimate.

If a run does not fit:
1. Reduce microbatch size or token count.
2. Reduce adapter footprint.
3. Apply supported lower-bit weight quantization.
4. Report failure and alternatives; changing the selected Phi-4 backbone requires
   an explicit user decision.
5. Consider CPU offload only after measuring its throughput cost.

Record changed configurations as separate runs.
Do not repeatedly retry the same OOM configuration.

Freezing backbone parameters does not eliminate the need to propagate
gradients through the backbone when training the input encoder.

Do not detach activations or use no-grad around the backbone if that
would disconnect the input encoder from the forecasting loss.

Cache backbone outputs only when the entire upstream pipeline,
backbone, preprocessing, and relevant stochastic behavior are fixed.

## 6. Historical Representation

For each asset, construct a fixed-size multiscale feature vector.

Preserve:
- Detailed recent observations.
- Ordered intermediate time buckets.
- Coarse distant-history summaries.
- Missingness, history length, and asset age.

Candidate numerical inputs:
- Log returns and cumulative returns.
- Relative high/low ranges.
- Realized volatility.
- Relative volume.
- Market and peer returns.
- UTC time-of-day and day-of-week features.

Use only information available at prediction time.
Scale price-dependent features into comparable numerical quantities.
Retain useful scale or volatility information separately.

Do not rely on averages alone.
Averages may erase volatility, event ordering, and short-lived patterns.

Distant history is a candidate feature, not a required advantage.
Test whether it helps under changing market regimes.

Compare:
- Linear projection versus nonlinear encoder.
- One token per asset versus multiple timescale tokens.
- Target-only versus peer-conditioned inputs.
- Short versus extended historical context.

Select peers using past data only.
Contemporaneous correlation is not proof of incremental predictive value.

## 7. Data and Prediction Contracts

Dataset sample:
- sample_id.
- venue.
- asset_ids.
- as_of_timestamp.
- feature_availability_timestamps.
- features [assets, scales, features].
- missingness masks.
- target_log_returns [assets, horizons].
- label_end_timestamps [assets, horizons].
- label_validity masks.

For horizon h:
target_return = log(price_at_target_endpoint / price_at_origin).

Specify the endpoint convention and treatment of missing endpoints.
Do not silently replace unavailable labels with nearby prices.

Forecast record:
- Asset and venue.
- Forecast timestamp.
- Horizon.
- Predicted return center.
- Lower and upper interval bounds.
- Optional parameters of an explicit probability distribution.
- Model/checkpoint identifier.
- Dataset and split identifiers.
- Training cutoff.
- Latest training-label endpoint.

Decision record:
- Decision timestamp.
- Available forecast identifiers.
- Previous positions.
- Target positions.
- Assumed execution time and price.
- Fees, spread, slippage, and other modeled costs.
- Realized portfolio outcome.

## 8. Forecasting Objectives

The active LTC candidate is selectable `mean_variance`; historical `quantile`
configuration and checkpoints remain separate comparison artifacts. Exact shared
contract and budget: [LTC_MEAN_VARIANCE.md](experiments/LTC_MEAN_VARIANCE.md).
Independent review is required before this candidate is promoted or fitted.

For standardized targets, independent mean and variance heads predict mu and rho.
Variance is float32 softplus(rho)+1e-4; sigma is its square root. Mean head receives
shared features with gradients through the frozen Phi-4 transformer. Variance
head receives detached features. Point loss is0.5*(target-mu)^2; uncertainty
surrogate is0.5*(log(v)+detached_residual^2/v), with weight1.0 initially. Only the
point branch updates shared features or mean parameters. Select valid cells
before arithmetic, reject empty valid batches, and avoid shared global clipping.
Initialization and fixed horizon RMS scales use matured fit targets only.

Log point/uncertainty separately; report MAE/RMSE and proper Gaussian NLL
separately from this deliberately separated training surrogate. Saved scales
convert mu and sigma into original log-return units. Sigma is a predictive
standard deviation, not an interval half-width or guaranteed confidence bound.
Normal quantiles give empirical interval coverage/width; calibration is a separate
calibration-period-only procedure. No expected future-price claim follows from
exponentiating a mean log return. Measured skill/calibration remain open questions.

Start with a point estimate and a specified prediction interval.

Use:
- Quantile losses, or
- A proper interval score, or
- A justified probabilistic likelihood.

Penalize excessive interval width.
Do not allow the model to eliminate errors by widening intervals
without cost.

Enforce ordered interval bounds.
Document whether the point output targets a mean or median.

A center and interval are not a full probability distribution.
Do not derive unsupported event probabilities from them.

Normalize training losses across horizons using training-only scales.
Otherwise, larger long-horizon targets may dominate optimization.

Report scores separately by horizon in original return units.

Cumulative horizon forecasts share outcomes and are dependent.
Do not treat agreement across horizons as independent confirmation.
Do not subtract interval widths to estimate uncertainty between horizons.

## 9. QA Gates

### Gate 1: Data Causality

- Appending future observations does not alter earlier features.
- Changing future values does not alter an earlier prediction.
- Scalers, peer selection, and eligibility are point-in-time.
- Assets sharing a timestamp belong to the same chronological partition.
- Training targets have matured before the training cutoff.
- Unavailable labels are masked.
- No random row split for final model selection or evaluation.

### Gate 2: Model Correctness

- Outputs, losses, and gradients are finite.
- The numerical encoder receives nonzero gradients.
- Frozen parameters do not change.
- A controlled tiny dataset can be overfit.
- Reloaded checkpoints reproduce evaluation predictions.
- Interval ordering is preserved.
- Synthetic cases reveal width-inflation failure modes.
- Attention masks permit intended context access.

### Gate 3: Statistical Validity

- Compare matched baselines at each horizon.
- Report coverage and width together.
- Inspect performance by asset and market regime.
- Use paired time-block-based comparisons.
- Account for overlapping labels.
- Record the number of tried configurations.
- Track pretraining provenance and possible historical contamination.
- Distinguish volatility prediction from directional prediction.

### Gate 4: Trading Validity

- Explicit execution timing and fill assumptions.
- Fees, spread, slippage, and turnover.
- Deterministic accounting tests.
- Position and exposure limits.
- No unavailable forecasts or outcomes in decision inputs.
- Nominal and stressed execution-cost scenarios.
- Aggregate portfolio risk, not only independent asset scores.

## 10. Experiment Ladder

Stage A: Synthetic smoke test
Validate interfaces, gradients, losses, locking, and accounting.

Stage B: Small real-data pilot
Validate ingestion, features, labels, splits, and simple baselines.

Stage C: Small-model comparison
Compare linear, tree, and small attention models.

Stage D: Frozen pretrained backbone
Use the same information set and output objectives.

Stage E: Adapter tuning
Test whether adaptation justifies its compute and complexity.

Stage F: Focused ablations
- Encoder type.
- Tokens per asset.
- Historical context length.
- Peer context.
- Forecast horizon contribution.
- Frozen versus tuned backbone.

Change one major factor at a time.
Use one seed for screening and multiple seeds for finalists.
Short smoke tests establish correctness, not statistical superiority.

Set experiment budgets before running.
Avoid a broad combinatorial search.

## 11. Decision Model

Begin with a simple cost-aware forecast-to-position rule.
Then evaluate a linear model or small MLP.

Inputs:
- Forecast centers and intervals by horizon.
- Horizon identity.
- Current positions and holding duration.
- Liquidity and estimated execution costs.
- Market and cross-asset risk information.

Output:
- Target long/cash portfolio weights.
- Explicit ability to hold or avoid trading.

Predefine rebalance frequency and portfolio constraints.

Train on chronological out-of-sample forecasts:
1. Train the forecaster on past, fully matured labels.
2. Predict a subsequent block.
3. Advance the cutoff and repeat.
4. Collect forecasts and subsequently realized outcomes.
5. Train the decision model on earlier forecast blocks.
6. Evaluate the full pipeline on later blocks.

Calibration must also use past data only.
Do not train the decision model on fitted training predictions.

When selecting forecaster configurations for these blocks, use only
information available within the corresponding historical cutoff,
or use a configuration fixed before the out-of-sample sequence begins.

Require improvement over the simple decision baseline after costs.

## 12. Reproducibility and Persistence

Every run records:
- Hypothesis.
- Prespecified success criteria.
- Git commit and environment.
- Model revision and quantization.
- Complete configuration.
- Data version/hash.
- Exact split boundaries.
- Seeds.
- Runtime and peak VRAM.
- Metrics by horizon.
- Stored predictions.
- Costs and execution assumptions.
- Failures and reviewer findings.
- Promotion or rejection decision.

Persist checkpoints with enough state to resume where supported:
- Encoder/head/adapter parameters.
- Optimizer and scheduler state.
- Step and epoch.
- Random-number generator state.
- Configuration and data references.

Maintain docs/STATUS.md with:
- Completed milestones.
- Active tasks and worktrees.
- Running jobs and checkpoint locations.
- Reproduction commands.
- Known blockers.
- Next bounded milestone.

Keep large datasets, credentials, weights, environments, and run
artifacts out of Git. Version their manifests and configurations.

## 13. Promotion and Stopping Rules

Select models using training and validation data only.
Evaluate a frozen selected pipeline on the final holdout.

If test results motivate changes, that period becomes development data.
Do not continue calling it an untouched test.

Promote additional complexity only when it improves:
- Reproducible out-of-sample forecasting, or
- The prespecified net-of-cost decision objective.

Reject the large-backbone hypothesis if matched smaller models perform
as well or better for the required compute budget.

Reject a feature, peer mechanism, or horizon if it adds no reproducible
incremental value.

Successful research may conclude that the smaller model is preferable.

## 14. First Milestone Acceptance Criteria

Deliver:
- Hardware and environment report.
- Reproducible local Python setup.
- Shared dataset and forecast interfaces.
- Synthetic dataset.
- Causal multiscale feature builder.
- Small forecasting baseline.
- Uncertainty head and loss.
- Exclusive GPU launcher.
- Independent correctness and leakage tests.
- One passing end-to-end smoke-test command.
- Updated docs/STATUS.md.

Do not require large model downloads or extensive market-data collection
to complete this milestone.

The next milestone is a small real-data baseline experiment and a
measured memory probe for the exact proposed backbone.

## 15. Historical BTC/ETH experiment and selected Phi-4 runtime

Shared specification: docs/experiments/LEARNED_AND_PHI4.md. Small independent
and joint-attention models use identical 10,857 parameters and seeds 7/19/31.
Fit before July2024, development July–September2024, calibration October–
December2024, validation January–June2025. All split labels must mature strictly
before the relevant cutoff. July–December2025 remains unscored. No portfolio
model or broad tuning is authorized in this milestone. See LEARNED_RESULTS.md
for paired common-origin validation and limited block-resampling evidence.

Official checkpoint: microsoft/phi-4 revision
`2db69c1c3e91a05d2c64a3185acfbaf36f744e25`, six BF16 safetensors shards
29,319,042,992 bytes. Existing Ollama GGUF remains unchanged; its exact conversion
revision is not established by the local manifest, so identical provenance is
not assumed. See PHI4_COMPATIBILITY.md for digest, shard hashes and primary sources.

The training-compatible route loads bare `Phi3Model` hidden states, not vocabulary
logits, using Transformers 4.51.3, torch 2.7.1+cu128, bitsandbytes 0.50.2,
accelerate 1.6.0 and safetensors 0.5.3 in separate `.venv-backbone`. This
environment references the unchanged `.venv-gpu` runtime through a local `.pth`
file; all new backbone dependencies are installed locally. Quantization
is NF4 plus double quantization with BF16 computation. Explicit single-GPU
placement, frozen backbone parameters, disabled KV cache, and original causal
SDPA attention preserve gradients from heads through backbone to encoder.
The bare transformer omits the separate untied LM head (100352 x 5120 weights),
so its parameter count is smaller than the full 14,659,507,200-parameter checkpoint;
this is the selected Phi-4 transformer, without unnecessary vocabulary output.
Do not wrap that path in no_grad or detach. No LoRA or Ollama HTTP substitution.

Numerical feature/missingness pairs project to the configured 5120-dimensional
hidden space with asset and scale identity. All context tokens precede appended
asset queries. The memory probe cycles the existing six asset/scale tokens to
16/32/64 numerical tokens; this adds no historical information and is a memory
fixture, not a forecasting experiment. Later queries can see earlier queries
under causal attention; asset order is explicit and is not permutation invariant.

Actual memory and full-step evidence must be recorded in PHI4_PROBE.md and
independently audited in QA_LEARNED_PHI4.md before declaring feasibility.

### Actual Phi-4 feasibility result (2026-10-11)

Outcome A: the selected official Phi-4 transformer supports encoder/head
training in the measured NF4/BF16 configuration, batch 1, 16/32/64 numerical
context tokens plus two asset queries, without offload or LoRA. All twelve
complete optimizer steps passed finite nonzero encoder/head gradients and
updates. All 160 quantized modules reported NF4, nested quantization, BF16
computation and CUDA uint8 storage. Frozen parameter fingerprints matched
exactly; custom-component reload prediction error was zero (tolerance 1e-4).

Measured model load: 83.82 s, allocated peak 8.20 GiB / reserved 8.65 GiB. Training-step
peaks for 16/32/64 contexts: allocated 8.03/8.14/8.37 GiB, reserved 8.74/8.76/8.76 GiB.
Sampled whole-device use reached 9431 MiB, with 2336 MiB free. Peak process RSS 5.64 GiB.
First complete step 1.68 s; subsequent steps approximately 0.22/0.24/0.32 s at
16/32/64 contexts. No gradient checkpointing was needed. Largest tested sequence
is 66 tokens; this is not a maximum-capacity claim or evidence of forecast skill.

Artifacts: runs/phi4-nf4-feasibility/manifest.json and custom-checkpoint.pt.
Independent review of actual artifacts is recorded in QA_LEARNED_PHI4.md.
Do not infer feasibility for larger batches, long contexts, LoRA, or full training.

## Development-task routing (not forecasting)

The existing overseer and six specialist roles remain the executor. Four worker
maximum, isolated worktrees and exclusive ownership remain mandatory. Hosted
Fastino GLiDE advises four bounded choices at task boundaries; strict stdlib
contracts and deterministic policy enforce risk/model/effort/dependencies/
ownership/resources/retry bounds. QA has a separate recommendation, consequence
risk floor and independently observed reviewer. Phi-4 remains the experimental
backbone; this router does not select forecasts, trades or portfolio positions.

The configurable map is economical=gpt-6-luna/medium,
standard=gpt-6.1-sol/medium, advanced=gpt-6-astra/high. Actual bootstrap execution
was verified from local runtime metadata; inventory is checked afresh and
required unavailable tiers block. Reasoning is separate from identity.
Signed cache/ledger plus revision-sensitive approval support offline operation.
The explicit task_router helper supplies existing-tool handoffs; it does not
intercept every spawn or replace external permission enforcement. CLI GPU tasks
block without a trusted external approval integration; established systems GPU
execution and shared lock remain authoritative. No new framework/dependencies.

See docs/routing/USAGE.md for commands/rollback, INTERFACES.md for contracts,
CODEX_CAPABILITIES.md for invocation limits, FASTINO_API.md for verified API,
BENCHMARK.md for cost accounting and QA.md for final scoped independent review.
No live Fastino inference or actual cost savings is established.

## Active Litecoin proof of concept

New independently versioned representation: [60-day five-minute history](experiments/LTC_HISTORY_60D.md).
`highres_contracts.py`, `coinbase_highres.py`, `highres_features.py` and
`highres_model.py` preserve the hourly workflow as a separate comparison.
The new layout has 880 buckets, 17,600 flattened value/mask coordinates, a
100,629,504-parameter encoder, and exactly two frozen Phi-4 input tokens.
This milestone authorizes ingestion and bounded feasibility only, not a long fit.

Preserved hourly specification: docs/experiments/LTC_ONLY.md, immutable cache
`data/coinbase-ltc` and separate `runs/ltc-*` artifacts. Its prior coverage and
results remain historical evidence. The active five-minute representation uses
its separately audited `data/coinbase-ltc-5m` cache and versioned feature store;
insufficient coverage blocks fitting and requires proposed revised boundaries.
No venue or quote substitution, forward filling,
invented candles or BTC/ETH-derived features. Reuse exact endpoints and assumed
close+60-second publication availability, recording that it is unobserved.

Fit January2023–June2024; development July–September2024; calibration October–
December2024; validation January–June2025. Labels must mature strictly before
each cutoff. July–December2025 final holdout remains unavailable to fitting,
calibration, early stopping, selection and scoring.

First audit data, then evaluate zero-return, volatility intervals, ridge and a
compact numerical model on identical eligible validation events. Report point
error, proper quantile/interval scores, coverage and width, with paired calendar
time blocks for overlapping horizons. Preserve raw and calibrated predictions.

Preserved earlier frozen-Phi-4 comparison: A compresses Litecoin history into one context
token; B retains a small ordered timescale sequence with explicit temporal
identity. Query tokens do not recover discarded information; A has no attention
over multiple original historical positions. Keep inputs, heads, chronology and
optimization matched where practical, gradients through the frozen backbone,
no generation cache/no detach. Historical memory/gradient probes are not forecast
skill evidence; a systems-owned approved locked LTC packing probe must pass
before the bounded real forecasting fit. No additional adaptation before review.

Separate implementation correctness, interval calibration, out-of-sample forecast
skill and incremental Phi-4 value. No profitability or other-coin generalization
claims. The old BTC/ETH metrics answer none of these Litecoin questions.

### Structured DNS development diagnostics

Policy5 adds only optional validated inspect_dns capability metadata, a pinned
fixed DNS resolver and execute-operation in the existing helper. No new hierarchy.
Text-only requests keep prior conservative risk inference. Fixed operations
receive no agent handoff and cannot carry code/tools, writes, secret/configuration
changes, mixed subtasks or GPU actions. All recommendation sources and execution
revalidate capability/schema/source digest and existing guards. Independent code
review passed279 focused checks; see routing/QA_STRUCTURED_DNS.md and
routing/STRUCTURED_OPERATIONS.md. Operation routing model metadata is separate
from actual execution, which uses no LLM. No forecasting/data/backbone changes.


## Position-free identity-aware asset sets (separate experimental configuration)

Implementation specification: [ASSET_SET_POSITION_FREE.md](experiments/ASSET_SET_POSITION_FREE.md).
The preserved single-asset causal model and selected39/latest352 checkpoints are
unchanged. New `AssetSetPhi4Model` has rank0 (frozen) and rank8 Q/K-LoRA variants;
configuration examples are `configs/asset-set-position-free-frozen.json` and
`configs/asset-set-position-free-qk-lora8.json`. No real fitting or dataset readiness
is implied by implementation/synthetic checks.

Each token is one asset's own unchanged 880-bucket/17600-input history, passed
through the shared exact100629504-parameter encoder, plus a persistent venue/product
identity and tokenwise LayerNorm. The asset slot is never identity. Unknown active
identities fail; `-1` is unavailable padding. There is no global query/pooling,
asset-position embedding, peer token duplication or old three-scale embedding.

The installed Transformers4.51.3 Phi3Model has40 layers and fused Q/K/V projections:
Q[0:5120], K[5120:6400], V[6400:7680], 40Qheads/10KVheads, head128. A local manual
layer path reuses frozen projections/norms/MLP/residuals with explicit full SDPA
`is_causal=False`, availability-only keys and no rotary calls. Original native
forward/mask/rotary methods and global libraries are unchanged. Safe all-masked
rows have no supervised update. Every available token may attend to all available
tokens including itself. Future-label validity never selects context.

Rank8 adapters add independent FP32 low-rank Q/K deltas only; alpha8, dropout0,
Kaiming A/zero B initialization, no V/O deltas. Pretrained NF4 double-quantized
BF16-compute weights remain frozen. This changes Phi-4's pretrained computation;
forecast skill and cross-asset transfer are hypotheses requiring later experiments.

Shared heads emit mean and raw variance for3h/24h/168h. Variance is softplus(rho)
plus floor1e-4 in standardized target units; sigma is predictive deviation. The
reviewed point/uncertainty gradient separation is preserved. New strict optimizer
handling adds identity/token-norm/adapters to encoder's3e-4 group, mean3e-4,
variance1e-4, CPU AdamW with native GPU gradient accumulation and separate clipping.
Checkpoints include registry/config, all custom weights/adapters, complete moments,
RNG, fit-only preprocessing/scales and explicit sampler/progress; missing components
fail instead of initialization. Expected pinned revision and actually observed
revision are recorded separately; actual weights require integrity preflight.

Future synchronized sampling is by common hourly close-anchor T, with inputs
assumed available by T+60s. This is not the existing independent row-balanced
pooled sampler; it is not implemented as a real-data training path here. All assets
share fit/development/calibration/validation boundaries; final holdout remains
untouched. See [ASSET_SET_SYNCHRONIZED_CONTRACT.md](ASSET_SET_SYNCHRONIZED_CONTRACT.md).

Actual synthetic feasibility and independent artifact QA passed on2026-10-20 for
microbatch1/N2 in both rank0 and QK-rank8 variants. Six optimizer updates, exact
checkpoint prediction reload and unchanged frozen fingerprints were recorded.
Peak sampled conservative device use10372MiB<11100; post-load105.448s<600. N4 was
declined by conservative projection;N8/N12 untested, not proven infeasible.
The one-session authorization is consumed. No real forecasting fit or skill claim.
See [results](ASSET_SET_GPU_RESULTS.md), [independent QA](QA_ASSET_SET_GPU_RESULTS.md),
[reproduction](ASSET_SET_REPRODUCE.md), and [later matched plan](ASSET_SET_EXPERIMENT_PLAN.md).

A separate opt-in `CheckpointedAssetSetPhi4Model` in
`crypto_predictor/asset_set_checkpointed.py` applies nonreentrant per-layer
activation checkpointing with RNG preservation. Original model files and
configuration behavior remain unchanged. Each recomputation binds its exact
layer and adapter; masks, full attention, no asset RoPE, precision, parameters,
optimizer and gradient separation are preserved. Checkpoints strictly save the
execution mode as `activation_checkpointing: enabled|disabled`; missing or
incompatible metadata is rejected, with no implicit migration of old artifacts.
The two `*-checkpointed.json` examples select this class explicitly.

CPU equivalence and independent model review passed; this establishes execution
correctness on fixtures, not quantized GPU memory savings. Memory measurement
uses the original headroom function and pre-warmup/pre-gradient baseline, with
11100MiB whole-device cap and3s freshness unchanged. Saved-storage inventories
are numeric reference unions, not live activation peaks. CPU AdamW masters/states
and fixed native gradient sizes must not be counted as N-dependent activations.
New systems-code and actual GPU evidence require separate independent approval;
see `runs/asset-set-memory-v1/INTERFACES.md` and
[model QA](QA_ASSET_SET_CHECKPOINTED.md). No real-data fitting is authorized.

The separately authorized checkpointed GPU session and independent artifact review
now passed at B1/N2 for both ranks. Whole-device peaks10186/10228MiB; old-rule N4
requirements including512MiB spare12870/12912MiB still exceed11100. N8/N12 were
not attempted. Checkpointing remains selectable, not a promoted default or proof
of twelve-asset feasibility. Full saved custom weights, AdamW state and RNG match
the original after two updates; no forecasting fit occurred. Baseline drift and
measurement overhead limit causal memory/performance attribution. See
[checkpointed results](ASSET_SET_MEMORY_RESULTS.md) and
[independent review](QA_ASSET_SET_MEMORY_RESULTS.md).
