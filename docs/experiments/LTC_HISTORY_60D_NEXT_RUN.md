# Proposed next comparison — not authorized or launched

Historical subset proposal only. The user has since required the full eligible
training dataset; the active proposal is [full-data schedule](LTC_HISTORY_60D_FULL.md).
Do not execute this subset proposal as a substitute.

The measured new microbatch1 rate is4.668 fit examples/s (eleven steady steps).
Microbatch2 lacks measured headroom. At this rate,13,116 fit origins with at least
one mature target take46.83minutes for training alone. Four full2208-row development
evaluations conservatively add31.53minutes, and52 checkpoint roundtrips about
3.43minutes. Thus the previous35-minute train/development cap does **not** cover
a full pass. No schedule or budget has been silently changed.

Suggested first feasibility comparison preserves35-minute training/development
and55-minute overall hard caps, seed7, effective batch256, microbatch1 and the
reviewed mean/variance objective. Use a **fixed4096-origin subset** uniformly
spaced across admitted fit rows with any valid matured label, selected using
timestamps/availability only, never validation outcomes. Save selection indices
and hashes before fitting; shuffle with seed7. This is a subset pilot, **not**
the original full-data comparison. Fit-only normalization/scales remain the
already saved full-fit statistics and are disclosed as such.

Budget:16 optimizer updates, one pass over that subset. Development point-loss
selection at updates8 and16 using a fixed512-row chronological, uniformly spaced
development subset with any valid target. Preserve minimumdelta1e-4/patience3;
only completed development events can select checkpoints. Save complete resumable
latest state at every update and selected state after improvement. Valid-cell
normalization, separate clipping groups, RNG/sampler/optimizer and exact provenance
must reuse the reviewed schedule semantics. Never choose epochs on validation.

Measured-rate estimates (not guarantees): fit+two development evaluations+
16 roundtrips≈19.34minutes. Conservative calibration2207 plus matched validation
4176 forward rows using the training-step rate≈22.79minutes; load/hash/bootstrap
allowance≈2.5minutes, plus final frozen hash/evidence. Expected≈45–48minutes overall.
Forward-only development/calibration throughput and sustained accumulated-update
throughput have **not** been separately measured. Short-probe rate may drift;
caps must preserve latest/selected state and stop, not extend automatically.
Score only a development-selected checkpoint when remaining time permits.

Proposed controls: preserve historical zero/volatility/ridge/small-model and
three-summary-token Phi-4 predictions as immutable artifacts. Recompute comparison
eligibility and confirm exact labels before using their predictions. New learned
controls should share the selected fit rows, objective, scales, update budget and
validation origins. A numerical-only **matched100.6M history-encoder/head control**
is needed to isolate the backbone contribution; its direct history readout must
not use an identity backbone that leaves a constant query independent of history.
Prepare/review its small adapter at the next approved training milestone.
Historical small-model results remain additional baselines, not a capacity-matched
causal attribution test. Disclose source granularity, encoder capacity, subset and
optimization differences. Make no claim that a gain comes solely from temporal
resolution or Phi-4.

Use the common eligible validation intersection (existing all-horizon baseline
origins4176; verify exact intersection againstsaved records). New native horizon
eligibility4341/4320/4176 is saved inruns/ltc-highres/validation-eligibility.json;
disclose excluded comparisons. Report MAE/RMSE, raw and separately Q4-calibrated
Gaussian NLL, empirical coverage/width/sigma/floor saturation. Save raw calibration
predictions so factor fitting can be independently reproduced. Sigma is a standard
deviation, not an interval half-width or guaranteed confidence bound.

Prespecify paired14-day time-block resampling, with7-day sensitivity, preserving
matched timestamps across models and overlapping targets. Six-month validation
contains only about13 primary blocks: intervals are preliminary. No seed/search
expansion, other coins, final-holdout scores, profitability or transfer claims.

Approval needed: this exact subset comparison (or a separately reported feasible
full-pass budget). Current milestone stops after implementation and feasibility.
