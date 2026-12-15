# Proposed measured-throughput LTC Phi-4 run — NOT APPROVED

This proposal follows the single authorized profile in
`docs/PHI4_THROUGHPUT.md`. No longer fit has been launched. Existing Litecoin
results, data and independent approvals remain unchanged.

## Fixed schedule proposed for approval

- Seed 7; official Phi-4 revision `2db69c1c3e91a05d2c64a3185acfbaf36f744e25`,
  frozen NF4/BF16, three history tokens plus query. Approved float32 separated
  mean/variance objective, floor `1e-4`, weight 1, Adam `.001` / decay `.0001`.
- **Microbatch 2, accumulation 128, effective batch 256**. Only microbatch changes
  from the original fit. The final 63-example window uses 32 microsteps and
  valid-target normalization; it is not padded with invented examples.
- **Maximum 52 optimizer updates: one complete pass over all 13,119 eligible fit
  origins**, shuffled with the prespecified seed. No training subset is selected.
  This is a new one-pass feasibility comparison, not the original 12-epoch cap
  or an equal-optimization-budget comparison to the completed seven-epoch CPU run.
- Full 2,205-origin development evaluation at updates **13, 26, 39 and 52**.
  Select minimum standardized point loss with minimum improvement `.0001` and
  patience 3, as in the reviewed preset. Selection never uses calibration or
  validation. A completed development event may select a mid-epoch checkpoint.
- Atomic `latest.pt` **every update**, plus interruption/finalization; separate
  `best.pt` only at an improved completed development event. Resume includes
  trainables, Adam, scheduler=None, RNG, sampler and exact provenance. Partial
  accumulation is discarded; the last committed update is preserved.
- **2,100-second training-plus-development cap**, with a proposed **3,300-second
  overall job cap** covering preparation/loading, fingerprints, fitting and
  selected-checkpoint evaluation. No automatic restart or extension on timeout.
  An unfinished pass remains explicitly incomplete, even if a dev-selected
  checkpoint exists; a checkpoint with no completed dev event is not scored.
- After selection, reuse the existing Q4-only calibration and matched 4,176
  validation origins. Reload only custom components on the same verified frozen
  backbone and check parity on eight prespecified origins, avoiding a second
  14B load. Report raw/calibrated uncertainty separately. H2 2025 is untouched.
- Recheck actual total-device headroom at launch; the profile does not reserve
  memory against future competing processes. Use the canonical shared GPU lock
  and supported host approval. If current headroom is insufficient, stop rather
  than silently change batching or enable offload.

## Expected time, not a guarantee

The measured microbatch-2 forward/backward rate was 10.044 examples/second;
the committed effective-64 profile rate was 9.713 examples/second. Extrapolating
row compute and 52 measured optimizer/capture/checkpoint costs gives **1,310.5s
(21.84 min)** for a complete effective-256 pass. Effective-256 execution itself
has not yet been measured.

Eight fit-only inference rows took `.4017s`, giving a rough full-development
proxy of **110.72s per event**, or **442.89s** for four events. It was not an
evaluation on development outcomes. Loading was **147.37s** and full frozen
fingerprints **27.62s** combined. At the same inference proxy rate, 2,205
calibration plus 4,176 matched validation rows cost about **320.42s**; eight
parity rows add about `.40s`. These components total about **37.5 min**. Allow
**38–42 min expected end-to-end**, with the above **55-minute overall hard cap**.
Preparation, reporting, CPU evaluation and variance in GPU throughput are not
fully characterized by the small profile; those ranges are estimates.

This schedule is chosen from throughput and existing chronology, without
inspecting new validation outcomes. One seed and one pass cannot establish
profitability, generalization or Phi-4's incremental forecast value. The existing
baselines and small-model results remain the matched comparison artifacts.

Next action: user approval of this exact schedule before creating/running its
fixed training entrypoint. The reviewed resume engine already exists; this
proposal itself grants no execution permission.
