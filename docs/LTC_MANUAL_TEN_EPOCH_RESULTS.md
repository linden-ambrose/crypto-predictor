# Offline Litecoin run: ten additional epochs requested

Run: `runs/ltc-fast-manual/20261019T135421.147705Z-58e04ebd1fb9`. Analysis uses existing scalar artifacts only; no
training, model loading, checkpoint tensor deserialization, or new evaluation.

The run **timed out**, not completed ten additional epochs. Requested resumed
work was update53 through572. It committed300 new updates, ending at352:
75,820 origins, five complete additional epochs plus10,240/13,116 origins in the
next. There are220 updates /55,340 requested origins left. The partially computed
update353 (243 completed microsteps at timeout) was not committed and must replay.
Latest progress is352; the DEV-selected best remains historical update39.
Checkpoint payload integrity/state was not reverified in this scalar analysis.

Elapsed 21150.609s (5h52m31s). Explicit train/dev cap was
21,000s (5h50m); requested overall21,600s (6h). Hard-cap exit124 occurred during
accumulation. Committed updates account for16846.311s, or4.501
origins/s. Whole-run committed throughput is3.585/s.
The difference includes development/checkpoint/preflight and uncommitted work;
precise separate totals are not available from the timeout manifest. Cumulative
optimizer diagnostics include prior runs and are not assigned wholly to this run.

## Learning

Training loss is **0.5 standardized squared error**, valid-cell-weighted. These
are training-batch statistics, not per-horizon return MAE/RMSE. Partial epoch7 is
not population-identical to the full epochs. Uncertainty is the training surrogate,
not independently measured calibration quality.

| Overall epoch | New updates | Training point loss | Uncertainty loss | Mean standardized sigma | End-of-epoch DEV point loss |
|---|---:|---:|---:|---:|---:|
| 2 | 52 | 0.463481 | 0.439862 | 0.9479 | 0.533227 |
| 3 | 52 | 0.429258 | 0.400634 | 0.9363 | 0.564640 |
| 4 | 52 | 0.422214 | 0.391193 | 0.9078 | 0.548596 |
| 5 | 52 | 0.379322 | 0.333176 | 0.8679 | 0.555264 |
| 6 | 52 | 0.329243 | 0.251911 | 0.7970 | 0.599579 |
| 7 (partial) | 40 | 0.295708 | 0.194611 | 0.7676 | not at epoch end |

All23 new DEV evaluations failed to improve the existing best. Best new DEV
was0.509688 at65; historical best39 is0.483056. Last DEV351 is0.640681,
32.63% worse than best and
33.18% worse than the saved matched
zero-return DEV comparator0.481048. Historical best is itself
0.42% worse than zero on this objective.
Falling training error and rising DEV error are consistent with overfitting;
this evidence does not isolate whether capacity, aggressive learning rates,
regime shift or another mechanism causes the divergence. No evidence here
supports continuing the same settings simply for more epochs.

Mean standardized training sigma declined; no new cell hit the logged variance
floor. This does not establish calibrated intervals. No new validation predictions,
Gaussian NLL, MAE/RMSE, coverage or interval widths were produced: `finalize=false`.
Prior published validation metrics remain prior evidence, not a test of later
weights. Final holdout remains unscored.

## Execution and limitations

All300 new update records retain encoder/mean3e-4, variance1e-4. Recorded losses
are finite. Telemetry sampled150,423 times with no query errors; maximum measured
used memory10,219MiB and conservative bound10,679MiB, below11,100MiB by421MiB.
The timeout ended the reporting path before a final frozen-backbone fingerprint
and full terminal report; those final checks are not inferred from prior QA.
No active training entrypoint was found during inspection.

Conclusion: preserve selected best39; latest352 is useful for resuming state but
is not the selected forecasting checkpoint. More fitting improved training loss
without improving development performance. No training/settings changes were made.

Independent read-only verification was attempted through the existing router,
but report-registration and enum admission errors exhausted its task attempt
budget before investigation. No independent approval of this analysis is claimed.
Evidence is preserved under `runs/ltc-highres/manual-run-analysis/`; overseer
arithmetic and source-artifact hashes are in `summary.json` there.
