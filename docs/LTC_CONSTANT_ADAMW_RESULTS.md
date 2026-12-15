# Constant AdamW Litecoin run: incomplete full-data pass

Execution outcome: **time cap, exit124; 27/52 optimizer updates committed**.
This is not a completed full-data forecasting comparison. The full eligible data
population was scheduled, not silently replaced by a subset; timeout interrupted
its seeded permutation at6912/13116 durable origins (52.70%). No second invocation,
rate reduction, file repair, model loading or inference was performed in analysis.

The overseer assembled this report from actual saved artifacts after the original
systems operator hit an account limit; that limit did not stop the already-running
job. No unavailable worker was repeatedly respawned. Distinct result QA is pending.
Actual GPU operator was /root/phi4_hash_systems, requested/runtime-confirmed
 gpt-6.1-sol/medium; genuineGLiDE recommended standard/systems/single/none and local
 dependency guard enforced sequential canonical shared-lock execution. Earlier code,
data/loss/telemetry and repaired-checkpoint approvals are reused unchanged.

## Learning progression and selection

All recorded evaluations are complete development-only passes over2205 origins/
6429 mature valid cells. Scores are pooled standardized point loss (half MSE),
not raw-log-return MAE, Gaussian NLL or validation performance.

| Completed update | Development point loss | Change from initialization |
| --- | ---: | ---: |
| 0 | 0.992755978334 | 0 |
| 13 | 0.540350746613 | -0.452405231720 |
| 26 | 0.524113181981 | -0.468642796353 |

The best evaluated checkpoint is **update26**, a47.2062% reduction from randomized
initialization. Pooled standardized RMSE falls from 1.40908196
to 1.02382927; this is not a per-horizon raw-return RMSE.
No evaluation at39/52 occurred; state.selection_complete remains false under the
approved full-pass selection procedure. Initial checkpoint was eligible and exact
ties favored earlier checkpoints. This observed development improvement is relative
to initialization, not evidence of beating zero-return/ridge/small-model baselines,
Phi-4 incremental value, independent final-test skill, trading profitability or
other-asset generalization.

Training window1 point/uncertainty losses1.04386377/1.04386791; window27
0.47598180/0.46043461. First5 cell-weighted point loss0.954510 vslast5 0.471106.
These are distinct training batches; falling losses alone do not prove forecasting
skill. Uncertainty values are the training surrogate, not measured Gaussian NLL.
Every one of27 committed update records has constant AdamW rates encoder/query/
identity0.0003, mean0.0003, variance0.0001. No scheduler or clipping was used;
all required group norms are finite/nonzero. This verifies actual observed updates,
not an unexecuted update52. Mean/variance gradient separation was unchanged.

Last-window standardized predicted sigma: mean1.01905947, min0.71092528,
max1.36818862. Zero floor-saturated cells among20638 committed valid-cell
observations; variance floor1e-4 standardized. Sigma is predictive deviation, not
an interval half-width or confidence guarantee. No calibration/coverage claim follows.

## Progress, checkpoint and failure evidence

latest.pt: optimizerupdate27;6912 durable microsteps/origins;20638 valid labelcells;
16 trainable tensors, three disjoint optimizer groups12/2/2, native AdamW moment
step27 for every state. best.pt: update26,6656 origins,19872 valid cells, selectedtrue,
optimizer step26, best_score0.5241131819805556. Both exclude frozen-backbone tensors
and retain exact scales, normalization, model/layout, source/config identity,
optimizer moments, RNG, sampler and development event state. CPU metadata inspection
is not a live CUDA resume-parity check. Checkpoint hashes are recorded by independent
artifact review; no large Phi-4 weight hashes were repeated for this analysis.

Timeout interrupted candidate28:249 microsteps fully accumulated and microstep250
in progress (gradient_copy_to_cpu). Those are NOT committed progress or resumable
partial gradients. Original latest27/best26 remain intact. The final partial effective
batch of60origins/178cells was never reached; its implementation tests are reused,
not described as exercised by this run. Final full frozen-weight fingerprint comparison
was not reached; per-update frozen trainability/absence-of-gradient checks ran, but
that is not a final full-weight equivalence proof. Required preflight was retained
and execution advanced beyond it; no hash failure, OOM or sampled telemetry failure
is the recorded cause. Historical read instability remains unresolved and user-accepted.

No calibration.json, calibration/validation prediction ledgers or model comparison
metrics exist. The approved runner gates these phases on complete-pass selection,
so do not score update26 by bypassing that gate. No validation MAE/RMSE/NLL/coverage/
width or matched-baseline differences can be reported. H2 finalholdout was not scored.
Historical models used hourly-source labels/different inputs and capacity; future
comparisons must replay them against identical canonical five-minute target cells
and are not controlled architecture-only comparisons.

## Runtime, memory and bottleneck

Host execution15:38:52.559557–17:20:50.569652 UTC on2026-10-15:
**6118.010095s (101m58s)**. Runner hard-cap receipt elapsed6112.942024s.
Model-ready offset derived from recorded deadline:152.942024s; train/dev cap5960s
was fully consumed. Exact separate loading vs preflight/fingerprinting times were
not retained by the hard-exit manifest and cannot be reconstructed precisely.

Durable checkpoint counters: completed-update training5303.607129s;
three full development passes324.104977s; checkpoint counter111.075877s. The saved
checkpoint counter excludes its own latest write and does not fully isolate all
best/dev checkpoint I/O; these components are not an exhaustive timing partition.
Candidate28 was still uncommitted at timeout. Overall allowance was not exhausted.

Committed training throughput1.303264 origins/s; last10 updates1.370560 origins/s.
CPU transfer/accumulation counters through latest27:1634.701635s gradientcopies,
423.682858s accumulation,26.428487s native CPU optimizer,1.054241s weightcopies.
Copies+accumulation alone account for38.81% of completed-update training time.
Keeping optimizer state/gradients in RAM is a material throughput cost; no placement,
precision, rates or batch settings were changed during execution.

Sampled conservative total device peak **9881MiB** (total minus actual free,
including reserved device overhead), below **11100MiB**. NVIDIA reported-used
peak9421MiB is a separate accounting field. Peak allocated8488.889MiB, peak
reserved8866MiB, host maxRSS7673044KiB (~7.32GiB). Sampled telemetry had no errors;
all committed safety checks passed. Sampling can miss brief spikes; no continuous
system-wide bound or hardware reliability proof is claimed. Postrun supported host
compute query was empty and shared-lock probe available; no competing GPU job started.

## Budget and next bounded prerequisite

Original limits6300s train/dev and8400s overall, previous conservative debits278+62.
This run used5960s of remaining train/dev and host6118.010095s (ceil6119) overall.
Current remaining: **0s training/development,1941s overall (32m21s)**.
Immutable prior budget snapshots remain; latest accounting is budget-after-run.json
and runs/ltc-highres/current-budget.json. Remaining overall time does not authorize
more training or renewal of checkpoint absolute deadlines. No retry/extension occurred.

To finish the same pass from latest27 would require6204 remaining origins/25 updates
and scheduleddev39/52. Based on last10 measured training throughput, training alone
is extrapolated4526.6s (~75m27s), two dev passes216.1s, regular checkpoint writes
~106.8s, plus loading/preflight ~152.9s and unmeasured additional evidence/calibration/
validation costs. This is a proposal, not an approved budget or new invocation.
A separately authorized continuation budget and bounded resume-deadline amendment
are needed. The reusable manual script starts fresh; repeated fresh runs would
restart this progress and do not complete the interrupted pass.

Reproduction evidence: runs/ltc-highres/constant-adamw/training-execution.json
records exact approved command; schedule.json and code-receipt.json pin configuration
and reviewed sources. Actual data/model files stay outside Git. Existing output:
.worktrees/systems/runs/ltc-highres-constant-adamw/training/{latest.pt,best.pt,
selection.json,updates.json,progress.json,hard-cap.json,manifest.json}.
Analysis summaries: runs/ltc-highres/constant-adamw/{analysis.json,
checkpoint-summary.json,budget-after-run.json,postrun-cleanup.json}.
No full test suite, hardware investigation, large backbone rehash or extra fit ran.
