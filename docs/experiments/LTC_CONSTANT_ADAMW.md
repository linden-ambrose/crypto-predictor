# Constant AdamW full-data Litecoin experiment

User authorizes a new configuration and one execution after scoped independent
review. The historical reliability risk is explicitly accepted without offline
RAM testing. This does not weaken integrity, telemetry, finite-value, memory,
permissions, lock, chronology or final-holdout gates. No automatic retry.

Seed7; all13,116 eligible hourly origins; microbatch1; effective256; one full pass,
52 updates, final60 origins/178 valid cells. Same reviewed880-bucket/17,600-input
encoder and frozen official pinned Phi-4, NF4/double/BF16 and FP32 custom weights.
Canonical five-minute targets and training-only scales, unchanged fit/dev/Q4
calibration/H1 validation chronology; H2 final holdout unscored.

New selectable CPU shadow native AdamW preset (legacy Adam remains selectable):
encoder, learned query and asset identity group lr0.0003; mean head lr0.0003;
variance head lr0.0001. Each trainable parameter exactly once; unknown trainable
families rejected; frozen backbone excluded. Existing betas0.9/0.999, eps1e-8,
weight_decay0.0001, foreachFalse retained. Requested AdamW uses decoupled weight
decay, distinct from prior Adam; document that comparison difference. No scheduler,
warmup, decay, plateau response, rate reduction or global clipping. Existing
separate mean/variance clipping remains disabled, norms and no-clipping reported.

Only full development point loss at updates0,13,26,39,52. Update0 initializes
best.pt/latest.pt before fitting and remains eligible. Strictly lower point loss
wins, minimum_delta0; exact ties keep earlier checkpoint. No early extra dev or
validation selection. Checkpoint/resume pins preset, all groups/rates, sampler,
RNG, initialization event, pending dev and progression. Resume cannot silently
restore a changed rate or scheduler. Old experiments/checkpoints preserved.

After each completed update persist losses, fixed rates, gradient norms/clipping,
examples/microsteps/valid cells/update, sigma/floor summaries, phase timings and
memory. Atomic latest checkpoint per update. Save logs only for committed updates;
interrupted updates never promoted. Initial and scheduled development events log
point loss relative to initialization. Dev selection independent of calibration
and validation. Evaluation microbatch1 streams CPU outputs without graphs.

Budget record runs/ltc-highres/integrity/remaining-budgets.json: original6300/8400
less conservative278+62 elapsed debits leaves5960s train/dev and8060s overall.
No additional active training occurred since; these are maximum remaining caps,
not a reset. Overall includes load/fingerprint, checkpoints, selection, calibration,
validation and evidence. Existing bridge reserves10s cleanup/receipt inside8060s.
Extra initialization dev evaluation consumes the same cap, not an extension.
CPU optimizer transfer throughput remains unmeasured for a complete pass; no claim
that the earlier GPU-Adam4.67examples/s guarantees completion. Stop safely on every
existing failure gate; preserve durable latest/best and exact diagnostics. No
rate adjustment, file repair or automatic second invocation.

If selection completes and time permits: calibration-period-only fitting and H1
predictions, matched baseline metrics on identical canonical target cells. Expose
MAE/RMSE, GaussianNLL/proper interval scores, coverage/width, deviation and floor
saturation. Retained models used hourly-source training targets and different
representations/capacity; comparison is not controlled architecture-only evidence.
A first seed is preliminary and does not establish profitability/generalization.

Scope ownership: systems changes highres_full.py, highres_memory.py and focused
new tests in isolatedsystems; overseer integrates and owns spec/config/fixed host
bridge; distinct QA reviews amendment and final artifacts under exact user standard
exception, global policy unchanged. Reuse approved loss/data/features/checkpoint
repair/telemetry, no broad hardware or router optimization audit.
