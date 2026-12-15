# Completed Phi-4 timeout: evidence and limits

The original real Litecoin run remains incomplete, with no selected checkpoint
or validation predictions. Its independently reviewed failure record is preserved
in `runs/ltc-first-real/phi4/failure.json` and `docs/QA_LTC_FIRST_REAL.md`.

The approved fit chronology provides 13,119 origins with at least one matured
target: 13,116 / 13,093 / 12,949 valid labels for 3h / 24h / 168h. These counts
derive from the existing approved grid, gaps and maturation rules, not a new
coverage audit. A complete pass at effective batch 256 requires 52 updates.

The timed-out configuration used three ordered history tokens plus one query,
microbatch 1 and 256-step gradient accumulation. The frozen official Phi-4 NF4
backbone, BF16 processing and float32 separated mean/variance objective are
unchanged. Adam used learning rate .001 and weight decay .0001, seed 7.

The wrapper took 1,948.213 seconds; the runner took 1,948.116 seconds. The
training budget was 1,800 seconds. Shard-loading progress indicates roughly
79 seconds, which is not a complete model-load measurement. Completed
microsteps, optimizer updates, training duration, development-evaluation time
and fingerprinting duration were not separately recorded. Consequently actual
examples/second and full-epoch duration cannot be reconstructed responsibly.

Peak allocated memory was 8,800,168,960 bytes; reserved memory was
9,095,348,224 bytes (9.10 decimal GB). The final device sample reported
9,396 / 12,227 MiB used/total, with 2,371 MiB free. This final sample is not a
peak-total-memory measurement or permission to consume all remaining VRAM.

The operational defect was epoch-only progress preservation and selection:
the budget expired before a complete epoch/checkpoint, leaving no resumable
training state. The bounded replacement records committed optimizer updates,
atomic resumable state, explicit development-selection events and phase timing.
The five-minute post-load profile will measure the actual throughput bottleneck;
no larger training schedule is approved yet.

Profile and resume acceptance criteria: `docs/experiments/PHI4_SCHEDULE.md`.
Derived count evidence: `runs/phi4-schedule/prior-origin-counts.json`.
