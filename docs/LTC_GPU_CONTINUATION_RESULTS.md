# CP27 native GPU continuation: incomplete attempt

The single authorized continuation **failed closed on stale whole-device
telemetry**, exit code 125. It committed **0 new updates**. The last durable update
remains CP27 and selected best remains inherited CP26. The attempt reached
microstep 57 of candidate update 28, with 56 microsteps complete, before the guard
ended the process. No retry, extension, telemetry change or repair was attempted.
This is a completed failure-evidence report, not successful training or forecasting
evaluation. `full_comparison_complete` is false.

## Exact failure and preserved evidence

The authoritative systems-worktree receipt is
`runs/ltc-highres-gpu-continuation/training/memory-cap.json`; `manifest.json`
contains the same failure record:

```text
status: incomplete_memory_cap
error_type: MemoryLimit
error: stale whole-device telemetry
exit_code: 125
phase: accumulation
durable_updates: 27
candidate_update: 28
elapsed_seconds: 222.73799354804214
```

Runtime diagnostics identify `microstep_in_update=57`,
`completed_microsteps_in_update=56`, origin index 312 and stage
`microstep_forward`. Candidate update 28 was supposed to contain 256 origins and 765
valid target cells. Metrics remained explicitly pending; no complete-update loss,
gradient evidence or optimizer update was committed. The 57th microstep was not
recorded complete. `updates.json` retains exactly 27 inherited committed events,
ending at update 27.

The receipt's telemetry observation was at monotonic 290587.375409658. Its last
received sample was at 290582.260363581, giving **5.115046077s receipt age** against
the unchanged 3s freshness limit. The last request/receive interval was
290582.224189203 to 290582.260363581, or 0.036174378s. Diagnostics record 1413 queries
and 1413 successful samples, no query errors, maximum completed query duration
0.191598907s, and no query shown in flight at the saved observation. These facts
establish the freshness violation; they do not establish why acquisition stopped
or why the receipt became stale. Root cause remains unconfirmed. This assignment
did not diagnose, alter or retry telemetry.

| Saved memory evidence | Value |
|---|---:|
| Sampled peak `memory.used` | 10215227392 bytes = 9742 MiB |
| Sampled peak total minus actual free | 10696523776 bytes = 10201 MiB |
| Conservative whole-device cap | 11100 MiB |
| Observed margin below cap | 899 MiB |
| Last-sample actual free | 2124414976 bytes = 2026 MiB |
| Tightened allocator fraction | 0.8475892510928976 |
| Allocator quota | 10457448448 bytes |
| Measured nonallocator allowance | 1047527424 bytes |
| Allocator guard margin | 134217728 bytes |

No sampled over-cap event is established by this receipt. Exit 125 here means
the memory-telemetry guard failed its freshness contract, not evidence of an OOM
or an 11100 MiB breach. Samples cannot exclude unsampled spikes. Peak PyTorch
allocated/reserved memory, host RSS, final fresh telemetry and final frozen-model
fingerprints were not durably reported by the hard-exit path and are unavailable
for this attempt. The earlier successful benchmark's memory/fingerprint values
must not be substituted for those missing final measurements.

## Window, restoration and durability

The authorized new window was recorded before CPU staging:

```text
started: 290364.637409849
overall_end: 293954.637409849
initial train_end: null
train/dev authorization: 2400 seconds after actual model_ready
overall authorization: 3600 seconds
internal process allowance: 3590 seconds, plus 10 seconds cleanup reserve
```

Staging validated the fixed parent/config/source/data/oracle identities, preserved
the old CPU history, and produced derived copies with explicit continuation
lineage. The saved staging artifact recorded latest SHA256
`59c3525e2c5ed8af97521af81b97514b579db49ffbf9322dfbda85450c743281`
and selected best SHA256
`829fbb4cef8ea15021d32119c632640348d4c1b5603068d9ddd5474e68a7d1ea`.
These are staging-time hashes, not additional post-failure model hashes.
Original latest CP27 and selected CP26 were input-only; no original checkpoint
path was written. No completed new update replaced the staged checkpoints.

The original input pins remain:

- Latest27: `44000843118204ce0ce798d5992e9bb788a5df0c7dcab38630ae63548d0dd6d6`.
- Best26: `bf327b39b53d306b28267cebb22d78991e51f7fc07b13f4df3cb1434ab6bd3b6`.

The unchanged runner passed strict derived identity/optimizer/RNG/sampler restore
and entered update 28 at elapsed 204.050576766s, with durable update 27. The log
shows all six official Phi4 shards loaded; no new model/loss/precision/rate or
data setting was introduced. Original optimizer/source/selection history and
budgets remain in the copied checkpoint lineage; past CPU updates are not
relabelled as GPU updates. No new final integrity attestation is claimed after
the hard exit.

The runtime timing counters in the guard receipt are mostly **inherited CPU
history**, not this attempt's native accumulation timing:

| Cumulative counter | Receipt value |
|---|---:|
| Gradient transfer | 1634.7016346669106s |
| CPU gradient accumulation | 423.6828584191062s |
| CPU optimizer | 26.42848708800466s |
| Updated-weight transfer | 1.0542414620013005s |
| Microsteps | 6968 = 6912 inherited + 56 new |

The first four counters match the inherited CP27 history; the new partial
update had not reached the once-per-update gradient transfer or CPU AdamW step.
They cannot be used to calculate this attempt's transfer fraction, complete-update
throughput or speedup. The earlier 3.48684x benchmark is a separate successful
one-pair measurement and does not make this interrupted continuation successful.

At the guard timestamp, arithmetic on the pinned new overall end leaves
3367.262006452 seconds before that scheduled end. This is historical accounting
only: **the single attempt ended, and no remaining time authorizes a retry**.
The original exhausted production budget remains 0; the previously unused 1941
seconds remain expired. No budget record was renewed. There was no first new
commit saving an actual finite train/dev deadline; the durable initial
`train_end=None` must not be treated as permission to restart model readiness.
Existing-output refusal, the one-time host log and no-retry authorization remain
in effect.

## Selection and predictive results

No DEV 39/52, calibration, H1 validation, canonical metric comparison or selected
prediction replay ran. There are no new MAE/RMSE/NLL/coverage/width/floor metrics,
no new selected checkpoint and no new predictive-performance result. H2 was not
scored. The preserved selected checkpoint and initial/zero DEV references below
are **inherited evidence**, not measurements produced by this continuation:

| DEV reference, 2205 origins/6429 valid cells | Standardized point loss |
|---|---:|
| Initialization, update0 | 0.99275597833375 |
| Inherited update13 | 0.5403507466134164 |
| Inherited selected update26 | 0.5241131819805556 |
| CPU-only zero-return comparator, same training-only scales | 0.48104795667502626 |

Inherited best26 improves over initialization by 0.4686427963531944 point-loss
units but remains worse than the zero-return comparator by about 0.0430652253.
This failed attempt supplies no evidence of improvement over that zero baseline
or of predictive skill/profitability. The source references are the staging
artifact's preserved `source_selection.dev_events` and main-project
`runs/ltc-highres/gpu-continuation/dev-zero-baseline.json`. The zero comparator
did not enter checkpoint selection or change the schedule.

## Admission, execution and review boundary

The exact one-time host command was:

```sh
/home/linde/Desktop/crypto-predictor/.venv-backbone/bin/python /home/linde/Desktop/crypto-predictor/runs/ltc-highres/gpu-continuation/approved_training_once.py
```

This is a record of the consumed command, not an instruction to rerun it.
Source-bound independent code QA passed and normal linked router review recorded
`independently_approved=true` before execution. The approval receipt hash was
`84a437bf30109639536559691b7fc335dc4a49e76c9df355b26dcd894dba0a57`;
the reviewed host hash was
`b077ea747b8e8074dda54965c8205a297e935ff088a736a60a95bd5ef4701ed7`.
The host deliberately disabled live routing after the known authentication failure;
admission was truthfully `fallback:live_disabled`, effective STANDARD
systems/sequential, with guards and permissions unchanged. No paid authentication
request was retried. The canonical shared project GPU lock was acquired.

Actual/requested operator was `/root/gpu_accumulation_impl`,
`gpt-6.1-sol`/`medium`, genuine runtime client 0.163.0. The registered evidence path
is `/home/linde/.codex/sessions/2026/10/15/rollout-2026-10-15T18-17-53-01a141a4-adea-78c1-9635-ba081f668c9f.jsonl`.
Main-project `runs/ltc-highres/gpu-continuation/training.identity.json` records the observation.
The host execution receipt records start `2026-10-18T22:43:03.305567+00:00`,
finish `2026-10-18T22:46:52.553958+00:00`, 229.248391 seconds of host process wall,
and exit 125. The guard's 222.737994 seconds use the later adapter start, so these
two timing origins must not be conflated. Process completion is confirmed by the
host wait receipt; no claim about agent quota or future worker availability is
needed.

All run artifacts remain under systems
`runs/ltc-highres-gpu-continuation/training/`; main-project
`runs/ltc-highres/gpu-continuation/` holds host log, execution/route/identity and
approval records. Prior 7 passing adapter fixtures, three independent focused code
checks and the approved core/benchmark evidence were reused. No new tests,
model hashes, GPU probe, diagnosis, repair or retry followed this failure. The
approved adapter/config/plan and core were not edited.

The next bounded task is independent failure/provenance review under
`ltc-highres-gpu-continuation-results-qa`, report
`docs/QA_LTC_GPU_CONTINUATION_RESULTS.md`. Missing prediction phases must be
reported as unavailable; this review must not manufacture completion or rerun
training. Any future telemetry investigation or new experiment would require its
own explicit scope and authorization. This attempt is closed.
