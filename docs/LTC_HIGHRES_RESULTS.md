# 60-day LTC history: implementation and feasibility results

The new representation and both bounded GPU probes passed independent QA.
This is implementation/feasibility evidence, not a forecasting result. No long
fit, calibration, validation scoring or final-holdout scoring was performed.
Existing hourly caches, three-summary-token/quantile configurations, checkpoints
and historical results remain separate and unchanged.

## Data and preprocessing

Coinbase Exchange LTC-USD five-minute opens: 2022-11-01 23:55 UTC inclusive
through 2026-01-01 exclusive. The predecessor plus full pre-2023 context is
present; context is never a training origin. Assumed publication latency is
60 seconds after close, not measured historical availability.

All 1,388 immutable pages were independently verified, including hashes,
sidecars, actual descending order and end-inclusive responses. Requests use
240 five-minute buckets, safely below the maximum 300 returned candles.
There are **332,929 expected /332,749 observed /180 missing** candles, in twelve
gap runs. No fills or cross-gap returns were introduced. Missing counts by
period: context0, fit89, development0, calibration15, validation2, H2 availability74.

The approved store has **26,288 hourly input rows** (of26,304 candidates), shape
`[26288,880,10]`, with explicit masks. Sixteen missing-current-close origins
are excluded; no full-window or .95-coverage gate exclusions occurred. All
4410 H2 input rows have zero targets and false valid-label masks; they are
availability-only. Eligible validation counts are4341/4320/4176 for3/24/168h.
These are eligibility counts, not forecast scores.

Layout: E120 six-hour +D184 three-hour +C96 hourly +B192 fifteen-minute +A288
five-minute buckets, oldest first. Ten exact underlying-five-minute summaries
and ten masks per bucket flatten to17,600 coordinates. Fit-only positional
normalization, exact label endpoints and all split cutoffs were independently
recomputed. Payload hashes/schema and atomic completion reject tampering or
incomplete stores. Store estimate1,161,085,440bytes; builder estimate196,649,280bytes.

Data version `b5d878af98fd44049d3b96d1c584000e5bf2b383e2f8b0c803712533e3db4a72`;
layout `e62f4c9fe06977b8818bf40c8d43c688167979ac5246ed74f1226038e5276636`;
preprocessing `ba768a8dd60f8562e8bba3ce6e70b5513e8ed08d56f8008fc44af99b6e94ed4f`.
Cache/store: `data/coinbase-ltc-5m`, `data/ltc-history-60d-v1` (outside Git).

## Actual GPU evidence

Both probes used the exact100,629,504-parameter FP32 history encoder, learned
LTC identity addition and two tokens `[history,LTC query]`. The official frozen
Phi-4 revision remains `2db69c1c3e91a05d2c64a3185acfbaf36f744e25`;
160 modules were observed as NF4 double-quantized/BF16 on CUDA, with SDPA and
generation cache disabled. Current official shard SHA256s were checked.
The existing environment, shared main-project lock and specifically approved
host bridge were used; no offload, input shrink or precision change occurred.

| Measurement | Synthetic | Real fit-only inputs |
|---|---:|---:|
| Backbone loading seconds |85.529|79.785|
| Post-load seconds, including evidence/checkpoint |36.137|36.791|
| Overall seconds, including SHA checks/bootstrap |186.794|183.291|
| Completed steps, including resumed step |5|13|
| First optimizer-step seconds |1.218|1.257|
| Steady step seconds, excluding first |.218|.214|
| Peak allocated bytes |10,429,562,368|10,426,301,952|
| Peak reserved bytes |10,737,418,240|10,917,773,312|
| Sampled whole-device peak bytes |11,439,964,160|11,621,367,808|
| Host maximum RSS KiB |5,847,116|5,823,948|
| Checkpoint bytes |1,208,073,773|1,211,051,821|
| Checkpoint roundtrip/hash/resumed-step seconds |4.018|3.960|
| Reload maximum prediction difference |0|0|
| Adam counters across reload |4→5|12→13|

Whole-device peaks are **100ms samples**, not continuous peaks. Runtime load,
first-step and subsequent-step snapshots, sampler records, host RAM/I/O and
allocator counters are preserved in each manifest. Current complete custom
weights/gradients are402,681,880bytes each; Adam state805,363,824bytes. The
encoder alone contributes402,518,016bytes of weights and the same of gradients,
plus805,036,032bytes of Adam moments. Other memory includes backbone, attention,
temporary optimizer/dequantization allocations and driver/display use.

Every recorded custom gradient and sampled update is finite/nonzero. The mean
gradient flows through actual frozen Phi-4; variance detachment and uncoupled
loss/clipping semantics reuse reviewed code. Full frozen-parameter fingerprints
before/after match. Each checkpoint contains all16 custom FP32 tensors, all16
complete Adam states, CPU/CUDA RNG, layout, source/data identity and scales;
real checkpoints also contain feature-normalization state. Independent CPU
inspection checked every moment's shape, dtype and finiteness. Actual GPU reload
prediction parity passes atol1e-4 (observed0); an optimizer step succeeds afterward.
Full CPU resumed-next-step equivalence is tested. **No additional independent GPU
replay or full CUDA shadow-trajectory equivalence is claimed.**

Real fit-only scales are[.0124239929,.0338914487,.0853616673], with13110/13086/12942
mature valid targets. The real probe sampled the first twelve admitted fit
origins; its narrow input sample cannot establish whole-fit stability.
Steady throughput including input IO is **4.668 examples/s**; twelve-step
first-inclusive throughput3.321/s. Whole post-load throughput is.353/s including
encoder construction, fingerprints and checkpoint work. These are different
measurement boundaries and must not be interchanged.

**Outcome A, with tight measured limits:** encoder/head training fits at
microbatch1. Final real device-free memory was686MiB. Microbatch2 was correctly
refused: projected free716,505,088bytes versus required1.5GiB. This is not ample
headroom and not a promise that other workloads/batches fit. There is no basis
to reuse the old small-encoder microbatch2 result.

Hard post-load watchdog300s and overall bridge600s were respected. CPU-resistant
child STOP drill confirmed actual host SIGTERM cleanup, child absence and lock
reacquisition in5.51s. Initial missing-import/cooperative-deadline and feature
integrity FAILs remain recorded, with bounded corrections independently reviewed.

## Verification and workflow

Main focused integration:35 data/features/full-encoder checks PASS13.46s;
13 host-admission checks PASS. Two root-specific official-hash/preflight checks
PASS; unchanged21 probe checks reused. Independent numerical oracles,17 feature
corruption cases, complete real raw/scaler/label audit and actual checkpoint
inspection supplement tests. Reports:
[data](QA_LTC_HIGHRES_DATA.md), [features](QA_LTC_HIGHRES_FEATURES.md),
[model](QA_LTC_HIGHRES_MODEL.md), [systems](QA_LTC_HIGHRES_SYSTEMS.md),
[host admission](QA_LTC_HIGHRES_HOST_GUARD.md), [actual GPU](QA_LTC_HIGHRES_GPU.md).
The joint GPU report reviews both probes; formal linked producer approval is
the real evidence task. It does not turn feasibility into forecasting approval.

Live GLiDE governed meaningful assignments:17 genuine HTTP attempts, all200,
with bounded retry/caching semantics. Worker and distinct reviewer requested
and runtime-confirmed identities aregpt-6.1-sol/medium. Standard review/developer
admission uses this user's exact scoped exception, not changed global floors or
a claim that standard is advanced. GPU recommendation single was locally changed
to sequential because dependencies require it. Supported delegation remains
overseer-invoked, not automatic interception. Provider accounting warnings/raw
totals are preserved; costs and unmeasured total task tokens remain unknown.
An initial host-approval wait was aborted before any GPU/HTTP launch; the later
specific approved prefix succeeded. No credential or permission changes occurred.

Reproduction: [commands](LTC_HIGHRES_REPRODUCE.md).
Next: [proposed schedule](experiments/LTC_HISTORY_60D_NEXT_RUN.md), requiring
approval before any long fit. No forecasting skill, uncertainty calibration,
incremental Phi-4 value, profitability or other-asset transfer has been measured.
