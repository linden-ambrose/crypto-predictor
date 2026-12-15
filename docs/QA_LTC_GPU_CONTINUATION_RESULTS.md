# Independent QA: incomplete CP27 continuation evidence

**PASS for the frozen failure/provenance report only. The training attempt
FAILED.** Exit 125 on stale telemetry committed zero new updates; durable latest
remains 27 and selected best remains 26. There is no completed continuation,
predictive evaluation or authorized retry to promote.

## Task, actual identity and scope

- `task_id`: `ltc-highres-gpu-continuation-results-qa`
- `review_of`: `ltc-highres-gpu-continuation-training`
- Actual independent reviewer `/root/gpu_accumulation_qa`, distinct from systems
  producer `/root/gpu_accumulation_impl`. Actual/requested `gpt-6.1-sol`, medium
  effort, client 0.163.0; STANDARD under the exact user continuation exception,
  including results/provenance review and developer admission. Global policy and
  logical advanced floors remain unchanged. This is not advanced review.
- Read normal registered identity MAIN
  `runs/ltc-highres/gpu-continuation/results-qa.identity.json`: genuine session
  `01a141ab-6ad3-7bf1-a05a-f3d0493e37bd`, observation
  `2026-10-18T22:51:19.219Z`, runtime-file SHA256
  `3c11a3465e63250eefec9d36059ddfffe8e8c5aff21c3cb50b4bba6e500e5db8`;
  genuine path
  `/home/linde/.codex/sessions/2026/10/15/rollout-2026-10-15T18-25-15-01a141ab-6ad3-7bf1-a05a-f3d0493e37bd.jsonl`.
- Read admitted compact handoff in MAIN
  `runs/ltc-highres/gpu-continuation/results-qa.route.json`. Route truthfully uses
  `fallback:live_disabled`, zero provider attempts, not live GLiDE success.
  Metrics-reproduction acceptance is unavailable because prediction phases never
  ran; this report does not waive that requirement for a successful experiment.
- All commands ran in `/home/linde/Desktop/crypto-predictor/.worktrees/router-qa`.
  Sole owned output is this report. Applicable project instructions/QA role and
  prior code/data/loss/repair/core/benchmark approvals are reused unchanged.
  No GPU work, model load, new original-parent/weight hash, provider call, hardware
  audit, tests for unchanged code, retry or shared source/status edit occurred.

## Exact report and artifact binding

SYSTEMS means `/home/linde/Desktop/crypto-predictor/.worktrees/systems`.
Run-relative files below are in SYSTEMS
`runs/ltc-highres-gpu-continuation/training/`; MAIN artifacts are in
`runs/ltc-highres/gpu-continuation/`.

| Reviewed artifact | Independently computed SHA256 |
| --- | --- |
| SYSTEMS `docs/LTC_GPU_CONTINUATION_RESULTS.md` | `3e4543e4256eedeb7d622da4f4f2bc9f917f2333e7707102a734ebfa4eee1026` |
| Run `manifest.json` and `memory-cap.json`, identical bytes | `0792381faa86c785ae2df10ca4b5c5c68645715f6c54ce4697285ad54cd28938` |
| Run `continuation-window-start.json` | `4f2aac10d8946066f7c5db3e03738ea526e4527d3b7e76a12f6d94b23e605529` |
| Run `continuation-window.json` | `8d2dc8f238601bbbfa5b6a3192c52da7225602ac5facf42425989d6bea8d42bf` |
| Run `updates.json` | `30428adf498dbca7cd6fffed1548b4c3c97d3ff2d41010972c43d0a0a8ab97bb` |
| Run `progress.json` | `1d7c536456c28667a3f7d1bf7ded6b2f95d63088b647ae1457bfd127191d57cb` |
| Run `latest.pt`, post-failure | `59c3525e2c5ed8af97521af81b97514b579db49ffbf9322dfbda85450c743281` |
| Run `best.pt`, post-failure | `829fbb4cef8ea15021d32119c632640348d4c1b5603068d9ddd5474e68a7d1ea` |
| MAIN `training-execution.json` | `b43a4f3627ac2aae1747ae5608374a7b693964bc62430ddd97a62849cd4b39a5` |
| MAIN `training.route.json` | `5364eee3ad5dc249e042203426a515ad04b7fcf8a5f124275829714e17b5f305` |
| MAIN `training.identity.json` | `6aadc829b0f440759ca5df1ebebcd6bc67d89933fa6127ad8a2c2c9022354ecd` |
| MAIN `code-qa-receipt.json` | `84a437bf30109639536559691b7fc335dc4a49e76c9df355b26dcd894dba0a57` |
| MAIN `dev-zero-baseline.json` | `541a7159446a6d0965acbc620b41eda2db54af9ec74d013ee8db07c8b4fe240e` |

## Checks actually run and findings

Standard-library Python reads/hash/arithmetic/assertion commands exited0. Read
producer report, actual failure/progress/window/updates, host execution/route/
identity/code receipt, inherited selection and zero comparator; inspected the
bounded host log tail showing canonical lock and six loaded shards. An initial
JSON display expanded embedded historical alignment and was truncated; corrected
targeted field extraction recovered only required lineage/selection/limits and
failure summaries. No conclusion relies on omitted display output.

Independently checked manifest and memory-cap byte equality; exactly 27 committed
update events numbered 1..27; candidate 28 with 256 origins and 765 valid cells;
runtime 57th microstep with 56 completed and deferred metrics pending. The partial
native accumulation was never promoted. Streaming SHA256 of the two staged
checkpoints after failure exactly matches their staging-time hashes in the window
artifact. This independently confirms neither staged latest nor staged best was
replaced by a new commit. No original checkpoint reread or tensor/model loading
was needed. Original parent validation/RNG/optimizer/state copying reuses the
reviewed adapter gates; hard exit supplies no new final tensor-integrity proof.

Lineage pins original latest27
`44000843118204ce0ce798d5992e9bb788a5df0c7dcab38630ae63548d0dd6d6`
and best26
`bf327b39b53d306b28267cebb22d78991e51f7fc07b13f4df3cb1434ab6bd3b6`.
It retains code approval, adapter/plan/authorization pins, original selection and
budgets; first native update is 28. No original output path was written by the
reviewed adapter/runner. Preserved DEV events are 0/13/26, selected point
0.5241131819805556. No newly eligible DEV 39/52 event exists.

The freshness violation reproduces directly:
`290587.375409658 - 290582.260363581 = 5.115046077s`, exceeding 3s. Receipt records
1413 successful samples/queries, zero errors, maximum completed query 0.191599s,
and no query shown in flight. These observations do not establish why acquisition
stopped or became stale. Root cause remains unconfirmed; no diagnosis is claimed.

Reported sampled conservative peak 10696523776 bytes equals 10201 MiB, 899 MiB below
11100 MiB; last free 2124414976 bytes equals 2026 MiB. Sampled memory.used peak is
9742 MiB. No OOM or sampled over-cap event is established; unsampled spikes cannot
be excluded. Final fresh telemetry, final frozen-backbone fingerprint, peak
PyTorch allocation/reservation and host RSS were not durably reported by this
hard-exit path. Successful benchmark values cannot fill those gaps.

Window start 290364.637409849 and overall end 293954.637409849 preserve 3590s internal
allowance, inside the total 3600s authorization including cleanup; train/dev authorization
remains 2400s after actual readiness. No first commit saved a finite phase deadline;
durable initial train_end=None is not permission to restart readiness. Guard
elapsed 222.737994s and host wall 229.248391s use different starts. Approximately
3367.262s remained on the scheduled overall clock at failure, but the one attempt
ended and this historical arithmetic grants no retry. Old budget 0 and expired
historical 1941s are unchanged.

Runtime cumulative microsteps 6968 equal 6912 inherited plus 56 new. Transfer/
CPU-addition/CPU-optimizer/weight-transfer counters are inherited history, not
complete native update timing. No current complete-update throughput or speedup
can be derived. The earlier successful one-pair benchmark remains separate.

The host receipt confirms exit 125 and process completion. Actual operator is the
registered systems worker, requested/actual gpt-6.1-sol/medium; fallback admission
used effective STANDARD/sequential and canonical shared lock with unchanged
permissions. This is not evidence of a fresh live provider authentication success.

## Missing results and disposition

Independently confirmed no calibration-raw, predictions, selected-replay, metrics
or paired-block artifacts exist in this attempt. No new DEV 39/52, calibration,
H1 validation, canonical metrics or H2 scoring ran. MAE/RMSE/NLL/coverage/width/
floor reproduction and selected-prediction replay are legitimately unavailable.
No successful-run result, frozen-state completion or predictive skill is certified.

Inherited DEV initialization 0.9927559783 versus best26 point 0.5241131820 is an
improvement over initialization, but remains worse than the separate zero-return
reference 0.4810479567 by about 0.0430652253. These are preserved pre-attempt/CPU
references, not continuation achievements; the zero comparator never selected a
checkpoint. No claim of forecast skill, profitability or cost savings is supported.

The producer report accurately closes the failed attempt without promoting
partial progress. **PASS applies only to failure/provenance reporting.** Further
telemetry investigation or a new execution window requires distinct authorization;
this review grants no rerun, extension, guard relaxation or automatic resume.
Formal linked review registration and shared STATUS remain overseer/systems
registrar responsibilities.
