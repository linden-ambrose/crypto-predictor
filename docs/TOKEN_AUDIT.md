# Bounded session token audit

Audit date: 2026-10-12. Owner: systems, task `token-session-audit`.
This is an investigation, not a benchmark of forecast performance or model quality.

## Scope and method

Read exactly five prior session files named by the main repository's ignored
`runs/task-routing-bootstrap/invocations.json`: the overseer and its original
four routing workers. Retain records with timestamp at or before
**2026-10-12 09:00:00 UTC**, so the current optimization task is excluded.
The overseer file begins on October 10; the worker files begin October 11.
This is a purposive local sample, not every project session or every worker.

Python standard-library parsing inspected structured metadata and classified
tool arguments/output strings in memory. Only aggregate counts, known project
document names, model/effort fields and session IDs were emitted. No message
text, shell command bodies, raw transcripts, authentication files, environment
values or account identifiers are included here. No network, provider, GPU,
installation or environment mutation was used. `python` was unavailable;
the audit used `python3` after that one failed invocation.

| Label | Session ID | Last included record (UTC) | Records |
|---|---|---|---:|
| Overseer | `01a1272a-af83-7912-9f42-9ce1e8c2882a` | Oct 12 08:46:07.787 | 3,271 |
| Systems | `01a12cf9-cf67-7df0-beba-1f1191d8ac2a` | Oct 12 03:05:26.360 | 353 |
| QA | `01a12cfa-2d99-7162-8961-dd0ee3508af0` | Oct 12 08:45:27.367 | 1,147 |
| Statistics | `01a12cf9-fac4-79a0-bef1-752560b40959` | Oct 11 22:06:12.959 | 295 |
| Model | `01a12cf9-9348-7a42-b6e9-ffd1becca958` | Oct 11 22:04:17.244 | 186 |

## Observed usage and attribution limits

Latest `token_usage_record.thread_token_usage` within the cutoff:

| Session | Input | Cached input (subset) | Output | Reasoning output (subset) | Total |
|---|---:|---:|---:|---:|---:|
| Overseer | 35,151,253 | 34,161,024 | 153,489 | 57,601 | 35,304,742 |
| Systems | 3,249,731 | 3,085,824 | 19,650 | 1,886 | 3,269,381 |
| QA | 16,134,359 | 15,763,072 | 56,195 | 19,094 | 16,190,554 |
| Statistics | 1,649,462 | 1,585,664 | 17,764 | 5,374 | 1,667,226 |
| Model | 1,011,036 | 972,672 | 11,776 | 1,933 | 1,022,812 |

There are respectively 366, 44, 164, 38 and 25 response usage records.
Within each sampled file, response IDs are unique and summing their `usage`
fields reproduces the latest thread fields above. Cache-write input is zero
in these records. Cached input is already included in input; reasoning output
is already included in output. Do not add either subset a second time.

The parallel `event_msg.token_count.info.total_token_usage` agrees for the four
workers but gives **34,859,047** total for the overseer, rather than 35,304,742.
The discrepancy is 445,695 tokens: 434,971 input and 10,724 output. Two
compaction records exist in that file, but this audit does not establish the
cause of the counter discrepancy. Preserve counter provenance and use
response-ID-deduplicated records for reconciliation; do not silently blend
these counter streams.

The older usage snapshots in `invocations.json` are consequently not the final
usage of these sessions. These thread totals include earlier turns and resumed
work. They are not task-local routing costs. Other spawned workers are outside
the sample; summing this table would not yield a complete milestone cost.
No supplied price schedule or actual billing records were inspected, so
financial savings and percentage savings are unknown.

Recorded `task_complete.duration_ms` fields exist for 9 overseer turns, 2
systems turns, 3 QA turns, and one turn each for statistics/model. These are
turn durations, including tool time and waiting, across different scopes;
overlapping agents prevent treating their sum as project elapsed time.
Requested wait duration is not elapsed wait duration. No inference-only
latency, critical-path improvement or response-time savings is established.

## Idle turns: concrete overhead, bounded causality

| Session | `wait_agent` calls | Outputs matching timeout | `sleep` calls | `list_agents` calls |
|---|---:|---:|---:|---:|
| Overseer | 2 | 2 | 28 | 5 |
| Systems | 0 | 0 | 0 | 0 |
| QA | 13 | 10 | 0 | 0 |
| Statistics | 5 | 3 | 0 | 1 |
| Model | 0 | 0 | 0 | 0 |

Timeout classification matched `timeout|timed out` in the corresponding
returned output. Fifteen such outputs were each followed by a recorded model
response in their session. Together those *next responses* report 1,504,462
input tokens (1,496,704 cached, leaving 7,758 uncached) and 3,529 output
tokens. This is observed processing after timeouts, **not an estimate of
eliminable tokens**: a next response can handle new information or useful work.

The overseer requested 25 sleeps of 50 seconds, two of 45 seconds and one of
40 seconds. Its two agent waits requested 10 seconds each. QA requested one
10-second and twelve 60-second waits; statistics requested five 30-second
waits. These are actual repeated synchronization calls; they demonstrate
avoidable-turn candidates without proving that every wait was redundant.
Do not infer a wait's actual duration from its request.

Use one result notification/handoff at a dependency boundary. Workers that
have completed their assignment should return a bounded result rather than
monitor peers. The overseer should batch independent work before waiting and
avoid alternating sleep/status checks without a decision to make. Retain
necessary waits and the required user progress updates. There is no evidence
here that removing independent QA is an appropriate optimization.

## Tool output, reads and tests

Only `response_item` tool outputs were measured, avoiding the duplicate
`event_msg.item_completed` representation. Character counts describe the
serialized output field, including wrappers, not tokenizer counts.

| Session | Tool outputs | Output characters | Outputs over 10,000 characters | Largest output | Truncation-marker outputs |
|---|---:|---:|---:|---:|---:|
| Overseer | 357 | 889,629 | 30 | 41,293 | 6 |
| Systems | 42 | 209,117 | 5 | 41,373 | 0 |
| QA | 163 | 351,949 | 13 | 29,632 | 2 |
| Statistics | 37 | 50,759 | 1 | 33,154 | 1 |
| Model | 24 | 42,278 | 1 | 38,260 | 0 |

Total: **1,543,732 characters**, 50 large outputs and 9 output strings with
truncation markers (`output truncated|tokens truncated|truncated output`,
case-insensitive). Markers are a textual proxy, not authoritative truncation
telemetry. Large/limited outputs are concrete context-volume evidence; their
unnecessary fraction is unknown. Prefer bounded summaries and exact source
sections; keep complete logs in ignored run artifacts with a referenced path.

Shell command strings decoded from `exec` tool input numbered 206, 41, 90,
14 and 7 respectively. Decoding covered double-quoted `cmd` string values;
it does not count dynamically constructed commands as known executions.

| Session | Decoded commands beginning with read/search tools | Commands mentioning pytest | Exact terminal `pytest -q` commands | Repeated terminal `pytest -q` occurrences beyond first |
|---|---:|---:|---:|---:|
| Overseer | 57 | 26 | 8 | 2 |
| Systems | 7 | 0 | 0 | 0 |
| QA | 37 | 39 | 3 | 2 |
| Statistics | 4 | 0 | 0 | 0 |
| Model | 2 | 0 | 0 | 0 |

Read/search means the command begins with `cat`, `sed`, `rg`, `head` or
`tail`; all such decoded command strings were distinct within each session.
This does **not** rule out repeated or overlapping file reads. Tool batches
referenced `ARCHITECTURE.md` 22 times and `AGENTS.md` 20 times across the
sample; these references include writes and strings inside scripts, so they
are not counts of actual full-document reads. The requirement to read the
architecture and independent review justify some overlap.

Pytest mentions may include script literals rather than invocations. The
narrow terminal pattern `(?:-m\s+pytest|pytest)\s+-q\s*$` identifies stronger
full-suite candidates. One overseer command and one QA command each appear
three times. Different intervening changes, failed checks or review rounds
may justify these repetitions; this audit does not claim they were wasted.
Record revision/configuration fingerprints with results, then repeat a broad
suite only for a changed revision, failure or unresolved concern. Preserve
renewed QA after relevant edits to a previously reviewed result.

## Context inheritance and local workflow

The overseer recorded ten historical `spawn_agent` calls within the cutoff:
four omitted `fork_turns`, model and effort, and six explicitly set
`fork_turns="none"` plus model/effort. The latter six include all four sampled
routing workers. These are requested arguments; they do not directly measure
which prompt tokens were inherited. Do not attribute routing-worker context
growth to full-history forks: their recorded requests excluded full history.

Observed turn contexts for sampled workers match their requested identities:
systems `gpt-6.1-sol/high`, QA and model `gpt-6-astra/high`, and statistics
`gpt-6-luna/medium`. The overseer reports `gpt-6.1-sol`, with effort missing.
No upstream identity attestation is available. The initial four omitted-fork
workers were not themselves sampled, so their actual inherited payload is
unknown. Under the documented tool default, omitted fork means a full-history
request; keep this distinct from observed payload contents.

First/last per-response input counts for the four sampled routing workers are
19,825/96,042, 23,859/172,717, 23,188/52,726 and 23,850/47,241 respectively.
That establishes growing input across their sessions, including resumed work;
it does not isolate instruction, history, tool-output or cache contributions.
Use bounded briefs, an explicit interface and concise durable result reports
for independent work; do not assume a new worker starts with zero instructions.

Applicable root and assigned-worktree `AGENTS.md` retain the architecture read,
explicit delegation, isolated worktrees/exclusive ownership, shared interfaces,
systems-only GPU launch with a shared lock, independent QA and overseer-owned
`docs/STATUS.md`. Architecture sections 3, 4, 9 and 12 define the six specialist
roles, review obligations and evidence requirements. No optimization may
bypass leakage, backtest or gradient gates. Only roles needed for a milestone
should be activated.

The inspected project `.codex/config.toml` has agents enabled and
`max_concurrent_threads_per_session = 4`. Neither project `.codex/agents` nor
`~/.codex/agents` exists; no custom definition was available to shorten.
This is an observation of the specified paths, not a claim that no other
configuration mechanism exists. The current runtime and router guards still
control admission.

`docs/routing/USAGE.md` and `CODEX_CAPABILITIES.md` require task-boundary routing,
separate requested/observed identity, independent linked QA and renewed review
after relevant edits. Keep those controls. Reducing blanket context, repeated
idle turns and oversized output is compatible with them; deleting evidence
or weakening review is not.

## Reproduction and next measurement

Run `python3` from the assigned systems worktree. Read the five `evidence_file`
paths from the main repository's `runs/task-routing-bootstrap/invocations.json`;
parse JSONL and apply the fixed UTC cutoff above. Use only `response_item`
records for calls/outputs and pair outputs by `call_id`. Decode quoted shell
`cmd` values inside `exec` inputs with JSON string decoding. Count string
equality within each session for repeats; never print those strings. Sum
`token_usage_record.usage` after response-ID deduplication and compare with
the last thread counter and last event token counter. All reported regexes
and field definitions appear above. No project runtime test is necessary for
this report-only change; independent QA should reproduce the key aggregates.

For a future bounded task, capture response IDs and start/end usage for its
producer and linked QA, exact code/configuration fingerprints, task timestamps,
requested/observed identity, outputs retained versus summarized, and reviewer
outcome. Compare matched tasks only after this instrumentation exists. The
present audit prioritizes idle-turn reduction and bounded reads/output; it
does not establish model downgrades, causal savings or a performance claim.

Integration: this worker owns only this report. The overseer must integrate
it and update `docs/STATUS.md`; no shared interfaces or runtime behavior were
changed. No running job or blocker remains for this investigation.
