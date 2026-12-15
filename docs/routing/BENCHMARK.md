# Router benchmark and telemetry

This benchmark measures offline routing and integration behavior. It does not
measure GLiDE quality, predictive performance, or model effectiveness. Use
mocked provider requests and CPU fixtures only; no paid requests or GPU work.

## Paired procedure

Run the three cases in `config/routing_benchmark_tasks.json` in order. For each
case, prepare two separate registered worktrees at the same recorded starting
revision, one per implementation arm. Start a fresh agent context for each
case and arm. Give both arms identical task text, acceptance criteria, tools,
resource limits, and QA checklist. Use the configured cold-cache condition for
each task in both arms. Do not reuse an agent context, intermediate result, or
cache entry between paired runs. Record any deviation and exclude that pair
rather than silently changing conditions. Capture the revision, task prompt,
order, cache state, and independent QA evidence.

The task cases cover a bounded documentation change, implementation/debugging
with one allowed retry, and high-risk review of an unauthorized paid-request
path. QA must be independent of the implementation author and use the same
acceptance criteria in both arms. A failed QA result is a quality failure, not
a completed task. These three small cases are a practical integration sample,
not a statistical claim about general agent performance.

## Event telemetry

`crypto_predictor.routing_benchmark` is dependency-free. Each event records one
task, attempt, and stage: coordination, routing, execution, retry, or QA. Include
failed and abandoned attempts, repeated tool calls, and QA. Each event must
carry explicit nulls for unavailable measurements. A duplicate task/attempt/
stage is rejected. Record every actual provider transport call as an individual
routing event with `provider_call: true`; the reported provider call count is
the number of those events, never a configured retry limit. `summarize()` counts unique attempted tasks, QA-verified
successes, and QA quality failures separately.

For cost, record a numeric amount only with its currency, source, and source
date. Use an explicit verified pricing source for metered API calls. If pricing
is unavailable, leave amount and its metadata null. Do not estimate subscription
actual spending from token use or label an API-equivalent estimate as actual
spending. If some costs are known and others are not, report the known-cost sum
and the number of unknown cost events. Cost per verified task is the known
cost component divided by independently verified successes; it is marked as a
full cost only when every event's cost is known. Failed-task costs remain in
the numerator. If no task passes QA, the per-success metric is null.

Record actual model identity only when runtime evidence establishes it; otherwise
use null. Record reasoning effort independently and only with invocation or
runtime evidence. Never infer either field from a requested setting or a
self-report. Duration is measured per event when available; partial duration
sums are sums of reported stage durations, not elapsed task wall time. The
runner separately reports `runner_wall_seconds_by_attempt` and its sum from the
local harness clock; do not add these values to stage-duration sums. Failed
adapter calls still create an execution-attempt event, with cost unknown unless
separately evidenced. These rules prevent unknown evidence from being turned
into a zero or a precise but unsupported total.

`compare_arms()` requires identical task sets, starting revision, acceptance,
cache condition, distinct author/reviewer identities, and QA evidence. Its output keeps completion rate and quality
failure rate separate and labels the interpretation as offline integration
behavior. Do not interpret the result as GLiDE quality or model effectiveness.

`run_paired_benchmark()` is the local CPU-fixture entry point. Supply separate
before/after runner adapters and independent QA callbacks. It executes the
configured case order in both arms with a common recorded revision and cache
condition, then returns the full event records and paired summary. The adapters
are responsible for binding the prescribed fresh agent contexts and isolated
worktrees; this helper itself does not invoke agents or make network requests.

## Executed offline fixture measurement

`runs/task-router-benchmark-final/benchmark.json` records three equivalent cases in
each arm: bounded normalizer implementation, fallback-floor correction and
critical unauthorized-paid-action guard review. Six isolated worktrees share
one seeded fixture commit under ignored runs/fixture-project; each gets a fresh
Python process. Routing implementation is common to both arms, not independently
versioned Codex implementations. Independent reviewer-authored callback checks
actual fixture behavior in isolated subprocesses with network blocked.

Both arms: 3/3 fixtures passed, no quality failures. After arm used four mock
provider attempts including one rate-limit retry; genuine requests zero. All
30 stage-event costs are unknown, as are executing model identities and tokens;
cost per verified task is unknown. Partial local measured durations are fixture
overhead only, not full agent latency or savings. No hosted GLiDE effectiveness
or subscription-spend conclusion follows. The real Codex paired benchmark above
is prepared, not executed. Task-local coordination/QA costs remain unallocated.

Reproduce without touching main Git metadata (fresh paths on every run):

```bash
.venv/bin/python scripts/routing_mock_benchmark.py --fixture-project runs/task-router-benchmark-reproduce/fixture-project --output runs/task-router-benchmark-reproduce/benchmark.json
```

The script creates only a standalone fixture Git repository under ignored runs/.
The two arms have the same task descriptions, acceptance, review requirements,
order and cold-cache state. No model invocation or paid request occurs.
