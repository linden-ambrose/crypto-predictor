# Verified Codex routing capabilities

Audit refreshed: 2026-10-12. Existing Codex is the overseer; this project adds no
agent daemon, replacement orchestration framework, global settings or packages.
CLI `codex --version` returned `codex-cli 0.162.1`. The project configuration
remains `[agents] enabled = true`, `max_concurrent_threads_per_session = 4`.

## Current availability evidence and cache-version boundary

At 2026-10-12 08:30 UTC the account cache again matches client0.162.1 and
lists the configured three IDs (plus additional IDs not used by this mapping).
The helper prefers fresh matching-client cache evidence, otherwise validates
the limited runtime pairs below. Live model/list remains unverified.
FASTINO_API_KEY is now available; no inference request is authorized or made.


On resume, `codex --version` still reports `0.162.1`. The read-only host
command `codex app-server daemon version` confirms the running server,
managed binary and CLI are all `0.162.1`. The shared account cache was
overwritten by client `0.151.0` (observed fetched timestamp
`2026-10-12T02:49:46.265653042Z`) and at that time listed older model IDs. That cache
is rejected as current 0.162.1 routing authority; its contents must not
silently change configured tier identities.

Bounded `codex app-server proxy` connections to the existing control socket
did not return an initialization response. The interactive attempt later
closed with a broken pipe. Therefore a fresh server `model/list` inventory
is **unverified**. No daemon restart, new daemon, inference request, global
configuration change or intentional global cache write was performed.

Recent successful existing invocations provide narrower positive evidence:

| Configured model ID | Actually observed efforts |
|---|---|
| `gpt-6.1-sol` | high, medium |
| `gpt-6-astra` | high |
| `gpt-6-luna` | medium |

These pairs were selected from session metadata declaring CLI `0.162.1`
and matching `turn_context` model/effort records. The new standard-medium
probe has session ID `01a12e0e-a7f4-7973-b7a8-79066fa453ee`, observed at
`2026-10-12T03:01:16.408Z`. Resumed Systems and QA contexts confirm
standard-high and advanced-high. The original Statistics context confirms
economical-medium within the same 24-hour evidence window.

Sanitized proof records are outside Git in
`runs/task-routing-bootstrap/current-model-inventory.json`: client/server
versions, refresh timestamp, model/effort pairs, per-proof session ID,
metadata filename, observation timestamp and selected-metadata SHA256.
Its source is **runtime-observed turn_context metadata**, not model/list.
Each proof expires 24 hours after its observation; regenerating an artifact
does not extend an older proof. Other efforts and future access remain
unknown. Local metadata is not an upstream model attestation. The routing
helper must revalidate this limited evidence and retain its provenance.

## Original 2026-10-11 availability, request, and runtime evidence

Read-only inspection selected only nonsecret fields from
`~/.codex/models_cache.json` and configuration files. Cache fetched at
`2026-10-11T21:58:21.644684038Z`, client version `0.162.1`:

| Route tier | Cached model ID | Default effort | Supported efforts |
|---|---|---|---|
| economical | `gpt-6-luna` | medium | low, medium, high, xhigh, max |
| standard | `gpt-6.1-sol` | low | low, medium, high, xhigh, max, ultra |
| advanced | `gpt-6-astra` | low | low, medium, high, xhigh, max, ultra |

All three entries had list visibility and API-support metadata, and matched
the collaboration tool inventory at the original audit. This was historical
local availability evidence, superseded by the current cache-version boundary
above; an inventory or requested model alone does not establish actual use.
The explicit user bootstrap preference is standard `gpt-6.1-sol/high`.

Metadata-only inspection of these existing workers' selected `turn_context`
records confirms the following configured runtime identities:

| Existing worker | Model | Effort | Session ID |
|---|---|---|---|
| router_systems | gpt-6.1-sol | high | 01a12cf9-cf67-7df0-beba-1f1191d8ac2a |
| router_model | gpt-6-astra | high | 01a12cf9-9348-7a42-b6e9-ffd1becca958 |
| router_statistics | gpt-6-luna | medium | 01a12cf9-fac4-79a0-bef1-752560b40959 |
| router_qa | gpt-6-astra | high | 01a12cfa-2d99-7162-8961-dd0ee3508af0 |

The parent session `01a1272a-af83-7912-9f42-9ce1e8c2882a` reports
`gpt-6.1-sol`; its latest turn context omits effort, so observed effort is
unknown. These are local runtime metadata observations, not server attestations
or evidence of inference prices, quality, or future access.

Sanitized observations, usage snapshots, selected-metadata SHA256 hashes and
source filenames are stored outside Git in
`runs/task-routing-bootstrap/invocations.json`. Only session identification,
selected model/effort and `token_count` totals were retained. Prompt/message
contents, authentication files, environment credentials and account identity
were not printed. Session token totals include earlier turns: parent totals
must not be attributed to this milestone. Missing telemetry stays unknown.

## Override and inheritance rules

The current [official OpenAI subagents documentation](https://learn.chatgpt.com/docs/agent-configuration/subagents)
confirms explicit model/effort selection, inheritance when settings are omitted,
and a concurrency cap excluding the primary thread. Custom agent configuration
can take precedence over resolved spawn settings. Existing permissions continue
to apply; model selection does not grant execution authority.

The current tool interface additionally requires `fork_turns="none"` for
explicit model or effort overrides. A full-history fork inherits both and
does not accept overrides. Record requested arguments, invocation results and
observed metadata separately. The existing model/tool inventory is the
allowlist; model output cannot invent model IDs or unsupported efforts.

## Available local telemetry protocol

The read-only command below generated schemas, without starting another server:

```sh
codex app-server generate-json-schema --out /tmp/crypto-router-codex-schema
```

The installed schema defines `model/list`, model identifiers and supported
reasoning efforts, `TurnStartParams.model`/effort, and
`thread/tokenUsage/updated` notifications. `TokenUsageBreakdown` has input,
cached input, cache-write input, output, reasoning output and total token
counts. These schemas establish field support, not that a telemetry collector
is connected or complete. No new daemon or inference request was launched.
Cost comparisons need task-local deltas, provider usage, all workers and QA,
and independently supplied prices. Unknown prices remain unknown; token
subsets must not be counted twice.
