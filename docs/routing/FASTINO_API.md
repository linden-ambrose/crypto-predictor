# Fastino decision adapter contract

Historical public-schema evidence was verified 2026-10-11 from the [documentation index](https://docs.fastino.ai/llms.txt),
[canonical OpenAPI](https://docs.fastino.ai/openapi.json),
[Choice guide](https://docs.fastino.ai/concepts/glide-choice), and
[retry guide](https://docs.fastino.ai/troubleshooting/retries).
Public documentation retrieval used no API credentials or inference call.
OpenAPI snapshot: `/tmp/crypto-router-fastino-openapi.json`, SHA256
`1f70509cb1dc77b9c2492c771099b064f34d849314460c5a687610e02a816d0b`.

The current local contract below was cross-checked on 2026-10-13 against the
approved main source and the independent [accounting review](QA_GLIDE_ACCOUNTING.md)
and [conditional escalation review](QA_GLIDE_ESCALATION.md). Their offline
findings and historical snapshots are distinct from the separately authorized
live verification recorded below.

## Canonical wire contract

Send `POST https://api.fastino.ai/v1/systemone` with
`Authorization: Bearer <FASTINO_API_KEY>` and JSON content type.
The request model remains exactly **`fastino/GLiDE`**. The
[September 30 launch blog](https://fastino.ai/blog/introducing-glide-the-first-thinking-decision-model)
uses lowercase `fastino/glide` and a shorter response example; the reviewed
adapter retains the documented request identifier without assuming alias support.
The response uses an engine name: the local exact allowlist is **`glide`** or
**`glide_v2`**. Metadata records the actual returned engine, independently of the
request identifier; arbitrary engine names and spelling variants reject.

The request contains only `model`, compact task metadata in `state`, and
four `questions`: model tier, specialist, execution mode and escalation.
Each question has `type: choice`, bounded instructions and `criteria` mapping
the exact contract options to descriptions. It sends no repository contents,
market data, weights, credentials, raw logs or absolute worktree path.

Decision validity requires HTTP 200, bounded unique-field JSON, an allowlisted
engine and exactly the four requested answers. Every answer contains exactly
`type: choice`, an allowlisted `choice`, `confidence` and `probabilities`.
Unknown top-level fields and undeclared answers/options reject. The response may
also contain `usage` and `token_usage`; their quality is separate accounting
telemetry and does not determine decision validity.

The Choice guide defines confidence as the highest minus second-highest
option probability, between zero and one. It requires probabilities for
every supplied option, summing approximately to one, and selection of a
highest-probability option. The adapter checks these relationships with
absolute tolerance `1e-5`. Confidence describes provider uncertainty;
it does not establish correctness or relax any policy gate.

## Conditional escalation and local admission

The escalation question has five exact options within the same four-question
request. Its instructions describe the current task state rather than require
a failure action for every task.

| Choice | Conditional meaning and admission |
| --- | --- |
| `none` | The task is clear, authorized and ready, without a prior failure or unresolved blocker. Local admission rejects it if failure attempts, evidence, the new-evidence flag or failure ambiguity is present. |
| `retry_new_evidence` | A prior attempt failed and genuinely new evidence supports another bounded attempt. Admission requires `failure.attempts > 0`, nonempty evidence and `new_evidence=True`. |
| `upgrade_model` | A prior capability failure warrants a stronger available model. Admission requires a failed attempt; Router additionally requires a higher effective tier and a different supported model relative to the recorded prior execution. |
| `clarify` | Necessary information or authorization is missing or ambiguous. It blocks starting until resolved. |
| `stop` | A real blocker prevents starting or the attempt budget is exhausted. It blocks starting. |

Ready deterministic fallback selects `none`. Failed tasks retain the bounded
retry/upgrade rules; ambiguous failure state clarifies and exhausted attempts
stop. `stop` and `clarify` are never rewritten into `none`. Every source, including
live, cache, fallback and manual decisions, passes current dependency, ownership,
capacity, model availability, independent QA, permission and GPU-resource guards.
Selecting `none` grants no permission, provider-call consent or QA waiver.

## Accounting telemetry and cost

The saved official schema describes nonnegative integer `input_tokens` and
`output_tokens`, with `token_usage` as their billed sum. The adapter preserves
safe reported numeric values under `usage` and `token_usage`; it records the
computed sum separately as `derived_token_usage` when both reported counts are
valid nonnegative nonboolean integers. It never substitutes that sum for the
reported total.

A parsed decision has `decision_valid=True`. Missing, malformed or inconsistent
accounting produces `usage_valid=False` and a fixed `usage_warning`, such as
`inconsistent_token_usage`, while retaining the valid decision. Missing fields
have null values and explicit `usage_presence` flags, without invented zeros;
`usage_type` and `usage_extra_fields` describe accounting shape. Invalid
untrusted strings/containers retain only fixed type tags and `[REDACTED]`, with
no raw content or arbitrary field names in logs/cache. Raw response values are
handled privately by the parser.

Cost remains unverified: metadata has `cost_verified=False` and `cost_usd=None`,
including when token counts are internally consistent. Inconsistent counts are
not verified billing, and a valid decision does not establish a monetary price
or savings. Existing authorization, attempt and transport budgets still apply.

## Consent, bounded transport and diagnostics

`FastinoProvider(timeout=10,max_attempts=2,transport=None)` exposes
`recommend(task,authorized=False) -> (Decision, provider_metadata)`.
It reparses task contracts and accepts only the four declared question schemas,
including all five escalation probabilities.
Only `authorized is True` admits requests, and then only with the environment
key. A configured key alone never implies consent. Missing consent or key
produces zero attempts; the original 2026-10-11 schema verification made zero
live inference calls. Later separately approved live evidence is recorded below.

The injected test transport signature is `(urllib.request.Request, timeout)`
returning `(HTTP status, body bytes, headers dictionary)`. The default stdlib
transport bounds response bytes and disables redirects to protect credentials.
Timeout is bounded to 30 seconds per attempt; the hard maximum is two actual
transport calls. Only timeouts/network failures and transient 425/429/503
statuses can retry. `Retry-After` is honored within a two-second delay budget;
larger or invalid delays stop retries. Authentication, billing, validation,
malformed decision schemas, unknown choices and model mismatches never blindly
retry. Accounting-only anomalies yield warnings, not transport retries.
These limits are local controller budgets, not provider service guarantees.

`ProviderError` carries fixed `reason`, actual transport `attempts`,
`rejection`, optional status, safe field-level `diagnostic` and bounded
`request_id`, never a raw response body or untrusted exception text. Diagnostics
contain a fixed field path/constraint, actual type, safely redacted value and
provider schema version; request IDs must match bounded hex/UUID grammar and
exclude credential substrings. Successful metadata includes reported/derived
accounting and flags, elapsed latency, attempts, actual provider/engine,
schema version and response hash. Failure token billing remains unknown.
No provider output becomes executable text or authorizes tools/permissions.

## Signed decision cache

`DecisionCache(path,ttl_seconds=86400)` uses a private directory and local
32-byte HMAC signing key. `put(key,decision,provenance,now=None)` reparses
decisions, allowlists provenance fields and atomically replaces signed records.
`get(key,now=None)` returns `(Decision, provenance)` or a miss. The key must
be the shared normalized-task SHA256 fingerprint, including failure evidence,
policy/model-map versions and material task constraints.

Records carry creation/expiry, context key, cache/contract/provider-schema
versions, decision and original provenance. Invalid signatures, expiry,
future timestamps, malformed records, wrong context, obsolete versions or
unsafe file permissions produce a miss. Cache entries never bypass current
policy enforcement. Key changes invalidate older records. Cache files and
signing key stay outside Git. HMAC detects edits by processes without the key;
it does not protect against another process with the same account access.

Current versions are contract **2**, cache **2**, policy **7** and provider schema
`fastino-systemone-2026-10-13-conditional-escalation-none`; the global model-map
version remains **1**. Older schemas miss and old policy keys are not replayed
or coerced. Accounting provenance must contain the complete canonical metadata;
cache validation recomputes presence consistency, derived totals, warnings and
validity/cost flags instead of trusting supplied flags.

Historical four-option responses lack the required `none` probability and are
incompatible with this new request schema. Their snapshots remain unchanged;
the adapter neither fills in a probability nor reinterprets an old `stop`.

## Verification chronology and limits

The 2026-10-13 accounting review validated an authentic earlier four-option
response offline with reported input/output/total `1089/0/1439` and derived
sum `1089`. At that reviewed revision its decision parsed successfully, but its
`stop` escalation blocked router admission. Those findings concern the previous
schema; the unchanged snapshot is rejected by the current five-option schema.

A subsequent four-option request for `document-decision-accounting-separation`
also returned `stop`, recorded in `runs/glide-accounting/live.task.json` and
`live-budget.json` with reported input/output/total `1157/0/1509`. Routing stopped
before implementation; no development attempt failed. The historical decision
and that distinction remain recorded rather than treated as a hidden failure
or converted into permission to proceed.

The old escalation question offered only failure actions despite a ready task
without previous failure attempts or dependencies. A worker-only restriction on
paid requests could also have been ambiguous alongside separate routing consent.
The missing ready choice and wording defect are demonstrated; no provider
explanation establishes that either alone caused the earlier `stop`.

After independent escalation review, the overseer's separately authorized
single-request budget produced one HTTP 200 response on **2026-10-13** for
`document-approved-escalation-contract`. Saved
`runs/glide-escalation/live-budget.json` and `live.route.json` record actual engine
`glide_v2`, source `glide`, and recommended/effective
`standard/systems/single/none`, admitted through local guards. The reported
input/output/total was `1395/0/1761`, derived sum `1395`, with
`usage_valid=False`, `usage_warning=inconsistent_token_usage` and unknown cost.
The response SHA256 is
`ab28645b687953bb04f7fc447066584fad454ed103ac6d608bd8ec07c75d049e`.
The admitted handoff covers the assigned local documentation work. Existing
user authorization and permissions remain authoritative; independent review of
that work remains separate.

Offline replay and mocked transport checks make no new provider call and do not
prove fresh live behavior. The recorded live result is one bounded observation,
not a guarantee that future requests choose `none`, verified billing, or measured
cost savings. Independent reviews used the user's narrow standard-review
exception after the advanced account limit, as recorded in the linked reports;
global QA floors and model availability settings remain unchanged.

Offline test commands use injected transport and temporary directories.
Live smoke requires separate explicit overseer consent and bounded CLI
activation; it is not authorized by these documentation examples.
