# Independent QA: provider compatibility patch

**Outcome: PASS for the exact two-file candidate below.** No blocking finding.
This approves the bounded compatibility correction against the saved official
schema and mocked evidence; real provider transport remains unverified.

## Frozen scope and evidence

Reviewed main-workspace `runs/glide-compatibility/provider.patch`, SHA256
`064da178ffd3237ca555e9ef792d4f21d5348302338ee021d8240ce259674a37`.
The reviewer and producer worktree copies both match the reserved frozen hashes:

| File | SHA256 |
| --- | --- |
| `crypto_predictor/routing_provider.py` | `c472c6ba520aae7de200b1cdfb608baae03f9ac5ad4caa82bc369c6bab27a0ae` |
| `tests/test_routing_provider.py` | `17bed0da1c15b993b711722c5b0237dba53fc5add6d8f003d12645588bf5e878` |

Authoritative saved same-day schema:
`runs/live-routing-verification/official-openapi.json`, SHA256
`43d7e06a824b7e12d1dd37aa8b1346109940c1dc46b728df5f4ce04da16530d3`.
Read `SystemOneRequest`, `SystemOneResponse`, `ChoiceAnswer`, `SystemOneUsage`,
`/v1/systemone` and authentication definitions directly from that artifact.

## Findings

The request still sends `model: fastino/GLiDE` to the unchanged SystemOne endpoint.
The response parser now requires the documented `model: glide`, and successful
provenance records that response value. `MODEL` remains the public request alias;
explicit request and response constants prevent conflating the two values.
There is no response `engine` field, permissive model alias, or model substitution.

The complete strict response contract remains intact: exactly `model`, `answers`,
`usage`, `token_usage`; exactly four requested answers; each answer contains
`type`, `choice`, `confidence`, `probabilities`; choices and probability keys are
allowlisted. Finite probabilities must be in range and normalized; the choice
must have maximum probability and confidence must equal the top-two margin.
Usage requires nonnegative integers, rejects booleans and coercions, and total
usage must equal input plus output. Duplicate fields and extra fields fail closed.

Authorization, credential handling, transport, redirect blocking and retry logic
are unchanged. Bearer authentication is supported by the saved schema. Explicit
consent and a valid key are still required before transport. Tests retain exact
attempt counts, authentication versus terminal/transient HTTP distinctions,
bounded retries, fixed error diagnostics, and rejection of credential/error-body
text in output. Success provenance retains source/provider, actual attempts,
usage, response hash and schema version without credentials.

The schema version changes to `fastino-systemone-2026-10-13-glide-response`.
`DecisionCache.get` rejects signed records with the old provider-schema version;
the focused test explicitly covers `fastino-systemone-2026-10-11`, so old response
provenance cannot be reused as a current-schema cache hit. Cache signing, context,
expiry and permission checks are unchanged.

## Verification actually performed and reused

Ran read-only patch/code/test/schema inspection and `sha256sum` in
`.worktrees/router-qa` on 2026-10-13. Both frozen source hashes match the producer
worktree. No fresh pytest execution was needed: reused
`.worktrees/router-systems/runs/provider-compatibility/tests.log`, which records
**141 passed in 0.70s** for the focused mocked provider/cache checks. Reviewed the
test bodies, including success, incorrect response IDs, missing/malformed fields,
all four answers, usage, HTTP errors, redaction, attempts and stale signed caches.

Reused unchanged routing evidence in `QA_ROUTING_COMPLETION.md` (24 independent
assertion groups), `QA_LIVE_ROUTING_VERIFICATION.md` (3 brief checks and 3 source
checks) and the historical parallel/capacity/ownership coverage in `QA.md`
(287 prior CPU tests, including 237 router tests). These counts are historical,
not reruns or a new aggregate suite. Current `task_router.py` and
`routing_policy.py` match the completion report hashes
`b241e290e21ba397cec8e9599c198d6bb8dd2f9f2eae270324396985742fce37` and
`df9790b44063558b539ff5b480f63e43099d0c561d889d2da4fd36185462a50c`.
The compatibility patch does not change router/parallel policy.

## Reviewer identity, exception and limits

Distinct independent reviewer `/root/provider_compatibility_qa`, linked task
`provider-compatibility-review`, writes only this reserved report. Requested and
observed identity is **standard `gpt-6.1-sol/medium`**, confirmed by
`runs/glide-compatibility/review.identity.json`, runtime session
`01a133a0-2bf8-7932-8a37-b0219ae32b45` and runtime evidence SHA256
`7c715d3c9201c5ae034474f42764bd05286843646a82ff29b37486106e1757b4`.
The user authorized this one-time standard review because advanced review was
account-limited. The per-ledger advanced logical slot maps to standard for this
exception; this is not actual advanced review. The global advanced floor remains
unchanged.

No real HTTP/provider call, credential/environment-file read, protected Git
operation, GPU job, prediction work, full suite or new broad audit was performed.
The authorized live probe has not yet run. PASS is scoped to these exact hashes;
integration must preserve them and relevant edits require renewed review. This
review grants no paid-call permission and establishes no predictive performance.
