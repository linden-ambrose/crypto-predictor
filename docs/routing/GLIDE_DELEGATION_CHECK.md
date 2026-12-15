# GLiDE Delegation Artifact Check

Outcome: **completed**. This report checks saved JSON consistency only; it does not validate a provider response or a live delegation.

## Evidence

Inspected the root-repository artifacts read-only:

- `runs/glide-compatibility/live-result.json` SHA-256: `2404564546da1017d64d94245013612aa24fe8b5e321b86c1eee338ae36d1fcb`
- `runs/glide-compatibility/live-budget.json` SHA-256: `62c188fbc31529ffb837728ac07bbe7623abc9c685fc89892443fd1d0598c87a`

## Checks

- **PASS — artifact consistency:** both artifacts identify `glide-directed-artifact-check`; budget limit is 3 and exactly one attempt is recorded. Recorded transport interval: 0.422492s; total routing duration: 0.464651s.
- **PASS — request failure evidence:** the one attempt records HTTP 401, request ID `6f1266c04d5b4eb8ba30c8421eb6b972`, endpoint `https://api.fastino.ai/v1/systemone`, requested provider model `fastino/GLiDE`, and matching result metadata `attempts: 1` / `error_reason: authentication`. This establishes an HTTP authentication rejection only; it does not establish why authentication failed.
- **PASS — source and decision provenance:** result source is `fallback:api_error`; rejection reason is `authentication`; cache provenance is null. The four recorded provider-decision fields are model `economical`, specialist `systems`, execution `single`, and escalation `upgrade_model`, with deterministic local-policy reason and null confidence. The artifact does not identify a validated provider decision. It records no provider response model.
- **PASS — effective handoff identity:** approved route and handoff both request `gpt-6-luna` at `medium` reasoning effort; the effective execution and minimum QA tiers are `economical`. No overrides are recorded. `actual_invocation`, `actual_model`, and `actual_reasoning_effort` are null, so these artifacts do not establish the observed identity of any later worker.
- **PASS — response digest scope:** the recorded response SHA-256 is the known digest of an empty byte string. The budget explicitly says the adapter returned an empty error body and the transport discarded the actual HTTP error body. Therefore this digest is not evidence of the actual HTTP error body.

## Limits

No provider request, source/config inspection, or full test suite was run. No claim is made that GLiDE was selected successfully or that a provider response was validated. The fallback handoff recommendation/effective route is `gpt-6-luna` / `medium`; the actual worker identity must be recorded separately from runtime evidence. No cause beyond HTTP authentication rejection is inferred.
