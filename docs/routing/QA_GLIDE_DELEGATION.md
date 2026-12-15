# Independent QA: captured GLiDE delegation evidence

**Outcome: FAIL for the exact producer report below.** One blocking factual
timing claim requires correction. Other inspected failure/provenance claims are
consistent with the captured artifacts. This review does not change the earlier
provider compatibility PASS.

## Scope and hashes

Linked QA task: `glide-artifact-independent-review`; producer task:
`glide-directed-artifact-check`. Read-only producer report:
`.worktrees/router-model/docs/routing/GLIDE_DELEGATION_CHECK.md`, SHA256
`4206e2a8148e1dab799f1115ccdffdf6f7b6526cb9d037f110571eb0102c17ea`.

| Checked root artifact | SHA256 |
| --- | --- |
| `runs/glide-compatibility/live-result.json` | `2404564546da1017d64d94245013612aa24fe8b5e321b86c1eee338ae36d1fcb` |
| `runs/glide-compatibility/live-budget.json` | `62c188fbc31529ffb837728ac07bbe7623abc9c685fc89892443fd1d0598c87a` |
| `runs/glide-compatibility/delegation.identity.json` | `e725ae318dbd8a98f7a597e9602fc2b7ebacc4589168f356d3d8f771aece3528` |
| `runs/glide-compatibility/review.identity.json` | `5b47f9ab38f5890808ad5605454230523d2f0ba46ccb4017d820e39374cb8c57` |

## Blocking finding

The producer report says the attempt's UTC start/finish timestamps bracket the
result's 0.464651-second routing duration. The saved timestamps are
`2026-10-13T05:01:51.513385+00:00` and
`2026-10-13T05:01:51.935877+00:00`: their interval is **0.422492 seconds**.
The result records routing duration **0.4646514740015846 seconds**, longer by
0.042159474001584596 seconds. The artifact supplies no separate routing start/end
timestamps that establish the claimed bracket. Correct or remove this timing
comparison, retain the failed review, and review the corrected frozen report.

## Consistent evidence and limits

The artifacts agree on exactly one genuine HTTP attempt within a limit of three,
status 401, request ID `6f1266c04d5b4eb8ba30c8421eb6b972`, SystemOne endpoint and
request model `fastino/GLiDE`. The result records one attempt and authentication
rejection. It establishes authentication rejection only; invalid, expired or
insufficient-scope credentials are not distinguished. No blind retry is warranted
by this evidence.

Source is `fallback:api_error`, cache provenance is null, and all four recorded
decisions are from deterministic local fallback: economical model tier, systems
specialist, single execution and upgrade-model escalation. No validated GLiDE
decision, provider response model or response token usage was captured. The empty
byte-string digest records the adapter's returned empty body; the transport
discarded the actual error body, so that digest does not identify it.

The result requests `gpt-6-luna/medium` and leaves actual invocation fields null.
Separate delegation identity evidence confirms the actual worker
`/root/glide_artifact_check` used `gpt-6-luna/medium`, runtime session
`01a133a5-4448-7c92-8921-2992eb046a36`. This supports observed local fallback
execution, not successful hosted GLiDE control over delegation.

## Checks and reviewer identity

Actually performed read-only report/artifact inspection, SHA256 comparisons and
one Python timestamp subtraction in `.worktrees/router-qa`. Reused the earlier
141 passing mocked provider/cache checks through `QA_PROVIDER_COMPATIBILITY.md`
as source-behavior evidence; none was rerun and none proves live success.
No new tests, broad audit, network/paid request, credential/environment-file read,
source edit, Git operation, GPU job or prediction work was performed.

Distinct reviewer `/root/provider_compatibility_qa` is the existing standard
`gpt-6.1-sol/medium` reviewer, confirmed by the original observed runtime identity
record and session `01a133a0-2bf8-7932-8a37-b0219ae32b45`. This separate task uses
normal policy: manual recommendation/effective tier standard, minimum QA tier
economical, permissions unchanged and zero provider attempts. The earlier
one-time compatibility exception is not applied to this task.

Only this reserved QA report was written. The prior compatibility report and
its exact PASS scope remain untouched. Live GLiDE governing delegation has
**not been demonstrated**; this review grants no further paid-call permission.
