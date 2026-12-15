# Independent QA: corrected delegation artifact report

**Outcome: PASS for the exact corrected producer report.** The sole blocking
timing claim is corrected; no other report content changed. This PASS verifies
captured failure/fallback evidence, not successful hosted delegation.

Linked task: `glide-artifact-final-review`, reviewing
`glide-directed-artifact-check`. Frozen producer report:
`.worktrees/router-model/docs/routing/GLIDE_DELEGATION_CHECK.md`, SHA256
`f32f4a9f2d47c8f8b07fc67f958e3fe706308052b8130038f9ac21c6a4c07b69`.

## Correction and checks

Ran read-only `diff -u` against
`runs/glide-compatibility/first-report-failed.md` and `sha256sum` in
`.worktrees/router-qa`. Exactly one sentence changed: the report now correctly
states transport interval **0.422492s** and total routing duration **0.464651s**.
These agree with the independently calculated timestamp interval and rounded
recorded routing duration from the first review. The erroneous bracket claim is
removed. No other checks required repetition.

Reused prior direct artifact/hash/identity checks recorded in
`QA_GLIDE_DELEGATION.md`, SHA256
`ee095b75e393bf9885a5541264a0b89f9432b303197ff6dd778aa8e61afa64f6`:

| Previously checked root artifact | SHA256 |
| --- | --- |
| `runs/glide-compatibility/live-result.json` | `2404564546da1017d64d94245013612aa24fe8b5e321b86c1eee338ae36d1fcb` |
| `runs/glide-compatibility/live-budget.json` | `62c188fbc31529ffb837728ac07bbe7623abc9c685fc89892443fd1d0598c87a` |
| `runs/glide-compatibility/delegation.identity.json` | `e725ae318dbd8a98f7a597e9602fc2b7ebacc4589168f356d3d8f771aece3528` |

The previous 141 mocked provider/cache checks remain reused source-behavior
evidence via `QA_PROVIDER_COMPATIBILITY.md`; no tests or broad audit were rerun.
The first FAIL report remains retained unchanged. The compatibility PASS report
also remains unchanged at SHA256
`3442707bedb35ad7229a4b6d5c6c76caea574086122a8cbdc34c855d2a84b242`.

## Identity and limits

Correction author `/root/provider_compatibility` is distinct from reviewer
`/root/provider_compatibility_qa`. Inspected correction identity confirms requested
and actual `gpt-6.1-sol/medium`, session
`01a1339d-3dd1-7391-a01f-496e2307f1b2`; identity artifact SHA256
`04bc4a18b983b1e8f8badec85a45927c25b24414b538f09bd4c46fdfe3b68465`.
The reviewer remains observed standard `gpt-6.1-sol/medium`, confirmed by the
original runtime identity evidence, session
`01a133a0-2bf8-7932-8a37-b0219ae32b45`. Final-review route uses normal policy,
manual standard recommendation/effective tier, economical minimum QA floor,
unchanged permissions and zero provider attempts. No prior compatibility
exception is extended to this task.

The single genuine HTTP attempt returned 401, request ID
`6f1266c04d5b4eb8ba30c8421eb6b972`. Authentication rejection is established;
the precise credential cause is unknown. Result source is `fallback:api_error`;
all four decisions are local fallback and no validated GLiDE response or usage
was captured. Separate runtime evidence confirms the original worker actually
used requested `gpt-6-luna/medium`. The empty-body digest describes the adapter's
empty error return, not the discarded actual HTTP error body.

Live GLiDE governing delegation **has not been demonstrated**. No additional
HTTP/paid call, network access, credential/environment-file read, source edit,
Git operation, GPU job or prediction work was performed. Only this reserved final
QA report was written. Relevant report edits require renewed review; this PASS
does not authorize any further provider request.
