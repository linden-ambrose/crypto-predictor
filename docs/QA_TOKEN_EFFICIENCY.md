# Independent QA: compact workflow and Phi-4 natural context

Date: 2026-10-12. Task: `token-workflow-final-qa`, linked to
`token-workflow-integration`. Reviewer worktree: `.worktrees/router-qa`.
Outcome: **PASS for the scoped CPU implementation and documented workflow**.
No forecast skill, actual Phi-4 natural-context feasibility, or measured savings
is established. No blocking correctness finding remains in this scope.

## Scope and independence

The reviewer authored only `tests/test_phi4_natural_context.py`,
`tests/test_task_brief.py`, and this report. The model, helper and workflow were
reviewed independently, without reviewer implementation edits. The approved
handoff used fresh context with explicit scope, owned paths, prohibited actions,
prior smoke evidence and frozen producer hashes. Requested model/effort and
observed identity remain separate; the overseer recorded the reviewer runtime
as `gpt-6-astra/high`, also present in the task-local usage snapshot.

Applicable architecture role, parallel-development, contract and QA sections
were read from the main repository. No network, installation, paid request,
GPU workload, market data, final holdout or live order was used. The working
interpreter was the existing `.venv/bin/python` (PyTorch `2.6.0+cpu`), with
`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`.

## Checks and results

Focused command, from the reviewer worktree:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /home/linde/Desktop/crypto-predictor/.venv/bin/python -m pytest -q tests/test_phi4_natural_context.py tests/test_task_brief.py tests/test_phi4_model.py tests/test_task_router.py
```

Result: **66 passed in 6.64 s**, exit 0. Complete output is retained in the main
repository at `runs/token-efficiency/qa-focused-tests.log`.

One full integration regression used the same environment and interpreter with
`-m pytest -q`: **303 passed in 9.18 s**, exit 0. Complete output is retained at
`runs/token-efficiency/qa-integration-tests.log`. No unchanged full-suite rerun
was performed. Sixteen cases were added across the two reviewer-owned files.

Natural-context checks independently cover six asset/scale tokens followed by
two queries, exact asset-major scale order, per-batch swapped IDs, subset ETH
identity, query/output row correspondence, all-present attention masks and
disabled cache. Natural boundaries include one cell, exactly 64 cells plus
queries, and rejected over-limit/empty dimensions. Existing 16/32/64 cycling
and the default 16-token behavior remain compatible with the unchanged probe.
Masked NaNs and fully missing cells retain explicit flags while ignoring values;
observed nonfinite inputs fail. Ordered finite outputs and gradients through a
backbone dtype conversion were checked. Every query reaches every numerical
cell under the fake causal backbone; encoder, identity/scale embeddings,
queries and head receive finite nonzero gradients. An optimizer step changes
encoder weights while frozen backbone parameters stay bitwise unchanged.

The wrapper preserves Phi-4's native causal attention rather than replacing
it. CPU fake-backbone tests verify packing and differentiability; they do not
prove a new actual-Phi-4 run, order equivariance or predictive performance.
Real callers still own stable integer identity IDs, point-in-time feature
construction, availability, chronological splits and training-only transforms.

Compact-brief checks cover objective, acceptance, ownership/worktree, failure
evidence, dependencies, inferred hazards, architecture/workflow instructions,
result format and financial/permission constraints. Handoffs explicitly request
`fork_turns=none` and the approved model/effort, without assigning requested
identity to observed identity. Provider explanation text is excluded. QA gets
distinct ownership and the producer's exact frozen scope. Existing lifecycle
tests recheck authorization, fallback/cache/manual floors, identity, ownership
and revision invalidation. Task-specific resources, effort bounds, exact
interfaces and open questions must be supplied in objective/acceptance or an
explicit overseer supplement: the unchanged strict Task contract has no
dedicated fields for those. The current assignment supplied its CPU-only and
single-regression bounds explicitly.

The audit was reused as the sole session investigation. Bounded verification
matched all five reported source IDs against
`runs/task-routing-bootstrap/invocations.json`, reconciled the 1,543,732 output
character total, the 445,695-token counter discrepancy and the 7,758 uncached
input calculation. The full historical audit was not duplicated. Its purposive
sample, cutoff, counter provenance, subset accounting, requested-versus-observed
distinctions and causality limitations are explicit. All four entries in
`runs/token-efficiency/usage-snapshot.json` satisfy input plus output equals
total, with cached input/reasoning output as subsets. That snapshot explicitly
excludes later responses and the final answer; it is not a final task-cost
measurement or evidence of percentage, money or latency savings.

## Reviewed fingerprints

SHA-256 values of the reviewed source and tests:

| Path | SHA-256 |
| --- | --- |
| `AGENTS.md` | `82533d0f03ff76a5108c29a7c8b4cf614d3d397b2460f3570abacb53042ae497` |
| `crypto_predictor/phi4_model.py` | `51f29a2477d6cdcbae36a7a7612f33b2ad4721d38950860a8261bb92184d7896` |
| `crypto_predictor/task_router.py` | `c9232b084288a48f154271f4a745ed32debd66d5239cc3503b9c97f14026a8a9` |
| `docs/PHI4_TOKEN_SPEC.md` | `260aad0a42f6d1d14dbc785fb6693d502a84dc1963b6f3e618889e5a72b3cbf0` |
| `docs/WORKFLOW.md` | `c06966c3fba273a7a7bcf8f128173885f6fa8a0e6539d03f0c34d76f4a4feae7` |
| `docs/STATUS.md` | `d756586ea676ea878d227993017892a7a950c53a3d90d9a2615f283e363c7455` |
| `docs/TOKEN_AUDIT.md` | `6e3baa12c718dab64e835792fe9e34539a1e3e1037b3bd52c589a0f86ee9cd25` |
| `tests/test_phi4_natural_context.py` | `71d0c7f19f8e6879da02b41074a492c16a314102e9727d72e2d1dffe44f67b76` |
| `tests/test_task_brief.py` | `587971b448ee2aba2f3aa0e8cfe808af33b115d75874033632b0909d64ad00d1` |

The five producer files match the approved snapshot. The final nine-file
manifest at `runs/token-efficiency/final-scope.json` was checked against main;
all hashes match. All 21 model-package Python files and 21 test Python files
also match the tested reviewer worktree byte-for-byte. The final STATUS prose
was read after integration; its counts, limitations and next bounded milestone
agree with this review. No test rerun was needed for that prose-only update.
Relevant later edits require renewed independent review. The overseer owns
integration and shared `docs/STATUS.md`; no job remains running from this review.
