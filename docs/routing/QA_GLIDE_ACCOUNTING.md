# Independent GLiDE accounting review

Verdict: **PASS** for the bounded decision/accounting patch and corrected consumer
fixture. The initial **FAIL** and its correction remain recorded below; the
formerly failing consumer test now passes independently. This is offline review,
not fresh live verification.

QA task `glide-accounting-review` independently reviews `glide-accounting-decouple`
in `/home/linde/Desktop/crypto-predictor/.worktrees/router-qa`. Reviewer
`/root/glide_schema_qa` is independent of implementation worker
`/root/glide_schema_fix`.

Requested and runtime-observed identity: `gpt-6.1-sol` / `medium`; observed session
`01a133d3-a55a-7612-b14b-d4ff0bfff77a`, client `0.162.1`, observation
`2026-10-13T05:54:31.815Z`, confirmed by overseer from runtime metadata. This is
STANDARD review under the user's explicit narrow exception after the Astra
account limit; it is not advanced execution. The task-local ledger remapping
does not change global policy or permission boundaries.

## Exact reviewed revision

Verified SHA256 values:

| Source | SHA256 |
| --- | --- |
| `crypto_predictor/routing_provider.py` | `2a268520fc4809a7f6b3e01ac8583df1c1facc93a95c771e4bb2f2dca85a7560` |
| `tests/test_routing_provider.py` | `3e758481c979b30e241ba83e7ee75590ab89226c1d5c9234cddb4da26ff3e573` |
| `tests/fixtures/glide_v2_live_redacted.json` | `4b78d5e6d567a9de701a6dc0d385ab57ff2b10556e917c403dd405fc31bc57b3` |
| `tests/test_task_router.py` | `1853b75503b0c31b23a7eae9f408b43fc68c58c12305cf700bae85cd4e78ef2d` |
| `crypto_predictor/task_router.py` | `b241e290e21ba397cec8e9599c198d6bb8dd2f9f2eae270324396985742fce37` |
| `crypto_predictor/routing_policy.py` | `df9790b44063558b539ff5b480f63e43099d0c561d889d2da4fd36185462a50c` |
| `config/task_router.json` | `47b7a02c5cfc32970f813c2462750875ca3e0d9ad54379156d2389249823e30e` |

## Preserved failure and verified correction

Initial review: `tests/test_task_router.py::test_live_success_with_mock_provider_can_cache` failed
with `ContractError: Incomplete accounting provenance` at
`routing_provider.py:374`. Its handwritten legacy mock supplies usage/token_usage
without the newly required complete accounting metadata. The initial test-file
hash was `13f9627eecde4c5d946eb21d2d42ffe5ccf8304cc02a981e6c309359f8fca5a6`.
The one-test run exited 1 (**1 failed in 0.20s**); retained log:
`runs/glide-accounting-review/existing-consumer.log` in the QA worktree.

Bounded retry corrected this fixture to inject synthetic transport into the real
FastinoProvider, yielding canonical metadata through its actual parser. Reviewed
the changed function: the request identifier and dummy authorization header are
asserted; canonical validity/warning/schema metadata is checked; the cache retains
original `cache_provenance`, while current request `provider_metadata` correctly
reports zero attempts. No production validation was relaxed. The provider,
provider-test and authentic-fixture hashes remain unchanged, so the earlier 47
passing checks remain applicable. No blocking finding remains in this scope.

## Independent findings that passed

- Engine remains exactly `glide` or `glide_v2`. Four exact answers, allowlisted
  choices, finite bounded probabilities, normalization, winner and confidence
  margin remain mandatory. Malformed/duplicate JSON and invalid decision fields
  still reject before successful provider provenance.
- Missing, malformed or inconsistent accounting is separate telemetry and yields
  fixed warnings. The authentic captured response now parses unchanged as
  standard/systems/single/stop. Its original input 1089, output 0 and total 1439
  remain separate from derived total 1089; `decision_valid=True`,
  `usage_valid=False`, `usage_warning=inconsistent_token_usage`,
  `cost_verified=False`, `cost_usd=None`.
- Invalid accounting strings/containers retain redacted fixed type descriptors,
  without their content or arbitrary field names. Missing fields have explicit
  presence metadata and null values, without fabricated zeros. Cache validation
  recomputes presence consistency, warnings, derived totals and flags; forged
  verified-cost, validity and derived metadata fails. New provider schema
  `fastino-systemone-2026-10-13-decision-accounting-separated` invalidates old
  signed cache entries through the existing schema check.
- Authentic `offline_replay` correctly blocks `Router.prepare` admission because
  escalation is `stop`; no provider decision cache is written. This valid parsed
  decision does not authorize delegation. A subsequent offline deterministic
  fallback is admitted with no additional mock transport call.
- A clearly synthetic escalation-only variant (valid upgrade_model probabilities
  and margin) tests successful router admission and cache reuse. Accounting is
  still unmodified/inconsistent and all warning/cost metadata survives. This
  variant is not the authentic response and is not live verification.
- Authorization, request identifier/endpoint, bounded attempts/time, redirect
  protection and local guards remain unchanged. Narrow inspection of router,
  policy, config and benchmark consumers found no monetary-limit gate to remove.
  Benchmark monetary evidence remains separate; no verified price is inferred.

## Checks and limits

Independently executed:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=tests:. /home/linde/Desktop/crypto-predictor/.venv/bin/python -m pytest -q runs/glide-accounting-review/test_offline_replay.py tests/test_routing_provider.py -k 'offline_replay or escalation_only or complete_real or accounting or signed_cache_recomputes or signed_but_stale or response_model_requires or duplicate_json or schema_error_never or semantic_probability'
```

Exit 0: **47 passed, 138 deselected in 0.60s**. Log:
`runs/glide-accounting-review/tests.log`; the two additional offline integration
checks are retained in `runs/glide-accounting-review/test_offline_replay.py`.
The initial existing-consumer failure above is not included in this passing count.

After inspecting the narrow correction, independently reran only:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /home/linde/Desktop/crypto-predictor/.venv/bin/python -m pytest -q tests/test_task_router.py::test_live_success_with_mock_provider_can_cache
```

Exit 0: **1 passed in 0.23s**, log
`runs/glide-accounting-review/corrected-consumer.log`. The prior failing log is
retained separately. Final source hashes were verified before this check.

Reused worker evidence, not independently rerun: main
`.worktrees/router-systems/runs/glide-schema-diagnostic-fix/accounting-tests.log`
records **183 passed in 0.76s**. The overseer supplied a further changed-case
37-pass result, but its log was not independently located or inspected, so it is
not treated as independently verified evidence here.
Also inspected the worker's bounded correction log at main
`.worktrees/router-systems/runs/glide-schema-diagnostic-fix/accounting-consumer-tests.log`:
**3 passed, 43 deselected in 0.37s**; these three were not all rerun by this reviewer.

No HTTP, credential/.env inspection, GPU, prediction, monetary-cost verification
or live orders. This report concerns offline parsing/accounting and guards only.
This renewed review covers the final hashes above. The authentic response remains
parsed-decision-valid with unverified accounting and guarded admission blocked by
its `stop` escalation. Relevant later edits require renewed independent review
before promotion.
