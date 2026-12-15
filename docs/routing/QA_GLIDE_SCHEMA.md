# Independent GLiDE schema review

Verdict: **PASS** for the bounded parser/diagnostic patch. The unmodified real
response replay remains **FAIL / invalid_schema**; this is not fresh live success.

QA task `glide-schema-independent-review` independently reviews
`glide-schema-diagnostic-fix`. Reviewer `/root/glide_schema_qa` is distinct from
the implementation worker `/root/glide_schema_fix`. Review executed in
`/home/linde/Desktop/crypto-predictor/.worktrees/router-qa`.

Requested identity: `gpt-6.1-sol`, reasoning `medium`. Observed identity, confirmed
by the overseer from runtime metadata: `gpt-6.1-sol` / `medium`, session
`01a133d3-a55a-7612-b14b-d4ff0bfff77a`, client `0.162.1`, observation
`2026-10-13T05:54:31.815Z`. The formal invocation is recorded in the main
`runs/glide-schema-diagnosis/patch-state` ledger. The explicit user exception
permits STANDARD review narrowly for this parser/diagnostic task after the known
Astra account limit; the advanced logical slot is remapped only in this ledger.
Global routing policy and review floors are unchanged.

## Frozen review scope

SHA256 hashes verified directly:

| Source | SHA256 |
| --- | --- |
| `crypto_predictor/routing_provider.py` | `6a6f42ddc2f3a20fbe77755aa514e1a3ee5a9a51983db248e6b160043220a5a6` |
| `tests/test_routing_provider.py` | `c4f95c29d8954103cf193df5052be4a15a5afae2ae3a9fbd5b8183f84e328ced` |
| `tests/fixtures/glide_v2_live_redacted.json` | `4b78d5e6d567a9de701a6dc0d385ab57ff2b10556e917c403dd405fc31bc57b3` |

Reviewed parser, ProviderError diagnostics, request-ID filtering, provenance,
signed cache invalidation, tests and complete redacted fixture. Inspected the
existing `Router.prepare` catch/admission/cache-write path. Read the stored
official OpenAPI `SystemOneResponse`, `ChoiceAnswer`, and `SystemOneUsage` schemas
in main `runs/live-routing-verification/official-openapi.json`: engine is a string
without an enum; billed total describes input plus output. No HTTP was performed.

## Findings

- Response engines admit exactly `glide` and `glide_v2`; request model remains
  `fastino/GLiDE`. Accepted provenance records the actual response engine.
- Exact fields, answer options, finite probabilities, normalization, maximum
  choice, confidence margin, nonboolean integer usage and total equality remain
  enforced. Duplicate/decode/malformed responses fail without retry or success
  provenance. Provider schema advances to
  `fastino-systemone-2026-10-13-glide-v2-diagnostics`; the signed cache checks this
  value, so old provider schemas miss even though cache envelope version remains 1.
- Real fixture has input 1089, output 0 and total 1439. Replay is rejected once
  at `$.token_usage`, actual type `integer`, actual 1439, HTTP status 200 and safe
  request ID preserved. The changed-total fixture is explicitly synthetic and
  only isolates acceptance of the remaining real answer fields.
- Diagnostics use fixed paths/constraints, bounded numeric or allowlisted engine
  values, otherwise redaction. Decoder/transport exception context is detached;
  unsafe request IDs and IDs equal to or contained in the credential are omitted.
  The tests verify secret/untrusted body strings are absent from error metadata.
- Authorization, credential checks, endpoint, request/attempt/time budgets and
  redirect protection remain intact. Existing integration uses guarded fallback
  for ProviderError and writes provider cache only after successful admission.
  Cached/manual/fallback decisions still pass local admission.

No blocking correctness finding in this scope. Integration limitation:
`Router.prepare` retains only attempts/error_reason on provider failure; it does
not propagate diagnostic/status/request_id. The milestone observer separately
persists these in access-restricted run artifacts and offline replay evidence
(reported by overseer). This review does **not** certify generic router propagation
or independently inspect those observer artifacts.

## Checks and limits

Executed independently from the QA worktree:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /home/linde/Desktop/crypto-predictor/.venv/bin/python -m pytest -q tests/test_routing_provider.py -k 'allowlisted_engine or complete_real or synthetic_corrected or diagnostics or diagnostic or request_id or response_model_requires or signed_but_stale or duplicate_json or schema_error_never or transport_exception_context'
```

Exit 0: **47 passed, 124 deselected**, 0.20s. Log:
`runs/glide-schema-independent-review/tests.log` in the QA worktree.
Separately reused the implementation worker's focused-suite log at main
`.worktrees/router-systems/runs/glide-schema-diagnostic-fix/tests.log`:
**274 passed in 4.60s**. The latter suite was not rerun by this reviewer.

No fresh provider request, credentials/.env inspection, GPU job, prediction,
research-performance assessment or live-order action. Scope PASS does not resolve
the real provider accounting discrepancy. Relevant later edits require renewed
independent review before promotion.
