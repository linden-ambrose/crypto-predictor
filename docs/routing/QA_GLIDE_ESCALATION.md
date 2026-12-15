# Independent conditional escalation review

Verdict: **PASS** for the bounded conditional-escalation revision. No live
verification or prediction claim is made.

QA task `glide-escalation-review` reviews `glide-escalation-none`. Reviewer
`/root/glide_schema_qa` independently reviewed the candidate in
`/home/linde/Desktop/crypto-predictor/.worktrees/router-qa`; implementation belongs
to `/root/glide_schema_fix`. Requested and runtime-confirmed model/effort are
`gpt-6.1-sol` / `medium`, session `01a133d3-a55a-7612-b14b-d4ff0bfff77a`
(overseer records formal invocation). This is STANDARD review under the explicit
user exception for the advanced-model quota limit, not advanced review. The
per-ledger exception leaves global model mapping and QA floors unchanged.

## Exact scope

Independently verified all 11 candidate SHA256 values against worker
`runs/glide-escalation/frozen-hashes.json`:

| Source | SHA256 |
| --- | --- |
| `crypto_predictor/routing_contracts.py` | `8b27183a44d1b868be690fc1daed9d9073855ec92f80bc0b8b7fd53ced35f9f5` |
| `crypto_predictor/routing_policy.py` | `d36c71868a568095e5f3bc6dfe1c3d1972c776d4322e170b390c23dacfae8395` |
| `crypto_predictor/routing_provider.py` | `6a4b74cac333768fa2e74cc7f60889e41370196be75981573639ebc30bcdf8e5` |
| `crypto_predictor/task_router.py` | `b241e290e21ba397cec8e9599c198d6bb8dd2f9f2eae270324396985742fce37` |
| `config/task_router.json` | `1113f0b317b78d8d138c838c9f3ebe5614ecd83a75eb55f6b568fb195eb53fb6` |
| `tests/test_routing_provider.py` | `33d09b3a66144638776d886a3a536768959a01072210e7df530957fb85cff80b` |
| `tests/test_routing_policy.py` | `bdb6f13ba12ea4e07121373f3ade86353aee4e6d401fcb074cc384f86ae8b537` |
| `tests/test_routing_contracts.py` | `7f5da434c83f3afc0e06961ac227bed95bcf04a41d90b43993f7ec488374e40d` |
| `tests/test_task_router.py` | `1853b75503b0c31b23a7eae9f408b43fc68c58c12305cf700bae85cd4e78ef2d` |
| `tests/test_routing_escalation.py` | `d1c69810e7fbb0a7422d93a50c5ea9e827778b7a90a8cd32df405cf019baabf4` |
| `tests/fixtures/glide_v2_live_redacted.json` | `4b78d5e6d567a9de701a6dc0d385ab57ff2b10556e917c403dd405fc31bc57b3` |

Reviewed narrow diffs against the previous reviewed main source, the conditional
criteria, fallback/admission, unchanged Router upgrade check, stale-cache versions
and historical fixture behavior. Independently compared ASTs of
`_accounting_value`, `_accounting_values`, `_accounting`, `_provenance`: all four
are unchanged from the prior accounting patch. Router source and authentic
fixture hashes are unchanged.

## Findings

Main `runs/glide-escalation/inspection.json` records exact prior request
reconstruction with matching digest. The earlier request offered four escalation
choices without `none` and instructed selection of a next failure action, despite
zero failure attempts/evidence, no dependencies and no GPU requirement. The
worker's negative API-call restriction and separately authorized routing request
could also be ambiguous to the provider. No explanation from the provider is
available: missing `none` and the wording defect are demonstrated, but neither is
proved to have caused the earlier `stop` recommendation alone.

The revised request offers five conditional choices and explicitly describes
`none` for a clear authorized ready task with no failure. Fallback selects it only
with no attempts, evidence, new-evidence flag or failure ambiguity. Admission
rejects `none` whenever any such failure state exists. Independent adversarial
tests verified that a prior failed assignment recorded in the ledger cannot be
hidden by a submitted zero-attempt task or manual/cache/provider `none` response.

Retry still requires an actual prior attempt, nonempty evidence and the explicit
new-evidence flag. Upgrade now requires a failed attempt; unchanged Router
admission additionally requires a higher effective tier and a different supported
model. Stop/clarify remain blocking decisions and are never rewritten into none.
Dependencies, paid-request authorization, task budgets, independent QA floors,
GPU approval and resource/ownership admission remain applicable to all sources.
Selecting none is advisory and grants no permission.

Contract version 2, cache version 2, policy version 7 and provider schema
`fastino-systemone-2026-10-13-conditional-escalation-none` invalidate historical
semantics. Model-map version remains 1. A historical four-option response is
rejected at `$.answers.escalation.probabilities.none`; its unchanged artifact is
retained without adding a probability or changing stop. Old signed cache schemas
miss; old policy keys are not replayed or coerced. Accounting remains separate,
with its prior warning/provenance protections intact.

No blocking correctness finding in the frozen scope.

## Checks and limitations

Independently executed from the QA worktree:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=tests:. /home/linde/Desktop/crypto-predictor/.venv/bin/python -m pytest -q runs/glide-escalation-review/test_adversarial_none.py tests/test_routing_escalation.py tests/test_routing_provider.py -k 'hide_failed_once or none_cannot_hide or retry_requires_prior or stop_and_clarify or missing_live_authorization or gpu_authorization_block or unmet_dependency or none_does_not_waive or historical_four_option or signed_but_stale'
```

Final exit 0: **33 passed, 184 deselected in 1.54s**, retained log
`runs/glide-escalation-review/tests-corrected.log`. Three new independent cases
are retained in `runs/glide-escalation-review/test_adversarial_none.py`. The first
run had 32 passes and one reviewer-harness KeyError while retrieving a status
field; the harness was corrected to use the actual initial preparation result.
No production correction was needed; the first log remains at
`runs/glide-escalation-review/tests.log`.

Reused worker evidence rather than rerunning broad tests: main
`.worktrees/router-systems/runs/glide-escalation/tests.log` records **360 passed
in 6.09s**; frozen manifest also records an earlier 28 focused passes. The 360
result was directly inspected; the earlier 28 result is manifest-reported.
Hash verification and the four-function AST comparison independently passed.

No HTTP, credential/.env inspection, GPU job, forecasting or live order action.
Provider behavior after the corrected request remains unverified until a
separately authorized live request; it may still legitimately choose stop/clarify.
Relevant later edits require renewed independent review before promotion.
