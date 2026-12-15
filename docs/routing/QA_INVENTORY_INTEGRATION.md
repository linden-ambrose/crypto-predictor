# Inventory integration QA

Outcome: **PASS**, limited to the exact inventory version lookup patch, its new
integration tests, and the existing inventory fixture adjustment listed below.
No blocking finding within this scope.

Independent reviewer: `/root/inventory_patch_qa`, distinct from implementation
author `/root/inventory_checks` and integration author `/root`. Report scope was
reserved before writing. Final review task `inventory-final-review` is linked to
`inventory-final-snapshot`; signed records reside in ignored
`runs/execution-milestone/qa-final.*` in the main workspace.

| Reviewed file | SHA256 |
| --- | --- |
| `crypto_predictor/task_router.py` | `66dec7c73788683edd130caa034fcb39272802976b4d1b9789e1944b8980edf7` |
| `tests/test_inventory_integration.py` | `91850fef400cc02f57352c1a19a5182b8586792f6f8e1cbecc2220e5e16e9b01` |
| `tests/test_task_router.py` | `d1c190378dc0eeff59f82b65d2f80b049a6775e7bd146fac7312d1c0d100c082` |

Comparison against main-workspace
`runs/execution-milestone/inventory-base.py`
(`ef37e13ff0855e4e5fe032dffa611e77cdd11f01861d6cfe4109436060a78b4b`)
confirmed the only production change replaces nested `codex --version` with
`runtime_capabilities.client_version()` and converts its `ValueError` to a
visible `RouteBlocked` preserving the validation message. The reviewed patch is
`runs/read-only-workflow/inventory-integration.patch`, SHA256
`88a9ee18c0b4a6b75c92f4db58cbf4f0cebeffc8148316094bf9cc087e80ae04`.

Comparison against `runs/execution-milestone/test-fixture-base.py`
(`51499de4231958766cc28118ed720f236bebfed9d4384246f5d0e1f9f7e0c433`)
confirmed the only existing-test change replaces its subprocess version mock
with an import and mock of `runtime_capabilities.client_version`. The new tests
exercise the real helper, so this fixture change does not substitute for testing
runtime evidence validation.

## Evidence

Ran in `.worktrees/router-qa` on 2026-10-12:

```sh
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider tests/test_inventory_integration.py tests/test_task_router.py -k inventory
```

Result: **41 passed, 32 deselected in 0.20 seconds; exit 0**. This comprises 27
new integration cases and 14 existing inventory cases. Source inspection,
`diff -u` baseline comparisons, and `sha256sum` supplemented those checks.
The final scope registration followed discovery of the fixture dependency;
the same final bytes were tested before registration and no source edits
followed. The focused evidence was reused without another test run.

The checks confirm matching-client cache acceptance without subprocess calls;
explicit malformed, wrong-client, stale and future cache rejection; visible
failure on missing, malformed, invalid-version, wrong-ID or stale selected
runtime metadata; and selection of the current thread over an inherited session
ID. A bad default cache can use independently rechecked observed pairs.
Proof model, effort, client version, session, agent and timestamp mismatches
block. Mutating the underlying metadata after a successful proof check also
blocks, demonstrating that model and effort are rechecked at each lookup.
Runtime-version failure occurs before either cache or observed-proof fallback.

The helper approval in [QA_RUNTIME_METADATA.md](QA_RUNTIME_METADATA.md) and its
33 prior passing tests were reused. All three approved hashes were independently
confirmed unchanged:

| Approved dependency | SHA256 |
| --- | --- |
| `crypto_predictor/runtime_capabilities.py` | `00338ad1a7016ed285df7b6156f7957c492613b517bed1ff9cf86ab8eb691c3b` |
| `scripts/capture_codex_capabilities.py` | `2f551cef628c13945c11f946fd71883e4bb509f70be9abeda4db99e5c35a13e5` |
| `tests/test_runtime_capabilities.py` | `2377232ef490a74fc7e1f17391fda790ba834586cc09679699b7d6a5ca795f6a` |

## Reviewer authorization and limits

The user explicitly authorized one-time **standard** independent review only
for this inventory integration while advanced review was account-limited.
Requested and observed reviewer identity are both `gpt-6.1-sol`, effort `medium`.
Observed identity was independently read from current-thread runtime metadata:
session `01a13358-d33d-7e20-bb96-08a3bfbc100f`, agent
`/root/inventory_patch_qa`, client `0.162.1`.

The ordinary logical QA floor remains advanced. The exception's per-ledger
configuration maps its advanced slot to the authorized standard reviewer.
This is a logical-label versus actual-tier discrepancy, explicitly authorized
for this scope; it is not an advanced review. Global configuration is unchanged.
The recorded raw recommendation source `fallback:api_error` with
`live_not_authorized` and zero attempts is a known pending source-label bug;
it is not evidence of a provider call. No paid provider call occurred here.

The broader pending routing/source candidate, general router correctness,
account entitlement, model availability and financial/predictive behavior are
excluded. Those broader changes still require their applicable advanced review.
No full suite, real Codex child process, network action, GPU job, prediction or
live order was run. Evidence validates client version and specific observed
pairs; it does not establish complete account availability. Relevant changes to
these reviewed bytes require renewed QA.
