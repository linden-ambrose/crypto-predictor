# Live source fixture check

Scope: three explicitly requested `tests/test_task_router.py` cases, run once
in the `router-statistics` worktree on 2026-10-13. No genuine provider request
was made and no actual credentials or environment files were inspected.

## Source outcomes

- `test_prepare_actual_git_worktree_and_no_automatic_spawn`: `fallback:no_key`;
  provider attempts are zero, actual model and invocation remain unset, and
  preparing the handoff does not automatically spawn a worker.
- `test_present_key_without_consent_zero_network`: with a test-only key value
  present and no per-call live consent, source is `fallback:live_disabled` and
  attempts are zero. The fixture replaces the provider method with a function
  that fails if called, so this checks the no-call/no-network path.
- `test_live_success_with_mock_provider_can_cache`: explicit test consent calls
  the mocked provider once and reports `glide` with synthetic fixture
  provenance. Repeating preparation without consent reports `cache`; provider
  call count remains one. Both the apparent live success and cache hit are
  fixture-generated, not evidence of a successful real Fastino request.

## Execution record

- Command: `/home/linde/Desktop/crypto-predictor/.venv/bin/python -m pytest -q tests/test_task_router.py::test_prepare_actual_git_worktree_and_no_automatic_spawn tests/test_task_router.py::test_present_key_without_consent_zero_network tests/test_task_router.py::test_live_success_with_mock_provider_can_cache`
- Result: exit 0; 3 passed in 0.42s. Full output: `runs/source-fixture-check/tests.log` (ignored).
- Start: 2026-10-13 04:41:39 UTC. End: 2026-10-13 04:41:50 UTC.
- Input SHA-256:
  - `tests/test_task_router.py`: `13f9627eecde4c5d946eb21d2d42ffe5ccf8304cc02a981e6c309359f8fca5a6`
  - `crypto_predictor/task_router.py`: `b241e290e21ba397cec8e9599c198d6bb8dd2f9f2eae270324396985742fce37`
  - `crypto_predictor/routing_provider.py`: `96f0b33ecbb7458f5dedf258546dc402e8ab864046550a59b726efa9a851ed4e`
  - `crypto_predictor/routing_policy.py`: `df9790b44063558b539ff5b480f63e43099d0c561d889d2da4fd36185462a50c`
  - `crypto_predictor/routing_contracts.py`: `d49a6c18781b660bee794c175e7b12f764db0648611b41d52ca43151b35fde47`

## Limits

This validates fixture-controlled routing source labels, consent gating, and
cache behavior. It does not validate network transport, live schema
compatibility, provider identity, credentials, or any forecasting performance.
