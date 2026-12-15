# Independent QA: scoped STANDARD host admission guard

Outcome: **PASS** (2026-10-14), including corrected actual nested-record callsite.
No GPU launch, live routing/provider request, schema/risk-policy change or permission
change occurred. This report is the narrow affected integration addendum;
QA_LTC_HIGHRES_SYSTEMS.md remains unchanged with its original reviewed scope.

## Task, identity and exact scope

QA task `ltc-highres-qa-host-guard`; producer `ltc-highres-host-guard`.
Owned report was reserved before execution; review commands ran only in isolated
`/home/linde/Desktop/crypto-predictor/.worktrees/router-qa`. Reviewer did not edit
producer code or root integration helpers.

Live GLiDE route recommended standard/qa/single/none. Requested and overseer-observed
actual identity is STANDARD `gpt-6.1-sol`, medium under the formally recorded
current exact high-resolution user review/developer exception. The conservative
logical QA advanced floor inferred from authorization semantics remains unchanged;
this is not advanced review and creates no general floor waiver. No independently
available runtime identity metadata was supplied to this worker.

| Reviewed file | SHA-256 |
| --- | --- |
| `scripts/highres_host_guard.py` | `ef1bce5300f4aaa481d15dc5511bd98a431b182dca018b2343c6e5cd4a03fe3c` |
| `tests/test_highres_host_guard.py` | `7500ce24cd1bd8b9290e251f633ec2ebbc55bcdb2245c49234b34dbfefc44745` |
| main `runs/ltc-highres/approved_probe_once.py` | `76b6d7c2329f8d61fe9031f37033ff2d0f8c95cb80f946278a9e358f413299a9` |
| main `runs/ltc-highres/host_control.py` | `81e0e1eaf8a21bf3e91645a32e26a38f5a7d1a8a26802a3cf17ab5460b43a3ee` |

The root-authored bridge/control files are explicit integration dependencies,
not producer-owned formal snapshot files. Main and systems-worktree guard helper
hashes independently match the reviewed helper. Existing probe remains
`792901258e4e5e5fa279b5cd39791576a980db9fe071f5195695d2a7575c113c`,
probe tests `17058d22ace59f9fe17fc6a14c9b1c46d813e244e7b0fdc64be2e356c62ba668`.
Applicable AGENTS/workflow/architecture requirements remain in force. Unchanged
21 probe CPU tests, model/loss, feature and actual data approvals are reused.

## Admission behavior and closed callsite finding

The pure helper returns the same mapping only when
`effective_execution_tier == 'standard'`; advanced, economical, case variants,
missing/null/boolean/list tiers and nonmapping inputs raise RouteBlocked without
mutating the input. Actual capability metadata or a review exception cannot turn
an advanced effective developer route into accepted standard execution.

Review found the first bridge revision passed the outer Router.prepare record
instead of its `approved_route` mapping. Router.prepare puts the effective tier
inside that nested mapping, so the initial call would incorrectly reject an
otherwise valid STANDARD assignment. Root corrected only the callsite to:

```python
require_standard_execution(route['approved_route'])
```

This finding is closed in the final bridge hash above. The guard executes after
prepare and route evidence recording, before runtime invocation or subprocess
creation. The runtime observation file is read after the guard. There is no
fallback override of rejection.

Bridge requires current independent approval of `ltc-highres-host-guard` alongside
model/features/systems/data approvals. It checks main helper bytes equal the
approved producer helper, binds final bridge/control hashes in the QA receipt,
and binds this affected report hash using `integration_report_sha256` while
retaining original systems-report binding. Thus the older systems report is not
silently asserted to cover an edited bridge. Relevant helper/bridge/report changes
invalidate these exact scoped approvals and require renewed affected review.

Existing fixed launch commands, source comparisons, reviewed store metadata,
signed live consent, router revalidation and runtime identity recording remain.
The 300-second hard post-load watchdog, 590+8-second host timeout/cleanup, direct
STOP PID/start-tick checks, authoritative timeout exit124 and timeout-free successful
synthetic prerequisite for real mode are unchanged. Receipt checks and this pure
guard do not grant permissions; only the systems worker may execute an externally
approved exact host command.

## Focused independent verification

Command, exit0 in review worktree:

```text
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. /home/linde/Desktop/crypto-predictor/.venv/bin/python -m pytest -q tests/test_highres_host_guard.py
```

**13 passed in 0.04 s**. No broader suite was repeated.

Additional read-only Python stdin command used the same `.venv/bin/python` and
`PYTHONPATH=.`. It parsed the actual final root bridge, compiled its exact guard
and invocation expressions into an isolated CPU test, and supplied Router.prepare-
shaped nested records. Standard caused exactly one mocked invocation; advanced,
economical, uppercase, null, boolean and list tiers caused zero. Five additional
malformed outer/approved records stopped before invocation. Input records remained
unchanged. Guard ordering before actual invocation was asserted from source AST.
No wrapper main, prepare, transport or real launcher was invoked. Complete command
body/results are retained in task execution evidence; no extra artifact file is
claimed.

No remaining blocking finding in this narrow final scope. Prior independent
systems/data/model approval remains necessary, and actual probe results remain
unobserved. PASS does not authorize full fitting or any GPU command by itself.
