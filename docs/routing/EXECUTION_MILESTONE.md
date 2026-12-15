# Execution milestone: bounded outcome

Prediction development and GPU work remain paused. Existing six roles, four-worker
limit, worktree/ownership guards, environments, Phi-4 and final-holdout controls
remain unchanged. No new framework or diagnostic capability was added.

## Inventory integration

Applied only the existing inventory-integration.patch production hunk. Current
runtime metadata replaces nested `codex --version`; invalid evidence is translated
to visible RouteBlocked. Existing matching-client cache and rechecked actual
model/effort/session proofs are unchanged. Approved helper hashes and its prior
33 tests were reused.

One implementation worker, systems /root/inventory_checks, wrote a focused test
file in router-systems. One distinct reviewer, /root/inventory_patch_qa, reviewed
in router-qa. Both used fresh context and actual gpt-6.1-sol/medium. Worker27 tests
passed; independent and integrated checks each passed41, with32 unrelated tests
deselected. A necessary old inventory fixture now mocks the new version helper;
new integration cases exercise real metadata validation instead of that mock.

Explicit user authorization permits STANDARD independent review of this exact
inventory patch while advanced is account-limited. The existing Router accepts
an invocation-local configuration; this ledger's advanced slot resolves to the
authorized standard model. Logical policy labels still say advanced, which is
NOT evidence of advanced model use. Exception scope, global-config-unchanged flag,
requested/observed identity and original advanced floor are recorded in
runs/execution-milestone/inventory-review-exception.json and inventory-promotion.json.
No global QA floor or model mapping was weakened. The exception does not approve
the broader routing/source candidate.

Final source SHA256: 66dec7c73788683edd130caa034fcb39272802976b4d1b9789e1944b8980edf7.
New tests: 91850fef400cc02f57352c1a19a5182b8586792f6f8e1cbecc2220e5e16e9b01.
Existing tests/fixture: d1c190378dc0eeff59f82b65d2f80b049a6775e7bd146fac7312d1c0d100c082.
Owned QA report: QA_INVENTORY_INTEGRATION.md. Formal record_review passed against
these exact snapshot hashes; main matches. Earlier source approval hashes no
longer cover the changed lookup; this scoped review plus unchanged prior evidence
covers the replacement. Root after-reservation candidate staging caused an initial
ownership registration rejection, and fixture discovery required final scope
registration. Both superseded records remain in the ledger; no enforcement was
altered to accept them. No test failures were hidden.

Reproduce only integration checks:

```bash
.venv/bin/python -m pytest -q tests/test_inventory_integration.py tests/test_task_router.py -k inventory
```

One real `python -m crypto_predictor.task_router diagnostic` succeeded without a
nested Codex startup. Current matching-client account cache lists seven models;
this does not establish available usage quota. Two new worker observations prove
standard/medium execution. Their narrow fresh proofs were saved, previous default
proof artifact archived before refresh. No model inventory or CLI version was
invented. Automatic spawn interception remains unavailable; the overseer explicitly
calls Router, applies guards, consumes handoffs and records runtime observations.

## Current execution boundaries

Authoritative session profile: workspace-write, approval never, restricted network.
Project and /tmp ordinary edits allowed; .git, .codex, .agents and .aws protected.
Previously successful ordinary write probe remains valid. No protected write was
retried. This session cannot request escalation. No Git/config write is needed to
apply ordinary source changes, and no commit/worktree creation was performed.

From a normal terminal, choose a bounded approval-enabled session if managed
policy allows it, without changing configuration files:

```bash
cd /home/linde/Desktop/crypto-predictor
codex --sandbox workspace-write --ask-for-approval on-request
```

Use `/permissions` to inspect/select the permitted profile; request specific
network/Git operations individually. If managed policy rejects the profile,
ask its owner rather than bypassing it. The IDE also has a permissions control
beneath the composer. Do not select blanket full access. Current official controls:
[OpenAI sandbox documentation](https://learn.chatgpt.com/docs/sandboxing).
Existing exact host Git/worktree examples remain in READ_ONLY_WORKFLOW.md.

## One network diagnosis

Exact hostname api.exchange.coinbase.com: one DNS resolution failed, errno -2.
No explicit sandbox-denial error was returned. HTTPS not attempted because DNS
failed: connection/TLS and HTTP/API status are unmeasured. This does not distinguish
host DNS from restricted-context DNS. No credentials, ingestion, DNS changes or
retries. Evidence runs/execution-milestone/network.json.

Host comparison cannot run through approval here. Run once from the normal
repository-root terminal, then return its non-secret output:

```bash
timeout 20s .venv/bin/python - <<'PY'
import socket, urllib.request, urllib.error, json
host = 'api.exchange.coinbase.com'
try:
    addresses = sorted({r[4][0] for r in socket.getaddrinfo(host,443,type=socket.SOCK_STREAM)})
    print(json.dumps({'hostname':host,'dns':'ok','addresses':addresses}))
except OSError as error:
    print(json.dumps({'hostname':host,'stage':'dns','error':str(error),'errno':error.errno}))
else:
    try:
        request=urllib.request.Request('https://'+host+'/products/LTC-USD',headers={'User-Agent':'bounded-research-diagnostic'})
        with urllib.request.urlopen(request,timeout=8) as response:
            print(json.dumps({'stage':'https','status':response.status,'body_bytes':len(response.read(65536))}))
    except urllib.error.HTTPError as error:
        print(json.dumps({'stage':'http_api','status':error.code}))
    except (urllib.error.URLError,OSError) as error:
        print(json.dumps({'stage':'connection_tls','error':str(error)}))
PY
```

Successful host output would establish host access, not access from this session.
Next permitted action is this comparison or a policy-permitted restarted session;
forecasting remains paused and no historical fetch is authorized by this milestone.

## Pending routing/source candidate

Demonstrated coupling: _risk sets execution=floor, so critical review entails
advanced development even for ordinary mechanically testable tasks. Proposed
change separates capability from reviewer floor: only computed low-risk simple
mechanical tasks can be economical, ordinary work standard, complex/ambiguous
work advanced; QA still takes max with the unchanged consequence-based floor.
Caller risk cannot suppress inferred component hazards. Ownership, protected
resources, dependencies, availability, bounded escalation and permissions unchanged.

Candidate also adds fallback:live_disabled to the contract and uses it for
present credential/no live authorization, zero provider attempts. Real errors
retain fallback:api_error, no key fallback:no_key, glide/cache unchanged. Version6
invalidates earlier decision cache keys. Source/selection candidate is unapplied,
requires advanced independent review; prior Astra quota reset reported Oct18 2026
12:36PM (timezone unspecified), not re-probed or repeatedly spawned.

Artifacts: runs/execution-milestone/pending-routing.patch, pending-routing/,
check_pending_routing.py and pending-routing-checks.json. Fourteen offline assertion
groups passed; mock provider attempt1, actual provider requests0. One initial
fixture lacked required QA linkage and was corrected; no product rule relaxed.
The passing checks are not independent approval.

Current router still labels disabled live calls fallback:api_error. Preserve those
signed historical records, but interpret their live_not_authorized/attempts0 as
fallback:live_disabled in reports; do not claim an API error occurred. New route
report interpretations are stored separately; the production label defect remains
pending advanced QA. FASTINO_API_KEY availability true, boolean only; no key or
envfile displayed and no paid call.

## Usage and rollback

runs/execution-milestone/usage.json records worker input236020 (cached219904),
output3542; reviewer input405611 (cached366464), output3860. Fresh session totals
include coordination/tool handling; cached inputs are a subset, not additional
input tokens. Overseer task-only usage is unknown because the session stream lacks
an unambiguous boundary in the sampled metadata. Snapshot excludes later reporting.
No comparable baseline, monetary estimate, or savings claim.

Rollback inventory production change by restoring runs/execution-milestone/
inventory-base.py to crypto_predictor/task_router.py, and fixture from
 test-fixture-base.py if needed; keep evidence and note approval invalidation.
The pending candidate needs no rollback because it is unapplied. No environment,
permission or GPU change requires rollback.
