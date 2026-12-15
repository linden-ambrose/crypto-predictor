# Current result

Inventory replacement now applied and nested startup trigger removed. Exact
patch received independent standard QA under the user-authorized one-time
exception; formal record_review passed and integrated41 focused checks passed.
See [EXECUTION_MILESTONE.md](EXECUTION_MILESTONE.md) for final hashes, permission
boundaries, network result and pending broader routing/source review. Prediction
and GPU work paused. The following original diagnosis is retained as history;
its pending-integration statements are superseded by this result.

# Read-only workflow diagnostics

Prediction development is paused for this bounded infrastructure task.

The effective session permits ordinary project and /tmp writes, while .git,
.codex, .agents and .aws are protected. Approval is unavailable in this session.
No attempted elevation, permission changes, chmod or configuration relocation.

Three distinct observations:

- Nested Codex printed `WARNING: proceeding, even though we could not create PATH aliases: Read-only file system (os error 30)`. The warning supplies no denied path; an exact alias path is unknown. Repeated inventory checks currently invoke `codex --version`, retriggering startup. Do not repeat those checks or suppress stderr.
- A recorded worker Git write denied `/home/linde/Desktop/crypto-predictor/.git/worktrees/router-systems/index.lock`. Read-only `rev-parse --git-path index.lock` confirms the location. Commit/worktree/configuration writes cannot be approved by this session.
- Create/read/delete of `runs/read-only-workflow/write-probe.txt` passed. Ordinary project files are writable; this is not a blanket read-only checkout. No fresh protected-write attempts were made.

## Runtime evidence

`crypto_predictor.runtime_capabilities.client_version()` reads the selected current
session metadata without executing Codex. THREAD_ID precedes inherited SESSION_ID.
It validates ID, contained path, version format and metadata mtime within 24 hours.
Invalid selected evidence fails closed. This proves runtime client version only,
not installed-host version or account model availability. Model inventory still
requires its existing matching-client and runtime/model/effort checks.

When public host evidence is needed, run exactly once from a normal terminal at
the repository root (outside a Codex session):

```bash
.venv/bin/python scripts/capture_codex_capabilities.py --output runs/codex-runtime-capabilities.json
```

The script invokes `codex --version` once with inherited stderr. The artifact
contains version and UTC capture timestamp only; validation expires it after
24 hours and rejects malformed/future evidence. Explicit host evidence combined
with current runtime evidence must match its version. It does not establish
model availability, host network reachability or permission to run protected jobs.

## Integration status

The active reviewed router remains unchanged. Candidate integration is
`runs/read-only-workflow/inventory-integration.patch`; it replaces only the nested
version subprocess and translates invalid evidence to RouteBlocked. One candidate
inventory check accepted a matching-client fixture and rejected a wrong-client
fixture without nested Codex. Existing model checks are unchanged. These fixtures
are not account-access evidence.

The protected router callsite requires advanced independent QA under current
policy. Its required reviewer is currently account-limited; do not repeat spawning
it or downgrade the floor. Standalone helper review is now formally approved through the existing
record_review mechanism and does not approve integration. Original reviewer
/root/runtime_metadata_qa confirmed unchanged source hashes and wrote the properly
reserved docs/routing/QA_RUNTIME_METADATA.md report under a renewed registration
task. Prior 33-test evidence was reused without test reruns. The signed helper
status is independently_approved:true; evidence is runs/read-only-workflow/completion.json. Do not apply the patch until that review is available.

## Protected host operations

Only when the corresponding operation is intended, use the normal terminal:

```bash
# Commit only previously inspected/staged changes; do not stage the nested empty clone.
git -C /home/linde/Desktop/crypto-predictor commit -m "Describe the reviewed change"
# Create an isolated worker checkout when a new worker is actually needed.
git -C /home/linde/Desktop/crypto-predictor worktree add -b worker-next .worktrees/worker-next HEAD
```

No protected configuration change is needed for this fix. These commands do not
change sandbox settings. Stage exact reviewed paths rather than `git add -A`.
Rollback of the unused helper is removal of its three new files; the active router
needs no rollback. Candidate/log artifacts are ignored under runs.

Completion follow-up: git apply --check confirmed the existing candidate still
applies; active router hash remains ef37e13ff0855e4e5fe032dffa611e77cdd11f01861d6cfe4109436060a78b4b.
Required integration reviewer is gpt-6-astra/high under the advanced QA floor.
Prior account-limit reset was reported as October 18, 2026, 12:36 PM (timezone
unspecified). Availability has not been re-probed; no repeated spawn. No patch
application or nested inventory process was run. Prediction development remains
paused. No protected Git/config write is needed to register this approval.
