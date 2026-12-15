# QA: Phi-4 verifier diagnostics (phi4-verifier-diagnostics-v1-qa)

Review of router task `phi4-verifier-diagnostics-v1` (producer worktree `.worktrees/verifier-diag`).
Reviewer: independent Claude Code QA agent (distinct from the producer). Date 2026-10-28.
Scope: CPU only, tiny tmp fixtures. No GPU, no reads or hashes of weight shards or data stores, no `.env`.

**Verdict: PASS_WITH_CONDITIONS.** The code change is correct and fails closed. The conditions are
about integration and launch, not about the code.

## Frozen inputs (verified before review)

| File | sha256 | Status |
|---|---|---|
| `.worktrees/verifier-diag/scripts/highres_probe.py` | `390b0d7ab3199732eb542219773b7b71540f3103481246dbfe21140014659efd` | matches brief |
| `.worktrees/verifier-diag/tests/test_verify_weights_diagnostics.py` | `d1382fdbe67aa09aa23a85b5732b2f9ba14f08184fb0ac27960bf80ea9b89bd7` | matches brief |
| root `scripts/highres_probe.py` (pre-change) | `792901258e4e5e5fa279b5cd39791576a980db9fe071f5195695d2a7575c113c` | matches brief |

The diff against the root copy only touches `verify_official_weights` (lines 109-176). It adds the
`_CountingReader`, `_fields`, `_identity`, `_realpath` and `_compact` helpers. `tests/test_highres_probe.py`
in the worktree is byte-identical to the root copy.

## (1) Predicate and exception order are equivalent

- **Predicate.** The deciding expression is byte-identical to the old code:
  `size!=entry['bytes'] or digest!=entry['sha256'] or (entry.get('official_lfs_sha256') and digest!=...)`.
  The only change is that `size` comes from `after=path.stat()`. That call runs at the same point as before:
  after the `with` block closes the stream and before the comparison.
- **Short-circuit and KeyError.** Everything evaluated before the predicate uses `entry.get(...)`, plain
  comparisons or dict equality, so none of it can raise.
  - A missing `bytes` key still raises `KeyError('bytes')` from the predicate.
  - A missing `sha256` key raises `KeyError('sha256')` only when the size matches. When the size differs,
    the code raises ValueError, as before.
  - Non-int `bytes` (str or None) compares unequal without a TypeError, and the result is a ValueError, as before.
  - The `failed` list mirrors each predicate term with the same values. Whenever the predicate raises, the
    list contains at least one of size, digest or official-digest mismatch (probe below).
- **Stat versus digest order.** The new code adds a diagnostic `os.stat` before open and an `fstat` before
  and after the read. All three go through `_identity`, which swallows only OSError and ValueError into an
  `unavailable` record and never decides. The open, digest, close, stat order is unchanged.
- **Mid-read mutation.** The digest is computed over the bytes actually read, and the size comes from
  the post-close stat, exactly as before. Metadata and short-read observations are diagnostic only.
  - If a shard is rewritten with identical bytes, or only touched, during the read, the verifier still
  passes, as the old code did. It records `metadata_unchanged: False` in the returned `file_checks`
  (by design: diagnostics never alter the decision).
- **Mismatch message.** The ValueError text keeps the old prefix
  `Phi4 weights fingerprint mismatch: <name>` and appends one space plus compact JSON. No caller matches the
  full message. The existing test uses `match='fingerprint mismatch'`.

## (2) Read path unchanged

- In Python 3.12.3, which both `.venv` and `.venv-backbone` link to, `hashlib.file_digest` checks for
  `getbuffer` first. `_CountingReader` has no `getbuffer`, and neither does BufferedReader, so both take the
  `readinto` loop.
- The loop uses one reusable `bytearray(2**18)` buffer (256 KiB), so memory stays bounded.
- `_CountingReader.readinto` passes the same buffer to the same `BufferedReader.readinto` and returns its
  count unchanged, including `None`. It never touches the buffer, so it cannot alter the digest.
- QA probe on a multi-chunk file: identical digest with and without the wrapper, every call received a
  262144-byte buffer, and `bytes_read` equalled the file length.

## (3) Diagnostic classification

All of these are covered by producer tests and re-checked by QA:

- size, digest and official-digest mismatch
- short or long read (`bytes_read` against the fstat sizes)
- metadata change (fd before/after, path before/after: dev, ino, size, mtime_ns, ctime_ns; atime is excluded)
- read error, open error and stat error

Other properties:

- **I/O labelling.** `io_mode='buffered'`, and the note states there is no O_DIRECT and no cache-bypass claim.
- **Absent values.** `actual_size` and `actual_digest` are `None` on exception paths. Failed stat or fstat
  calls record `{"unavailable": <type>, "errno": ...}`, and `realpath` falls back to `'unavailable'`.
- **No sensitive data.** The diagnostic keys are a fixed set: name, index, realpath, stage, failed, I/O
  labels, the expected manifest values, size, digest, counters and stat fields, plus error type and errno only.
  File contents, exception messages, environment values and credentials never appear (QA probe with a
  sentinel environment variable and content markers).
- **Exception propagation.** Exceptions propagate as the same object, so type, args and str are unchanged.
  The diagnostics ride on `exc.diagnostics` and `add_note`; `add_note` exists in 3.12.
- **What the launchers keep.** The launchers record `str(error)` and `traceback.format_exc()`. The traceback
  includes the notes, so the OSError diagnostics survive in the evidence. The ValueError diagnostics are in
  `str()`.

Minor findings (non-blocking):

- An error raised while closing the file (stage `close`) is labelled `read_error`.
- In a contrived case where the stream itself is closed during the read, `stream.fileno()` in the inner
  `finally` raises and replaces the original exception. The original stays chained as `__context__`, the
  type is still ValueError, and the verifier still fails closed. A regular file read has no such closer.
  An optional hardening would be to call `fileno()` inside `_identity`.

## (4) Fail-closed behaviour

- `except Exception` always ends in a bare `raise`.
- BaseException (KeyboardInterrupt, SystemExit) passes through untouched (QA probe).
- MemoryError, RuntimeError and odd-args ValueError from the read propagate as the same object (QA probe).
- There is no retry or loop, and no second read pass.
- Success requires all 8 entries to fail the predicate. Then the function returns the old keys unchanged,
  plus `file_checks`. No consumer validates the exact keys of `weights_verification`.

## (5) Tests

**Producer suite.** Run with the producer layout: an overlay holding only `crypto_predictor` linked to the
root, `PYTHONPATH=$overlay:$W`, root `.venv`, `--import-mode=importlib`, `test_highres_probe.py` first, run from
a neutral cwd. Result: **49 passed, 1 failed**.

The failure is `test_import_isolated_preflight_records_failure_no_legacy_dependency`, and it is caused by the
worktree layout:

- `ROOT=Path(__file__).resolve().parents[1]` is the worktree. The worktree's `crypto_predictor/` is the
  committed HEAD tree, which lacks the untracked `highres_model.py`, so the error is `FileNotFoundError` on
  that file rather than on `download-manifest`.
- To confirm, QA built a full-layout scratch tree: a real copy of the frozen `highres_probe.py`, the other
  root scripts and `crypto_predictor` linked in, and an empty-commit git HEAD for `git rev-parse`.
  Result: **50/50 passed**.
- The same test passes in the root with the old probe.

**Independent QA probes.** 15 tests, all passing. File:
`/tmp/claude-1000/-home-linde-Desktop-crypto-predictor/7fb51195-ef91-41d0-9f45-25f60874ebc5/scratchpad/qa-full/tests/test_qa_verifier_adversarial.py`.
They cover:

- same digest and the 256 KiB buffer through the wrapper; `None` passes through
- a 300-trial randomized equivalence fuzz against a verbatim copy of the old function: missing, None, string
  or off-by-one `bytes`; missing or wrong `sha256`; empty, None, 0, 1, bad or good `official_lfs_sha256`;
  empty, missing or reversed shards. Decisions and exception type, args and str match, and ValueError messages
  keep the old prefix.
- a post-close stat error is the same object, labelled `stat_error`
- a close error propagates unchanged
- BaseException is not caught; non-OSError read failures propagate as the same object
- the contrived closed-stream replacement described above
- a same-bytes rewrite during the read still passes
- symlinked shard equivalence and realpath
- no environment values or content in the output, with an exact key set
- the `failed` list is non-empty on every mismatch

## (6) Signed-code bindings invalidated by landing the edit in root `scripts/highres_probe.py`

The edit changes the file hash from `7929012…c113c`. Each entry below says how the change is detected.

- **pair-preflight.** `crypto_predictor/pair_preflight.py` `SOURCES` includes the file. Detection: the check
  against `runs/pair-preflight-v1/code-qa-receipt-v2.json` raises `reviewed source changed after PASS`. The
  `dry-run-v2.json` sources are stale.
- **pair-trainer.** `crypto_predictor/pair_trainer.py` `SOURCES` and `BINDING_SOURCES` (code only) include it.
  Detection:
  - the check against `runs/pair-trainer-v1/code-qa-receipt.json` and `dry-run.json` fails
  - resuming a checkpoint (the `actual-verification/latest.json` bindings) raises
    `ResumeMismatch('resume binding differs: sources')`.
- **pair-diagnostic.** `crypto_predictor/pair_diagnostic.py` `SOURCES` (from `T.SOURCES`) includes it.
  Detection:
  - `verify_qa` against `runs/pair-diagnostic-v1/code-qa-receipt.json` raises `reviewed source changed after PASS`
  - `dry-run.json` `sources` no longer match (`stale`)
  - `gpu-authorization.json` binds `qa_receipt_sha256` and `dry_run_sha256`, so any refreshed receipt or
    dry-run makes it fail with `GPU authorization differs`.
- **ltc-highres family.** `highres_full.identity_record` and `highres_process_continuation.CORE_PATHS` include
  the file, as do `configs/ltc_*_continuation_plan.json`. Detection: a checkpoint made in root is refused as
  `incompatible immutable checkpoint identity`. The continuation and the router approval `ltc-highres-systems`
  bind the `.worktrees/systems` copy (still `7929012…`), so they are unaffected unless that copy is edited, in
  which case they fail loudly.
- **Router approvals.** `BYTE_BOUND_APPROVALS` and the `STATUS_APPROVALS` components do not cover this file,
  so no router approval is invalidated. The receipt `source_hashes` check is the gate.
- **Historical evidence.** `gpu-launch.json`, `actual-*/manifest.json`, `superseded-v1/` and the older
  pair-preflight and pair-trainer receipts keep the old hash as records of what ran. They must stay untouched.

**Nothing in the pair or ltc-highres paths is silently invalidated or silently accepted:** every check
compares against current bytes and raises.

**Gap that predates this change (silent acceptance).** These launchers call `verify_official_weights` but
do not bind `scripts/highres_probe.py`, so they would accept the edited verifier under their old PASS receipts:

- `scripts/probe_asset_set.py`, `probe_asset_set_memory.py` and `probe_asset_set_allocation.py` (`verify_qa`
  `SOURCES` excludes it)
- `highres_probe.py`'s own `main`, which checks only `status == PASS` for the QA receipt and merely records
  `source_hashes`.

None of these currently holds a launch authorization.

**Supported refresh mechanism.** `pair-diagnostic-v1` already holds launch evidence. `launch()` refuses
when prior evidence exists, the dry-run refuses to overwrite, and the receipt paths and task IDs are
constants. A refresh therefore follows the pair-preflight `-v2`/`superseded-v1` precedent:

1. A reviewed launcher revision with new versioned artifact paths and task IDs. That revision is itself in `SOURCES`.
2. A fresh CPU dry-run from the main checkout to a new path.
3. A renewed independent code-QA PASS receipt binding all current `SOURCES` hashes, including the new
   `highres_probe.py`.
4. A new GPU authorization from the user, bound to the new dry-run and QA sha256 values.

Historical receipts, ledgers and evidence are never edited or reset.

## Conditions

1. **Integrate first.** Land `scripts/highres_probe.py` in root only through overseer integration. Treat
   every pair-preflight, pair-trainer and pair-diagnostic receipt, dry-run and authorization that binds
   `7929012…` as stale. Refresh them only by the versioned mechanism above, without editing historical files.
2. **New authorization.** The existing `runs/pair-diagnostic-v1/gpu-authorization.json` cannot authorize a
   launch with the new verifier. Any launch needs a new user authorization bound to the new dry-run and QA receipt.
3. **No relaunch on old receipts.** Do not relaunch the asset-set probes or `highres_probe.py main` on old
   receipts after landing, because their scope does not bind this file.
4. **Optional nits.** Relabel close-stage errors, and move `fileno()` inside `_identity`. Either change is
   a code edit after this PASS and needs renewed review.
5. **Read diagnostics only as diagnostics.** Classifications describe one buffered read pass. They are not
   evidence about the cause (cache, memory or disk), and a pass with `metadata_unchanged: False` should be
   inspected by the overseer.
