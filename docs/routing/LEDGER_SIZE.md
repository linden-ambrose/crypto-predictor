# Mutable router state size

`Router._transaction` reads the signed `runs/task-router/state.json` envelope.
It now uses the explicit `STATE_MAX_BYTES = 16 * 1024 * 1024` limit (16 MiB,
16,777,216 bytes). The cumulative mutable task state can legitimately exceed
one generic input budget as completed tasks and revision evidence accumulate.
The diagnosed canonical state was 1,072,782 bytes with 55 tasks, according to
the overseer's bootstrap investigation. This repair does not alter that file.
The append-only `events.jsonl` is a separate artifact and was not the failing
reader. Raising a whole-event-log budget would not fix the transaction reader.

Only mutable-state transactions receive the larger reader budget. `_load`
retains its generic 1 MiB default; task input overrides and inventory inputs
are unchanged. The append-only event writer is unchanged and has no independent
byte cap; this repair adds none. No record is removed, compacted,
rewritten manually, migrated, or exempted from integrity checking.

## Bounded reads and writes

For file input, `_load` checks pathname size before opening, checks the opened
file descriptor size again to cover replacement/growth between stat and open,
then reads at most `maximum + 1` bytes. It rejects an excessive result before
JSON parsing, covering growth after the descriptor check. The extra byte
separates an exactly-full input from an oversized one. Already-supplied `raw`
input is length-checked before parsing; its allocation belongs to its caller.
These checks bound this reader's raw input allocation, not the complete process
RSS or the size of unrelated reads elsewhere in the module.

The decoder still rejects duplicate JSON keys and nonfinite numbers. Existing
envelope shape and HMAC verification follow decoding without modification.
The lock, permission/ownership guards, approval invalidation, reservation logic,
and attempt accounting have no new bypass. A large valid signed state receives
the same lifecycle checks as a small one.

The transaction writer uses the same on-disk byte limit, including the trailing
newline. It counts the encoded JSON chunks while writing the existing private
temporary file and rejects excess before atomic replacement; cleanup removes
the incomplete temporary file and leaves the prior state intact. This avoids a
successful transaction committing a state that its next transaction cannot
read. Generic `_write` calls have no new limit. Serialization options, fsync,
atomic replacement and private file mode remain the same.

At the limit, the raw file read is at most 16 MiB plus one byte. Decoding,
Python objects, the signed canonical serialization and HMAC byte encoding add
memory overhead, potentially several times the file size. This is a bounded
input limit, not a guarantee of 16 MiB peak RSS. The writer streams JSON chunks,
but a single large string chunk and the existing `_mac` serialization can still
allocate additional memory. No database, streaming JSON parser or dependency is
introduced.

## Capacity behavior and verification

A future state exceeding 16 MiB fails closed. An oversized new write preserves
the previous signed state; an already oversized input is rejected before full
read or parsing. The existing event emission order is unchanged: a transaction
body can append an event before its final state write fails. This repair does
not add atomicity across the mutable state and append-only event log. Operators
must investigate such a failure and explicitly design/review any future capacity
change; this patch provides no automatic history reset or compaction.

Focused coverage in `tests/test_router_ledger_size.py` exercises actual signed
prepare/finish history larger than 1 MiB; subsequent lifecycle operations;
large-state attempt and revision-bound approval controls; HMAC tampering;
malformed, duplicate and nonfinite JSON; envelope shape; pre-open rejection;
descriptor replacement/growth checks; a bounded growth read; raw-input limits;
and writer rollback, cleanup and exact byte/newline boundaries.

Run from the implementation worktree with the shared CPU-only environment.
This invocation selects the current MAIN lifecycle tests and fixture helpers,
while importing the candidate implementation from the worker worktree. The
explicit import mode avoids duplicate test-module basename conflicts:

```sh
/home/linde/Desktop/crypto-predictor/.venv/bin/python -c 'import sys; import pytest; sys.path.insert(0,"/home/linde/Desktop/crypto-predictor/.worktrees/router-model"); sys.path.insert(0,"/home/linde/Desktop/crypto-predictor/tests"); raise SystemExit(pytest.main(["-q","--import-mode=importlib","tests/test_router_ledger_size.py","/home/linde/Desktop/crypto-predictor/tests/test_task_router.py"]))'
```

The worker's older `test_routing_contracts.decision_record` defaulted to
`upgrade_model` on an initial attempt; the current MAIN helper defaults to
`none`. The initial combined local-fixture run therefore had three pre-existing
fixture incompatibility failures (59 passed, 3 failed), which are retained in
`runs/ledger-size-repair/tests.log`. No unrelated fixture was edited.
The current-fixture command above passed all 62 checks in 31.89 seconds;
its complete output is `runs/ledger-size-repair/current-fixture-regression.log`.

Test fixtures use disposable state and keys under pytest temporary directories.
No canonical ledger, GPU job, provider call, market dataset or model checkpoint
is needed. Bootstrap implementation and independent QA remain separate,
hash-bound assignments; this change alone does not establish router approval
or GLiDE attribution for the bootstrap work.
