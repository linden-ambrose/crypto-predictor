# Independent whole-device telemetry

The prior native-gradient production continuation failed closed with stale
telemetry at candidate update28, microstep57 (56 completed). Its final genuine
query completed5.115046s before the watchdog observed it; no query was recorded
in flight, no query error was recorded, and the maximum earlier query lasted
0.191599s. This establishes stale acquisition/publication, not its underlying
scheduler, GIL, driver or operating-system cause. Existing failure QA remains
valid and is not repeated here.

`RuntimeSampler()` now launches a small Python process containing only standard
library acquisition code, independently of training Python threads. Each actual
`nvidia-smi` call obtains a new consecutive sequence number. Request, successful
completion, publication start, postcommit status heartbeat and first consumer
observation timestamps use the host monotonic clock. The record publication
occurs between publication start and consumer observation; the status record
also reports the time immediately after that record was committed. These are
honest bounds, not an invented exact rename timestamp. The consumer stamp is
recorded once per newly accepted sequence and never renews receipt freshness. Completion is not the instant the GPU measured memory; the
measurement remains somewhere within the request/completion interval. Reading
an old record never changes its timestamps or sequence. Status records are
separate from samples and cannot renew measurement freshness.

The child writes each complete query result by atomic rename into a private
scratch spool. The parent consumes all consecutive records, including peaks
that occurred between guard checks; no latest-only overwrite loses a violation.
Strict sequence validation lives in the serialized spool consumer. DeviceGuard
checks all interval samples without a second mutable sequence cursor, so direct
fresh checks and the watchdog can safely inspect overlapping slices. Errors remain sticky. Malformed, incomplete committed records, sequence gaps,
replays, future clocks, query durations exceeding2s and child death fail closed.
Uncommitted `.tmp` files are ignored until an atomic publication arrives; a
publication stall still reaches the unchanged3s freshness limit. A live child
is not proof of fresh acquisition. Parent consumer bookkeeping uses only a short
local lock, with no model/optimizer/training lock held by the query child.

The cap remains11100MiB of total minus actual free (including reserved memory),
not vendor reported used memory. Receipt freshness remains3s, query timeout2s,
interval0.1s and fresh-query wait5s. A post-GPU completion check requires a query
that actually started after that boundary. Samples can still miss brief spikes;
this is not a global GPU allocation limiter. Allocator tightening and deadline
watchdogs remain unchanged. Injected synchronous query/clock construction is
retained solely for deterministic CPU tests and does not run in production.

Normal exit terminates and waits for the acquisition process, drains committed
records and removes the spool. Linux PR_SET_PDEATHSIG kills the worker if the
runner exits through `os._exit`; the same setting kills an active query if its
worker dies. Parent PID is rechecked after installing the signal to close the
startup race. Kernel zombie records may await the operating system's reaper;
no query continues executing. Abrupt parent death can leave a small diagnostic
spool in `/tmp`; it contains only memory numbers and monotonic timestamps.

Focused CPU tests cover allowed slow acquisition, timeout/nonzero exit,
malformed/partial publication, process crash, suspended publication, future
clocks, repeated/gapped sequences, preservation of interval cap peaks, normal
cleanup and runner hard-exit cleanup of an active query. Deterministic overlapping guard
checks and delayed atomic publication regressions cover the two findings from
independent attempt1 FAIL; the initial failed report and sources are archived. A real CPU PyTorch
workload exercises repeated gradient accumulation, FP32 CPU AdamW and atomic
checkpoints while the process continues acquiring; a failure leaves the last
committed checkpoint intact. Synthetic tests do not establish GPU reliability
or predictive performance.

`scripts/verify_highres_telemetry.py` prepares a separate scratch verification:
fixed CP27 SHA25644000843118204ce0ce798d5992e9bb788a5df0c7dcab38630ae63548d0dd6d6,
seed7, microbatch1, effectivebatch256, unchanged real next768 origins, native
GPU accumulation and existing FP32 CPU AdamW parameters. It audits original
source/data/model/schedule identities, restores sampler/RNG/optimizer state,
completes updates28–30 with a scratch checkpoint per update, strictly reloads
the final scratch checkpoint and verifies the frozen backbone fingerprint.
Historical production deadlines are audited and preserved, never extended.
There is no development scoring, selection, holdout work or production promotion.
The fresh verification alone has600s after model load and1200s overall, with
existing Caps watchdog, allocator limits,512MiB sampled headroom and the shared
project GPU lock. Source CP27/latest and selected CP26 remain untouched.

CLI requires existing named input paths plus `--updates 3 --post-load-seconds
600`; `--original-sources` points at the approved original CP27 source archive.
It requires a current independently approved code receipt covering exactly the
five telemetry ownership paths. The overseer owns the separately reviewed fixed
host entry and its authorization binding. Code QA, formal registration and that
specific approved entry are prerequisites to any GPU execution; preparation or
passing CPU checks does not authorize a launch. No GPU verification has yet run.
