# Bounded actual Phi-4 asset-set probe

`scripts/probe_asset_set.py` is synthetic systems feasibility code. It never reads
real observations, fits preprocessing, evaluates a holdout, or claims predictive
performance. Synthetic vectors preserve bucket-major `[880,20]` layout: ten
standardized values followed by ten binary missing flags, missing values zero.
Input availability and future target validity are separate masks.

Run only after independent model and probe code PASS, through the existing
`scripts/gpu_job.py --nonblocking -- ...` launcher, as the training/systems role.
This implementation task does not launch a job. Arguments are `--weights`,
`--output` (new directory), `--qa-receipt`, `--stop-receipt`,
`--prior-verification`, and `--seconds` (default600, maximum600).
The QA receipt must be JSON with `status: PASS` and `source_hashes` exactly equal
to current SHA256s for `SOURCES` in the script (the three probe files and four
asset-set modules). The existing host launcher-stop receipt must independently
pass its existing validator. These evidence checks grant no host permissions.

Preflight reuses full official-weight SHA256 verification at pinned Phi-4
revision `2db69c1c3e91a05d2c64a3185acfbaf36f744e25`. The base is loaded once,
NF4 with double quantization and BF16 compute, with160 observed quantized
projections. Each variant uses the exact100629504-parameter FP32 HistoryEncoder,
5120-dimensional tokens, full noncausal position-free attention, and shared
per-asset heads. Per-layer Q/K/V slices and actual projection precision are saved.

Rank0 then QK-only rank8 run sequentially with the same frozen base. The prior
encoder, optimizer masters, moments, and gradients are released before constructing
the next variant. Identical custom initialization permits exact initial
zero-adapter parity against the saved small rank0 prediction tensor. Only one
encoder exists on the GPU at a time. A single600-second post-load deadline covers
construction, hashes, warmup, updates, assertions, checkpointing and cleanup.
The existing hard-exit watchdog implementation is reused with a600-second bound;
its new subclass also checks DeviceGuard during loading and native CPU work.
Existing launcher process-group cleanup retains the shared project lock.

Dedicated ProcessTelemetry plus DeviceGuard enforce11100MiB whole-device
conservative use and maximum3-second receipt freshness. Existing allocator quota
logic leaves128MiB margin, accounts for observed external usage and only tightens.
No memory/telemetry/finiteness failure or OOM permits a retry, altered precision,
offload, smaller encoder, or alternative configuration. Any failure terminates
the session. Sampled telemetry can miss short device spikes; its complete samples
and process allocator peaks are retained separately.

Each variant starts at microbatch1/N2 and attempts two complete CPU AdamW updates.
Each update accumulates two sets on GPU, weighted by actual valid-cell counts
(the second set has one fewer valid target). This is a synthetic effective window,
not256-step fitting. Separate sets never form all-to-all context. N4/8/12 are
admitted in order using observed memory increment with quadratic token scaling,
a minimum256MiB increment,512MiB spare, and measured-time reserve. The cap remains
active after admission; estimates do not establish feasibility.

The manifest records first and subsequent optimizer-inclusive times (first
includes initialization/warmup), allocation/reservation peaks, observed whole-device
peak and end memory, CPU master/gradient/Adam bytes, CPU transfer/optimizer timings,
peak host RSS, full frozen-base fingerprints including quantization metadata,
independent encoder/identity/token-normalization/mean/variance/Q/K gradient norms
and sampled updates. Weight update evidence samples the first1024 elements per
parameter; frozen-base integrity uses complete hashes. First-step LoRA A gradients
may be zero from zero-initialized B; Q/K aggregate gradients and sampled updates
must be nonzero. Subsequent A gradients must be nonzero.

Tensor permutation assertions reorder the same features, identities and masks.
Maximum observed errors are recorded with atol0.002/rtol0.02, allowing BF16
mantissa quantization and SDPA reduction-order changes. Masked-NaN invariance and
all-unavailable finite-zero outputs require exact equality. V deltas are structurally
zero: actual attention adds separate Q/K branches to native slices and leaves V
untouched; the harness reconstructs and checks the resulting fused delta.

Checkpoint save/load is attempted at N2 when more than180 seconds remain. It
records strict trainable/optimizer/RNG/registry/config/preprocessing/scales/sampler
serialization costs, exact prediction reload, CPU-master equality and a complete
resumed optimizer update. A second complete encoder is never allocated. Continued
update parity against a separately uninterrupted trajectory is explicitly recorded
as unmeasured. A skipped checkpoint records the time-reserve reason. Every variant
records maximum measured N and explicit stop reasons; a hard timeout or guard stop
writes an authoritative failure receipt, never PASS. The last committed manifest
is preserved alongside guard/timeout receipts; consumers must treat either terminal
receipt as failure even if the earlier manifest was still marked running. Larger-N budget exhaustion
and an unattempted second variant must be read as coverage limits.


The bounded correction following initial independent QA FAIL adds observed byte
accounting and failure diagnostics without changing the model, optimizer, cap,
freshness, or admission policy. The initial reviewed candidate and FAIL report
remain archived by the overseer.

At base load, custom construction/transfer, optimizer construction, native-gradient,
finalized-gradient and completed-update boundaries, the harness records actual
parameter elements and logical tensor bytes for encoder, identity, token norm,
mean, variance, Q and K, plus each adapter layer. Frozen parameters, buffers and
all quant-state tensor references (including nested double-quantization state)
are inventoried without dequantization. Native gradients, CPU masters, CPU master
gradients and native optimizer state tensors are separately measured. Logical
sums count aliases/views. Unique storage bytes use underlying device/address/size
and deduplicate within each category; `all_observed_unique_storage` and
`frozen_with_quantization` deduplicate across their complete scopes. Category
unique totals can overlap and must not be added. Neither logical nor physical
storage inventories are allocator totals or peak VRAM; CUDA allocator and sampled
whole-device measurements remain separate evidence.

Before the first expensive construction, a durable manifest records the base
inventory and allocator quota. At subsequent boundaries an immutable JSON snapshot
caches phase, allocator measurements, current parameter/state inventory, last
telemetry sample and quota. The watchdog uses this CPU-native cache only: no CUDA
calls, tensor inspection or device synchronization. Hard failure writes only its
separate guard/timeout receipt, retaining completed manifest results and attaching
cached in-flight evidence. Normal exceptions retain their original type/message
and collect current parameter/state inventory plus independent best-effort live
CUDA allocated/reserved/peak/stats queries. Each diagnostic error is recorded
separately and cached evidence remains available if live queries fail. Cleanup
errors are recorded without replacing an existing primary exception. None of
these paths retries a failed configuration.

The third, explicitly authorized same-task correction covers loading only. The
existing watchdog publishes `loading-snapshot.json` atomically before entering
`Phi3Model.from_pretrained`, then at most every0.5 seconds while that call remains
blocked. This bounded sidecar is independent of loader completion and leaves the
committed manifest intact. It contains the loading phase and monotonic snapshot/
phase times, last accepted telemetry sample with its original receipt timestamp
and sequence, receipt age/freshness,11100MiB cap and last observed conservative
bound, plus allocator quota/application status and original measurement time.
The quota's age and sample sequence remain tied to its measurement even as newer
telemetry arrives. A new snapshot time never refreshes an old measurement. Missing
measurements and unknown stop reasons are explicitly `unknown`; sampled usage
never purports to establish the current unsampled device state.

The watchdog reads the existing ProcessTelemetry accepted CPU records and makes
no CUDA query. It captures the exact guard/timeout reason in a final sidecar and
terminal receipt when possible. An abrupt external kill can leave only the last
readable sidecar, whose stop reason correctly remains unknown. Diagnostic write
errors are isolated; the existing `os._exit` terminal path executes even if both
the snapshot and failure-receipt writes fail. The pre-loader committed quota and
sidecar survive such later failures. This adds no monitoring service or new GPU
workload and changes no lock,3-second freshness,11100MiB cap or retry policy.

Focused persistence tests use actual candidate `run()` with a mocked loader and
mocked device/telemetry I/O boundaries, the existing DeviceGuard checks, and a real
watchdog thread in subprocesses. They exercise real exit125 during load, SIGKILL,
periodic sample-sequence advancement, and failed diagnostic writes. CUDA boundary
mocks reject calls from the watchdog. Separate clock tests distinguish unknown,
fresh and stale measurements without rewriting receipt times. No14B load is used
for persistence tests; the previous26 checks and unchanged model PASS remain
applicable.
