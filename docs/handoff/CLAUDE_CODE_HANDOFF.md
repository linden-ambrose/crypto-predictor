> Historical intake snapshot (2026-10-25), superseded by [docs/STATUS.md](../STATUS.md).

# Claude Code overseer handoff

Snapshot: **2026-10-25T15:26:08.590277+00:00**. Repository root: **`/home/linde/Desktop/crypto-predictor`**.
Source branch: **main**, HEAD **`646722a4a810cba884d4169f720bb7e881c34189`**, one commit ahead of local origin/main (not fetched).
This is an evidence-based documentation snapshot, not a migration, new approval,
training authorization, or independent review. These handoff files and the
concise STATUS update are themselves uncommitted. No job was launched/stopped,
no model loaded, no weights rehashed, no provider contacted, and no tests rerun.

## 1. Read this first: discrepancies and current priorities

- Most recent implementation is **not committed**. HEAD alone cannot reproduce
  this workspace. Preserve dirty files, untracked files, ignored runs/data/weights,
  and every worktree. Do not clean/reset, mass-add, reclone over it, or delete the
  untracked nested `crypto-predictor/` directory. It is not the canonical root.
- The previous top of [`docs/STATUS.md`](../../docs/STATUS.md) said allocation GPU approval was pending.
  It is stale: [`runs/asset-set-allocation-v1/gpu.execution.json`](../../runs/asset-set-allocation-v1/gpu.execution.json) records exit0,
  2026-10-21T13:03:14.746306Z–13:07:40.101783Z. Do not submit it again.
- [`docs/MULTIASSET_JOB_STATUS.md`](../../docs/MULTIASSET_JOB_STATUS.md) says acquisition is running at242 requests.
  Actual terminal status says **complete**, all12 assets, **29,186/35,000**
  attempts (5,814 remaining). It finished2026-10-20T19:37:27.031719Z.
- Completion is NOT approval: allocation GPU producer is `implemented`, its QA
  task only `prepared`; no actual-results QA report exists. Multi-asset producer
  remains `invoked` despite completed stores; its QA JSON exists but no linked
  QA task is registered in the ledger. Neither completed dataset nor allocation
  GPU artifacts may be described as independently approved.
- No matching project Python/timeout workload was alive in the host inspection
  below. There is no running training/acquisition/probe to resume as a process.
- Current future research is not authorized by this handoff. First establish
  Claude compatibility and task scope; then reconcile the two unfinished artifact
  reviews. No new forecasting fit, dataset retrieval, probe or migration now.

Authority order: actual executable code + immutable run/source receipts + formal
signed task records + independent reports; prose status is only a navigation aid.
Read `AGENTS.md`, [`docs/WORKFLOW.md`](../../docs/WORKFLOW.md), and relevant portions of
[`docs/ARCHITECTURE.md`](../../docs/ARCHITECTURE.md). Architecture contains historical LTC-only/deferred-cross-
asset sections followed by implemented experimental asset-set additions; do not
read an old opening paragraph as the entire current implementation.

## 2. Processes, approvals and locks

Read-only supported host inspection at **2026-10-25T15:16:36.802116Z** enumerated
`/proc`, filtering Python/timeout entrypoints by repository path, repository cwd,
or `crypto_predictor.*` module. It returned **no project workloads**. Matching
processes would have been tied to executable, cwd, command entrypoint and kernel
start ticks; a bare PID is never sufficient. This scan did not signal anything.
The sandbox initially exposed only3 PIDs and could not attest host death; the
host check, not sandbox invisibility, supports the conclusion.

At15:11:21Z host `/proc/locks` had no matching kernel lock entry for:
- `.gpu.lock`, inode45111043;
- [`data/coinbase-expanded-5m-v1/acquisition-supervisor.lock`](../../data/coinbase-expanded-5m-v1/acquisition-supervisor.lock), inode47714443.
No lock was acquired or changed for inspection. This is a snapshot, not a lease.
Historical PIDs3326889 (acquisition),353778 (allocation launcher),353804 (probe),
354789 (telemetry) were absent. Receipts corroborate terminal completion.

| Workload | Saved identity/command authority | Status/progress/log evidence |
|---|---|---|
| Expanded acquisition | `crypto_predictor.multiasset_acquisition`; prior PID3326889 | [`runs/multiasset-expansion/resume/c7384102-8981-4f31-b775-568a5a97ae2f/status.json`](../../runs/multiasset-expansion/resume/c7384102-8981-4f31-b775-568a5a97ae2f/status.json) and `receipt.json`; per-asset logs in same directory; outer log [`runs/multiasset-expansion/resume-outer-20261020T105949Z-ec6fec65.log`](../../runs/multiasset-expansion/resume-outer-20261020T105949Z-ec6fec65.log) |
| Allocation GPU profile | exact argv in [`runs/asset-set-allocation-v1/gpu.execution.json`](../../runs/asset-set-allocation-v1/gpu.execution.json); launcher353778 | `gpu-launch.json`, `gpu-job.log`; [`.worktrees/systems/runs/asset-set-allocation-v1/actual-probe/manifest.json`](../../.worktrees/systems/runs/asset-set-allocation-v1/actual-probe/manifest.json), `progress.json`; exited0 |
| Offline manual LTC run | [`runs/ltc-fast-manual/20261019T135421.147705Z-58e04ebd1fb9/launch.json`](../../runs/ltc-fast-manual/20261019T135421.147705Z-58e04ebd1fb9/launch.json) exact argv | `training/progress.json`, `manifest.json`, `hard-cap.json`, `updates.json`, `selection.json`; terminal timeout, no live process |

The specific allocation host request was submitted, approved and **executed**,
not still pending/denied/expired/never-submitted. Relevant Codex systems thread
was inactive/notLoaded with its last turn completed in a read-only runtime check;
no active approval was reported for that checked thread. There is no global,
cross-client approval-inbox attestation here. Do not infer permission for Claude
from a saved Codex command prefix or historical UI click.

Safe restart policy: do not restart completed acquisition. A future genuinely
incomplete acquisition must reuse the same plan/cache/budget/source freeze and
supervisor lock, using the exact documented command in
[`docs/MULTIASSET_JOB_STATUS.md`](../../docs/MULTIASSET_JOB_STATUS.md) / [`docs/MULTIASSET_RESUME.md`](../../docs/MULTIASSET_RESUME.md) only after reconciling
actual state. Never duplicate a supervisor or reset the attempt ledger. Existing
one-shot GPU wrappers refuse prior receipts and are consumed, not generic resume
commands. Never delete their receipts to make them launch again. Any new GPU run
needs its own task, reviewed executable/outputs, valid host permission and budget.

## 3. Git and worktree ownership

Baseline before creating this handoff:260 status entries,11 modified tracked paths
and249 untracked entries (some entries summarize directories). There were no
staged changes. Full baseline inventory is in Appendix A. Ignored artifacts are
not in that inventory: `.worktrees/`, `runs/`, `data/`, `weights/`, environments,
locks and secrets are intentionally outside Git. This documentation snapshot is
not a backup of them. Current main is not a clean reproducible checkout.

Worktree HEADs below often predate main; integration has commonly copied exact
reviewed files rather than advancing those branches. Run worker commands in the
assigned worktree and use explicit reviewed root paths; do not assume every
worktree has the latest complete package. Past tests used ROOT package fallbacks.
Ownership is **per task/path**, not permanently per branch name. The latest
relevant systems scope is [`.worktrees/systems`](../../.worktrees/systems); independent QA is
[`.worktrees/router-qa`](../../.worktrees/router-qa); multi-asset output producer is [`.worktrees/router-systems`](../../.worktrees/router-systems);
checkpointed model was authored in [`.worktrees/learned-stats`](../../.worktrees/learned-stats). Ledger task
`task.worktree`, `task.owner`, components and snapshots are authoritative.

| Path relative to root | Branch | HEAD | Dirty/untracked entries |
|---|---|---|---:|
| `.` | `main` | `646722a4a810cba884d4169f720bb7e881c34189` | 260 |
| [`.worktrees/data`](../../.worktrees/data) | `milestone-data` | `ca9c3b72526fc9b8549c5bdcac9c1e591da17f8f` | 37 |
| [`.worktrees/learned-model`](../../.worktrees/learned-model) | `learned-model` | `ca87a7861f5d37240fe22914ef56835e7c0f1965` | 9 |
| [`.worktrees/learned-qa`](../../.worktrees/learned-qa) | `learned-qa` | `ca87a7861f5d37240fe22914ef56835e7c0f1965` | 10 |
| [`.worktrees/learned-stats`](../../.worktrees/learned-stats) | `learned-stats` | `ca87a7861f5d37240fe22914ef56835e7c0f1965` | 8 |
| [`.worktrees/learned-systems`](../../.worktrees/learned-systems) | `learned-systems` | `ca87a7861f5d37240fe22914ef56835e7c0f1965` | 8 |
| [`.worktrees/model`](../../.worktrees/model) | `milestone-model` | `ca9c3b72526fc9b8549c5bdcac9c1e591da17f8f` | 22 |
| [`.worktrees/pilot-baselines`](../../.worktrees/pilot-baselines) | `pilot-baselines` | `2ac45f619271c7ba4694cf37c70ddda0b7028f29` | 2 |
| [`.worktrees/pilot-data`](../../.worktrees/pilot-data) | `pilot-data` | `2ac45f619271c7ba4694cf37c70ddda0b7028f29` | 3 |
| [`.worktrees/pilot-gpu`](../../.worktrees/pilot-gpu) | `pilot-gpu` | `2ac45f619271c7ba4694cf37c70ddda0b7028f29` | 3 |
| [`.worktrees/pilot-qa`](../../.worktrees/pilot-qa) | `pilot-qa` | `2ac45f619271c7ba4694cf37c70ddda0b7028f29` | 11 |
| [`.worktrees/qa`](../../.worktrees/qa) | `milestone-qa` | `ca9c3b72526fc9b8549c5bdcac9c1e591da17f8f` | 7 |
| [`.worktrees/router-model`](../../.worktrees/router-model) | `router-model` | `646722a4a810cba884d4169f720bb7e881c34189` | 53 |
| [`.worktrees/router-qa`](../../.worktrees/router-qa) | `router-qa` | `646722a4a810cba884d4169f720bb7e881c34189` | 154 |
| [`.worktrees/router-statistics`](../../.worktrees/router-statistics) | `router-statistics` | `646722a4a810cba884d4169f720bb7e881c34189` | 37 |
| [`.worktrees/router-systems`](../../.worktrees/router-systems) | `router-systems` | `646722a4a810cba884d4169f720bb7e881c34189` | 42 |
| [`.worktrees/systems`](../../.worktrees/systems) | `milestone-systems` | `ca9c3b72526fc9b8549c5bdcac9c1e591da17f8f` | 77 |

No ownership reservations or signed task states were changed for this handoff.
Historical `invoked`/`prepared` reservations may be stale even when processes
finished. Reconcile through the supported lifecycle after client compatibility;
do not edit state JSON, signatures, attempts or ownership manually.

## 4. Data: what actually exists

Venue is **Coinbase Exchange USD spot**, five-minute OHLCV, granularity300,
maximum300 candles/request (existing pages typically240). API timestamps are
candle OPEN times. Origin T is an hourly candle CLOSE anchor, forecast available
at T+60s; the60s publication latency is an assumption, not measured history.
Sources are sorted/deduplicated/trimmed to UTC half-open request windows. Preserve
missing intervals, raw responses/content hashes and provenance; no filled prices,
no returns bridging gaps, no silently substituted venue/pair.

| Artifact | Scope and readiness |
|---|---|
| [`data/coinbase-pilot`](../../data/coinbase-pilot) | preserved BTC/ETH hourly pilot; historical results are not LTC evidence |
| [`data/coinbase-ltc`](../../data/coinbase-ltc) | original LTC hourly source/cache; see newer real-data reports rather than stale initial-DNS text in [`docs/LTC_DATA.md`](../../docs/LTC_DATA.md) |
| [`data/coinbase-ltc-5m`](../../data/coinbase-ltc-5m) | independently audited original LTC5m2023–2025 +precontext;332929 expected,332749 observed,180 missing; [`docs/QA_LTC_HIGHRES_DATA.md`](../../docs/QA_LTC_HIGHRES_DATA.md) |
| [`data/ltc-history-60d-v1`](../../data/ltc-history-60d-v1) | approved LTC feature store,26288 rows including H2 input-only rows with zero targets/false labels; 2023–2024 fit chronology. Do not evaluate its holdout inputs/labels |
| [`data/coinbase-expanded-5m-v1`](../../data/coinbase-expanded-5m-v1) | completed12-asset raw acquisition through2025-07-01 exclusive; authoritative `http-budget.json`29186/35000, **do not reset** |
| [`data/multiasset-history-60d-v1`](../../data/multiasset-history-60d-v1) | completed stores reported by supervisor; independent completed-data QA still outstanding |

Expanded identity registry/plan: [`runs/multiasset-expansion/acquisition-manifest-v2.json`](../../runs/multiasset-expansion/acquisition-manifest-v2.json),
`acquisition-approval-v2.json`, `reliability-source-freeze.json`; producer artifact
index [`.worktrees/router-systems/docs/MULTIASSET_ARTIFACT_INDEX.json`](../../.worktrees/router-systems/docs/MULTIASSET_ARTIFACT_INDEX.json).
Each source `PRODUCT/manifest.json` and store `PRODUCT/metadata.json` records data,
layout, preprocessing and payload hashes. The12 small store-metadata hashes match
the terminal receipt in this handoff check. Huge payload/raw-page hashes were NOT
recomputed and no independent dataset approval is implied. Metadata listing dates
can be unknown; a requested grid start is not verified listing/first-trade history.
Large absent histories for XRP/AVAX/ATOM must not be called continuous coverage.
The deliberately chosen universe is not survivorship-free.

Expanded counts below are **saved producer metadata**, not independently
reproduced QA. Missing counts include unavailable/prelisting intervals where
requested, not necessarily isolated outages. Source end is2025-07-01T00:00Z for
all. Eligible origin counts differ from valid horizon-cell counts; metadata has
exact horizon exclusions/maturation. Fit scales use rows with at least one valid
matured fit label, hence fewer scaler rows than eligible fit origins.

| Product | Requested source start UTC | Missing/expected5m slots | Fit origins | DEV | Calibration | Validation | Scaler fit rows |
|---|---|---:|---:|---:|---:|---:|---:|
| LTC-USD | 2018-11-01 23:55 | 471/700705 | 48158 | 2208 | 2207 | 4344 | 48155 |
| BTC-USD | 2018-11-01 23:55 | 333/700705 | 48172 | 2208 | 2207 | 4344 | 48169 |
| ETH-USD | 2018-11-01 23:55 | 267/700705 | 48176 | 2208 | 2207 | 4343 | 48173 |
| BCH-USD | 2018-11-01 23:55 | 3066/700705 | 47671 | 2206 | 2207 | 4343 | 47668 |
| XRP-USD | 2018-11-01 23:55 | 294616/700705 | 22286 | 2208 | 2206 | 4344 | 22280 |
| ADA-USD | 2021-03-18 00:00 | 347/451008 | 27357 | 2208 | 2206 | 4344 | 27354 |
| DOGE-USD | 2021-06-03 00:00 | 311/428832 | 25510 | 2208 | 2206 | 4344 | 25507 |
| LINK-USD | 2019-06-26 00:00 | 1302/632736 | 42429 | 2208 | 2207 | 4344 | 42426 |
| SOL-USD | 2021-06-17 00:00 | 316/424800 | 25175 | 2208 | 2206 | 4344 | 25172 |
| AVAX-USD | 2018-11-01 23:55 | 307801/700705 | 20776 | 2208 | 2207 | 4344 | 20773 |
| DOT-USD | 2021-06-16 00:00 | 464/425088 | 25192 | 2206 | 2206 | 4343 | 25189 |
| ATOM-USD | 2018-11-01 23:55 | 130070/700705 | 33994 | 2194 | 2204 | 4337 | 33991 |

Stores total 22,928,985,536 bytes; saved build wall sums
159.522s (sum of asset build phases, not full
acquisition runtime). Supervisor receipt:31057.463s wall,633.990s CPU,
2912944128bytes peak RSS. Budget started151 and ended29186; this invocation
charged29035, including retries. The old TLS failure/staging/log evidence remains.

### Chronology and exact labels

| Partition | Single-asset original | Expanded own-history dataset |
|---|---|---|
| Fit |2023-01-01 to2024-07-01 |2019-01-01 or later eligible history, to2024-07-01 |
| DEV |2024-07-01 to2024-10-01 |same |
| Calibration |2024-10-01 to2025-01-01 |same |
| Validation |2025-01-01 to2025-07-01 |same |
| Final holdout |2025-07-01 to2026-01-01 |not materialized/scored in expansion |

DEV is repeatedly inspected development evidence, NOT fresh test evidence.
Targets are exact log(close(T+h)/close(T)), h=3/24/168h, never future averages,
nearest endpoints or filled targets. Require exact endpoint/current closes and
label availability before each cutoff; respect code's strict maturation boundary,
including assumed latency. Context before fit starts is history only. No H2
fitting, calibration, tuning, model selection or scoring; no post-Dec2025 data use.

Historical hourly vs5m labels differ in raw Coinbase closes despite matching
endpoint times; local timestamp/construction audit found no defect but upstream
cross-granularity/retrieval-revision cause is unresolved. Differences >1e-6 occurred
in261/260/251 of4176 validation origins (3/24/168h), max~0.00158712 log return.
Use canonical5m targets and matched eligible cells; keep old forecasts/targets
unaltered. This is not an architecture-only controlled comparison.
Authority: [`docs/LTC_TARGET_ALIGNMENT.md`](../../docs/LTC_TARGET_ALIGNMENT.md), [`docs/QA_LTC_FULL_TARGETS.md`](../../docs/QA_LTC_FULL_TARGETS.md).

### Feature contract (implemented)

Source close interval boundaries below are forecast-relative, disjoint and
concatenated globally **oldest to newest E,D,C,B,A**:

| Block | Close times relative to T | Width | Buckets | Vector bucket positions |
|---|---|---|---:|---|
| E |(T-1440h,T-720h] |6h |120 |0:120 |
| D |(T-720h,T-168h] |3h |184 |120:304 |
| C |(T-168h,T-72h] |1h |96 |304:400 |
| B |(T-72h,T-24h] |15min |192 |400:592 |
| A |(T-24h,T] |5min |288 |592:880 |

Require full60-day cache grid and predecessor close atT-1440h (its source candle
opens5min earlier). Interior gaps remain masked. Every constituent5m close in the
window belongs to exactly one bucket. Hourly origins remain hourly, not12x more.
Feature order, aggregated from underlying5m observations:
0 first available5m log return;1 last;2 min;3 max;4 sum available returns;
5 sqrt(sum(return²));6 mean(log1p(base-asset5m volume));7 valid-return-count /
expected-count;8 cache-grid history hours capped at bucket duration (not age or
observed count);9 mean((high-low)/close). A return needs adjacent closes, no gap
bridging. Single5m return features intentionally coincide. No coarse-candle
replacement, calendar/boundary constants or cross-asset features.

Values and missingness each `[B,880,10]`; expanded per-asset memmaps preserve FP32
features and bool flags. Per bucket/feature **fit-only** means/population std,
missing excluded; near-zero std<=1e-8 becomes1. Missing standardized values become
0 with explicit flags; structural coverage/history remain available. Bucket-major
concatenation ten values then ten flags gives `[B,880,20]` →`[B,17600]`. Coverage
floor0.95 and exact eligibility exclusions remain explicit. Original LTC layout
hash `e62f4c9fe06977b8818bf40c8d43c688167979ac5246ed74f1226038e5276636`;
expanded hash `141387680de55164a4057ebc47bc8aae4be152a2a061bbfda5912af8aa7d5d04`
includes different dataset/identity metadata; do not interchange silently.
See `highres_contracts.py`, `highres_features.py`, `multiasset_contracts.py`,
`multiasset_store.py` under `crypto_predictor/`.

Expanded sampling implemented in `multiasset_store.balanced_epoch`: sort eligible
assets, select asset uniformly then eligible fit row uniformly **with replacement**;
PCG64 SeedSequence([seed,epoch]); draws=number_assets * max(asset_fit_rows), final
partial batch retained. This independent-row sampler is NOT synchronized attention
sets. Full populated-store deterministic sampling still needs dataset QA.

## 5. Models, objective, precision and execution

HistoryEncoder architecture (unchanged):
`u=GELU(Linear(17600,5120)(x))`;
`z=LN_final(u+Linear(1024,5120)(GELU(Linear(5120,1024)(LN_inner(u)))))`.
Distinct norms;100629504 FP32 parameters. Input weights normal std0.001;
residual-output std1e-5, zero biases, standard affine LayerNorm initialization.
Persist layout/masks/normalization/target scales in checkpoints.

**Single-asset causal**: `highres_model.HighResPhi4Model`; one history embedding
plus learned LTC identity, followed by a learned LTC query token, `[B,2,5120]`.
Native causal Phi-4 retains RoPE. Final query state feeds heads; query is a learned
readout, not market data and cannot restore information discarded by compression.
Preserve older three-summary-token and quantile configurations/artifacts too.

**Separate position-free set**: `asset_set_model.AssetSetPhi4Model`; input
`[B,N,17600]`, shared encoder across B*N rows, persistent venue/product identity
embedding `[12,5120]` +token-wise LayerNorm. No global query; per-asset token states
feed shared heads →`mu,rho [B,N,3]`. Registry maps stable product IDs, not slots;
unknown active IDs reject, -1 is unavailable padding. Registry follows permutation
and is saved in checkpoints; never reuse LTC identity for all coins.
Configured registry order is LTC,BTC,ETH,BCH,XRP,ADA,DOGE,LINK,SOL,AVAX,DOT,ATOM,
with explicit `coinbase_exchange:PRODUCT-USD` keys in the example configs. Actual
GPU feasibility used synthetic identities/data, not real cross-coin forecasts.
Input availability `[B,N]` excludes keys/values and supervised outputs; target
validity `[B,N,3]` is independent and must not hide label-missing context. Allmasked
sets are handled safely. Samples must share one timestamp; synchronized-set
contract exists, but real synchronized training/data adapter is not established
by the row-balanced store or these synthetic probes.

Pinned bare Phi3Model:40 layers,5120 hidden,40Q/10KV heads,head128. Fused QKV:
Q[0:5120],K[5120:6400],V[6400:7680]. Local per-layer path reuses actual projections,
MLP/norms with full SDPA `is_causal=False`, available-key mask, **no RoPE or asset
position embeddings/biases**. No global library mutation. All layers audited.
This changes pretrained computation; synthetic correctness is not forecast skill.
Variants: frozen rank0 or **Q/K-only rank8 LoRA**, alpha8/dropout0; A Kaiming,
B zero, no V/O adaptation. Rank8 adds5324800 trainables. For12 registry rows,
trainables total100731910 (rank0),106056710 (rank8); base quantized weights frozen.
Configuration examples [`configs/asset-set-position-free-frozen.json`](../../configs/asset-set-position-free-frozen.json),
[`configs/asset-set-position-free-qk-lora8.json`](../../configs/asset-set-position-free-qk-lora8.json).

Opt-in `asset_set_checkpointed.CheckpointedAssetSetPhi4Model` / `*-checkpointed.json`
uses nonreentrant per-layer activation checkpointing, preserve_rng_state=True,
stably bound layer/adapters. Original config unchanged. Saved execution metadata
is strict enabled/disabled; no implicit old-checkpoint migration.

**Accuracy-first mean/variance**, `mean_variance.py`, head branches have separate
parameters. `mu=mean_head(h)`, `rho=variance_head(h.detach())`,
`v=softplus(rho.float())+1e-4`, sigma=sqrt(v).
`point=.5*(target.float()-mu.float())²`;
`uncertainty=.5*(log(v)+error.detach()²/v)`; masked mean of
point+1.0*uncertainty on fixed training-only horizon-scaled targets.
Select invalid labels BEFORE unsafe arithmetic; empty batches explicit. Mean and
encoder gradients remain independent of predicted variance and flow through frozen
Phi-4; never no_grad/detach changing shared input/backbone output. Variance cannot
update shared features/mean/adapters. Separate clipping groups; float32 loss.
Sigma is predictive deviation, not a guaranteed interval half-width. Report MAE,
RMSE, Gaussian NLL separately from training surrogate, coverage/width/floor
saturation; unscale saved means/sigmas with target scales. Calibrate Q4 only.

Native GPU `.grad` accumulation, no second persistent GPU accumulator; normalize
by actual valid horizon cells across effective batch, including partial tails.
Transfer completed gradients once/update to unchanged CPU AdamW masters/moments;
copy updated weights back in-place, then clear at committed boundary. Encoder/
identity/adapter and mean LR3e-4; variance1e-4, no scheduler. Preset AdamW
betas(.9,.999), eps1e-8, decay1e-4, foreach=False. Preserve code-specific clipping
metadata; do not retrofit one benchmark's clipping assumptions into another run.

Only systems may execute GPU work, via [`scripts/gpu_job.py`](../../scripts/gpu_job.py) and shared ROOT
`.gpu.lock` across every worktree. Keep whole-device cap11100MiB, conservative
**total-minus-actual-free** usage (not just allocator or NVML used), allocator
budget guard, integrity preflight and dedicated telemetry subprocess. Telemetry
queries~0.1s, timeout2s, sequence/query-completion monotonic time, atomic publication;
max freshness3s. Stale/error/crash/deadline/OOM/nonfinite/cap failure stops safely;
no stale timestamp refresh, threshold weakening or automatic retries. Loading
failure diagnostics persist independently before loader completion. Preserve last
committed checkpoint; partial accumulation is not optimizer progress.

## 6. Backbone, environments and historical integrity

Selected official backbone **microsoft/phi-4**, pinned revision
`2db69c1c3e91a05d2c64a3185acfbaf36f744e25`. Actual official safetensors/config path
[`weights/phi4`](../../weights/phi4) (six shards); trusted local manifest [`weights/phi4/download-manifest.json`](../../weights/phi4/download-manifest.json).
Inference runtime is actually NF4 double quantization, BF16 compute,160 4-bit linear
modules, FP32 trainables/loss. Bare hidden states only, no vocabulary logits.
Ollama `phi4:14b` download is separate preserved inference provenance; not the
end-to-end training path. Do not substitute or download another backbone.

Historical shard1/6 corruption/inconsistent hash reads were investigated. Controlled
single-shard repairs and recorded canonical size/authoritative pinned LFS SHA256
checks passed independent [`docs/QA_PHI4_SHARD1_REPAIR.md`](../../docs/QA_PHI4_SHARD1_REPAIR.md); reports and quarantine
remain in [`weights/phi4/.quarantine`](../../weights/phi4/.quarantine), [`docs/PHI4_HASH_REPRO.md`](../../docs/PHI4_HASH_REPRO.md),
[`docs/PHI4_SHARD1_REPAIR_COMPLETE.md`](../../docs/PHI4_SHARD1_REPAIR_COMPLETE.md), [`docs/QA_PHI4_HASH_REPRO.md`](../../docs/QA_PHI4_HASH_REPRO.md) and repair run
records. Supplied SMART did not establish active storage failure, but unexplained
cross-read inconsistency is NOT explained by a later passing hash. Offline RAM
test was proposed, not performed/reported; user explicitly accepted residual risk
and proceeded. Preserve that uncertainty; no weights rehashed/repaired in this
handoff. Future GPU integrity preflight remains mandatory and failure must stop.

All environments local, Python3.12.3:
- `.venv`: torch2.6.0+cpu, pytest8.3.5; routing/data/tests.
- `.venv-gpu`: torch2.7.1+cu128; preserve working CUDA stack.
- `.venv-backbone`: transformers4.51.3,bitsandbytes0.50.2;
  `lib/python3.12/site-packages/shared_gpu_runtime.pth` points to the absolute
  `.venv-gpu/.../site-packages` path for PyTorch. Moving/deleting GPU env breaks it.
  GPU reports confirm2.7.1+cu128; no new environment/model imports were run here.
GPU RTX5070, last saved total12227MiB; this is prior runtime hardware evidence,
not a fresh readiness assertion. No driver/CUDA/global-package changes.

## 7. Checkpoints and results (latest verified paths, not chat assumptions)

Newest discovered `latest.pt` by filesystem mtime (bounded search of root/worker
run directories) is:
[`runs/ltc-fast-manual/20261019T135421.147705Z-58e04ebd1fb9/training/latest.pt`](../../runs/ltc-fast-manual/20261019T135421.147705Z-58e04ebd1fb9/training/latest.pt)
(1218369949bytes, mtime2026-10-19T19:45:59.937115Z). Its scalar progress records
**durable update352**, candidate353, within-epoch offset10240; the timeout manifest
says `incomplete_time_cap`. It is NOT a completed ten-epoch fit. Companion
`training/best.pt` (1214421789bytes) selected **update39**, DEV score0.4830563735264081.
Both exist. No tensor deserialization/full checkpoint integrity verification was
performed for this documentation pass; do not infer payload readiness from stat.

Historical complete one-pass production source:
[`.worktrees/systems/runs/ltc-highres-process-continuation/training/latest.pt`](../../.worktrees/systems/runs/ltc-highres-process-continuation/training/latest.pt)
(update52), sibling `best.pt` (selected39), both retained. Earlier selected26/
latest27 are historical, not current latest. Manual checkpoint state includes
encoder/heads, CPU AdamW moments/step counters, Python/NumPy/PyTorch/CUDA RNG,
epoch/sampler position, preprocessing/target scales, parent lineage and full DEV
selection history; restore requires ALL components and matching identity. Review
of resume implementation is not a fresh independent review of update352 payload.

One-pass seed7:13116 fit origins, microbatch1/effective256,52 updates; full DEV at
0/13/26/39/52; selection point loss only, initialized checkpoint eligible, earlier
ties win. Manual epoch0 uses default_rng(7), epoch e uses default_rng(7+e), no batch
crosses epoch boundary; final partial update uses actual valid-cell count.
Pending DEV must replay on resume. More work needs explicit additional epoch or
update bound and explicit positive time caps, not an implicit unlimited run.

[`docs/LTC_PROCESS_CONTINUATION_RESULTS.md`](../../docs/LTC_PROCESS_CONTINUATION_RESULTS.md) and
[`docs/QA_LTC_PROCESS_CONTINUATION_RESULTS.md`](../../docs/QA_LTC_PROCESS_CONTINUATION_RESULTS.md) are independently approved historical
full-pass/selected39 calibration+validation. On4176 matched H1 origins, highres
MAE/RMSE was0.01202089/0.01728978 (3h),0.03484493/0.04843410 (24h),
0.08117093/0.10331099 (168h). Zero-return:0.01161791/0.01695064,
0.03401729/0.04788773,0.07970129/0.10285592. Thus no point improvement over zero.
Q4-only calibration and H1 sigma/coverage/NLL are in that report; no new metrics
computed here. Different source resolution/encoder capacity and historical
hourly-label training prevent architecture-only attribution.

Manual run requested ten additional epochs but timed out after300 new updates,
ending352 (75820 origins; five complete extra epochs plus10240 origins of next).
All23 new DEV evaluations failed to improve39; latest DEV351~0.640681 versus
matched zero DEV~0.481048. Training error decreased while DEV rose; no demonstrated
benefit from continuing those settings. `finalize=false`: no new validation,
calibration or holdout score. [`docs/LTC_MANUAL_TEN_EPOCH_RESULTS.md`](../../docs/LTC_MANUAL_TEN_EPOCH_RESULTS.md) is scalar
analysis **not independently approved**; its attempted review exhausted admission
before investigation, evidence [`runs/ltc-highres/manual-run-analysis/`](../../runs/ltc-highres/manual-run-analysis/).
Timeout did not produce final full frozen-base integrity attestation; retain risk.

GPU-accumulation historical benchmark is independently reviewed:
1.288970→4.494432 origins/s,198.608259→56.959373s per256-example update (3.48684x),
including restore/checkpoint1.252061→4.031229 origins/s. One ordered pair, not cost
or repeatability proof. This is examples, not text tokens: single LTC example is
one hourly origin, encoded into one history token +one learned query token.
Authority [`docs/QA_LTC_GPU_ACCUMULATION_BENCHMARK.md`](../../docs/QA_LTC_GPU_ACCUMULATION_BENCHMARK.md).

| Synthetic asset-set experiment | Actual completed evidence | Approval/readiness |
|---|---|---|
| Original position-free | Both ranks N2; peak10372MiB,6 total updates incl resume | formally verified; [`docs/ASSET_SET_GPU_RESULTS.md`](../../docs/ASSET_SET_GPU_RESULTS.md), [`docs/QA_ASSET_SET_GPU_RESULTS.md`](../../docs/QA_ASSET_SET_GPU_RESULTS.md) |
| Checkpointed | Both ranks N2; peak10228MiB,110.963s postload | formally verified; [`docs/ASSET_SET_MEMORY_RESULTS.md`](../../docs/ASSET_SET_MEMORY_RESULTS.md), [`docs/QA_ASSET_SET_MEMORY_RESULTS.md`](../../docs/QA_ASSET_SET_MEMORY_RESULTS.md) |
| Allocation diagnostic | Both ranks N2; whole-session10401MiB, allocated8850.21/8890.86MiB,115.483s postload; wrapper265.355s | producer implemented, actual-results QA only prepared; report exists ONLY [`.worktrees/systems/docs/ASSET_SET_ALLOCATION_RESULTS.md`](../../.worktrees/systems/docs/ASSET_SET_ALLOCATION_RESULTS.md) |

Allocation evidence shows real350MiB BF16 bnb dequant matrices and343.75MiB FP32
incoming projection gradients reuse the same allocator region, with distinct
persistent gradient storage. No per-asset persistent duplicate/waste was proven.
History8192 entries wrapped; physical actions retain29/23 complete cycles versus
40 metadata dispatch calls each. Exact incoming free timing/global unique peak
attribution is unresolved. Generic CPU-metadata label is qualified; physical GPU
claims require separate allocator actions/addresses/sizes/stacks. Code PASS is
[`docs/QA_ASSET_SET_ALLOCATION_CODE.md`](../../docs/QA_ASSET_SET_ALLOCATION_CODE.md), not an approval of actual results.
Current diagnostic N4 projections+512 spare13577/13612MiB>11100; N4 **declined**,
not OOM-tested. N8/N12 untested. Do not assert12-asset feasibility.

Original admission in [`scripts/probe_asset_set.py:admit_next`](../../scripts/probe_asset_set.py):
`increment=max(256MiB, peak-baseline)`;
`projected=peak+increment*((nextN/currentN)^2-1)`; require projected+512MiB<=11100
and time reserve. Baseline is after model/CPUoptimizer construction BEFORE warmup/
native gradients. This deliberately extrapolates the whole increment, including
fixed shared costs; it is not a measured N4 allocation or proven arithmetic bug.
Do not inflate baseline, weaken margins or silently replace the formula. No
admission/model change was made by the diagnostic milestone.

## 8. Agent workflow and formal review

Six specialist IDs in `routing_contracts.py`, architecture roles:
`data` ingestion/features/availability; `baselines` simple models/statistics;
`model` encoders/backbone/heads/loss; `systems` runner/GPU/memory/telemetry/logging;
`qa` independent gradients/leakage/results review; `decision` portfolio/backtests
(deferred, no live orders). Overseer owns scope/interfaces/integration/status.
No seventh persistent specialist is implemented by the temporary research threads.
Repo [`.codex/config.toml`](../../.codex/config.toml) contains agents enabled/max concurrency4, but no custom
role-definition files; `.agents` has no discovered files. Checked user-level Codex
agent config/agents directory also had no persistent role entries/files. Named
`/root/...` actors are temporary Codex threads, not portable agent definitions.

Meaningful assignments need bounded objective, exact ownership/worktree/interfaces,
acceptance, dependencies/hazards, evidence and result format. Fresh context when
supported; retain useful dependent-correction context when justified. Reserve
output and QA-report ownership BEFORE work. Max4 admitted workers, independent
work only in parallel; dependencies sequential and GPU always exclusive. Avoid
extra bookkeeping agents/polling and unchanged-suite reruns. Completion notices,
short evidence-based handoffs and scoped revalidation are in [`docs/WORKFLOW.md`](../../docs/WORKFLOW.md).

QA is separate linked task and distinct actual actor, actual source/results
review not tests-only. Normal `prepare`→`invocation`→`finish`→linked `review`,
with requested/observed identity, exact producer source snapshot, report path/hash,
policy/map versions and task-scoped review-exception records. Relevant edits after
PASS invalidate that scope; unchanged exact artifacts reuse prior review through
supported mechanism. Default max2 attempts; preserve failures, never create a new
identity/reset ledger to evade exhaustion. [`docs/routing/TASK_ATTEMPT_EXTENSION.md`](../../docs/routing/TASK_ATTEMPT_EXTENSION.md)
describes a signed, once-only +1 requiring exact consent and failure binding.

Ledger snapshot:104 tasks; [`runs/task-router/state.json`](../../runs/task-router/state.json) signed envelope, mutable
state16MiB bounded reader/writer; `events.jsonl` append-only history; `ledger.key`
private integrity material, NEVER print/copy into prompts. Documentation parsed
recorded states without performing a fresh HMAC re-certification. Relevant approval
report hashes were matched against their worktree files for original model/probe,
checkpointed model/memory probe/memory results/allocation code/reliability code.
No records were changed. Historical failures remain, including:
- `ltc-highres-memory11100-training`: failed,2 failures, no automatic attempt left
  (stale telemetry then shard6 preflight). Repair did not reset its budget/attempts.
- `asset-set-probe-code-v1`: now verified after2 failures plus exact signed +1;
  preserve [`runs/asset-set-v1/profiler-third-cycle-consent.json`](../../runs/asset-set-v1/profiler-third-cycle-consent.json) and both failures.
  Its allowance is task-specific, not a reusable extension for new work.
- `ltc-highres-shard6-integrity` and QA failed; later shard1 repair verification
  and accepted residual risk do not rewrite those historical findings.
- `asset-set-allocation-gpu-v1`: implemented, no approval;
  `asset-set-allocation-gpu-v1-qa`: prepared, no invocation/report.
- `multiasset-artifacts-v1`: invoked; `multiasset-artifacts-v1-qa` task spec exists
  at [`runs/multiasset-expansion/artifacts-v1.qa.task.json`](../../runs/multiasset-expansion/artifacts-v1.qa.task.json) but is not in state.
Other legacy implemented-only preparations/test tasks remain; consult full ledger
boundedly rather than assuming every old task is approved or needs rerunning.

## 9. Routing: implemented path, not automatic orchestration

`task → live GLiDE / eligible cache / offline fallback → deterministic guards →
effective tier/model/effort → compact handoff → supported client invocation →
observed runtime identity → outcome → separately routed independent QA`.

Sources: [`crypto_predictor/task_router.py`](../../crypto_predictor/task_router.py) (overseer CLI/lifecycle),
`routing_contracts.py` (strict schema),`routing_policy.py` (risk/guards/model/QA),
`routing_provider.py` (hosted provider/decision parsing/accounting),
`runtime_capabilities.py` (client inventory),`diagnostic_operations.py` (audited
bounded operations); configs [`config/task_router.json`](../../config/task_router.json) and task-scoped
[`runs/ltc-highres/scoped-config.json`](../../runs/ltc-highres/scoped-config.json); [`docs/routing/USAGE.md`](../../docs/routing/USAGE.md),
`FASTINO_API.md`, `READ_ONLY_WORKFLOW.md`, `AGENT_CONSOLIDATION.md` under docs/routing.

Four decisions only:
- model: economical/standard/advanced;
- specialist: data/baselines/model/systems/qa/decision;
- execution: single/parallel/sequential;
- escalation: none/retry_new_evidence/upgrade_model/clarify/stop.
`none` allows normal execution only if guards pass; no permission or budget grant.
Retry requires failure/new evidence; upgrade follows stronger available capability
rules; clarify/stop block and must not be rewritten to none.
Sources are glide/cache/fallback:no_key/fallback:live_disabled/fallback:api_error,
plus explicit manual. Zero unauthorized live attempts is live_disabled, not API
error. Cached provenance retained; every source/manual route re-runs current guards.
Policy7/schema2, versioned normalized cache keys include failures/policy/map;
TTL86400s. Invalid/stale/tampered/incompatible entries miss or block; no secret
in cache. Permissions, validated operations, protected paths, ownership, dependency,
concurrency, GPU lock, hazard and retry enforcement stay local, not GLiDE's authority.

Hosted verified historical wire path: `POST https://api.fastino.ai/v1/systemone`,
request model `fastino/GLiDE`, response engine strict glide/glide_v2; request and
response IDs differ intentionally. Credential env name **FASTINO_API_KEY** only.
No raw key, headers, fragments, hashes or .env contents belong in model context.
Existing launcher `/home/linde/.local/bin/start-crypto-predictor` exists; it is
Codex-specific, not a Claude launcher. Preserve existing secret loading; establish
that Claude request subprocess inherits the intended exported environment with
boolean-only presence/whitespace/matching diagnostics. Do not assume a restart or
launcher name proves inheritance; do not execute/source uninspected launcher code
inside Claude or display its secrets. This handoff made no credential/API test.

Signed standing ordinary GLiDE consent: [`runs/task-router/glide-consent.json`](../../runs/task-router/glide-consent.json),
recorded2026-10-13T17:34:58.458328Z, authorized=true/revoked=false. User requested no
repeat per-task GLiDE consent questions. This is not unrelated purchase authority,
platform host permission, unlimited retries, or proof of cross-client integration.
Default helper prepare is offline unless explicitly authorized for live in its
existing mechanism. Root live default was not permanently enabled. Main config
provider_max_attempts2; recent fixed task helpers/scoped config max1, one exclusive
claim per decision. Do not rerun consumed `*_once.py` wrappers.

Global intended mapping: economical=gpt-6-luna/medium,standard=gpt-6.1-sol/medium,
advanced=gpt-6-astra/high. Scoped historical config maps logical advanced to
actual gpt-6.1-sol/medium under exact explicit STANDARD exceptions. This is not
advanced review. Static available=true does not prove current account access or
quota. Last actual relevant actors were gpt-6.1-sol/medium, Codex client0.163.0;
current account availability after these old snapshots is **not revalidated**.
Inventory uses client-version/freshness/source provenance/model-effort pairs and
signed task-local snapshots. Version-only artifacts are insufficient; no nested
`codex --version/help` invocations for routine inventory. Foreign/stale/incomplete
records cannot establish availability; quota exhaustion is distinct from support.

Developer capability selection is separate from consequence-based QA floors:
low economical allowed; medium at least standard; high at least standard and
advanced when ambiguity/complexity/consequence demands; critical advanced.
Structured validated diagnostic operation cannot execute arbitrary supplied code;
legacy ambiguous text remains conservative. GLiDE/manual labels cannot weaken risk.
If required reviewer unavailable, preserve blocker; do not silently downgrade or
repeatedly respawn. Existing exceptions bind exact tasks, producer hashes and
requested/observed reviewer identities, not all future high-risk work.

Live decisions and actual actor records are distinct: immutable `.route.json`
may have actual_model=null; `.identity.json` and signed invocation carry observed
identity from real Codex session metadata, not prompt assertions. No automatic
spawn interception exists. Python helper recommends/guards/admit/registers; actual
Codex collaboration consumes its handoff. Direct deviations must be recorded.

Provider decisions and accounting validate separately. Preserve raw reported input,
output,total; derived input+output labeled derived. Inconsistent totals yield
usage_valid=false/warning but may accompany valid source=glide decisions. Costs
stay unknown/unverified, not zero; hard spending gates remain fail-closed. Offline
replay is offline_replay, not a newly successful live request. Do not infer total
verified-task savings from shorter prompts or the training throughput benchmark.

## 10. Claude Code compatibility boundary — NO migration performed

Client-independent/reusable: numerical Python/data/model/feature/loss code,
immutable artifacts, provenance/layout contracts, substantive tests, GPU lock and
telemetry implementations, policy concepts, provider wire contract and historical
reports. These are usable for audit without pretending the client bindings work.

Codex-specific: [`.codex/config.toml`](../../.codex/config.toml), `/root/...` thread identities, collaboration
spawn/followup/wait APIs and `fork_turns` controls, concrete gpt-* names/efforts,
`runtime_observation` session JSONL parsing, host evidence capture/client matching,
model caches/task-local inventory sources, managed sandbox approval UI/command
prefixes, and trusted-host wrapper assumptions. `Router.prepare` admission is
NOT client-neutral merely because it is Python; it depends on these bindings.
`ApprovedHostRouter` wrappers are fixed, reviewed scopes, not permission escape
hatches or generic Claude launchers. Protected Git/config/worktree writes require
real client/platform permission, not a route recommendation.

Incoming overseer must verify actual Claude agent/context/concurrency/model and
permission/runtime evidence capabilities BEFORE proposing new bindings. Do not
guess Claude models, reasoning effort equivalents, availability or quota; do not
add another framework. Preserve abstract tiers, six roles, guards, independent QA,
GLiDE four-field contract, cache validity and permissions. Old signed records
attest historical Codex actors only; NEVER rewrite them to claim Claude authored/
reviewed work. New execution requires new correctly attributed evidence and, where
needed, a separately authorized minimal adapter. If no supported binding exists,
report that blocker; do not fabricate a runtime record or bypass admission.

Historical user standing provider consent and task-specific exceptions remain
valuable evidence, but their applicability to a different client, billing path,
reviewer identity and host approval must be established/reconfirmed. UI approvals,
Codex prefix rules and narrowly exhausted review exceptions do not transfer by
copying config. The current user authorized HANDOFF DOCUMENTATION ONLY. Do not
perform migration/paid calls/new review/training on the strength of this document.

## 11. Next actions, in dependency order

| Priority / owner/task | Objective and completion criterion | Inputs / blocker / authority |
|---|---|---|
|1 incoming overseer |Read-only reconcile dirty state/jobs and give user a concise understanding/discrepancy report; verify Claude permissions/routing/runtime support |This handoff, AGENTS/WORKFLOW, actual configs/ledger; compatibility/migration not authorized here; no guessed model binding |
|2 independent QA, `asset-set-allocation-gpu-v1-qa` |Consume/reapply guards to saved prepared route, inspect frozen actual profile/equivalence/cap/cleanup evidence, register exact report |[`runs/asset-set-allocation-v1/gpu-qa.task.json`](../../runs/asset-set-allocation-v1/gpu-qa.task.json), `gpu-qa.route.json`, producer worktree report and actual-probe; no missing GPU run, only review/client admission. Historical exact standard exception must be checked for new actor applicability |
|3 systems/data +independent QA, `multiasset-artifacts-v1` and planned QA |Reconcile completed artifact producer normally, bind actual index/stores, register separate QA and independently audit actual source/labels/scales/sampler; dataset-ready only after PASS |Terminal12asset receipt, artifacts-v1 task/QA specs, all manifests/stores; lifecycle+review blocking, not missing bulk data. No new fetch or ledger reset needed |
|4 systems/model proposal, no new execution task yet |Use reviewed allocation evidence to decide whether a justified admission model or allocation optimization exists; produce bounded reviewed proposal, not a silent smaller margin |Actual350/343.75MiB shared-region reuse; global peak uniquely attributable unknown/historywrapped. Current rule stays. New correction/profile authorization if outside prior consumed session |
|5 overseer/data/model/statistics future experiment |Only after dataset QA, real synchronized-set adapter/identity/preprocessing checks and explicit measured schedule, propose matched LTC-only vs pooled/joint/QK-LoRA evaluation |Preserve best39/latest352, no continued fitting simply because training error fell. No pooled/joint training or long budget approved by handoff |

No active long-running job currently needs restart. Historical manual resume
implementation can restore352 plus matching best39, not promote352; work bound and
new explicit time windows are necessary. No previous exhausted window revives.
Fresh start is distinct from resume; missing components fail closed; source
checkpoint never overwritten. `--finalize` is separate and manual-format replay
has a documented compatibility limitation ([`docs/TRAIN_LTC_FAST.md`](../../docs/TRAIN_LTC_FAST.md)); do not
repeatedly score validation or assume finalize-ready. No new training command is
recommended before scope/identity/integrity/permission checks and user decision.

Verified read-only navigation commands (from ROOT; not permissions to launch):
```bash
git status --short --branch
git rev-parse HEAD
git worktree list --porcelain
python3 scripts/train_ltc_fast.py --help
```
The help syntax was verified from argparse source, not invoked here. Exact consumed
allocation argv is in gpu.execution.json; exact acquisition restart argv is in
MULTIASSET_JOB_STATUS.md. Both are historical implementations, NOT instructions
to rerun completed jobs. Inspect launch/progress/receipts and process identity
before even planning a restart. Do not run dry-run planners casually: manual
resume dry-run hashes large checkpoint files, though it does not train.

## 12. Evidence map and validation scope

Read relevant sections only; do not load all histories into every worker.

| Area | Primary paths |
|---|---|
| Instructions/roles |`AGENTS.md`, [`docs/WORKFLOW.md`](../../docs/WORKFLOW.md), [`docs/ARCHITECTURE.md`](../../docs/ARCHITECTURE.md), [`.codex/config.toml`](../../.codex/config.toml) |
| Exact highres feature/source QA |[`docs/experiments/LTC_HISTORY_60D.md`](../../docs/experiments/LTC_HISTORY_60D.md), [`docs/QA_LTC_HIGHRES_DATA.md`](../../docs/QA_LTC_HIGHRES_DATA.md), [`docs/QA_LTC_HIGHRES_FEATURES.md`](../../docs/QA_LTC_HIGHRES_FEATURES.md), [`docs/QA_LTC_HIGHRES_MODEL.md`](../../docs/QA_LTC_HIGHRES_MODEL.md) |
| Loss QA |[`docs/experiments/LTC_MEAN_VARIANCE.md`](../../docs/experiments/LTC_MEAN_VARIANCE.md), [`docs/QA_LTC_MEAN_VARIANCE.md`](../../docs/QA_LTC_MEAN_VARIANCE.md), [`docs/LTC_MEAN_VARIANCE_GPU.md`](../../docs/LTC_MEAN_VARIANCE_GPU.md) |
| Pooled acquisition/store code |[`docs/experiments/MULTIASSET_DATASET.md`](../../docs/experiments/MULTIASSET_DATASET.md), [`docs/MULTIASSET_ACQUISITION.md`](../../docs/MULTIASSET_ACQUISITION.md), [`docs/MULTIASSET_STORE.md`](../../docs/MULTIASSET_STORE.md), [`docs/QA_MULTIASSET_RELIABILITY.md`](../../docs/QA_MULTIASSET_RELIABILITY.md), [`docs/MULTIASSET_ARTIFACT_LIFECYCLE.md`](../../docs/MULTIASSET_ARTIFACT_LIFECYCLE.md) |
| Attention/identity model |[`docs/experiments/ASSET_SET_POSITION_FREE.md`](../../docs/experiments/ASSET_SET_POSITION_FREE.md), [`docs/ASSET_SET_SYNCHRONIZED_CONTRACT.md`](../../docs/ASSET_SET_SYNCHRONIZED_CONTRACT.md), [`docs/QA_ASSET_SET_CODE.md`](../../docs/QA_ASSET_SET_CODE.md), [`docs/QA_ASSET_SET_CHECKPOINTED.md`](../../docs/QA_ASSET_SET_CHECKPOINTED.md) |
| Actual latest profile |[`.worktrees/systems/docs/ASSET_SET_ALLOCATION_RESULTS.md`](../../.worktrees/systems/docs/ASSET_SET_ALLOCATION_RESULTS.md), [`.worktrees/systems/runs/asset-set-allocation-v1/actual-probe/manifest.json`](../../.worktrees/systems/runs/asset-set-allocation-v1/actual-probe/manifest.json), its allocator-rank0/rank8 snapshots, [`runs/asset-set-allocation-v1/gpu.execution.json`](../../runs/asset-set-allocation-v1/gpu.execution.json) |
| Prior memory evidence |[`docs/ASSET_SET_GPU_RESULTS.md`](../../docs/ASSET_SET_GPU_RESULTS.md), [`docs/QA_ASSET_SET_GPU_RESULTS.md`](../../docs/QA_ASSET_SET_GPU_RESULTS.md), [`docs/ASSET_SET_MEMORY_RESULTS.md`](../../docs/ASSET_SET_MEMORY_RESULTS.md), [`docs/QA_ASSET_SET_MEMORY_RESULTS.md`](../../docs/QA_ASSET_SET_MEMORY_RESULTS.md) |
| GPU accumulation/monitoring |[`docs/QA_LTC_GPU_ACCUMULATION_BENCHMARK.md`](../../docs/QA_LTC_GPU_ACCUMULATION_BENCHMARK.md), [`docs/QA_LTC_GPU_TELEMETRY_RESULTS.md`](../../docs/QA_LTC_GPU_TELEMETRY_RESULTS.md), [`docs/QA_LTC_PROCESS_CONTINUATION_RESULTS.md`](../../docs/QA_LTC_PROCESS_CONTINUATION_RESULTS.md), [`crypto_predictor/highres_memory.py`](../../crypto_predictor/highres_memory.py), [`crypto_predictor/highres_telemetry.py`](../../crypto_predictor/highres_telemetry.py) |
| Offline run/resume |[`docs/TRAIN_LTC_FAST.md`](../../docs/TRAIN_LTC_FAST.md), [`docs/QA_TRAIN_LTC_FAST_RESUME.md`](../../docs/QA_TRAIN_LTC_FAST_RESUME.md), [`docs/QA_TRAIN_LTC_FAST_DURATION.md`](../../docs/QA_TRAIN_LTC_FAST_DURATION.md), [`docs/LTC_MANUAL_TEN_EPOCH_RESULTS.md`](../../docs/LTC_MANUAL_TEN_EPOCH_RESULTS.md), [`scripts/train_ltc_fast.py`](../../scripts/train_ltc_fast.py), [`crypto_predictor/highres_manual_resume.py`](../../crypto_predictor/highres_manual_resume.py) |
| Integrity |[`docs/QA_PHI4_SHARD1_REPAIR.md`](../../docs/QA_PHI4_SHARD1_REPAIR.md), [`docs/QA_PHI4_HASH_REPRO.md`](../../docs/QA_PHI4_HASH_REPRO.md), [`docs/RAM_TEST_PREPARATION.md`](../../docs/RAM_TEST_PREPARATION.md), [`weights/phi4/download-manifest.json`](../../weights/phi4/download-manifest.json) |
| Routing/control plane |[`docs/routing/USAGE.md`](../../docs/routing/USAGE.md), [`docs/routing/FASTINO_API.md`](../../docs/routing/FASTINO_API.md), [`docs/routing/READ_ONLY_WORKFLOW.md`](../../docs/routing/READ_ONLY_WORKFLOW.md), [`docs/routing/TASK_ATTEMPT_EXTENSION.md`](../../docs/routing/TASK_ATTEMPT_EXTENSION.md), [`docs/QA_ROUTER_LEDGER_SIZE.md`](../../docs/QA_ROUTER_LEDGER_SIZE.md), [`runs/task-router/state.json`](../../runs/task-router/state.json), [`runs/task-router/events.jsonl`](../../runs/task-router/events.jsonl) |

Explicit missing/not-yet-produced paths: `docs/ASSET_SET_ALLOCATION_RESULTS.md`
(main has not integrated the systems report), `docs/QA_ASSET_SET_ALLOCATION_RESULTS.md`
and its router-qa counterpart (review not done). Planned
`docs/QA_MULTIASSET_ARTIFACTS.md` report/registered QA task is not established by the
presence of its JSON specification. Old `/tmp` OpenAPI snapshot references may be
ephemeral; prefer saved run fixtures and approved adapter/report sources, never
fabricate an absent snapshot. Current file-existence validation is below.

This documentation pass checked small JSON/source/report paths, current Git state,
small metadata hashes, live host process/lock identity, selected report hashes and
ledger statuses. No fresh model/data regression, payload/weight checksum sweep,
checkpoint-deserialization QA, provider request or independent handoff review was
performed. These omissions are deliberate scope boundaries, not PASS evidence.

### Appendix A — complete baseline short-status inventory

Captured before these handoff files; `?? directory/` may summarize multiple files.
Ignored data/runs/environments/worktrees are separately described, not listed here.
```text
 M AGENTS.md
 M README.md
 M config/task_router.json
 M crypto_predictor/coinbase.py
 M crypto_predictor/learned_model.py
 M crypto_predictor/phi4_model.py
 M crypto_predictor/real_features.py
 M crypto_predictor/routing_contracts.py
 M docs/ARCHITECTURE.md
 M docs/STATUS.md
 M docs/routing/INTERFACES.md
?? config/routing_benchmark_tasks.json
?? configs/
?? crypto-predictor/
?? crypto_predictor/asset_set_allocation.py
?? crypto_predictor/asset_set_attention.py
?? crypto_predictor/asset_set_checkpoint.py
?? crypto_predictor/asset_set_checkpointed.py
?? crypto_predictor/asset_set_model.py
?? crypto_predictor/asset_set_optim.py
?? crypto_predictor/coinbase_highres.py
?? crypto_predictor/diagnostic_operations.py
?? crypto_predictor/highres_continuation.py
?? crypto_predictor/highres_contracts.py
?? crypto_predictor/highres_features.py
?? crypto_predictor/highres_full.py
?? crypto_predictor/highres_manual_resume.py
?? crypto_predictor/highres_memory.py
?? crypto_predictor/highres_model.py
?? crypto_predictor/highres_process_continuation.py
?? crypto_predictor/highres_telemetry.py
?? crypto_predictor/ltc_mean_variance.py
?? crypto_predictor/ltc_pilot.py
?? crypto_predictor/ltc_target_comparison.py
?? crypto_predictor/mean_variance.py
?? crypto_predictor/multiasset_acquisition.py
?? crypto_predictor/multiasset_contracts.py
?? crypto_predictor/multiasset_ingestion.py
?? crypto_predictor/multiasset_store.py
?? crypto_predictor/phi4_bounded.py
?? crypto_predictor/phi4_schedule.py
?? crypto_predictor/routing_benchmark.py
?? crypto_predictor/routing_policy.py
?? crypto_predictor/routing_provider.py
?? crypto_predictor/runtime_capabilities.py
?? crypto_predictor/task_router.py
?? docs/ASSET_SET_ALLOCATION_DESIGN.md
?? docs/ASSET_SET_EXPERIMENT_PLAN.md
?? docs/ASSET_SET_GPU_PROBE.md
?? docs/ASSET_SET_GPU_RESULTS.md
?? docs/ASSET_SET_MEMORY_DESIGN.md
?? docs/ASSET_SET_MEMORY_RESULTS.md
?? docs/ASSET_SET_REPRODUCE.md
?? docs/ASSET_SET_SYNCHRONIZED_CONTRACT.md
?? docs/LTC_CONSTANT_ADAMW_RESULTS.md
?? docs/LTC_DATA.md
?? docs/LTC_FIRST_REAL_RESULTS.md
?? docs/LTC_GPU_ACCUMULATION.md
?? docs/LTC_GPU_ACCUMULATION_BENCHMARK.md
?? docs/LTC_GPU_CONTINUATION_RESULTS.md
?? docs/LTC_GPU_CURRENT.md
?? docs/LTC_GPU_TELEMETRY.md
?? docs/LTC_GPU_TELEMETRY_VERIFICATION.md
?? docs/LTC_HIGHRES_FULL_RESULTS.md
?? docs/LTC_HIGHRES_GPU_REAL.md
?? docs/LTC_HIGHRES_GPU_SYNTHETIC.md
?? docs/LTC_HIGHRES_MEMORY11100_ATTEMPT1.md
?? docs/LTC_HIGHRES_MEMORY11100_RESULTS.md
?? docs/LTC_HIGHRES_REPRODUCE.md
?? docs/LTC_HIGHRES_RESULTS.md
?? docs/LTC_MANUAL_TEN_EPOCH_RESULTS.md
?? docs/LTC_MEAN_VARIANCE.md
?? docs/LTC_MEAN_VARIANCE_GPU.md
?? docs/LTC_NETWORK.md
?? docs/LTC_PHI4_BOUNDED_REPRODUCE.md
?? docs/LTC_PHI4_BOUNDED_RESULTS.md
?? docs/LTC_PHI4_BOUNDED_STOP.md
?? docs/LTC_PROCESS_CONTINUATION_RESULTS.md
?? docs/LTC_RESUME_DATA.md
?? docs/LTC_TARGET_ALIGNMENT.md
?? docs/MULTIASSET_ACQUISITION.md
?? docs/MULTIASSET_ARTIFACT_LIFECYCLE.md
?? docs/MULTIASSET_DATASET.md
?? docs/MULTIASSET_JOB_STATUS.md
?? docs/MULTIASSET_RESUME.md
?? docs/MULTIASSET_STORE.md
?? docs/PHI4_HASH_REPRO.md
?? docs/PHI4_SHARD1_HEALTH_REPAIR.md
?? docs/PHI4_SHARD1_REPAIR_COMPLETE.md
?? docs/PHI4_SHARD6_INTEGRITY.md
?? docs/PHI4_THROUGHPUT.md
?? docs/archive/PHI4_TIMEOUT_DIAGNOSIS.md
?? docs/PHI4_TOKEN_SPEC.md
?? docs/QA_ASSET_SET_ALLOCATION_CODE.md
?? docs/QA_ASSET_SET_CHECKPOINTED.md
?? docs/QA_ASSET_SET_CODE.md
?? docs/QA_ASSET_SET_GPU_RESULTS.md
?? docs/QA_ASSET_SET_MEMORY_PROBE.md
?? docs/QA_ASSET_SET_MEMORY_RESULTS.md
?? docs/QA_ASSET_SET_PROBE_CODE.md
?? docs/QA_LTC.md
?? docs/QA_LTC_APPROVAL_CONFIG.md
?? docs/QA_LTC_CONSTANT_ADAMW_CODE.md
?? docs/QA_LTC_CONSTANT_ADAMW_RESULTS.md
?? docs/QA_LTC_EXISTING_EVIDENCE.md
?? docs/QA_LTC_FIRST_REAL.md
?? docs/QA_LTC_FULL_RUNNER.md
?? docs/QA_LTC_FULL_RUNNER_INITIAL.md
?? docs/QA_LTC_FULL_TARGETS.md
?? docs/archive/QA_LTC_FULL_TARGETS_INITIAL.md
?? docs/QA_LTC_GPU_ACCUMULATION.md
?? docs/QA_LTC_GPU_ACCUMULATION_BENCHMARK.md
?? docs/QA_LTC_GPU_CONTINUATION_CODE.md
?? docs/QA_LTC_GPU_CONTINUATION_RESULTS.md
?? docs/QA_LTC_GPU_TELEMETRY_CODE.md
?? docs/QA_LTC_GPU_TELEMETRY_RESULTS.md
?? docs/QA_LTC_HIGHRES_DATA.md
?? docs/QA_LTC_HIGHRES_FEATURES.md
?? docs/archive/QA_LTC_HIGHRES_FEATURES_INITIAL.md
?? docs/QA_LTC_HIGHRES_GPU.md
?? docs/QA_LTC_HIGHRES_HOST_GUARD.md
?? docs/QA_LTC_HIGHRES_MODEL.md
?? docs/QA_LTC_HIGHRES_SYSTEMS.md
?? docs/archive/QA_LTC_HIGHRES_SYSTEMS_INITIAL.md
?? docs/QA_LTC_MEAN_VARIANCE.md
?? docs/QA_LTC_MEMORY11100.md
?? docs/QA_LTC_MEMORY11100_INITIAL.md
?? docs/QA_LTC_MEMORY11100_TELEMETRY.md
?? docs/QA_LTC_PHI4_BOUNDED_RESULTS.md
?? docs/QA_LTC_PROCESS_CONTINUATION_CODE.md
?? docs/QA_LTC_PROCESS_CONTINUATION_RESULTS.md
?? docs/QA_MULTIASSET_ACQUISITION.md
?? docs/QA_MULTIASSET_RELIABILITY.md
?? docs/QA_MULTIASSET_STORE.md
?? docs/QA_PHI4_BOUNDED_CODE.md
?? docs/QA_PHI4_HASH_REPRO.md
?? docs/QA_PHI4_SCHEDULE.md
?? docs/QA_PHI4_SHARD1_HEALTH_REPAIR.md
?? docs/QA_PHI4_SHARD1_REPAIR.md
?? docs/QA_PHI4_SHARD6_INTEGRITY.md
?? docs/QA_PHI4_THROUGHPUT.md
?? docs/QA_ROUTER_LEDGER_SIZE.md
?? docs/QA_TASK_ATTEMPT_EXTENSION.md
?? docs/QA_TOKEN_EFFICIENCY.md
?? docs/QA_TRAIN_LTC_FAST.md
?? docs/QA_TRAIN_LTC_FAST_DURATION.md
?? docs/QA_TRAIN_LTC_FAST_GPU.md
?? docs/QA_TRAIN_LTC_FAST_RESUME.md
?? docs/RAM_TEST_PREPARATION.md
?? docs/TOKEN_AUDIT.md
?? docs/TRAIN_LTC_FAST.md
?? docs/WORKFLOW.md
?? docs/experiments/ASSET_SET_POSITION_FREE.md
?? docs/experiments/LTC_CONSTANT_ADAMW.md
?? docs/archive/LTC_CONSTANT_ADAMW_CONTINUATION_PROPOSAL.md
?? docs/archive/LTC_GPU_ACCUMULATION_CONTINUATION_PROPOSAL.md
?? docs/experiments/LTC_GPU_CONTINUATION.md
?? docs/experiments/LTC_HISTORY_60D.md
?? docs/experiments/LTC_HISTORY_60D_FULL.md
?? docs/experiments/LTC_HISTORY_60D_MEMORY11100.md
?? docs/experiments/LTC_HISTORY_60D_NEXT_RUN.md
?? docs/experiments/LTC_HISTORY_60D_TELEMETRY_RETRY.md
?? docs/experiments/LTC_MEAN_VARIANCE.md
?? docs/experiments/LTC_ONLY.md
?? docs/experiments/LTC_PHI4_BOUNDED.md
?? docs/experiments/LTC_PROCESS_CONTINUATION.md
?? docs/experiments/MULTIASSET_DATASET.md
?? docs/experiments/PHI4_NEXT_RUN.md
?? docs/experiments/PHI4_SCHEDULE.md
?? docs/routing/AGENT_CONSOLIDATION.md
?? docs/routing/BENCHMARK.md
?? docs/routing/CODEX_CAPABILITIES.md
?? docs/routing/EXECUTION_MILESTONE.md
?? docs/routing/FASTINO_API.md
?? docs/routing/GLIDE_DELEGATION_CHECK.md
?? docs/routing/LEDGER_SIZE.md
?? docs/routing/LIVE_BRIEF_CHECK.md
?? docs/routing/LIVE_SOURCE_CHECK.md
?? docs/routing/QA.md
?? docs/routing/QA_AGENT_CONSOLIDATION.md
?? docs/routing/QA_GLIDE_ACCOUNTING.md
?? docs/routing/QA_GLIDE_DELEGATION.md
?? docs/routing/QA_GLIDE_DELEGATION_FINAL.md
?? docs/routing/QA_GLIDE_ESCALATION.md
?? docs/routing/QA_GLIDE_LIVE_NONE.md
?? docs/routing/QA_GLIDE_SCHEMA.md
?? docs/routing/QA_INVENTORY_INTEGRATION.md
?? docs/routing/QA_LIVE_ROUTING_VERIFICATION.md
?? docs/routing/QA_PROVIDER_COMPATIBILITY.md
?? docs/routing/QA_RISK_ACTIONS.md
?? docs/routing/QA_ROUTING_COMPLETION.md
?? docs/routing/QA_ROUTING_TEST_FIXTURE.md
?? docs/routing/QA_RUNTIME_METADATA.md
?? docs/routing/QA_STRUCTURED_DNS.md
?? docs/routing/QA_WORKFLOW_HANDOFF.md
?? docs/routing/READ_ONLY_WORKFLOW.md
?? docs/routing/RISK_ACTIONS.md
?? docs/routing/STRUCTURED_OPERATIONS.md
?? docs/routing/TASK_ATTEMPT_EXTENSION.md
?? docs/routing/USAGE.md
?? scripts/benchmark_highres_accumulation.py
?? scripts/capture_codex_capabilities.py
?? scripts/highres_host_guard.py
?? scripts/highres_probe.py
?? scripts/probe_asset_set.py
?? scripts/probe_asset_set_allocation.py
?? scripts/probe_asset_set_memory.py
?? scripts/routing_mock_benchmark.py
?? scripts/train_ltc_fast.py
?? scripts/verify_highres_telemetry.py
?? tests/fixtures/
?? tests/qa_ltc_full_predictions.py
?? tests/test_asset_set_allocation.py
?? tests/test_asset_set_checkpoint.py
?? tests/test_asset_set_checkpointed.py
?? tests/test_asset_set_memory_probe.py
?? tests/test_asset_set_model.py
?? tests/test_asset_set_probe.py
?? tests/test_coinbase_highres.py
?? tests/test_highres_constant_adamw.py
?? tests/test_highres_continuation.py
?? tests/test_highres_features.py
?? tests/test_highres_full.py
?? tests/test_highres_gpu_accumulation.py
?? tests/test_highres_host_guard.py
?? tests/test_highres_manual_resume.py
?? tests/test_highres_memory.py
?? tests/test_highres_model.py
?? tests/test_highres_probe.py
?? tests/test_highres_process_continuation.py
?? tests/test_highres_telemetry.py
?? tests/test_inventory_integration.py
?? tests/test_ltc_approval_config.py
?? tests/test_ltc_data.py
?? tests/test_ltc_mean_variance.py
?? tests/test_ltc_pilot.py
?? tests/test_ltc_qa.py
?? tests/test_ltc_target_comparison.py
?? tests/test_mean_variance.py
?? tests/test_multiasset_acquisition.py
?? tests/test_multiasset_ingestion.py
?? tests/test_multiasset_store.py
?? tests/test_phi4_bounded.py
?? tests/test_phi4_natural_context.py
?? tests/test_phi4_schedule.py
?? tests/test_router_ledger_size.py
?? tests/test_routing_benchmark.py
?? tests/test_routing_contracts.py
?? tests/test_routing_escalation.py
?? tests/test_routing_inventory_snapshot.py
?? tests/test_routing_policy.py
?? tests/test_routing_provider.py
?? tests/test_runtime_capabilities.py
?? tests/test_structured_dns.py
?? tests/test_structured_dns_qa.py
?? tests/test_task_attempt_extension.py
?? tests/test_task_brief.py
?? tests/test_task_router.py
?? tests/test_train_ltc_fast.py
?? tests/verify_routing_benchmark.py
```

Validation: 105 literal repository path/function references checked for
existence; intentional missing result/QA paths are enumerated above. Relative
links target local files, including ignored evidence unavailable from Git alone.
