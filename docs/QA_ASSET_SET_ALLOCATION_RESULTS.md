# Independent QA: actual asset-set allocation diagnostic results

Verdict: **PASS (scoped)** for producer `asset-set-allocation-gpu-v1`, frozen report
`.worktrees/systems/docs/ASSET_SET_ALLOCATION_RESULTS.md` SHA256
`6366ae15b31716c20e1e654147c60ae1f2a334d0e52e936623242fa77a5740f9` (matches the handoff
`review_scope.frozen_snapshot`). Review date 2026-10-25. No blocking findings. This PASS covers
the synthetic B1/N2 systems evidence, the measured memory and admission outcome, and allocator
attribution as the report qualifies it. It does **not** approve forecasting value, N4/N8/N12
feasibility, twelve-asset feasibility, a unique global-peak attribution, or any admission/model change.

## Assignment and reviewer identity

- QA task `asset-set-allocation-gpu-v1-qa`, role qa, independent of producer operator
  `/root/asset_set_probe_code_v1_d56e94ea` (requested and observed gpt-6.1-sol/medium per
  `runs/asset-set-allocation-v1/gpu.identity.json`).
- Effective router handoff: `ROOT/runs/claude-adapter/alloc-qa-rebind.handoff.txt`, with route summary
  model `claude-opus-5-5`, reasoning `high`, effective tier `advanced`.
- Reviewer: Claude Code subagent. The requested model/effort was opus/high. The session runtime reports
  model `claude-opus-5-5`. The reasoning-effort setting was not independently observable from inside the
  session, so it is recorded as requested only.
- **STANDARD exception:** this review ran at the advanced floor (requested opus/high). The historical
  user-scoped STANDARD developer/reviewer exception, which the producer and the earlier code QA used, was
  **not used** for this review. The producer's own use of that exception is reported as fact here, not
  re-adjudicated.
- Sole written output: this file. Scratch scripts and logs are under
  `ROOT/runs/asset-set-allocation-v1/qa-claude/`. No GPU use, probe/wrapper rerun, network,
  credential read, `runs/task-router` access, git mutation or training/data write.

ROOT = `/home/linde/Desktop/crypto-predictor`; systems = `ROOT/.worktrees/systems`.

## Evidence reviewed (exact hashes)

All 23 artifacts in the producer's immutable-evidence table were re-hashed. Byte sizes and SHA256 match
in every case (log `qa-claude/hash-verify.log`). Key items:

| Artifact | Bytes | SHA256 |
|---|---:|---|
| systems/runs/asset-set-allocation-v1/actual-probe/manifest.json | 8578751 | 3bf7ab8931ce749f54a5aa5222772d0da159af227223cb363113dc980cadd818 |
| systems/runs/asset-set-allocation-v1/actual-probe/progress.json | 107 | cf56b2cab8daa88666a00be48f053a782605dbb41a04a64c096247e622b05cea |
| systems/runs/asset-set-allocation-v1/actual-probe/loading-snapshot.json | 1391 | f6880b676746d6e34ec0155d0174465ed3bc9837947a71723c43af11af3a8a35 |
| systems/.../allocator-rank0/0-second-incoming.json | 220738 | 4b71cf0485e42a7e731ff380af145b9d0ad3321f2759933a862f4296fe249723 |
| systems/.../allocator-rank8/0-second-incoming.json | 175483 | 604a5560666b94319fa027526f783b4b0dd349dbde84cdfd13a811a37e5a1f35 |
| (10 further allocator snapshots, rank0/rank8 1..5) | as claimed | all match producer table lines 91-101 |
| systems/.../actual-probe/rank0.pt | 1208825681 | 239af7a81a60d2719c5dd374bcc7bbd974191042177fa3a963152e12881c1f6c |
| systems/.../actual-probe/rank8.pt | 1272920691 | d62542fe73c44043c530adf1de636a3f21409208bad3648751da4333bcc96db4 |
| systems/runs/asset-set-allocation-v1/cleanup-receipt.json | 340 | f4f8ff39a13615adb2689f4fb81654ee90bdbff5f12b5d7a5ee97c71fc3077a2 |
| systems/runs/asset-set-allocation-v1/checkpoint-inspection.json | 689 | 122bfd95ea468188f8bb0ada562ef7fdd1ece36a4f9097bb5a786a26d17f42e2 |
| ROOT/runs/asset-set-allocation-v1/gpu.execution.json | 1167 | b078f706ff96dd2d18acf8d6dab46223d27b02f0cdb257348130d287ee7cc96c |
| ROOT/runs/asset-set-allocation-v1/gpu.route.json | 4511 | 9b05c2bcb1371652ef07dc3fb67cf17be15eb590785e8251cb44838cec0642bf |
| ROOT/runs/asset-set-allocation-v1/gpu.identity.json | 580 | d1dd1d3ce974be1cc899a8fe9bc0f71c46ceefdf10ffb43ac1c1a91250280dfd |
| ROOT/runs/asset-set-allocation-v1/gpu-job.log | 728 | 5a1d0d13710208497b8595ce8e85c04f318c237f3f8410800a27bb0b6c5b2a37 |
| ROOT/runs/asset-set-allocation-v1/approved_probe_once.py (wrapper) | - | b8a96d4b2c5835ad74f5b3a1fa91a3a0215271e9694aa96418ffbd2cc2a780a8 (matches report line 9 and code QA) |
| reference systems/runs/asset-set-memory-v1/actual-probe/manifest.json | - | 4400614951072b6982f2dd272e26ba62ba0092d4e0abdf19cf2e6630694c791a (matches manifest `original_comparison.sha256`) |
| ROOT/docs/QA_ASSET_SET_ALLOCATION_CODE.md | - | a3137dec35f635606b6d204ac5ba0add514dd83d1c618c330ea44b867faf0912 |
| ROOT/docs/QA_ASSET_SET_MEMORY_RESULTS.md | - | 2074ac838acb1d77175e79dc9390b2657217c02d820afd8f5111531e33c9f042 |
| .venv-backbone bitsandbytes/autograd/_functions.py | - | 77ca54c87b69ad470ac73e5d7dde94948f20de9de8b8764957728bc29831f37f (matches code QA) |
| .venv-backbone bitsandbytes/backends/cuda/ops.py | - | d58fa0a0c053d5a0ecd1e93d847531d5e0226a0bd8048472ee0ca632464cc20f (matches code QA) |

**Source drift:** I checked all 16 `manifest.source_hashes` entries against current files. At ROOT,
which is the executed path (`gpu.execution.json` runs `ROOT/scripts/probe_asset_set_allocation.py`),
all **16/16 match: no drift.** The systems worktree holds 10 of them, all matching. The other six
(`asset_set_model/attention/optim/checkpoint/checkpointed.py`, `tests/test_asset_set_checkpointed.py`)
are absent there. That is absence, not content drift, and it does not affect the executed ROOT sources.
The four allocation files also match the code-QA frozen table (fd31ad13..., 0327ade2..., 171d92c0...,
17e89d51...).

## Findings

| # | Severity | Location | Finding |
|---|---|---|---|
| F1 | Info (strengthens claim) | producer report :76; manifest `configurations[*].configurations[0]` | The report says the *second-update* norms match the prior checkpointed run. In fact, for both ranks, **all three** recorded updates (first instrumented update, second update, and resumed update) have losses, group-norm sums, sampled update maxima, clip norms and valid cells exactly equal to the reference manifest. Invariants (excluding timing) are also identical. So the instrumentation did not change the recorded computation. The claim is understated, not wrong. |
| F2 | Info (omission, non-contradicting) | allocator snapshots `0..5`, block `138727074562048` | Every snapshot shows a third active block of 343.75 MiB (size 360710144, requested 360448000) that the report does not mention. Dispatch metadata `aten.t.default [17600,5120] FP32 storage_pointer 138727074562048` identifies it as the encoder `input_projection.weight` parameter storage. It is expected and is not a duplicate gradient. Mentioning it would make the "no persistent duplicate" argument more complete. |
| F3 | Info | `scripts/probe_asset_set.py:175`; progress.json | The final `progress.json` reads `phase: rank8_N2, completed_steps: 0`. `mark()` defaults `completed_steps=0` and is only called at phase entry, so this is a phase marker and not completion evidence. Completion is established by manifest `status=passed` and cell `status=completed` (below). Not stale failure evidence. |
| F4 | Info | manifest telemetry seq 1278 at t=515014.46 | The whole-session sampled peak of 10401 MiB occurs after the rank8 N2 cell's sample window (cell peak 10400 MiB), consistent with the checkpoint save/reload/resume period. Admission uses the cell peak by design (`scripts/probe_asset_set_allocation.py:183,203-205`). A 1 MiB difference cannot change a decision with a ~2512 MiB deficit. The report labels 10401 correctly as whole-session. |
| F5 | Low (limitation, disclosed) | cleanup-receipt.json | At-exit absence of PIDs 353804/354789, the shared-lock reacquire and the host GPU listing all rest on a producer-written receipt (observed 13:13:09Z, about 5.5 min after exit). They are corroborated by the manifest telemetry `worker_exit_code=-15` (`highres_telemetry.py:136` `terminate()` on normal shutdown), launcher `exit_code 0`, and `cleanup_errors` absent. My own read-only check on 2026-10-25 found no probe/gpu_job/telemetry process and no process holding `ROOT/.gpu.lock`. I could not re-observe the state at exit itself. |

No finding on temporal leakage (synthetic only; `split: none; synthetic; no real data read`), invalid
backtest (none performed), or missing gradients (see below).

## Verified claims: recomputed vs claimed

### N2 completion, both ranks

The manifest has `status: passed`, `mode: synthetic_only`, `performance_claim: false`, and
`execution_configuration` = activation checkpointing, microbatch 1, ranks [0, 8], `original_v1`,
diagnostic only.

| Item | Rank0 | Rank8 | Claimed |
|---|---|---|---|
| N2 cell status / updates / microsteps | completed / 2 / 2 | completed / 2 / 2 | yes |
| valid cells per microstep | [6,5] | [6,5] | 6+5 |
| max_assets_measured | 2 | 2 | N2 only |
| checkpoint reload_max_abs; cpu_masters_exact | [0,0]; true | [0,0]; true | yes |
| resumed update microsteps/valid cells | 1/[6] | 1/[6] | full 6-cell |
| save / total / resumed seconds | 11.402 / 26.045 / 3.951 | 11.912 / 27.590 / 4.413 | match |
| checkpoint-inspection trainables=optimizer entries; offset/updates/seed | 17=17; 4/2/7 | 177=177; 4/2/7 | match |
| frozen base SHA before == after | 363820540a83...b64b | same | match |
| zero-adapter parity / permutation max | n/a / [0,0] | [0,0] / [0,0] | match |
| V exact-zero layers | none | all 40 | rank8 40 |
| quantized modules; fused QKV slice audit; projection audit NF4/nested/BF16 | 160; 40/40; 40/40 | same | match |

Gradients: there are no non-finite floats in any update record. Rank0 has zero zero-norm parameters in
all three updates. Rank8 update 1 has 80 zero-norm parameters, all `q_A`/`k_A` (zero-init LoRA-A
exemption, `allow_zero_a=(rank==8)` on the first update only). In update 2 and the resumed update there
are zero zero-norm parameters, and the Q/K group sums are nonzero (e.g. Q 0.00408 and K 0.00324 in
update 2). The exemption stayed bounded, so there is **no missing-gradient failure**.

### Measured memory, cap and freshness (MiB = 1048576 B)

| Measurement | Rank0 recomputed | Rank8 recomputed | Report |
|---|---:|---:|---|
| prewarmup baseline (phase `after_model_and_CPUoptimizer_before_forward_or_gradients`) | 9457.00 | 9500.00 | match |
| N2 cell sampled whole-device peak (max total-free over cell samples) | 10359.00 | 10400.00 | match |
| torch peak allocated / reserved | 8850.21 / 9158.00 | 8890.86 / 9200.00 | match |
| first-update boundary table (5 rows x 4 columns) | identical | identical | match |
| vs reference: whole / allocated / reserved delta | +173 / -1.609 / +24 | +172 / -1.609 / +24 | match ("about 1.61 MiB") |

- Whole-session conservative sampled peak: `device_guard.sampled_peak_conservative_bytes` =
  10906238976 B = **10401.0 MiB**. The independent max over 1432 telemetry samples of total-free is also
  10401.0. The cap `maximum_total_device_bytes` is 11639193600 B = **11100 MiB**, so the peak sat
  699 MiB below the cap.
- Telemetry: 1432 samples with contiguous sequences 1..1432, all `received`, `errors: []`, max query
  0.29640 s. The maximum gap between successive receipts was **0.572 s**, below the 3.0 s
  `maximum_receipt_age_seconds`. Samples span monotonic 514837.89 to 515035.39 (197.5 s, about
  load 81.945 + post-load 115.483). The loading snapshot shows `telemetry_status: fresh` (age 0.0097 s).
  Limitation (disclosed in the report): 0.1 s sampling can miss brief spikes, and the allocator quota
  bounds only this process.
- Host: max RSS 6441272 KiB = 6.143 GiB; end MemAvailable 16467988 kB. Fixed storage 8060672896 B;
  trainables 402927640 / 424226840 B; CPU Adam state 805855348 / 848454388 B. All match.

### Admission, recomputed from original `admit_next` (`scripts/probe_asset_set.py:42-61`)

The function is unchanged and imported as the same object (`scripts/probe_asset_set_allocation.py:24`,
called at :183 with the cell peak and the pre-warmup baseline). CAP = 11100 MiB (:22).

| | Rank0 | Rank8 |
|---|---:|---:|
| increment = max(256, peak - baseline) | 902.00 | 900.00 |
| projected = peak + inc x ((4/2)^2 - 1) | 13065.00 MiB (13699645440 B) | 13100.00 MiB (13736345600 B) |
| projected + 512 spare vs 11100 | 13577 > 11100 (deficit 2477) | 13612 > 11100 (deficit 2512) |
| time check: seconds_left >= 90 + 4 x max(step, 1) | 549.53 >= 118.07 (ok) | 491.89 >= 115.29 (ok) |
| recorded decision | admitted=false, `memory_headroom` | admitted=false, `memory_headroom` |

All recorded `projected_bytes`, `measured_peak_bytes` and `baseline_bytes` values are bit-identical to my
recomputation. Under this rule, N4 would have needed an N2 increment of at most 282.75 MiB (rank0) or
272 MiB (rank8).

**Outcome classification:**
- **N4 DECLINED by admission, not attempted**, for both ranks (`stop_reasons`
  `rank0:memory_headroom`, `rank8:memory_headroom`; each variant has only an N2 cell).
- **N4 OOM did not happen.** There was no N4 execution, no OOM action, no guard trip, and no
  `terminal_failure_no_retry`.
- **N8 and N12 are UNTESTED.** No admission was evaluated and nothing was executed.
- The projection is a deliberately conservative extrapolation that includes fixed shared costs. It is
  not a measured N4 allocation and not proof of infeasibility. **Twelve-asset feasibility is not
  established, and this review does not assert it.**

### Allocator attribution claims (qualification check)

These were independently verified from the 12 snapshots and the dispatch metadata (logs
`qa-claude/snapshots.log`, `dispatch.log`):

- Dispatch: 1002 records per rank, `dropped_events 0`, `retained_tensor_or_graph_references 0`. There
  are exactly 40 `bitsandbytes.dequantize_4bit.default [35840,5120] BF16` outputs, each 367001600 B =
  350 MiB, all at storage pointer 138725967265792. There is exactly one `aten.mm.default [5120,17600]`
  FP32 output of 360448000 B = 343.75 MiB at the same pointer. The trace records every call
  (`asset_set_allocation.py:47-69`, no dedup), so "40 calls" is correct. All 1002 records carry the
  legacy label `measured CPU tensor metadata`, and the report's line 17 qualification of that label is
  applied correctly.
- Hook pointers: incoming 138725967265792 and existing native 138726336364544; after accumulation the
  native pointer is unchanged. Both ranks match report lines 27-30.
- First snapshot: the allocator `alloc` of 360448000 B at the incoming pointer is the last large event
  (ring index 8184). Both that block and the native block are `active_allocated`, 343.75 MiB each. That
  allocation's saved stack is only `_ops.py:756` plus the dispatch frame, so linking it to the gradient
  depends on the hook-pointer and aten.mm-pointer match. That is exactly how the report argues it
  (line 32).
- 350 MiB cycles: rank0 has 29 alloc / 29 free_requested / 29 free_completed and rank8 has 23/23/23,
  all at the incoming address and none at other addresses. **All of them occur before the gradient
  alloc** (ring order within a snapshot). Every retained 350 MiB alloc stack contains
  `backends/cuda/ops.py:432`, `functional.py:1063 dequantize_4bit` and `autograd/_functions.py:384 backward`.
  The pinned source at :384 is `grad_A = matmul(grad_output, F.dequantize_4bit(B, ...))`. This verifies
  "actual reuse of the same allocator region by the 350 MiB dequant and the 343.75 MiB gradient". They
  are **sequential, not coexisting**.
- Later snapshots (second-backward, finalized, optimizer_complete): the incoming address is an inactive
  block of 367001600 B and the native block is active 343.75 MiB. Second-backward has zero events
  >=128 MiB (filter at `asset_set_allocation.py:180`) in an 8192-entry ring, which supports "the
  incoming free action rolled out of history; exact free timing unknown". That statement is correctly
  qualified.
- After zero_grad, the native pointer shows explicit `free_requested` and `free_completed` for
  360448000 B with a `highres_memory.py:63 zero_grad` stack, and its block is inactive. The block stays
  reserved, and the report correctly says this is not a device-level release.
- Ring wrap: `history_ring_may_have_wrapped=true` and `history_entries=8192` in all 12 snapshots.
  29/23 retained cycles against 40 dispatch calls is consistent with wrap loss. `filtered_events_truncated`
  and `block_filter_truncated` are false everywhere. The maximum is 176 events, 6 blocks and 8 frames,
  inside the 512/64/8 bounds.
- Qualification verdict: report lines 23-40 claim reuse, distinct persistent native storage, the absence
  of an observed per-asset/persistent duplicate, and unresolved free timing and global-peak attribution.
  Those claims are **qualified as the evidence allows**. No over-claim was found. Per F2, the
  third 343.75 MiB block is the parameter itself.

### Runtime and cleanup

- Wrapper span 13:03:14.746306Z to 13:07:40.101783Z = **265.355 s**, under the 1200 s cap. Load
  81.945 s. Post-load **115.483 s**, under 600 s. First/second update 7.018/4.666 s (rank0) and
  6.323/5.163 s (rank8). Two-update spans 12.180/12.233 s. All match.
- Launcher `exit_code 0`, `no_retry true`. The wrapper refuses to run if prior launch evidence exists
  (`approved_probe_once.py:25-26`) and uses wait 1190 s plus cleanup 8 s (:80-84). The lock path is
  `ROOT/.gpu.lock` (manifest `lock`, gpu-job.log). There is one launch record, PID 353778.
- Telemetry shutdown: worker PID 354789 exit -15 (SIGTERM from `terminate()`); `cleanup_errors`
  absent; status remained passed.
- See F5 for how far the at-exit orphan/lock evidence goes. Current read-only state is clean.

## Limitations

- No GPU rerun, by mandate. Physical numbers come from the producer's recorded telemetry and allocator
  snapshots. I re-derived them from those artifacts and did not re-measure them.
- I did not re-hash the 29 GB Phi-4 weights. Weight integrity relies on the manifest record (`full current
  SHA256 verification`, revision 2db69c1c...). Checkpoint `.pt` contents were not deserialized
  (that would need torch). I relied on hash identity and the producer's `checkpoint-inspection.json`.
- GPU next-update parity against an uninterrupted trajectory is unmeasured (`resume_vs_uninterrupted_update_parity:
  not measured`), as the producer reports.
- Sampled telemetry can miss sub-0.1 s spikes. The unique global peak cause is unattributed.
- The state at exit is evidenced by the producer receipt plus manifest and launcher records, not
  re-observed by this reviewer (F5).
- No unrelated tests were run (WORKFLOW scope rule). The prior code-QA test evidence covers the
  unchanged code hashes.

## Commands run (all read-only; logs under ROOT/runs/asset-set-allocation-v1/qa-claude/)

| Command | Exit |
|---|---|
| `cat` handoff, WORKFLOW.md, CLAUDE_CODE_HANDOFF.md 400-440, producer report, small run JSONs | 0 |
| `sha256sum` frozen producer report | 0 |
| `git -C .worktrees/router-qa status --porcelain=v1 -uall` + sha256 of dirty files (before/after baseline) | 0 |
| hash/size loop over 23 claimed artifacts -> hash-verify.log | 0 (23/23 OK) |
| `python3 -I` source_hashes check -> source-hash-verify.log | 0 (16/16 OK at ROOT) |
| `python3 -I recompute.py manifest.json` -> recompute.log | 0 |
| `python3 -I snapshots.py actual-probe` -> snapshots.log | 0 |
| `python3 -I dispatch.py manifest.json` -> dispatch.log | 0 |
| `python3 -I stacks.py actual-probe` (one earlier inline attempt had a SyntaxError, exit 1, and was rewritten as a script) | 0 |
| `python3 -I grads_ckpt.py manifest.json` (+ reference manifest sha) -> grads_ckpt.log | 0 |
| inline `python3 -I` zero-norm/progress/peak-timing/audit checks | 0 |
| `grep`/`sed` on probe_asset_set.py, probe_asset_set_allocation.py, asset_set_allocation.py, highres_telemetry.py, approved_probe_once.py, bnb sources | 0 |
| `ps -eo` for probe/gpu_job/telemetry | 1 (no matches = none running) |
| `/proc/*/fd` scan for `.gpu.lock` holders | 0 (none) |
| `sha256sum` bnb installed sources, wrapper, code-QA receipt, prior QA reports | 0 |

No torch/CUDA import, no nvidia-smi, no network, no ledger.key/.env/secret reads, and no
`runs/task-router` access.

## Disposition

The PASS accepts the synthetic rank0/rank8 B1/N2 allocation-diagnostic evidence as reported:
whole-session peak 10401 MiB under the 11100 MiB cap, fresh telemetry, clean exit, original admission
unchanged with N4 declined (not OOM), N8/N12 untested, and qualified allocator reuse attribution.
It does not authorize any admission, model or memory remedy, any further GPU session, or any claim
of forecasting value or larger-set feasibility. Relevant edits to the producer report or the evidence
after this PASS require renewed review.
