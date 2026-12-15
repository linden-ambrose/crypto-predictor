# Independent QA: real native-gradient accumulation benchmark

**PASS for this bounded real comparison and its predeclared practical benefit
gate.** The measured full-update throughput ratio is **3.48684x** in one ordered
baseline/candidate pair. No production training was continued or promoted by QA;
this result establishes neither repeatability, forecast skill nor cost savings.

## Task, actual identity and scope

- `task_id`: `ltc-highres-gpu-accumulation-benchmark-qa`
- `review_of`: `ltc-highres-gpu-accumulation-benchmark`
- Distinct actual reviewer `/root/gpu_accumulation_qa`; producer
  `/root/gpu_accumulation_impl`. Actual reviewer model `gpt-6.1-sol`, effort
  `medium`, client `0.163.0`, session `01a141ab-6ad3-7bf1-a05a-f3d0493e37bd`.
- Requested live GLiDE `standard/qa/single/none` and observed STANDARD execution
  are recorded separately. The exact user accumulation/performance exception
  covers this reviewer/developer admission; logical advanced floor and global
  policy remain unchanged. This is not advanced review.
- Registered observation: MAIN
  `runs/ltc-highres/gpu-accumulation/benchmark-qa.identity.json`, observed
  `2026-10-15T22:52:08.835Z`; genuine runtime path
  `/home/linde/.codex/sessions/2026/10/15/rollout-2026-10-15T18-25-15-01a141ab-6ad3-7bf1-a05a-f3d0493e37bd.jsonl`,
  observed runtime-file SHA256
  `b0638c16420026ff5f591db028e671940595ae5f9f4071535772e73ec969e83b`.
- Sole owned output is this report; all commands ran in
  `/home/linde/Desktop/crypto-predictor/.worktrees/router-qa`. No GPU work, model
  load, new weight hash, original-checkpoint reread, provider call, source edit,
  broad test suite or shared STATUS edit occurred.

## Evidence binding

SYSTEMS means `/home/linde/Desktop/crypto-predictor/.worktrees/systems`;
MAIN means `/home/linde/Desktop/crypto-predictor`.
Independently computed small-artifact SHA256 values:

| Artifact | SHA256 |
| --- | --- |
| SYSTEMS `docs/LTC_GPU_ACCUMULATION_BENCHMARK.md` | `4cf6ace752d644af02c05e68d9e88562321c6d316144c7aa66c39b9480d2f544` |
| SYSTEMS `runs/ltc-highres-gpu-accumulation/benchmark/benchmark.json` | `2664d560e6ca5300e6cf4db5d0fafb6409fc06a5ff7f59333cff07ea3009acc3` |
| MAIN `runs/ltc-highres/gpu-accumulation/benchmark-execution.json` | `bc52f0a0f3afd42e45922f4de7f56c9ab02cd91b46f90b256011e1f04de37377` |
| MAIN `runs/ltc-highres/gpu-accumulation/benchmark.route.json` | `01a656ed2b52dd7840aa72321d0650846cfd9e3e270bac353a26793b868f3f08` |
| MAIN `runs/ltc-highres/gpu-accumulation/benchmark.identity.json` | `5aa01a6a2cd5a9ea04406c0488a2cae568f3d1f9ef7669558a350c2aa654f4d1` |
| MAIN `runs/ltc-highres/gpu-accumulation/benchmark-acceptance.json` | `75b833c1b898b861abd98913fd7b67d3b8d1a11eddbb3b31394e6231bd893d14` |
| MAIN `runs/ltc-highres/gpu-accumulation/code-qa-receipt.json` | `405e718c439bf018faba36d6ea8e79dac9183739ea62e97dd2d7057749e5ffa6` |
| MAIN `runs/ltc-highres/gpu-accumulation/benchmark-qa.identity.json` | `6eecdf02ce1240611ce44a38f3a88d1096cdd8c0ba74fcaa3665d8f2512ec23e` |

All five current SYSTEMS code-scope hashes were recomputed and matched both the
raw benchmark artifact and unchanged prior independent code approval:

| Source | SHA256 |
| --- | --- |
| `crypto_predictor/highres_memory.py` | `9c6854234fec7b991a8e83b201be33a9a2cdb18004ad47edd0d789b6b4dccb1a` |
| `crypto_predictor/highres_full.py` | `c3ad2da61f3e9fc2bd08ec469cbb58ecdb58d1f8230bb7926d05ecdbd1bf2d57` |
| `tests/test_highres_gpu_accumulation.py` | `3032ac73222daffbff6d29e982edb8684ea8dd1bd577be5d43b0c324978b4f5a` |
| `scripts/benchmark_highres_accumulation.py` | `e392e0a144ebf8610eec630f0b643096879c0bb1242d8bdaa858b8cb3f7bf141` |
| `docs/LTC_GPU_ACCUMULATION.md` | `828cb8d623fef45a019d691a699b88a9bd695db74b6306546ccdfcedebae4fa1` |

Reused unchanged code report `docs/QA_LTC_GPU_ACCUMULATION.md`, SHA256
`d80079c5572aa49b5c2d821cd2dddff96180b804403c302100b5e4af2ed07f50`,
and its scoped data/features/model/loss/repair/constant-AdamW QA dependencies.
Historical blocker prose in that code report/receipt describes its earlier gate,
not the current admitted execution. Current benchmark route is genuine GLiDE,
effective STANDARD systems/sequential, unchanged permissions/shared GPU lock;
actual systems invocation is registered, and execution records exit0.

## Independent checks actually run

Used the existing `.venv/bin/python` from the QA working directory. All completed
checks below exited0. CPU checkpoint comparison ran with
`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` and `torch.set_num_threads(1)`.

1. Read the producer report and bounded raw JSON fields; calculated the artifact
   hashes above and compared route, invocation, acceptance and code receipt.
2. Loaded only `baseline-scratch.pt` and `native_grad-scratch.pt` using
   `torch.load(..., map_location='cpu', weights_only=False)`. Compared every custom
   tensor and every native AdamW state tensor in 262144-element chunks at the
   preregistered `rtol=2e-5`, `atol=2e-7`, also counting unequal elements and maximum
   absolute differences. Compared full saved state, RNG, parameter groups and all
   identity fields except the explicitly different transport metadata.
3. Checked saved sampler slice `[6912:7168]` exactly equals the raw artifact's
   complete 256-origin window. Independently mmap-read only actual
   `data/ltc-history-60d-v1/validlabels.npy` and recomputed its window sum: 765.
4. Recomputed update and restore/checkpoint-inclusive rates from raw timers;
   checked all raw telemetry samples against the cap, query-duration bound,
   sample count/errors, final fresh receipt, fingerprints, losses, gradient norms,
   source hashes and both deadlines. No full telemetry dump is part of this report.

No new model/loss baseline audit was needed; unchanged reviewed harness restores
the same original CP27, original sources, data/preprocessing/model/schedule,
sampler and RNG strictly before each arm. The retained artifact records those
checks and official full-weight verification during the actual systems run.

## Correctness findings

No blocking finding. Independent saved-CPU comparison was stronger than the
required tolerance gate for this pair:

| Compared durable tensors | Tensor count | Elements | Unequal elements | Maximum absolute difference |
| --- | ---: | ---: | ---: | ---: |
| Custom model | 16 | 100670470 | 0 | 0 |
| Native AdamW state, including step/moments | 48 | 201340956 | 0 | 0 |

All compared elements were bitwise equal. Both snapshots have identical native
groups/rates and complete saved state/RNG. AdamW step counters equal 28, while saved
sampler/progress deliberately remain CP27 at offset 6912. Each arm performed one
complete update; these scratch artifacts are nonresumable comparison snapshots,
not committed production step 28. Their identities explicitly say benchmark-only.

The reviewed harness restores original CP27
`44000843118204ce0ce798d5992e9bb788a5df0c7dcab38630ae63548d0dd6d6`
before each arm, including RNG. Fixed permutation hash is
`154d0a46ddd867197cfdcec023e344fca0a1d7ebaa2c4773e2a0bc5f83499efb`.
Both arms use microbatch 1/effective 256 and 765 actual valid cells, unchanged
preprocessing/model/loss/masks/frozen backbone, FP32 custom parameters and CPU
shadow AdamW. Rates remain encoder/mean 0.0003, variance 0.0001, decay 0.0001,
betas 0.9/0.999, epsilon 1e-8, foreach=False, no scheduler/clipping. Independent
variance-gradient isolation reuses the unchanged code QA; no missing/nonfinite
gradient failure was recorded. All 16 recorded gradient norms match exactly.

Full accumulated gradients were compared in memory by the actual GPU harness at
the declared tolerances, with retained PASS. Raw gradient tensors were not saved;
this reviewer cannot independently replay their full comparison from norms alone.
Durable custom weights and all native AdamW states were independently compared as
above. Loss reports independently pass tolerance; total loss differs by about
4.97e-8, consistent with deferred detached FP32 reporting. Sigma summaries match.
Complete frozen-backbone before/after fingerprints match exactly:
`dce0a6bae79aecec4085dd026f8a2599022e427b6f2fd5ce811f9f60dd04ecde`.

Producer post-run latest CP27 and selected CP26 integrity checks are reused, not
repeated with additional original-checkpoint reads. CP26 remains
`bf327b39b53d306b28267cebb22d78991e51f7fc07b13f4df3cb1434ab6bd3b6`.
No production sampler advance, development evaluation or holdout scoring occurred.

## Performance, safety and limits

| Raw measured/recomputed quantity | Baseline | Native gradients |
| --- | ---: | ---: |
| Complete update, seconds | 198.608259 | 56.959373 |
| Origins/second | 1.288970 | 4.494432 |
| Update + restore/transition + checkpoint, seconds | 204.462900 | 63.504214 |
| Inclusive origins/second | 1.252061 | 4.031229 |

Full-update ratio 3.486840694 exceeds the predeclared 1.05 benefit gate. Inclusive
ratio is 3.219674538. CUDA forward/backward intervals and host phase timers overlap
and must not be summed; blocking transfers can contain queued CUDA work, and CUDA
intervals can contain host idle gaps. The observed benefit is for the combined
transport/deferred-reporting candidate. One ordered pair leaves cache/warm-order,
timing noise and repeatability uncertainty; it gives no statistical or cost proof.

All 2997 raw telemetry samples were successful with zero errors and at most
10163 MiB conservative total-minus-actual-free usage, below 11100 MiB. Candidate
sampled cap margin is 937 MiB; measured peak allocated 8864.972 MiB and
reserved 9192 MiB. Maximum acquisition duration 0.229624s is within 2s. Final fresh
telemetry explicitly PASSes, with receipt age about 0.031s. Sampling can miss short
spikes; the allocator budget controls only this process. Shared lock/integrity/
finite/frozen guards were retained in the actual execution.

Post-load 307.340603s is within 600s, total 453.081913s within 1200s; separately
reported model load 90.159925s. No OOM, deadline or telemetry failure was recorded.
The harness includes fingerprints, scratch copy/hash, restores, updates,
checkpoint I/O/reload/comparison and final telemetry inside its post-load budget.

This results PASS supports overseer integration of the reviewed candidate only.
It creates no production training time: original deadline record is unchanged
(`started=5714.359460475`, `train_end=11827.301332973`,
`overall_end=13764.359460475`) and expired. Any CP27 production continuation still
requires explicit source/backend-transition review, strict provenance/optimizer/
sampler/RNG handling and a newly approved budget. Scratch snapshots must never
replace production latest/best or serve as training resume inputs. Formal linked
review recording and shared STATUS remain the overseer's responsibility.
