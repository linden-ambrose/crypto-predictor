# Independent asset-set code QA

Outcome: **PASS for the exact model/attention/optimizer/checkpoint and synchronized-contract code scope below**, 2026-10-20. No blocking correctness finding remains. This is CPU implementation correctness evidence; it does not establish production GPU feasibility or predictive skill.

## Assignment and identity

Producer task `asset-set-model-v1`, producer `/root/asset_set_model_v1_40dc2810`; independent QA task `asset-set-model-v1-qa`, reviewer `/root/asset_set_model_v1_qa_c3bcf484`. Independent tests were authored separately in `.worktrees/learned-stats`. Owned QA output is only `.worktrees/router-qa/docs/QA_ASSET_SET_CODE.md`. ROOT is `/home/linde/Desktop/crypto-predictor`; producer files were read directly, never edited. The overseer owns STATUS.

Consumed `ROOT/runs/asset-set-v1/model.qa.route.json` effective handoff. Requested and runtime-observed reviewer identity are both STANDARD `gpt-6.1-sol`, medium; requested and observed producer identity are also `gpt-6.1-sol`, medium, with distinct agents. This is the exact current user-scoped STANDARD exception; logical advanced floor/mapping does not mean actual advanced review. Normal router `invocation` and `review-exception` succeeded using ROOT's `.venv`, config `runs/ltc-highres/scoped-config.json`, state `runs/task-router`. Exception binds unchanged producer hashes and changes no permissions/global guards. Reviewer runtime session `01a15918-fef0-7b02-a219-37ac319e8679`, client `0.163.0`, observed `2026-10-20T11:36:13.763Z`; evidence `/home/linde/.codex/sessions/2026/10/20/rollout-2026-10-20T07-36-12-01a15918-fef0-7b02-a219-37ac319e8679.jsonl`. Runtime observation digest at registration `f278e57325ccdb6923aff02a071a6cbf7528fd6f6674c692440e3b994587a5e8`.

## Frozen scope

SHA256 independently recomputed; `model/` and `learned-stats/` denote their isolated worktrees under ROOT/.worktrees. Relevant edits require renewed review.

| Source | SHA256 |
|---|---|
| model/crypto_predictor/asset_set_attention.py | b3e16ea0b274488931ff6b16c29f827711caabd3966a4abf9c9f1a96e7c2b6a9 |
| model/crypto_predictor/asset_set_checkpoint.py | 58249901b8a3de838229e79cff5237f45df80ec26706cab8b9a16a4190b81530 |
| model/crypto_predictor/asset_set_model.py | 03749159f0667ba836e0f26fbdd07be294c735acf409fa318b7091075e336c4d |
| model/crypto_predictor/asset_set_optim.py | e26b6a45965b28263763dd182b7d9c1ed64b77da39448cf9dbe3987d708e0b82 |
| learned-stats/tests/test_asset_set_model.py | 0f04cfeaa651f1117e369c967d8642ca55452830bc4e323126e84525fc96fc89 |
| learned-stats/tests/test_asset_set_checkpoint.py | 0cda6a9c34aab85b3e914dd373639d0a61b71b59d85d8aa5f4bc0cff7d6544b5 |
| learned-stats/docs/ASSET_SET_SYNCHRONIZED_CONTRACT.md | 34a0e6423cb794b5027f07f581cf42500f764b90eb8b0ddccf9e61ff57f5dcb6 |
| ROOT/crypto_predictor/highres_features.py | a6f6bde6c279248ba2d29424344f2312d7e9ccdef998b3bfc3f22b5743621993 |
| ROOT/crypto_predictor/highres_contracts.py | 3491b88ba8897abb65557097410cf21d1f965fdb8685aa3865985d103c785113 |
| ROOT/crypto_predictor/highres_model.py | 900e60d9cc17c839ed59951faa75049c3addde3bae297c7205c31eff25525bed |
| ROOT/crypto_predictor/mean_variance.py | 72bebfbe0602fab84ccc1f16dbc94ad6f62bf4629118d56d80a8fb64fd075ba0 |
| ROOT/crypto_predictor/highres_memory.py | 0bf3877e1a28a3673ba0907ba63d3de44ecca436e72a62edec38b31f5b6243cc |
| ROOT/crypto_predictor/highres_telemetry.py | 2d72a4c0a67e65e0f9dcddc3a077009ff8714fa18940de46239e47c4cd9e3d38 |
| ROOT/docs/experiments/ASSET_SET_POSITION_FREE.md | 3dfa29838ed3af2abd24d5d6f016c9edba56cecebee46d7b0ed24e1c62b66671 |
| ROOT/runs/asset-set-v1/backbone-inspection.json | f1f1f30f37122f3e58760da5fb2db407a1c89dc083046365729cd37347f0e1fc |

## Verification actually performed

Read applicable AGENTS, architecture, compact workflow/routing instructions, shared specification, all four producer modules, separately authored tests and synchronized contract. Inspected installed Phi3 attention, decoder residual/norm/MLP ordering and native causal/rotary callsites. Installed implementation hash is `c631e518190be30db59d3135114e815043afbb9971405fa8dac4aa35d316b5e4`, matching pinned inspection; actual packages are torch2.7.1+cu128, Transformers4.51.3, bitsandbytes0.50.2. No official weights loaded.

CPU commands ran from QA worktree, with OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1:

1. `/home/linde/Desktop/crypto-predictor/.venv-backbone/bin/python runs/asset-set-v1-qa/run_checks.py` — exit0, **33 passed in 2.18s**. Log `runs/asset-set-v1-qa/final-tests.log`. Harness loads actual installed backbone packages first, then adds existing CPU pytest dependencies and explicitly inserts producer package path; invokes the two absolute learned-stats test paths. Initial direct import failed because pytest is absent from the backbone environment, before tests ran; corrected using existing installed pytest, with no environment/install changes. Initial log is retained at ROOT/runs/asset-set-v1/qa-final-tests.log.
2. Same interpreter `runs/asset-set-v1-qa/adversarial.py` — exit0, all independent checks PASS; log `runs/asset-set-v1-qa/adversarial.log`. Six malformed checkpoint cases (rate, group ordering, maximize option, fractional/negative Adam step, missing sampler) reject before trainable mutation. Simulated frozen quantization tensor/scalar metadata changes alter fingerprints. All-unavailable NaN source padding produces finite zero input gradients. A controlled synthetic tiny Phi3 overfit reduced point loss0.1929880828 to0.0000011832 in101 CPU Adam steps; frozen base stayed identical, CUDA remained uninitialized. This is solely a trainability diagnostic, using a separate diagnostic optimizer.
3. Hash comparison against handoff freeze and `git diff --check -- docs/QA_ASSET_SET_CODE.md` — exit0. No source, data, acquisition, cache or GPU edits or jobs.

## Findings

Every constructed layer is audited for exact Phi3 structures, dimensions/fused QKV slices and zero dropouts. Production gates require40 layers,5120 hidden,40Q/10KV heads and loaded NF4 nested BF16 projections. Explicit SDPA uses is_causal=False and availability keys at every layer; local execution reuses actual tokenwise norm/MLP/residual/finalnorm without calling native forward, causal-mask generation or rotary operations. Native methods/configuration remain intact; another tiny native model still executes causally. Official dimensions imply Q[0:5120],K[5120:6400],V[6400:7680]. Forty-layer loaded production execution remains a systems gate.

Tests cover joint feature/id/mask permutation equivariance, identity following assets across slots, every active pair's input influence, unknown/duplicate/active-padding rejection, variable counts, unequal available counts, padding and all-masked safety. Missing values are cleaned before encoder arithmetic, unavailable keys excluded and outputs forced zero. Forward has no target mask. Loss intersects separate target validity with input availability before arithmetic and explicitly skips empty valid cells. Timestamp helper rejects asynchronous/nonhourly available origins and information later thanT+60s; it cannot prove source provenance.

Rank8 alpha8 dropout0 Q/K branches are FP32, A Kaiming/B zero. Tests verify zero-adapter parity, nonzero Q/K changes and exact unchanged actual first-layer SDPA V; source applies no V/O branch at any layer. Later-layer V activations may legitimately change through earlier-layer hidden representations; frozen V projection weights remain unchanged. Point gradients reach encoder/identity/token norm/mean/QK branches through the frozen base; variance-only gradients stay in detached variance heads. Frozen parameters stay unchanged, and full fingerprints include buffers plus quantization scales/code metadata, excluding adapters.

The narrow optimizer subclass preserves CPU FP32 masters and native AdamW preset, three strict named disjoint groups/rates0.0003/0.0003/0.0001, exact once-only trainables, valid-cell weighted accumulation and separate shared/mean versus variance clipping. Empty batches skip, finalization prevents subsequent accumulation, missing/nonfinite gradients fail. Unequal1/9-cell microsteps match an independent weighted gradient; variance scale cannot rescale shared clipped gradients. Inherited runtime/saved group identity/order and options are checked.

Strict checkpoint persistence includes exact trainable keys/types/shapes, registry order/config/backbone provenance/fingerprint, complete native optimizer moments, masters synchronization, preprocessing, per-asset horizon scales, progress/sampler and Python/NumPy/torch RNG (CUDA state when initialized). Exclusive atomic publication preserves existing paths. Exact next-update and evaluation parity pass. Missing/extra/corrupt trainables/components, registry/base/scales/preprocessing/config mismatches, partial accumulation, malformed RNG, malformed moments and bad optimizer groups reject. Checkpoints treat preprocessing/progress as caller-supplied metadata: they preserve it and enforce expected preprocessing when supplied; future data assemblers must establish fit-only provenance and sampler semantics.

## Reused evidence and limits

Unchanged feature/causality scope is reused from ROOT/docs/QA_LTC_HIGHRES_FEATURES.md at the exact current feature/contract hashes above; unchanged full encoder from QA_LTC_HIGHRES_MODEL.md; approved detached loss/head from QA_LTC_MEAN_VARIANCE.md at exact unchanged mean_variance.py hash. Current highres_memory.py/highres_telemetry.py exactly match QA_LTC_GPU_TELEMETRY_CODE.md revision2 hashes, preserving telemetry/process guards. Their source histories and prior CPU accumulation evidence remain scoped; current set optimizer integration was rerun here. These historical approvals do not authorize a new run or establish current official-weight/storage integrity.

No real-data fit, data audit, synchronized dataset/sampler, holdout scoring, GPU allocation, NVIDIA query, official model load or forecast evaluation occurred. Protected acquisition PID3326889 was not touched. No claim about GPU headroom, quantized production numerical behavior, forecast skill, calibration or profitability follows. Future systems probe code has its own separate independent QA gate; launch additionally requires current official integrity verification, systems ownership, approved host boundary and shared project lock. Production feasibility and any later experiment remain unpromoted by this PASS.
