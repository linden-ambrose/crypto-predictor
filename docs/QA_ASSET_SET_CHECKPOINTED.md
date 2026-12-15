# Independent QA: activation-checkpointed asset-set model

Outcome: **PASS for the exact separate model execution module and tests below**, 2026-10-20. No GPU memory reduction, production quantized equivalence or forecast skill is established by these CPU checks. Systems probe code and actual measurements remain separate reviews.

## Assignment and identity

Producer `asset-set-checkpointed-v1`, author `/root/asset_set_checkpointed_v1_7391c4ba`; independent QA `asset-set-checkpointed-v1-qa`, reviewer `/root/asset_set_model_v1_qa_c3bcf484`. Requested and genuine runtime-observed reviewer are STANDARD gpt-6.1-sol/medium; author likewise observed gpt-6.1-sol/medium with distinct agent. Current explicit user-scoped STANDARD review/developer admission exception covers this memory remedy; logical advanced route floors are not actual advanced review. No permissions/global policy change.

Consumed admitted runs/asset-set-memory-v1/model-qa.route.json as a continuing independent assignment, with matching actual model/effort. Normal ROOT current router invocation and scoped review-exception succeeded before writes, using runs/ltc-highres/scoped-config.json and runs/task-router. Reviewer runtime session01a15918-fef0-7b02-a219-37ac319e8679, client0.163.0, observed2026-10-20T22:55:09.416Z; observation digest5016f5aee3107fdd612d6e3065be3238acd17f3bca13275a1154b38229f499ce.

ROOT=/home/linde/Desktop/crypto-predictor; assigned QA worktree ROOT/.worktrees/router-qa; owned output only docs/QA_ASSET_SET_CHECKPOINTED.md. Read shared runs/asset-set-memory-v1/INTERFACES.md, both candidate files, and relevant unchanged attention/model/optimizer/checkpoint helpers under existing architecture/workflow constraints. No producer or old source edits, GPU jobs, model-weight load or data operations.

## Exact frozen hashes

learned-stats/ denotes ROOT/.worktrees/learned-stats. First two hashes match admitted candidate freeze. Four original modules independently remain byte-identical to original reviewed hashes.

| Source | SHA256 |
|---|---|
| learned-stats/crypto_predictor/asset_set_checkpointed.py | 5fd9d443485d57af0cf2510c533ab1017afd5f7e8ffe64c60647033f9dfcd006 |
| learned-stats/tests/test_asset_set_checkpointed.py | ba965a77475d33300568ca37eff6129f62e7f606fccc8005541e9722a78d7793 |
| ROOT/crypto_predictor/asset_set_attention.py | b3e16ea0b274488931ff6b16c29f827711caabd3966a4abf9c9f1a96e7c2b6a9 |
| ROOT/crypto_predictor/asset_set_checkpoint.py | 58249901b8a3de838229e79cff5237f45df80ec26706cab8b9a16a4190b81530 |
| ROOT/crypto_predictor/asset_set_model.py | 03749159f0667ba836e0f26fbdd07be294c735acf409fa318b7091075e336c4d |
| ROOT/crypto_predictor/asset_set_optim.py | e26b6a45965b28263763dd182b7d9c1ed64b77da39448cf9dbe3987d708e0b82 |

## Findings

No blocking finding remains. The separate subclass constructs the approved original model once, transfers its already initialized attention adapter modules/audit and scalar dimensions into a local execution wrapper, and preserves parameter names, exact initial state and RNG. Backbone registration remains solely on the model; no duplicate trainable aliases or adapter reinitialization. Original classes/configurations/checkpoints remain unchanged.

Grad-enabled execution checkpoints each exact layer with installed torch.utils.checkpoint, use_reentrant=False and preserve_rng_state=True. Default arguments bind both layer and adapter in each closure for backward. No native Phi3 forward, causal-mask path or RoPE call occurs. Copied layer math matches approved fused QKV splits, grouped KV repetition, SDPA is_causal=False, available-key/allmasked handling, residual/norm/MLP and final norm. No detach/no_grad interrupts encoder/shared/adapter gradients; variance isolation remains inherited. Disabled or no-grad execution dispatches the unchanged original attention implementation.

Checkpoint metadata preserves original provenance and adds canonical enabled/disabled activation_checkpointing string. Existing strict loader rejects a different/missing flag, original configuration and boolean/numeric substitutes; no migration, partial initialization or old-checkpoint rewrite occurs. CPU AdamW grouping/normalization/clipping and optimizer moment/resume semantics remain inherited.

## Verification actually performed

Commands from QA worktree use CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1. Installed backbone environment supplies actual torch2.7.1/Transformers4.51.3; existing CPU site-packages is appended only for pytest dependencies, with no installs.

1. `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/linde/Desktop/crypto-predictor/.venv-backbone/bin/python runs/asset-set-memory-model-qa/run_checks.py` — exit0, **10 passed in2.63s**, runs/asset-set-memory-model-qa/tests.log. Three distinct tiny installed Phi3 layers, ranks0/8 and nonzero layer-specific adapter B exercise predictions, input/encoder/identity/token norm/head/adapter gradients, two CPUAdamW updates/moments, frozen base, RNG, separate variance branch, permutations/full masks/padding/allmasked, unequal5/15 valid-cell accumulation and exact strict checkpoint next-update parity. Explicit checkpoint flags/per-layer call counts, disabled/no-grad bypass and nonreentrant adapter gradients with input not requiring grad are checked. FP32 comparison tolerance2e-5 relative/2e-6 absolute; construction/state and resumed updates exact.
2. Same backbone interpreter `runs/asset-set-memory-model-qa/independent.py` — exit0, ranks0/8 PASS; runs/asset-set-memory-model-qa/independent-final.log. Independent hooks verify exact forward/recompute order[0,1,2,2,1,0]. A fixture-only stochastic residual dropout intentionally added after construction exercises real RNG replay: original versus candidate outputs/all participating gradients agree at declared tolerance, backward preserves forward RNG state, and parameter aliases are absent. Production still permits zero dropout only; this artificial fixture is solely an RNG-contract adversary. CUDA remained uninitialized. Initial diagnostic import lacked pytest and exited before checks; corrected by appending existing CPU dependency path, no source/environment change. Initial log retained.
3. Independently matched candidate/old-module hashes and inspected full bounded source/callsites; git diff --check for this report exit0. No original33checks rerun because four original modules are unchanged.

## Reused evidence and limits

Original model/profiler/actual N2 evidence remains scoped to its frozen versions, including no-RoPE/full masks/QK-only semantics, loss gradient separation, strict checkpoint/integrity and native-gradient CPUAdamW behavior. This new module supplies an explicit separate selectable execution configuration and no training runner. CPU fixtures demonstrate correct recomputation, not reduction in actual quantized Phi-4 memory; recomputation compute/time costs are unmeasured here. No attribution of prior allocator peaks to retained activations is inferred. Tests do not establish real-data causality, dataset validity, calibration, forecast skill or profitability. No acquisition PID3326889/checkpoint39/352/old-source modification. Future systems-owned approved locked probe and independent artifact review remain required for any measured memory/throughput claim.

Read-only integration compatibility: both new ROOT config examples preserve original config/registry/backbone/preprocessing exactly, select the separate constructor with model_kwargs.activation_checkpointing=true, and label memory-feasibility status. No training runner or GPU action follows. Reference hashes: `configs/asset-set-position-free-frozen-checkpointed.json` SHA256778dcccc5fe1608c2f475d826421e5cc5c3c9426937288745687a8591be38c89; `configs/asset-set-position-free-qk-lora8-checkpointed.json` SHA2560762dfc12a3b9a92865c866b80a01f3d6f6a80c3fa1e6fc3461bba14d2ef0638.
