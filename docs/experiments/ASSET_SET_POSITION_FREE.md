# Position-free identity-aware asset sets v1 — implementation specification

No real fitting, data dependency, holdout scoring or long training. Existing acquisition
is an independent protected running job. Do not edit its ten frozen modules or cache.
Preserve official Phi-4 NF4/double-quant BF16 compute, existing encoders/checkpoints39/352.
This changes pretrained attention semantics and is an untested forecasting hypothesis.

## Shared interface (overseer owned)
New modules only: asset_set_model.py, asset_set_attention.py, asset_set_optim.py.
Model worker owns all three plus asset_set_checkpoint.py. Tests worker owns
 tests/test_asset_set_model.py and tests/test_asset_set_checkpoint.py, plus
 docs/ASSET_SET_SYNCHRONIZED_CONTRACT.md. Root integrates and documents.

AssetRegistry stores an immutable ordered tuple of venue/product keys, e.g.
coinbase_exchange:LTC-USD. Stable mapping is saved exactly. Unknown active identities
raise; padding id=-1 permitted only when input_available=False. Never infer ids from
slot or use LTC's old embedding for another asset. Reject duplicate available identities.

AssetSetConfig: attention_mode='position_free_full', adapter_rank=0 or8,
adapter_alpha=8, adapter_dropout=0, variance_floor=1e-4. Production input17600,
hidden5120; horizon3/24/168. Default exact HistoryEncoder unchanged, shared acrossN;
add per-registry learned identity then shared token LayerNorm, one token per asset.
No query token, global pooling, peer/history repeats or old scale embedding.

AssetSetPhi4Model(backbone, registry, config, *, encoder=None, test_only=False)
forward(features[B,N,17600], asset_ids[B,N], input_available[B,N]) -> (mu,rho)
both[B,N,3]. Tiny injected encoders/config only with explicit test_only=True;
actual probe MUST use exact full encoder and actual5120 Phi-4. Unavailable values
are zeroed before unsafe arithmetic; unavailable outputs are deterministic finite
zero. Target validity is never consulted in forward/context masking.

set_mean_variance_loss(mu,rho,target,target_valid,input_available,...) intersects
independent masks before approved mean_variance_loss; returns None if no validcells
(explicit skip; no optimizer update). Otherwise approved detached variance objective,
FP32 arithmetic and loss dictionary. Sigma=sqrt(softplus(rho)+floor), never interval
half-width. Target scales/preprocessing per asset from fit only; no new fitting here.

PositionFreePhi4 attention backend must inspect actual Phi3 implementation, fail
closed on unsupported structures, bypass native Phi3Model.forward causal/RoPE path
without monkeypatching global/native methods. Reuse each layer's actual fused
qkv_proj and o_proj, tokenwise norms/MLP/residuals and finalnorm; explicit SDPA
is_causal=False with available keys only and safe allmasked handling. Do not call
rotary_emb/apply_rotary_pos_emb. Audit all layers and fused Q/K/V slice sizes.
Original backbone's native causal forward must remain structurally unchanged.

QKLoRA: rank8/alpha8/dropout0, separate trainable Q/K low-rank branches around frozen
fused projection, V delta EXACTLYzero. A Kaiming, B zero; no V/O adapters. Trainable
FP32 adapters with differentiable cast to backbone compute. LoRA zero-output must
preserve no-adapter result. Frozen base fingerprint excludes added custom adapters.

SetGPUAccumulatedCPUAdamW reuses approved GPU accumulation/CPU AdamW behavior via
narrow subclass or adapter in NEW module; no changes to existing optimizer helpers.
Strictly cover each trainable exactlyonce. Identities/tokenNorm/QK adapters at encoder
3e-4, mean3e-4, variance1e-4; existing AdamW beta/epsilon/decay/foreach unchanged.
Separate mean/shared versus variance clipping, actual valid-cell accumulation.

Checkpoint public functions in asset_set_checkpoint.py:
save_set_checkpoint(path,model,optimizer,*,preprocessing,target_scales,progress)
load_set_checkpoint(path,model,optimizer,*,expected_preprocessing=None)
Strict full trainable keys, registry/config/backbone provenance, optimizer state,
RNG torch/NumPy/Python/CUDA if present, progress/sampler state, preprocessing/scales.
No missing-component initialization; exclusive atomic save, no base-weight duplication.
Return loaded payload/progress on load. CPU AdamW masters sync after loadingmodel.

## Synchronized future sampler (no real training implementation)
One item = common hourly forecast origin T with available own-history asset set;
features available by T+60s assumption, masks independent of future labels. Same
shared fit/dev/cal/val cutoffs and strict label maturation. Timestamp sampler with
seed/epoch permutation and no replacement over eligible fit timestamps, asset sets
historically eligible at each timestamp. This is separate from current row-balanced
pooled sampler; neither is silently replaced. Development is previously inspected.

## Verification and budget
Parallel implementation and independent test preparation; distinct final QA linked
to implemented model with report docs/QA_ASSET_SET_CODE.md (preregistered template).
Tests check permutations/slot identity/all-pair influence/masking/allmasked/variableN,
actual installed tiny Phi3 modules, no RoPE/causality, LoRA QK-only/zero parity,
gradient paths, checkpoint/optimizer/resume and unchanged causal configuration.
Reuse prior feature/causality/loss/telemetry checks; no data audit or acquisition edits.
After code PASS one locked actual-model session, <=600s after loading. Microbatch1,
N=2 first, then4/8/12 only measured headroom; both variants when feasible. No automatic
OOM retry or unapproved change to precision/offload/encoder. Whole-device11100MiB,
3s freshness, dedicated telemetry, integrity preflight and existing launcher lock.
Measure CPU optimizer inclusive steps, state memory, all gradient/update groups,
frozenbase integrity, permutation/masks and checkpoint evidence where feasible.
User authorizes task-scoped STANDARD review/developer admission for exact scope,
only when advanced unavailable; global policy/permissions unchanged.

Synchronized contract helper: asset_set_model.validate_set_timestamps(forecast_origins[B], asset_origins[B,N], input_available[B,N], availability_times=None) rejects nonhourly common origins, mismatched available row times and availability later than common origin+60s when supplied. Padded rows are ignored. Tensor forward alone cannot establish provenance or synchronization; future assemblers must validate the timestamp contract.
