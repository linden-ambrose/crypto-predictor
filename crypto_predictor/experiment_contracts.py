"""Bounded learned and Phi-4 feasibility experiment interfaces."""
SEEDS = (7, 19, 31)
DEV_CUTOFF = 1719792000  # 2024-07-01 UTC
FIT_CUTOFF = 1727740800  # 2024-10-01 UTC
EPOCH_CAP = 12
PATIENCE = 3
# learned_model.py: NumericalAttentionModel(n_scales=3,n_features=10,n_assets=2,
# hidden=32,n_heads=4,variant='independent'|'joint'); forward(features,missingness,
# asset_ids=None,asset_valid=None) -> (median,lower,upper) each [B,A,H].
# Same parameters for both variants; only attention mask differs (diagonal vs
# all available assets). Missingness explicit, asset IDs embeddings, no dropout.
# quantile_loss(median,lower,upper,target,valid,scales)->scalar normalized pinball
# at .1,.5,.9, averaged per horizon. Outputs scaled original units externally.
# learned_train.py: prepare_data(arrays)->dict of CPU tensors/arrays metadata,
# fit preprocessing and target RMS only forecast < DEV_CUTOFF, labels AVAILABLE
# < DEV_CUTOFF. Dev Jul-Sep2024 labels available<FIT_CUTOFF; calibration Oct-Dec
# labels available<TRAIN_CUTOFF; validation Jan-Jun labels available<VAL_CUTOFF.
# run_experiment(cache,output,seeds=SEEDS,device='cuda')->None:
# only systems calls GPU via launcher. Store raw/calibrated forecasts+checkpoint
# and manifests for each variant/seed. Zero/ridge/vol predictions preserved.
# learned_eval.py: evaluate_runs(run_root,baseline_path,output)->dict;
# exact common validation events, per asset+horizon MAE/pinball/interval/coverage/
# width; paired aligned UTC 336h moving-block bootstrap 1000 samples seed2026,
# cross-asset rows + forecasts of all models resampled together, mean three seeds
# for primary joint-minus-independent; disclose nominal ~13 independent blocks.
# phi4_model.py: Phi4ForecastModel(backbone,n_features=10,n_assets=2,hidden_size=None)
# forward(features[B,A,S,F],missingness,context_tokens=16,asset_ids=None)
# ->median,lower,upper [B,A,3]. All context numerical tokens followed by A readout
# query tokens; causal backbone readouts access all context. use_cache=False,
# no vocabulary logits, frozen backbone WITHOUT no_grad/detach; heads+encoder
# trainable. Exact actual Phi-4 only in feasibility job; fake tiny backbones in QA.
