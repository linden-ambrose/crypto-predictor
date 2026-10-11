# Prespecified learned-model training

Systems owned implementation `learned_train.py`; architecture authored separately
by model worker and reviewed independently by QA. All fits use the existing
immutable Coinbase arrays and retain the untouched Jul-Dec2025 holdout.

Training fit Jan2023-Jun2024 uses labels available strictly before Jul1.
Development Jul-Sep2024 uses labels available before Oct1 and chooses early
stop only. Calibration Oct-Dec2024 adjusts lower/upper residual quantiles only,
with labels available before Jan1. Validation Jan-Jun2025 is predicted once;
labels must be available before Jul1. Input means/std use observed training
features only and target horizon RMS uses matured training outcomes only.
Explicit missingness and origin validity pass to the model; zero imputation
in normalized space means training-average imputation.

Independent and joint variants have matched parameters and fixed Adam .001,
weight decay .0001, batch256, <=12epochs, patience3 and minimum improvement
.0001. Seeds7/19/31 only; no tuning. All six GPU fits passed finite gradients,
nonzero encoder gradients, finite losses and restored prediction parity atol1e-6.
Fitting took about20seconds combined; artifact serialization adds wall time.

Artifacts: main `runs/learned-attention/<variant>-seed<seed>/`, each with full
checkpoint, raw/calibrated predictions, manifest. Checkpoints preserve model,
optimizer, epoch, RNG state, preprocessing, target scales and calibration.
Manifests record exact split counts/endpoints, data version/provenance,
configuration, code hashes, Git/environment identity, development-loss history,
runtime, peak allocated/reserved VRAM and gradient norms. Failures persist separately.

Reproduce as systems worker only, from main repo, in permitted host context:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv-gpu/bin/python scripts/gpu_job.py -- .venv-gpu/bin/python -m crypto_predictor.learned_train --cache data/coinbase-pilot --output runs/learned-attention-new --device cuda
```

Do not overwrite prior runs. GPU launch requires inherited canonical main lock.
Calibration intervals expand to include the raw median; they are not full
probability distributions. Actual validation comparisons and paired bootstrap
belong to independently authored `learned_eval.py`, not development losses.
No performance, profitability, promotion or final-test claim follows from fits.

A post-fit metadata amendment exposed identical checkpoint RMS values in each
manifest for audit: [.0089977437356, .0258891992875, .0716761084729]. This did
not change any fit, checkpoint or prediction. The runner retains the exact
executed source hash `dbf9a11611e16ccc8a4a9937ff4f365ab8fef7cd8776fcc8d493b4701bedeb9d`;
checkpoint scales remain authoritative for evaluation. The proposed later
source edit adding this optional JSON field was abandoned to preserve source
parity with the actual six runs.
