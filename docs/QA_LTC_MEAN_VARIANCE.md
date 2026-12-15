# Independent LTC mean/variance implementation review

Outcome: **PASS, exact loss/head and direct integration scope only**, 2026-10-13.
Reviewer task `ltc-mean-variance-review`; producer task `ltc-mean-variance-model`.
This passes the frozen implementation and static synthetic probe callsite. It does
not approve a dataset, real-data fit, measured experiment, predictive performance,
or host GPU permission. Relevant source edits require renewed review.

Actual reviewer `/root/ltc_mean_variance_qa`, STANDARD `gpt-6.1-sol`, medium effort,
distinct from producer `/root/ltc_mean_variance_impl`. Requested and runtime-observed
identities are recorded separately in main `runs/ltc-mean-variance/review.identity.json`
and `model.identity.json`; reviewer runtime session
`01a1367b-74e6-7843-bd70-eb291712fd0c`. The user's explicit exception covers this exact
loss/head, direct integration and developer admission. `review-exception.json`,
`scoped-config.json`, `ltc-mean-variance-review.route.json` and signed
`formal-review-exception.json` retain the policy/identity evidence. Normal requested
advanced policy slots are not the actual review tier. Global floors and permissions
remain unchanged; this STANDARD exception does not transfer to the data audit or
experiment gate.

## Frozen reviewed files

Review commands ran in `/home/linde/Desktop/crypto-predictor/.worktrees/router-qa`.
These six candidate hashes match the producer's frozen snapshot:

| File | SHA256 |
| --- | --- |
| crypto_predictor/mean_variance.py | 72bebfbe0602fab84ccc1f16dbc94ad6f62bf4629118d56d80a8fb64fd075ba0 |
| crypto_predictor/learned_model.py | 9623b8c525ffbce87e747e3e1fc53453d39a2fbb0dacc9ded6fd3fe94c3e6091 |
| crypto_predictor/phi4_model.py | 648b7a89322fc1aaf09162ec8289a886d60ef9470bc38a844e845f1eb22800fb |
| crypto_predictor/ltc_mean_variance.py | 9e562400ca8609f36298ee50c80a2bded34af3fec675022ed229a6071a97fa48 |
| tests/test_mean_variance.py | c9e472856e8cddac3e976925aedf8646251e4becc25806f389ab874c78806997 |
| tests/test_ltc_mean_variance.py | c7a0a5aad1e82cc473f1961624e344e5e12d9448c374735a729a067143884402 |

## Checks actually run

All commands exited 0. Absolute log paths below are under main
`/home/linde/Desktop/crypto-predictor/runs/ltc-mean-variance/`.

1. `/home/linde/Desktop/crypto-predictor/.venv/bin/python -m pytest -q tests/test_mean_variance.py tests/test_ltc_mean_variance.py tests/test_learned_model.py tests/test_phi4_model.py tests/test_phi4_natural_context.py`
   — **46 passed in 3.57s**, `qa-tests.log`.
2. `/home/linde/Desktop/crypto-predictor/.venv/bin/python -m pytest -q tests/test_learned_training.py`
   — **4 passed in 2.24s**, `qa-legacy-training.log`.
3. `PYTHONPATH=. /home/linde/Desktop/crypto-predictor/.venv/bin/python /home/linde/Desktop/crypto-predictor/runs/ltc-mean-variance/qa_adversarial.py`
   — **PASS**, `qa-adversarial.log`; retained independent diagnostic source
   `qa_adversarial.py`. It derives the variance gradient analytically, checks both
   descent directions, compares five Adam steps with uncertainty weights 0 versus
   10000, and checks extreme rho with masked nonfinite entries.

No failed commands/tests in this review; no GPU jobs, network calls, real-data fits,
or producer source edits. Existing producer/failure artifacts remain intact.

## Findings

No blocking correctness findings in the reviewed scope. Point loss is exactly
`0.5 * mean((y-mu)^2)` over valid entries. The uncertainty residual is detached;
variance-head input is separately detached. Variance has disjoint parameters and
cannot weight, cancel or clip mean/feature gradients. The independent Adam check
found mean and feature parameters bit-identical across five steps even with a
10000-fold uncertainty coefficient. Analytic uncertainty derivative is
`0.5 * sigmoid(rho) * (1/v - residual^2/v^2)`, giving the required descent directions.

Mask selection precedes float32 arithmetic; invalid NaN/Inf entries yield zero
gradients, empty valid batches and nonfinite valid values fail explicitly. Softplus
plus positive floor, stable inverse initialization, fit-target empirical variance,
separate head parameters and absence of joint clipping satisfy the specification.
Synthetic heteroscedastic learning succeeds; this is a correctness diagnostic.
Legacy quantile defaults and frozen-backbone gradient flow pass regression checks.

Static pipeline review plus synthetic integration checks confirm fit-only matured
RMS scales, centered variance initialization without target mean subtraction,
fit-only feature normalization, dev-point-only checkpoint selection, saved scales
and floor, checkpoint parity, calibration-only sigma factors, unchanged means,
and holdout exclusion. Proper Gaussian NLL includes its constant and is reported
separately from the training surrogate and existing quantile/interval metrics.
Strict baseline/event/dataset/chronology matching precedes fitting; comparisons
reuse paired calendar 336-hour blocks, 1000 draws, seed 2026. The exact real count
of 4176 origins was not independently reproduced here because data approval and
real-data execution are outside this exception.

The real Phi4 path checks the fixed official revision and local weight hashes,
NF4/double quantization/BF16, and inherited project lock. Training forward is
differentiable through frozen weights; no `no_grad` wraps it. Natural ordered
three scale tokens precede the LTC query. CPU fake-backbone exact probe passes
encoder/mean/variance gradients and updates, frozen fingerprint and checkpoint
parity. Real quantized GPU feasibility remains unmeasured by this review.

## Systems probe bridge and remaining gates

Static review of main `runs/ltc-mean-variance/approved_gpu_once.py`, SHA256
`61e98784387ef08655bc7fe88f43a536046c07833c6bfa46c8f86e94ca69cab2`, confirms its fixed
command invokes `scripts/gpu_job.py --nonblocking -- ... -m crypto_predictor.ltc_mean_variance --probe`
with local weights and a synthetic output directory. It requires signed current
loss-producer approval, applies router guards, rejects effective developer tiers
other than STANDARD, records existing systems runtime identity, and uses the
shared project lock. No cache, baseline or real-target fitting arguments are passed.
The probe verifies observed NF4/BF16 modules and gradients/updates/fingerprint/parity;
it reports synthetic status without predictive claims.

This bridge supplies host approval context only at the separately approved fixed
command boundary; static PASS does not supply that permission. Only the systems
worker may execute it. Before any real fit, the signed independent data audit must
be approved and match dataset/baseline/source fingerprints; the present unapproved
data gate blocks fitting. Experiment promotion requires its separate review.
The 1800-second Phi4 cap may end before a complete epoch and explicitly records
`incomplete_time_cap`; no equal-budget or market-skill conclusion follows.
