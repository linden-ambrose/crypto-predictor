# Independent QA: exact LTC high-resolution features

Outcome: **PASS for feature implementation correctness after bounded integrity retry**
(2026-10-14). Initial FAIL is preserved by the overseer in the INITIAL report and
signed task state; finding F1 is now closed. This report does not promote a
real-data experiment or establish forecast performance.

## Scope and identity

QA task: `ltc-highres-qa-features`; producer task: `ltc-highres-features`.
Review worktree: `/home/linde/Desktop/crypto-predictor/.worktrees/router-qa`.
Owned report was reserved before execution. Independent reviewer did not author
or modify producer source. No GPU jobs, dependency changes, live orders or new
agents were used. The overseer alone maintains shared status.

Admission evidence: `runs/ltc-highres/ltc-highres-qa-features.route.json`, live
Fastino GLiDE recommendation. Requested identity: `gpt-6.1-sol`, medium reasoning.
Actual identity/tier communicated by overseer for this invocation: STANDARD
`gpt-6.1-sol`, medium. The route JSON itself still has null actual model/reasoning
fields; independently available runtime metadata has not been supplied here.
This is the current user-authorized exact high-resolution representation STANDARD
review/developer admission exception. Global advanced consequence floors remain
unchanged; this review must not be described as advanced.

Frozen reviewed SHA-256:

| File | SHA-256 |
| --- | --- |
| `crypto_predictor/highres_features.py` | `a6f6bde6c279248ba2d29424344f2312d7e9ccdef998b3bfc3f22b5743621993` |
| `tests/test_highres_features.py` | `c03d2e6f229e0a62643d9f70c559bdbf5039374c7880ef931e1a15bc6bef83db` |
| shared `crypto_predictor/highres_contracts.py` | `3491b88ba8897abb65557097410cf21d1f965fdb8685aa3865985d103c785113` |

These match the bounded retry producer snapshot supplied at admission. Reviewed shared contract and
root `runs/ltc-highres/interfaces.md`; read AGENTS.md, relevant architecture and
workflow instructions. Ingestion/model correctness and actual raw-cache coverage
are separate routed reviews, outside this feature report.

## Closed finding F1 and affected retry

The initial source loader accepted changed `mean.npy` despite a stale
preprocessing hash. This was a blocking FAIL, not a waived requirement. The
producer received a bounded admitted retry with new evidence; this review reused
unchanged numerical evidence and checked the persistence correction only.

Final loader hashes all eleven complete `.npy` files against the completion
manifest before accepting them as read-only memmaps. It checks canonical layout,
partition metadata, array-name set, shape and dtype for each payload, including
cross-array row dimensions. It recomputes preprocessing hash from mean/std/count
and layout; requires finite means/stds, positive stds and nonnegative fit counts.
The producer publishes the `complete` metadata marker last by atomic rename,
after flushing/writing all payloads. Interrupted or missing-manifest stores cannot
load. This is an atomic completion marker for process interruption, not a claim
of crash/power-loss durability or protection against an adversary rewriting all
payloads and trusted metadata. Such authentication is outside this cache-integrity
scope.

Producer final evidence: `runs/ltc-highres/features/tests-integrity-retry.log`,
**26 passed in 1.25 s**. Independent affected command, exit 0 in this worktree:

```text
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. /home/linde/Desktop/crypto-predictor/.venv/bin/python /home/linde/Desktop/crypto-predictor/runs/ltc-highres/qa-features/integrity_retry_check.py
```

Independent script/log: `runs/ltc-highres/qa-features/integrity_retry_check.py`
and `integrity-retry.log`. All eleven stored file SHA-256 values were computed
independently and matched. **17 rejection cases passed**: changed payload content
for each of the eleven files (including mean/features/labels), truncated features,
rehashed wrong scaler shape, rehashed wrong scaler dtype, rehashed modified mean
with stale preprocessing hash, absent completion manifest and modified canonical
layout. Thus the original mean-tamper reproduction is rejected, and shape/dtype
checks still reject malformed arrays even if their file hash is refreshed.

No remaining blocker in the reviewed feature implementation. Required actual
raw-cache coverage and production resource observations remain separately gated.

## Passing evidence

Initial numerical evidence was inspected and reused unchanged: `runs/ltc-highres/features/tests.log`
records **7 passed in 0.68 s**. The tests cover tiling/formulas, gaps, causality,
origin gates, fit-only normalization, strict labels, flattening and a direct oracle.
They do not test persisted-store tampering.

Independent command (run in the review worktree, exit 0):

```text
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. /home/linde/Desktop/crypto-predictor/.venv/bin/python /home/linde/Desktop/crypto-predictor/runs/ltc-highres/qa-features/independent_check.py
```

Full independent script/log: `runs/ltc-highres/qa-features/independent_check.py`
and `runs/ltc-highres/qa-features/checks.log`. These use seed 839 synthetic data,
no market-data fetching and temporary disk-backed stores. This initial log includes the successful reproduction of the old F1 failure;
the affected retry above closes it. The initial oracle was not rerun against a
script whose old expected loader behavior was intentionally changed.

The independent direct oracle checks every one of 880 buckets and ten fields:
first/last/min/max adjacent five-minute return, sum of valid adjacent returns,
sqrt(sum squared returns), mean log1p volume, return coverage, cache history
hours, and mean relative high-low range. Random returns, gaps, invalid negative
volume and inverted range are independently handled. Exact `(left,right]`
close boundaries assign all 17,280 return observations once. A predecessor close
is required for the oldest return; no missing-price gap is bridged. Empty numeric
fields are masked and zero, while coverage/history remain structural available
fields. Changing all future close values leaves earlier values and masks identical.

Fit-only population moments and counts match a direct independent missing-excluded
calculation over actual admitted fit origins. Standard-deviation threshold is
`1e-8`; missing standardized entries remain zero. Stores use chunked float32
features and bool masks in memmaps, source prefix/rolling summaries, no GPU.
RAM/disk preflight is present, and output caches refuse overwriting. Resource
estimates were inspected; production full-cache peak RAM/time is not measured here.

Independent label checks confirm exact 3/24/168-hour endpoint indices and prices,
endpoint strictly before each partition end, and missing endpoint masking. Every
unassigned row has zero targets and false valid-label masks; source implements
2025H2 this way rather than computing holdout outcomes. H2 is unavailable for
fitting, calibration, selection or scoring. The short synthetic partition fixture
exercises this mechanism without touching actual holdout data.

Source inspection plus producer tests confirm hourly origins, complete 60-day
grid/predecessor/current-positive-close gates, overall `.95` adjacent-return
coverage, disclosed overlapping exclusion counts, T+60 forecast availability,
and bucket-major 10 values then 10 missing flags yielding 17,600 inputs. The
NumPy flatten path is tested; torch implementation was inspected without launching
GPU or independently executing its path in this task.

Next bounded milestone: finish the separately admitted real-cache audit, then
consider the systems probe only after all required gates. Numerical passing
evidence was carried from the initial source hash
`0d47843d46c9869baa360a9e8014c6ee0106f3b710c02cf97bf3dbe907c497a3`
and initial test hash
`8a4e92d7e2a40ca467e3f04bfb5d2f2a91383c06494483c47d8722c89e8b9a78`;
formula/builder/normalizer/label behavior is unchanged in the persistence-only
correction. Affected persistence acceptance uses the final hashes above. Relevant
source/contract edits require renewed affected review. Real-cache coverage and selected-Phi-4 feasibility
remain separately gated; no full fitting is authorized by this report.
