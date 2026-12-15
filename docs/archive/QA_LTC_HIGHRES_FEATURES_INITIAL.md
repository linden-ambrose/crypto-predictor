# Independent QA: exact LTC high-resolution features

Outcome: **FAIL** (2026-10-14). Persistence integrity is blocking; the numerical
representation and chronology checks below pass. This report does not promote a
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
| `crypto_predictor/highres_features.py` | `0d47843d46c9869baa360a9e8014c6ee0106f3b710c02cf97bf3dbe907c497a3` |
| `tests/test_highres_features.py` | `8a4e92d7e2a40ca467e3f04bfb5d2f2a91383c06494483c47d8722c89e8b9a78` |
| shared `crypto_predictor/highres_contracts.py` | `3491b88ba8897abb65557097410cf21d1f965fdb8685aa3865985d103c785113` |

These match the route's frozen producer snapshot. Reviewed shared contract and
root `runs/ltc-highres/interfaces.md`; read AGENTS.md, relevant architecture and
workflow instructions. Ingestion/model correctness and actual raw-cache coverage
are separate routed reviews, outside this feature report.

## Blocking finding F1: persisted store integrity is not enforced

`load_store` compares the metadata layout hash, then memory-maps all arrays
without recomputing preprocessing integrity or validating stored array shape,
dtype and cross-array dimensions. It also has no persisted payload digest for
features, masks, labels or origins. Its read-only mappings do not prevent prior
corruption or external file replacement.

Independent reproduction built a store, replaced `mean.npy` with the same array
except `mean[0,0] += 1`, and called `load_store`. Loading succeeded. Recomputing
SHA-256 from the loaded mean/std/count/layout produced a digest different from
`metadata['preprocessing_hash']`; this inconsistency was neither detected nor
rejected. The changed scaler would silently contradict the recorded preprocessing
and stored standardized features. This fails the required hash-integrity gate.

Require bounded producer correction: persist and verify integrity for relevant
store payloads (including preprocessing); validate the exact schema and coherent
array dimensions/dtypes before accepting a store. Reject altered mean, feature,
mask and label payloads and malformed shapes. Add focused corruption/schema tests.
No broad feature rewrite is indicated. Relevant source edits need renewed affected
review with updated hashes; unchanged formula evidence can be retained.

## Passing evidence

Producer evidence was inspected and reused: `runs/ltc-highres/features/tests.log`
records **7 passed in 0.68 s**. The tests cover tiling/formulas, gaps, causality,
origin gates, fit-only normalization, strict labels, flattening and a direct oracle.
They do not test persisted-store tampering.

Independent command (run in the review worktree, exit 0):

```text
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. /home/linde/Desktop/crypto-predictor/.venv/bin/python /home/linde/Desktop/crypto-predictor/runs/ltc-highres/qa-features/independent_check.py
```

Full independent script/log: `runs/ltc-highres/qa-features/independent_check.py`
and `runs/ltc-highres/qa-features/checks.log`. These use seed 839 synthetic data,
no market-data fetching and temporary disk-backed stores. Exit 0 means the checks
and tamper reproduction ran as specified; it does not override the FAIL above.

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

Next bounded milestone: producer persistence-integrity correction and renewed
independent corruption/schema review. Numerical passing evidence remains scoped
to the frozen hashes above. Real-cache coverage and selected-Phi-4 feasibility
remain separately gated; no full fitting is authorized by this report.
