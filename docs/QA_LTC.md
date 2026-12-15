# Independent LTC-only QA, 2026-10-12

**Implementation correctness: PASS for the exact scope below. Actual LTC data audit,
forecast skill and experiment promotion: BLOCKED / unverified.** No real LTC
model was fitted, no real LTC validation metrics were produced, and final
July–December 2025 outcomes were not scored. Synthetic checks are not evidence
of predictive performance, profitability, or incremental Phi-4 value.

## Scope and independent reviewer

Task `ltc-final-qa`, linked to `ltc-integration`; isolated worktree
`.worktrees/router-qa`. Reviewer owned only `tests/test_ltc_qa.py` and this report.
Read the approved `runs/ltc-scope/qa-route.json` handoff, architecture, workflow,
LTC-only specification, data evidence, changed ingestion/feature code and the
complete new entrypoint, plus reused training, baseline and evaluation callsites.
The report covers the LTC implementation and scope documents, not an actual
Phi-4 LTC training experiment or unrelated routing changes.

Requested identity: `gpt-6-astra`, reasoning `high`, from the approved handoff.
Observed identity: `gpt-6-astra`, reasoning `high`, independently read from
the runtime turn context of session `01a131f7-cc39-7ac2-b1a0-6d8b203ca127`.
The separate invocation record is in `runs/ltc-scope/events.jsonl`; requested
identity alone was not used as evidence of execution identity. No network requests, GPU
jobs, dependency changes, live orders, or paid provider calls were made by QA.

## Checks and findings

No blocking correctness finding in the reviewed code. The review verified:

- Explicit LTC-only loader calls and cache-universe guards preserve legacy
  defaults; exact endpoints and unavailable-origin/endpoint masks remain intact.
  Independent numerical checks compare target values with raw fixture closes
  and verify future candle changes cannot modify earlier features/masks.
- Every fitting/development/calibration/validation partition purges both label
  endpoint and assumed availability strictly before its own cutoff. Boundary
  equality is excluded. Publication latency remains an unobserved 60s assumption.
- Baseline fitting excludes July–September development and labels not matured
  by July. Ridge preprocessing uses only allowed fit rows; its interval residuals
  use October–December. Learned preprocessing and target RMS use matured fit
  data; independent means/std/RMS calculations agree. Development loss alone
  selects the checkpoint, and calibration uses only its dedicated partition.
- Poisoning validation outcomes and holdout features/outcomes cannot change a
  real tiny synthetic CPU fit's model state, selected history, calibration
  adjustments, or raw/calibrated forecasts. Nonzero encoder gradients and
  checkpoint reload parity pass. Outcome poisoning cannot alter the holdout
  availability-only audit, whose matured-label field remains null.
- Common complete validation origins are enforced across all models and three
  horizons. Saved-record validation rejects wrong assets, late availability,
  holdout forecasts, mismatched fit cutoffs, duplicate/mismatched events,
  nonfinite or unordered intervals, and target/dataset disagreement.
- Independent scalar formulas reproduce MAE, three pinball losses, their mean,
  interval score, coverage and width from saved synthetic baseline and learned
  predictions. The evaluator hashes both prediction files. Shared 336-hour
  calendar blocks, 1000 draws and seed2026 retain calendar gaps and paired
  horizon/model comparisons. This verifies formulas, not real market results.
- Audit failure persists evidence before any fitting, rejects inadequate
  coverage/gaps/boundaries, and fresh run/output paths prevent artifact overwrite.
  Source/data identifiers, configuration and chronological boundaries are saved.

## Executed verification

Commands ran only in the QA worktree with the existing main CPU environment:

```bash
/home/linde/Desktop/crypto-predictor/.venv/bin/python -m pytest -q tests/test_ltc_qa.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /home/linde/Desktop/crypto-predictor/.venv/bin/python -m pytest -q
```

Focused: **9 passed in 2.51s**, `runs/ltc-scope/qa-focused.log`.
Final integration suite: **331 passed in 9.91s**,
`runs/ltc-scope/qa-full-suite.log`. The final suite includes the final QA test
source after removal of a no-op statement. No implementation changes were
needed. Existing unchanged ingestion evidence is `data-tests.log` (20 passing
checks); existing LTC entrypoint tests contribute 9 checks to the full suite.
The added tiny fits cap training at one epoch and use synthetic data only.

## Real-data evidence and remaining gates

Inspected the actual immutable failure artifact:
`data/coinbase-ltc/raw/failure_4f21afea6e574420b5e755571e5b0524.json`.
It records attempt1 at `2026-10-12T21:07:46.143103Z`, the LTC-USD Coinbase
3600-second request for Jan1–2,2023, no HTTP status and
`<urlopen error [Errno -2] Name or service not known>`.
The corresponding traceback is `runs/ltc-scope/data-sample.log`.
No LTC `manifest.json` or real LTC prediction artifacts existed when reviewed.

Therefore the actual 2023–2025 coverage, gaps, candle validity, data version,
label counts, real model/calibration behavior and out-of-sample scores are
**unverified**. The dataset has not passed QA. A successful acquisition must
first be followed by an independent audit against immutable raw evidence.
Only a passing actual-data gate admits the bounded CPU experiment; saved real
predictions and exact targets then require independent reproduction/review.
The later Phi-4 comparison additionally needs its separately approved systems
packing/memory/gradient probe. Existing BTC/ETH results and historical Phi-4
feasibility do not establish LTC skill. No experiment is promoted here.

## Final reviewed source identity

All ten approved handoff hashes matched both this worktree and the main
checkout at review. Reused callsites/contracts and the independent QA test
are additionally identified below. Relevant edits invalidate the affected
approval and require renewed review; unrelated prose does not require
repeating the complete suite.

| File | SHA-256 |
| --- | --- |
| `README.md` | `b9f9f18e29ebbbdc86adf3702f07418b2a18b4753f5bd1ce57ceda5544de95c8` |
| `crypto_predictor/coinbase.py` | `0a7c2eb24e9174b2a853beb79ac837bf2807eca69f64b442d59599db32bce7a4` |
| `crypto_predictor/ltc_pilot.py` | `599d6da8f3ba7a9fc0d9479219bea2f43fa675202cc959bbf26d9a12f73a660f` |
| `crypto_predictor/real_features.py` | `b8f7eab025e921f15756e7b642adcc940fca061c9afb21d7b09689cecf31c145` |
| `docs/ARCHITECTURE.md` | `fb11046f2ded1c38cd9b40b8f82276631b0ea2709c4a69c8d821ed85364fdffe` |
| `docs/LTC_DATA.md` | `3474d8134d46e7c8c2ed03c7d30ec98b15724be6515f5467d60b5bf2b8d75df7` |
| `docs/PHI4_TOKEN_SPEC.md` | `66a0e5df842890e72eb7d49acf756fe8ce383ab2acad7b268adb2d3407b52a0f` |
| `docs/experiments/LTC_ONLY.md` | `dd0bdf6c0cac1139de4bc157fb20939f2496d0f05249eb253cfeebbd98d40b5c` |
| `tests/test_ltc_data.py` | `5305b02da5214ae3d4f153ea91c5397080c9df4f48a503d4bec0b10121962cbe` |
| `tests/test_ltc_pilot.py` | `e9316e7fdb22bc731c62a06afcca7827ec2b5e2389187962404dea8931947d53` |
| `crypto_predictor/real_baselines.py` | `2d412c649a15bcba54da2af73b13607acc429744ff31ec632b76201ac44cac02` |
| `crypto_predictor/learned_train.py` | `dbf9a11611e16ccc8a4a9937ff4f365ab8fef7cd8776fcc8d493b4701bedeb9d` |
| `crypto_predictor/learned_model.py` | `d2031344fc1e60bd29d094d73b6e4fbb50d255d245de929155a70d4a320c38fc` |
| `crypto_predictor/learned_eval.py` | `178a75b8544bf55018bec283d6388982f2c8017923d39c657f224270f1fee665` |
| `crypto_predictor/pilot_contracts.py` | `61c1b6149a544d08b48f21d7562636bf2ad41fd7c04d37f0e810235ec3a0d8f2` |
| `crypto_predictor/experiment_contracts.py` | `cb3c2c6873109c33351dad0fdb083f44b18e297bb40e1a6bcb6fcf08085b66b4` |
| `tests/test_ltc_qa.py` | `02c9e0414a4883de828181f9e11d2fdcf98d2644273dc393ac45d745c0aa2565` |

## Overseer status review

Read the final main `docs/STATUS.md` directly, including the active LTC scope
and final integration outcome. Its implementation PASS, actual data/prediction
BLOCKED, preserved holdout and next bounded acquisition/audit steps agree with
this review. Earlier in-progress handoff entries are superseded by that final
outcome. The reviewer did not copy or edit STATUS.

Final STATUS SHA-256:
`06a5412c2940007007076f0d00dd50c7d3b11dba19ccf70766014ac50fd1f1d8`.
