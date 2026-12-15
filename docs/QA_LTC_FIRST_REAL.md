# Independent first real LTC artifact review

Outcome, 2026-10-13: **small CPU dataset/checkpoint/result arithmetic PASS; Phi4 failed-execution artifact correctness PASS**. Phi4 training itself failed to complete its first epoch/checkpoint; this PASS preserves that failure. No forecasting-skill validation or model/experiment promotion is granted.

Reviewer task `ltc-first-real-prediction-review`, linked producer `ltc-first-real-training`. Actual reviewer `/root/ltc_existing_evidence_qa`, STANDARD `gpt-6.1-sol`, medium effort, distinct from producer `/root/ltc_approval_consumer_systems`. Requested and actual identities recorded separately in main `runs/ltc-first-real/prediction-review.identity.json`; runtime session `01a136e7-a627-7750-bbd2-c6f6b4f0455f`, observation2026-10-13T20:57:17.179Z. GLiDE recommendation standard/qa/single/none. Signed `formal-prediction-review-exception.json` records explicit user task-scoped STANDARD review of derived LTC dataset/metric arithmetic and actual bounded GPU execution artifacts only. Logical normal advanced admission slots are not the actual reviewer. Global floors, model availability, permissions, fixed budgets and holdout rules remain unchanged.

Frozen producer report `.worktrees/systems/docs/LTC_FIRST_REAL_RESULTS.md` and identical main copy SHA256 `599a22a2b9e1a933f4d94e677f86398d302eae2f8571628af8589cd085515d14`. Its as-of unreviewed wording is preserved; this separate report supplies subsequent bounded artifact review. Prior formally registered raw-data/synthetic-GPU and consumer reviews plus unchanged loss checks reused; no suite or probe rerun.

## Small CPU evidence

Raw dataset version `4bd80fb1f99414adab71cd0b93b3aaa4cb6a933c3c718c1e0cb584f3fc28966a`; approved baseline SHA256 `3eae4eef52d8b2e2065d2105425adeeee1a5c3bbb2ef22f962739c170c6d0e69`. Saved learned predictions SHA256 `19b67e1baa3c3b37b68199f348c5eee57fd4dd5f01e210f7823d101b9ccf1d3c`; checkpoint `c456efbbfd84743d448f7df15ccee0c20153e610d55b83b923d65967a341ed82`.

Independently reconstructed numerical inputs using pre-holdout raw candles only; raw coverage/hash audit reused unchanged. Every learned and retained baseline record matches exact origin+h*3600 raw-close log target within1e-7, endpoint availability+60s strictly before July1 2025, fit cutoff July1 2024, validation availability in H1 2025 and the same dataset. Five model groups each contain12,528 identical events over4,176 complete origins. Learned raw/calibrated records total25,056; no duplicate events or mismatched target. Holdout candles were not used in numerical replay, preprocessing, calibration, predictions or metrics. Publication close+60s remains an assumption, not measured historical publication.

Saved checkpoint has finite trainable tensors, epoch4 and prespecified config identical to manifest. Fit-only means/std and matured target RMS scales independently reproduce exactly: [0.012419009219736066,0.033882505129055766,0.08537959849942896]. Fit-only initial centered variance also matches. CPU checkpoint reload reproduces all validation mean/sigma predictions within1e-6; maximum absolute difference 0. No fitting occurred in QA. Independent Q4-only residual/sigma .8 quantiles divided by normal80% critical value reproduce saved calibration factors exactly: [1.0265796184539795,1.1179336309432983,1.4196199178695679]. Raw and calibrated means are identical; only sigma is multiplied. Actual factor computation retains producer float32 prediction arithmetic; stored intervals equal mean±normal80% critical*sigma.

History contains seven complete epochs; applying point-loss-only min_delta .0001/patience3 selection yields epoch4, development point loss0.44871518029768337, then three stale epochs. Source confirms uncertainty loss is not checkpoint selector. One seed7/hidden32/batch256/Adam lr.001/wd.0001, cap12, variance floor1e-4, weight1, no shared clipping. Small first gradients are retained finite/nonzero, parameter count10726. Training1.976270072s, runner5.116561542s, wrapper5.170555712s; these timings have different boundaries.

Independent original-unit MAE/RMSE, proper Gaussian NLL including0.5*log(2*pi), mean sigma, nominal80% coverage/full width and interval score match every saved corresponding metric within1e-12. Baseline interval/point records have no Gaussian sigma/NLL fields; none are invented. Entire retained paired/bootstrap evaluation also reproduces exactly using the approved evaluator on independently checked records.

| Mode | h | MAE | RMSE | Gaussian NLL | Mean sigma | Coverage | Width |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| small-seed7-raw | 3 | 0.01163857 | 0.01704919 | -2.63724755 | 0.01302522 | 0.78711686 | 0.03338499 |
| small-seed7-raw | 24 | 0.03468566 | 0.04892127 | -1.49668733 | 0.03507815 | 0.73754789 | 0.08990892 |
| small-seed7-raw | 168 | 0.08877984 | 0.11166251 | -0.65799115 | 0.08131102 | 0.67313218 | 0.20840852 |
| small-seed7-calibrated | 3 | 0.01163857 | 0.01704919 | -2.65146707 | 0.01337143 | 0.79501916 | 0.03427235 |
| small-seed7-calibrated | 24 | 0.03468566 | 0.04892127 | -1.57325482 | 0.03921505 | 0.77322797 | 0.10051221 |
| small-seed7-calibrated | 168 | 0.08877984 | 0.11166251 | -0.77860996 | 0.11543074 | 0.81920498 | 0.29586089 |

Raw intrinsic floor diagnostic `(raw_sigma/fit_RMS)**2 <=1.01*1e-4` independently yields0/4176 at every horizon. Minimum standardized variance is0.67820614/0.66958431/0.67088476. Calibrated sigma is not used to diagnose intrinsic floor saturation.

Shared calendar336h moving blocks,1000 draws, seed2026,4176 calendar hours/no gaps yield nominal12.428571 blocks, described as about13; dependence can reduce effective information further. MAE small-minus-zero/trailing intervals include zero at all horizons. Ridge MAE differences3h/24h intervals exclude zero on the positive (small worse) side;168h includes zero. Other metric intervals are not all zero-containing. Raw/calibrated point errors are descriptively above zero/trailing at every horizon. Q4 scaling improves measured validation coverage, with greater width; one seed/window does not establish general calibration improvement, directional skill, profitability or statistical promotion.

## Phi4 failure evidence

Canonical systems shared-lock launch exited2 at2026-10-13T20:55:21.696862Z, `TrainingBudgetExceeded`, `incomplete_time_cap`. Actual `phi4/` directory contains only audit.json and failure.json: no checkpoint, manifest, predictions, calibration results or validation scores. Prescribed training cap is1800s in hash-matched approved source. Wrapper end-to-end1948.213062800s and runner failure1948.116420088s include loading/data/weight verification and initial frozen fingerprint overhead outside training timer. The artifact does not record exact training elapsed/start, microbatch counts, optimizer steps, partial gradients or retained history; no such values are inferred. No changed cap/subset, retry, substitute or probe relaunch.

Peak Torch allocated8,800,168,960 bytes, reserved9,095,348,224 bytes; final before-exit device used/total/free9396/12227/2371MiB, peak host RSS6,014,096KiB. Local weight verification, official frozen revision `2db69c1c3e91a05d2c64a3185acfbaf36f744e25`, NF4/double-quant/BF16 and batch1/accumulation256 are enforced by unchanged approved source; this failed-run artifact does not retain a new160-module observation. Prior observed synthetic probe remains separate and was not rerun. Exception occurs before post-training frozen fingerprint check and returned gradient/history report, so this failed real fit provides neither frozen post-training parity nor forecast metrics. Artifact correctness PASS cannot convert failed fit into success or support a Phi4/small forecast comparison.

## Actual QA command, logs and errors

Commands ran in `/home/linde/Desktop/crypto-predictor/.worktrees/router-qa`; targeted reads covered current STATUS, frozen results, manifests, execution/failure/log records, source callsites, runtime identities and signed exception.

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /home/linde/Desktop/crypto-predictor/.venv/bin/python /tmp/ltc_first_real_qa.py > /home/linde/Desktop/crypto-predictor/runs/ltc-first-real/prediction-independent-qa.log 2>&1
```

Final exit0, approximately4.99s. Exact diagnostic retained main `runs/ltc-first-real/prediction-independent-qa.py`; JSON log stores full recomputed metrics, hashes, parity, scales, factors and floor statistics. Initial diagnostic exit1 assumed baseline Gaussian fields existed as null and raised `KeyError: gaussian_nll`; preserved in prediction-independent-qa-attempt1.log. Corrected reviewer schema check accepts absent fields as unavailable; producer artifacts unchanged. No failed correctness assertion after correction. No fit, GPU, network, broad/loss test suite, final-holdout score or source/report-producer edit.

## Hash-bound artifacts and source

All paths relative to main root; hashes independently recomputed. Runner and dependencies match exact reviewed source and manifest lineage.

| File | SHA256 |
| --- | --- |
| `.worktrees/systems/docs/LTC_FIRST_REAL_RESULTS.md` | `599a22a2b9e1a933f4d94e677f86398d302eae2f8571628af8589cd085515d14` |
| `docs/LTC_FIRST_REAL_RESULTS.md` | `599a22a2b9e1a933f4d94e677f86398d302eae2f8571628af8589cd085515d14` |
| `runs/ltc-first-real/small/manifest.json` | `e741a0efd3118571f606e054667b6cde405227b5ff23e8346c63da989b568cf5` |
| `runs/ltc-first-real/small/evaluation.json` | `dc856bfcd3d0b922c22621965bad1f483a1c757fcff330fbd2485165e2a19d68` |
| `runs/ltc-first-real/small/predictions.jsonl` | `19b67e1baa3c3b37b68199f348c5eee57fd4dd5f01e210f7823d101b9ccf1d3c` |
| `runs/ltc-first-real/small/checkpoint.pt` | `c456efbbfd84743d448f7df15ccee0c20153e610d55b83b923d65967a341ed82` |
| `runs/ltc-first-real/small/audit.json` | `49afaec6570727914bb34f4d91259c634e312ba5c9c4a1ea76dc578fdb058ac6` |
| `runs/ltc-first-real/small-execution.json` | `595139c3e5435f9b44009e8ae618097ba9aacb49d1cfff96566dce5900ad402a` |
| `runs/ltc-first-real/phi4/audit.json` | `49afaec6570727914bb34f4d91259c634e312ba5c9c4a1ea76dc578fdb058ac6` |
| `runs/ltc-first-real/phi4/failure.json` | `4a1b427bebb8432d63243977408c32f59c0d354ef9e91de8d9e971c5593b45c5` |
| `runs/ltc-first-real/phi4-execution.json` | `8c8cbd090377b37750f07d46a43b86d0548aad42a47c7025a46e2aae20e71d99` |
| `runs/ltc-first-real/gpu-execution.json` | `5711285789c4db27c2a74e03666a2129568e790569477cff773f80d0caab8e85` |
| `runs/ltc-first-real/gpu.route.json` | `d01f98346cb20c11a39fea20a71c5b5fd6a0a3532c4a1a0bc3290240a4e3731b` |
| `runs/ltc-first-real/run_training_once.py` | `97d0f37c7696bafaf8e0ccf31850bbacfb9b0654b45f837745eee6730cbd9e8e` |
| `runs/ltc-first-real/approved_training_once.py` | `d595b37cc8635ca6961014eb2b9f28b0d1c3dbe82545a5190465043068294797` |
| `crypto_predictor/ltc_mean_variance.py` | `3707072bc58d7db1f5aacefe2c677e67e8f938dee413ec689ac3089a67f3d646` |
| `crypto_predictor/mean_variance.py` | `72bebfbe0602fab84ccc1f16dbc94ad6f62bf4629118d56d80a8fb64fd075ba0` |
| `crypto_predictor/learned_model.py` | `9623b8c525ffbce87e747e3e1fc53453d39a2fbb0dacc9ded6fd3fe94c3e6091` |
| `crypto_predictor/phi4_model.py` | `648b7a89322fc1aaf09162ec8289a886d60ef9470bc38a844e845f1eb22800fb` |
| `crypto_predictor/learned_train.py` | `dbf9a11611e16ccc8a4a9937ff4f365ab8fef7cd8776fcc8d493b4701bedeb9d` |
| `crypto_predictor/ltc_pilot.py` | `599d6da8f3ba7a9fc0d9479219bea2f43fa675202cc959bbf26d9a12f73a660f` |

## Remaining scope and gate

No blocking artifact-correctness finding. Overseer must register this exact linked report. Read and HMAC-verified the distinct `experiment_outcome` event in main `runs/task-router/events.jsonl` at2026-10-13T20:57:00.194165Z: task ltc-first-real-training, variant phi4, experiment_success false, TrainingBudgetExceeded/incomplete_time_cap, actual_job_attempts1, retry_scheduled false, outcome_report_complete true. Verification used existing Router._mac on the retained event with no ledger mutation, exit0; log `runs/ltc-first-real/prediction-independent-qa-failure-event.log`. Completed producer report/task and failed experiment execution are distinct; artifact PASS does not rewrite failure. Real forecasting/model promotion remains unapproved. Phi4 feasibility under this full fixed budget remains blocked by incomplete first epoch; no additional GPU launch or budget change follows from QA. Final holdout stays untouched. Relevant edits invalidate affected approval; future experimental decisions require separately authorized scope and review.
