# Independent review of existing LTC data and GPU evidence

Outcome, 2026-10-13: **data and retained baseline evidence PASS; retained GPU synthetic feasibility evidence PASS**. Producer task `ltc-real-cache-baselines`; linked reviewer task `ltc-existing-evidence-review`. This is artifact approval for those two bounded scopes, not approval of a real learned experiment or predictive-performance promotion.

Actual reviewer `/root/ltc_existing_evidence_qa`, STANDARD `gpt-6.1-sol`, medium effort, distinct from original data producer `/root/ltc_real_cache_baselines_eaa1a228` and GPU systems actor `/root/ltc_gpu_probe_preparation_593a6c3b`. Requested STANDARD identity and actual runtime identity are separate evidence; the overseer records runtime observation. Route admitted GLiDE standard/qa/single/none. The user explicitly authorized this task-scoped STANDARD exception for dataset and retained GPU artifact review. The normal logical advanced policy slot is not an actual advanced reviewer, and global floors remain unchanged. Existing loss/head PASS in `docs/QA_LTC_MEAN_VARIANCE.md` is reused unchanged; its suite was not rerun.

## Frozen data identity

Raw dataset version: `4bd80fb1f99414adab71cd0b93b3aaa4cb6a933c3c718c1e0cb584f3fc28966a`.

Baseline prediction SHA256: `3eae4eef52d8b2e2065d2105425adeeee1a5c3bbb2ef22f962739c170c6d0e69`.

Exact original frozen producer report `.worktrees/data/docs/LTC_RESUME_DATA.md` SHA256: `32d5379e214572978651ec3d06f5968c207c1bbc88d2915cc1f62824f8e1bb5a`. This review binds the original report bytes, not an edited replacement.

Coinbase Exchange LTC-USD hourly UTC cache, 2023-01-01 inclusive to 2026-01-01 exclusive. Independently rehashed every raw response and recomputed manifest dataset version: 110 pages, 26,294 unique observed candles, 109 identical overlap rows, 26,304 expected hours, ten unavailable hours. Page URL/product, HTTP200 and granularity provenance agree. Missing open times are 2023-03-04 17:00–21:00 UTC and 2025-10-25 16:00–20:00 UTC. No conflicting duplicate or nearby-price replacement was found. All-NaN missing raw candles and explicit masks preserve unavailable endpoints; feature imputation is separate from price/label availability.

Historical publication timing is unobserved. Close+60 seconds is an explicit assumption and cannot establish observed real-world availability. Cache acquired in October2026 preserves retrospective provenance, not a contemporaneous publication archive.

## Data and baseline checks

Independent raw timestamp enumeration reproduces all period coverage and strictly matured exact 3/24/168-hour label counts:

| Period | Observed origins | Matured labels 3/24/168h |
| --- | ---: | --- |
| fit Jan2023–Jun2024 | 13122 | 13116 / 13093 / 12949 |
| dev Jul–Sep2024 | 2208 | 2205 / 2184 / 2040 |
| calibration Oct–Dec2024 | 2208 | 2205 / 2184 / 2040 |
| validation Jan–Jun2025 | 4344 | 4341 / 4320 / 4176 |
| holdout availability only | 4411 | not computed |

All boundaries observed; maximum missing stretch five hours; coverage exceeds95%. Final raw close at2026-01-01 has assumed availability after the bound, explaining 26,303 forecast origins versus26,304 raw grid candles. Labels use `log(close(origin+h*3600)/close(origin))`, both exact observed endpoints, assumed endpoint availability+60 seconds strictly before each period cutoff. Fifteen pre-holdout missing-endpoint cases remain masked. No holdout target value or score was computed by this reviewer: feature/label arrays were constructed from pre-holdout candles only; holdout raw bytes were hashed and timestamp presence counted.

All37,584 retained records independently match raw-close targets within1e-7 and valid chronology. Each of three models has12,528 identical events over4,176 origins, all three horizons once; model dataset IDs/targets agree and duplicates are absent. Fit cutoff July1 2024; training/calibration cutoff January1 2025; validation endpoint availability strictly before July1 2025. Counts and dataset/source hashes agree with retained artifacts.

Without refitting, independently recomputed each horizon's saved ridge imputation mean and standard deviation from matured fit-only features, applied retained coefficients to reproduce every saved ridge validation center within1e-12, and recomputed calibration-only residual .1/.9 quantiles within1e-12. Ridge fit counts13116/13093/12949 and calibration counts2205/2184/2040 match saved state. Dev excluded; no post-dev refit or validation-selected calibration. Static review plus pre-holdout `prepare_data` confirms fit-only feature normalization and matured horizon RMS scales, no target mean subtraction. These scales are diagnostics, not newly fitted model parameters.

Independent MAE, RMSE, interval score, coverage, width and three-quantile loss reproduce saved metrics within1e-12 for all nine model/horizon rows. RMSE is retained in data-baseline-verification.json; evaluation.json stores MAE/pinballs/quantile/interval metrics, not RMSE. Baseline alpha10 and nominal80% are fixed. Zero-return zero-width intervals are a point baseline; trailing volatility uses causal24h population std and sqrt(h); ridge calibration uses October–December only. Bootstrap is null for this baseline-only result: no learned comparison, inferential superiority or profitability follows from these descriptive overlapping-label metrics.

## Retained GPU evidence

Actual systems command via shared `/home/linde/Desktop/crypto-predictor/.gpu.lock` exited0; log confirms lock and local six-shard loading. GPU systems identity above is actual STANDARD gpt-6.1-sol/medium from gpu.identity.json. gpu.route.json has null actual fields before observation; it is not substituted for runtime proof. gpu-worker-outcome.json separately records successful GPU execution and later failed worker handoff/account limit. That handoff failure is not a CUDA/probe failure. No relaunch occurred in this review.

One synthetic optimizer step on retained official Phi4 revision `2db69c1c3e91a05d2c64a3185acfbaf36f744e25`, actual Phi3Model hidden backbone, no vocabulary logits. All160 observed Linear4bit modules report NF4, BF16 compute and nested double quantization. Local-only loading verifies official revision, required files and local hashes before load. Numerical encoder, mean head and variance head gradients are finite and nonzero; all nine trainable tensors update. Example gradient norms: encoder.weight28.7426376, mean-head.weight1363.76636, variance-head.weight0.45700344. Frozen full named-parameter SHA before and after is identical: `dce0a6bae79aecec4085dd026f8a2599022e427b6f2fd5ce811f9f60dd04ecde`. Fingerprint hashes every named parameter byte; it is not a separate assertion about arbitrary non-parameter buffers.

CPU `torch.load(map_location="cpu")` of retained checkpoint confirms seven top-level fields, nine finite trainable tensors, no backbone tensors, encoder shape5120x20, separate three-output mean and variance heads, output_mode mean_variance, floor1e-4, official revision and fixed synthetic target RMS scales[.03,.06,.15]. Static hash-matched probe source saves checkpoint, creates a fresh wrapper sharing the frozen backbone, restores saved trainable state/floor and compares original-unit mean/sigma predictions with rtol0/atol1e-4 before successful probe JSON emission. Thus retained exit0 supports checkpoint parity; this reviewer did not rerun quantized forward or load/dequantize backbone weights. No separate prediction arrays are saved for an independent CPU numerical replay.

Observed synchronized step wall1.267378454s; forward0.662566495s, backward0.463504164s, optimizer0.102360981s. Load/verification123.605665954s; probe entry through loading/fingerprints/step/parity153.829128107s, excluding final JSON write. Peak overall allocated8,799,587,328 bytes, reserved9,489,612,800 bytes; step allocated8,507,205,120 bytes. After-step device snapshot used9719MiB/free2048MiB of12227MiB. These are one-step feasibility measurements, not full-run throughput/memory guarantees. Ordered distant/intermediate/recent numerical tokens precede one LTC query; source honestly records learned scale IDs without explicit elapsed-duration encoding. No richer historical attention or elapsed encoding claim is made.

## Commands and review evidence

All commands ran from `/home/linde/Desktop/crypto-predictor/.worktrees/router-qa`. Targeted cat/sed/rg reads inspected AGENTS, architecture QA/data/GPU rules, WORKFLOW, current STATUS, experiment specifications, original report/verifier, data source and archived GPU source/logs. One initial combined read referenced nonexistent baselines.py and exited2; corrected read used real_baselines.py. No production source changed.

Independent diagnostic actually run:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /home/linde/Desktop/crypto-predictor/.venv/bin/python /tmp/ltc_existing_qa.py > /home/linde/Desktop/crypto-predictor/runs/ltc-mean-variance/existing-evidence-qa.log 2>&1
```

Final exit0, approximately4.88s. Exact final diagnostic retained as main `runs/ltc-mean-variance/existing-evidence-qa.py`, SHA256 `a6c6b6c337b0957f377224ec50ecaafa4cf6a23cb98ea31b526eaa174c446185`. Successful JSON log retains full recomputed metrics, scales, counts, checkpoint shapes and hashes. Initial diagnostic exit1 (`KeyError: rmse`) incorrectly assumed evaluator schema contained RMSE; preserved in existing-evidence-qa-attempt1.log. Only QA diagnostic was corrected to compare RMSE with retained worker verification and other metrics with evaluator. This was a reviewer schema assumption, not a producer failure.

No loss-suite rerun, network call, data fetch, model fit, GPU launch, source edit, final-holdout score or order was performed. No external web lookup was needed for this local-artifact review.

## Hash-bound source and artifacts

Paths below relative to main project root; every listed file was independently hashed. Data source hashes match baseline manifest; GPU source hashes match probe JSON and reused loss/head approval.

| File | SHA256 |
| --- | --- |
| `.worktrees/data/docs/LTC_RESUME_DATA.md` | `32d5379e214572978651ec3d06f5968c207c1bbc88d2915cc1f62824f8e1bb5a` |
| `data/coinbase-ltc/manifest.json` | `fec15f0fd65987a775daa847aea29141fe7d4d5c5d658b1fb68ce63e9fbedd15` |
| `runs/ltc-resume/data-audit.json` | `49afaec6570727914bb34f4d91259c634e312ba5c9c4a1ea76dc578fdb058ac6` |
| `runs/ltc-resume/data-baseline-verification.json` | `5b8ba15e3c2e13b7822de2f8619018d2fb5b0acac531dea9af48fedfa347af08` |
| `runs/ltc-resume/verify_data_baselines.py` | `5ff71656500b47c34b25fa4b1f5695f75404aeddf771494a40b652e34ee5851a` |
| `runs/ltc-resume/baselines/manifest.json` | `137ef9e8ab471f0ef118209e4cd6346101d57c3e4e665f7601ff6fc57be10962` |
| `runs/ltc-resume/baselines/baseline-state.json` | `afffb73e776d5a3c99aa87ea6581a416ffd98aa73aa393fb3142386923b2ad8c` |
| `runs/ltc-resume/baselines/baseline-predictions.jsonl` | `3eae4eef52d8b2e2065d2105425adeeee1a5c3bbb2ef22f962739c170c6d0e69` |
| `runs/ltc-resume/baselines/evaluation.json` | `6e23741db9bbe6066fbc402fa8e74c8233fab491d4a4cad060332c097c4d36e8` |
| `runs/ltc-mean-variance/gpu-probe/probe.json` | `afbe84db704438edb16a589aefd152c1622289a8332aafc29757a557464ddcef` |
| `runs/ltc-mean-variance/gpu-probe/checkpoint.pt` | `83fa26a2f399d60b6eab06ac5d85d9f8ae24cadc151975b08166d9f361e983f1` |
| `runs/ltc-mean-variance/gpu-execution.json` | `fcdfbf5986c45bdec2f1423313028a5f26cf31c32faafd71edcb2d09c41bfe2d` |
| `runs/ltc-mean-variance/gpu.route.json` | `e57a806b6dce6085c92a70a421f5696d89b1c4baff32fb676b5a5e75d0facf28` |
| `runs/ltc-mean-variance/gpu.identity.json` | `29eed87a123cbe7cef9232067c2f96912c0d4edc0f1a3154cdeefedc67cd47e3` |
| `runs/ltc-mean-variance/gpu-worker-outcome.json` | `a7c7c675b63b88324377624886d44e73997935f439f10fed8840b3f2d5bacf3a` |
| `.worktrees/data/crypto_predictor/ltc_pilot.py` | `599d6da8f3ba7a9fc0d9479219bea2f43fa675202cc959bbf26d9a12f73a660f` |
| `.worktrees/data/crypto_predictor/learned_train.py` | `dbf9a11611e16ccc8a4a9937ff4f365ab8fef7cd8776fcc8d493b4701bedeb9d` |
| `.worktrees/data/crypto_predictor/learned_model.py` | `d2031344fc1e60bd29d094d73b6e4fbb50d255d245de929155a70d4a320c38fc` |
| `.worktrees/data/crypto_predictor/real_baselines.py` | `2d412c649a15bcba54da2af73b13607acc429744ff31ec632b76201ac44cac02` |
| `.worktrees/data/crypto_predictor/real_features.py` | `b8f7eab025e921f15756e7b642adcc940fca061c9afb21d7b09689cecf31c145` |
| `.worktrees/data/crypto_predictor/coinbase.py` | `0a7c2eb24e9174b2a853beb79ac837bf2807eca69f64b442d59599db32bce7a4` |
| `.worktrees/router-model/crypto_predictor/ltc_mean_variance.py` | `9e562400ca8609f36298ee50c80a2bded34af3fec675022ed229a6071a97fa48` |
| `.worktrees/router-model/crypto_predictor/mean_variance.py` | `72bebfbe0602fab84ccc1f16dbc94ad6f62bf4629118d56d80a8fb64fd075ba0` |
| `.worktrees/router-model/crypto_predictor/phi4_model.py` | `648b7a89322fc1aaf09162ec8289a886d60ef9470bc38a844e845f1eb22800fb` |

## Remaining gates

No blocking correctness finding in either reviewed artifact scope. Overseer must register this exact report against the reserved linked producer before the signed data gate becomes formally approved. The independently assigned scoped-config consumer change is outside this report and requires its own final-scope review. Real mean/variance small/Phi4 fits remain unexecuted and must use approved frozen evidence and fresh run paths, the fixed budget and systems-only shared GPU lock. Any changed relevant dataset/prediction/source bytes require renewed review. Real experiments require separate independent QA; final holdout remains untouched. Incremental Phi4 value, calibration improvement and trading profitability are unmeasured; synthetic gradient/parity assertions establish feasibility only.
