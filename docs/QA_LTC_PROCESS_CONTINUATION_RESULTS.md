# Independent final LTC continuation artifact and scientific QA

**PASS for experiment implementation, saved artifacts and reported comparisons.** The single authorized continuation completed52 updates; selected39 was evaluated correctly. The new forecast has worse H1 MAE and RMSE than zero-return at3h,24h and168h. This PASS establishes neither predictive advantage, profitability nor permission for further training or holdout use.

- task_id: `ltc-highres-process-continuation-results-qa`
- review_of: `ltc-highres-process-continuation-training`
- actual_reviewer: `/root/telemetry_review`; genuine runtime thread `01a15145-c449-76c2-8f60-fb5f6d5f118c`
- requested/actual model and effort: `gpt-6.1-sol` / `medium`, **standard**; logical advanced consequence floors/global policy remain unchanged. Existing independent reviewer context is retained explicitly.
- Effective results handoff consumed from ROOT/runs/ltc-highres/process-continuation/results-qa.route.json. Current narrow binding authority is separate from scientific review authority. Scientific authority is the exact same-experiment full-data-plan and constant-AdamW code/results exceptions, both independently hash-verified through review-authorization-evidence.json. The earlier failed-telemetry/failure-only exception is not used for this forecast review.
- Exclusive output: this report in `.worktrees/router-qa`; producer files and raw artifacts read from `.worktrees/systems`. No source, shared STATUS, data, weights or production artifacts were changed.

## Frozen scope and artifact binding

Producer report `WORK/docs/LTC_PROCESS_CONTINUATION_RESULTS.md` SHA256 **757aa3fc1b0e681f8bfd37e7fdb066a24dac537f0a6d205503f4da593937264c** matches the exact route snapshot. All ten artifacts in OUT/training-artifact-hashes.json were independently hashed and matched. Additional calibration JSON and execution/cleanup evidence were bound separately below. Manifest JSON was read with an explicit64MiB ceiling; observed size19,727,935 bytes. Large nested state/logs were not printed into this report.

| Artifact | SHA256 |
|---|---|
| manifest.json | 8873739fbbad517935ca0a74978abe50daf1349310b392f767b38f1eed335085 |
| updates.json | 35df72d00e1758b2408dfa2d34cb86250fc4076f990adeeb9c44b4c89800f0cd |
| selection.json | 546a80b6166767ebf2bfd702f0624a17ceaff449d1d89bb47670e029c23460d9 |
| calibration-raw.jsonl | 99430178a0bec48c1303ed4f336303d33dc87e0956534a4ea798880e721b1194 |
| calibration.json | 3e3f582d7c4e7ba3af429a895d5fd5162fa0e61acf19e030220c36b9e4c77306 |
| predictions.jsonl | 42e9a889930bef844cd6d3d278f278bd6277db70e1db758c6be089da9cb12a59 |
| qa-selected-predictions.json | b042dcaeed32c993e05cbacc23c919417888faede65ea6ba7b15f861f3d1b154 |
| metrics.json | 65d2137977753cab749e7474caae138de18ae888d8aa4e0e3a111f2b536455ae |
| paired-blocks.json | 1d88a7b29d02a629ad1c6171755e421696fdc4e37ccbf208998775d3a9cb17f9 |
| canonical-comparison.jsonl | bd1811f93cc1e53edc68ac8bd812a3428fe2e1a8b089d3ac4144186ccb9cb509 |
| continuation-window.json | 481cb34460056a1a665d10fd3faf4ba7514a6e0712c0cce67fe15ab4a8f0ae3b |
| OUT/training-cleanup.json | 81f80b793a4e75d275b260ed59822282b3601fc9934c61ee7cc65ecb57582500 |
| OUT/training-execution.json | d75d339be2feee4a7cfe8adfc8d9a6bf90c07d83e37b21d25fbbf99bc43fdc71 |
| OUT/training-artifact-hashes.json | 163d0d554ea3f5a624e3e316ba2037d994d86207ad09a6d9275b236872f767a0 |
| OUT/review-authorization-evidence.json | baad4b61a494553a0a8d64fed29dbe0f69698aa3371a0bf2bdc4be4d6104b479 |

Raw artifact paths above are under WORK/runs/ltc-highres-process-continuation/training unless prefixed OUT. OUT is ROOT/runs/ltc-highres/process-continuation. Current five-file code receipt/report/host and all13 actual dependency source hashes were independently rechecked. Host remains c529792d2ff239f1c627ab281dbeb5a62a8efc2550c4ae0b1932f57ca868aee9. No model-weight or large checkpoint digest scan was repeated.

## State, selection, execution and safety

CPU memory-mapped latest52 and selected best39 contain finite FP32 custom tensors and finite AdamW moments; all16 optimizer steps match their respective update. Python/NumPy/CPU-torch RNG states were accepted by independent generators; one-device CUDA RNG state is present, without a new CUDA replay. Sampler permutation exactly matches originalCP27. Latest counters are13116 origins/examples/microsteps and39138 valid cells. Original first27 update events and DEV0/13/26 history remain exact. New25 updates28–52 cover6204 origins; tail52 contains60 origins/microsteps and178 valid cells. All recorded rates are unchanged, clipping is false, and new parameter/group gradient norms and update prefixes are finite/nonzero. Prefixes do not prove every tensor element changed.

DEV events0/13/26/39/52 reproduce earliest-best selection39: score0.483056373526 versus final52 score0.509713479023. Initialization was0.992755978334; its51.341882% reduction is not held-out skill. Independently recomputed DEVzero exactly matches0.48104795667502626 using the actual float32-batch/per-row reduction convention; selected39 is worse by0.00200841685138184. Every DEV event contains2205 origins/6429 valid cells. No final-validation score selected the checkpoint.

Continuation lineage preserves original CP27/best26 pins, historical budgets and prior history; scratch update30 is absent as a parent. Historical started5714.359460475/train_end11827.301332973/overall_end13764.359460475 are retained. New start309165.935298041 plus3590s gives312755.935298041; completed latest train_end is null because fit/DEV work is finished. Phase-counter differences, rather than cumulative old CPU counters, are training1408.697648s, DEV221.079305s, checkpoints113.129187s. Manifest elapsed2349.222756s and host elapsed2356.006853s fit the new2400s train/DEV and3600s overall bounds. No retry or extension is supported or inferred from unused time.

Recorded frozen-before/after fingerprints match dce0a6bae79aecec4085dd026f8a2599022e427b6f2fd5ce811f9f60dd04ecde; this reuses actual runtime fingerprint evidence, not a new backbone scan. All16,743 actual telemetry samples are consecutive, successful and correctly ordered, with zero errors. Independent maxima: conservative memory10280MiB below11100; minimum free1947MiB above512; query0.285842288s; completion gap0.568445904s; first-consumer receipt age0.699203965s; publication-start-to-consumer upper bound0.699184899s. Terminal fresh query passed. These observed ages are not exact maxima at every guard call, and publication upper bounds include consumer delay. Sampling can miss brief spikes.

Worker1647612 and launcher1647277 are currently absent. Reviewer independently acquired/released canonical ROOT/.gpu.lock; saved supported host compute query reports exit0/no rows. Normal sampler exit was-15. Saved cleanup pins original latest27=44000843118204ce0ce798d5992e9bb788a5df0c7dcab38630ae63548d0dd6d6 and best26=bf327b39b53d306b28267cebb22d78991e51f7fc07b13f4df3cb1434ab6bd3b6. New latest52=254cb7cfa473b7f886a06283c21eaab17d30d08688702ccb01b765b67b469696 and best39=aa269776f35100c1105be3635bdca6ec73ae50f5b870ca65ddd02721f89db937. These checkpoint digest values are bound saved execution/cleanup evidence; this reviewer inspected payloads but did not rehash them.

## Independent scientific reproduction

Saved calibration contains6423 matured cells from2204 Q4 origins; validation contains25,056 raw+calibrated records,4176 origins×3 horizons×2 modes. Every saved prediction target, origin/endpoint/availability, split, maturity mask and cutoff matches the canonical stored label. H1 cells are complete and unique; H2 is not scored. Feature ingestion/large-data audit was not repeated. Fit-only RMS scales were independently reconstructed from valid fit labels and match0.012423992902684968/0.033891448672334255/0.08536166727994092. Q4-only80th-percentile absolute-error/sigma calibration exactly reproduces factors0.9174103522791824/1.0445789469348274/1.2721872682620627. Validation means remain raw; only sigma/interval scaling changes. Variance-floor flags agree with saved variances and raw saturation is zero.

The six-origin in-job independent prediction oracle is bound to selected39 digest, exact calibration/validation ledgers and reviewed oracle source. It reports standardized maximum error0 at tolerance1e-4, checking three calibration and three validation origins with the same loaded backbone. This is reused genuine GPU parity evidence; it is not a new full model replay or verification of every numerical prediction.

All nine model variants have exactly the same12,528 canonical origin/horizon cells. Every archived center/interval/sigma and original target matches the stated original line from the three preserved forecast archives. Independent vector formulas reproduce all canonical and separately original-truth MAE/RMSE/Gaussian NLL/coverage/width/interval score metrics exactly (maximum difference0), plus mean sigma and raw floor rates. Gaussian NLL is computed only where explicit sigma exists; it is never inferred from ridge/volatility intervals. Canonical and archived original truth remain separately identified.

| h | New calibrated MAE | RMSE | Coverage | Gaussian NLL |
|---|---:|---:|---:|---:|
|3|0.01202088782|0.01728977854|74.4253%|-2.569746310|
|24|0.03484492714|0.04843410182|77.0833%|-1.570756617|
|168|0.08117093228|0.10331098915|79.8611%|-0.838835603|

Point MAE and RMSE are worse than zero-return at every horizon. Q4 calibration worsens H1 short-horizon coverage/NLL while improving longer-horizon uncertainty metrics; it does not establish uniform calibration success. Interval comparisons use nondegenerate trailing-volatility/ridge/small models as well as the degenerate zero interval. Negative continuous-density NLL is valid and is not profit. Historical ridge/small/earlier-Phi4 forecasts have different training/input/capacity/calibration provenance; matched truth does not make this a controlled incremental-backbone comparison.

Independent paired bootstrap code reproduced every saved model-pair/horizon estimate and95% interval for both336h and168h blocks, seed7/1000 repetitions, within1e-12. It reproduced weighting by resampled cell counts for unequal final blocks. There are only13 primary blocks and25 weekly-sensitivity blocks, one training seed and overlapping outcomes, particularly at168h. The4176 rows per horizon are not independent replications. The saved intervals are descriptive and do not justify a consistent forecast advantage, promotion or trading claim.

## Checks, findings and limits

Commands ran from `.worktrees/router-qa` with explicit environment interpreter, single CPU/BLAS threads and PYTHONDONTWRITEBYTECODE=1. They used bounded JSON reads, streaming JSONL, independent NumPy metric/bootstrap/calibration/scales arithmetic, CPU torch mmap checkpoint inspection and nonblocking flock. Existing unchanged code/data/probe QA was reused; no broad tests, GPU/model reconstruction, retuning, new funding/provider call, weight SHA or additional evaluation period was introduced.

Final metric/bootstrap reproduction exited0; final dtype-correct DEVzero check exited0; all state/provenance/telemetry/baseline checks passed. Reviewer harness corrections were necessary: float32 sqrt/reduction must not be tested as exact float64 arithmetic; canonical ledger already contains the new forecasts and must not be concatenated twice. One later summary print shadowed the checkpoint-state variable and exited1 after substantive state checks had passed; the phase-delta-only follow-up reproduced the counters. These were reviewer-check issues, with no producer edit or metric correction required.

No blocking finding remains. This is a valid completed experiment with a negative point-skill result against zero-return, not evidence of profitability or generalization. No H2 outcome was used, no live order was placed, and no new training/holdout use is authorized by this PASS. Relevant later artifact/report changes require affected-scope revalidation; overseer owns STATUS/integration and formal review registration.
