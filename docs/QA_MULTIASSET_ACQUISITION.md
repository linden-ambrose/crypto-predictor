# Multiasset acquisition independent QA

Verdict: **PASS for frozen acquisition implementation, bounded real samples and v2 acquisition plan. Full historical coverage remains PENDING.**

Reviewed 2026-10-19 UTC. Task `multiasset-acquisition-v1-qa`; review_of `multiasset-acquisition-v1`. Independent QA agent `/root/multiasset_acquisition_v1_qa_a2875373`, isolated report worktree `.worktrees/router-qa`; producer `.worktrees/data`. Requested and runtime-observed model/effort: `gpt-6.1-sol` / `medium` (STANDARD). This uses the explicit dataset-only STANDARD developer/reviewer admission exception. The logical route tier maps to advanced; the actual reviewer is STANDARD, and this report does not claim actual advanced execution. Normal route provenance `fallback:no_key`, zero provider attempts. Genuine invocation recorded through ROOT's normal task_router using runtime session `01a1564a-46a3-7400-a583-2b729d8c6880`; no direct-spawn deviation was introduced by this reviewer.

## Frozen scope

Canonical requirement: ROOT `docs/experiments/MULTIASSET_DATASET.md`. Frozen source evidence: ROOT `runs/multiasset-expansion/acquisition-source-freeze.json`.

| Producer path | SHA256 |
| --- | --- |
| crypto_predictor/coinbase_highres.py | 313306d2f6d49d2319e61d01ad17c6f82124c8f1f2441e7422df821f2fc6341f |
| crypto_predictor/multiasset_ingestion.py | f8552f976ad22d8a630106114a690fa3d7c1757344c030819d775f151413a61f |
| tests/test_multiasset_ingestion.py | c59000f08fbc8d70668ecd96e1c8f676b832ca942d5ea746cb5ae8b2065a3750 |
| docs/MULTIASSET_ACQUISITION.md | a6e772204db3f9f767ca641c6af01bcb1a6b98ab5146de6e39dc6eaf9fe58598 |
| crypto_predictor/multiasset_contracts.py (shared contract) | 2b499c4503cf91b0fcc91d089ddac9040fa62d5110248585ac00a9c917d0798a |

All hashes independently checked. Feature-store eligibility/scalers, actual full 60-day histories and training are outside this acquisition review and need their own QA. No prediction/performance claim follows from these fixtures or samples.

## Checks actually completed

- Read producer code, contract, canonical dataset specification, original downloader diff, focused fixtures and historical-metadata evidence. The original downloader preserves default transport behavior; an optional context wraps each actual HTTP attempt.
- Ran from producer worktree: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /home/linde/Desktop/crypto-predictor/.venv/bin/python -m pytest -q tests/test_multiasset_ingestion.py tests/test_coinbase_highres.py`. Exit0, **20 passed**; ROOT log `runs/multiasset-expansion/acquisition-independent-qa-tests.log`.
- Independently audited cached product metadata bytes/identity/hashes and every bounded sample page (34 pages spanning all 12 assets, early/late and five launch hints), raw SHA256, five-minute timestamps, OHLCV consistency, duplicates, retained half-open timestamps/counts, unknown listing dates and source metadata. ROOT log `runs/multiasset-expansion/acquisition-independent-qa-audit.log`; audit script `/tmp/acquisition_qa_audit.py`. No extra HTTP requests.
- Independently reconciled consecutive attempt numbers1–58 with durable budget58: **12 preserved failures, 46 transport completions**. These failures remain environment failures rather than evidence of unavailable historical markets.
- Independently recomputed v2 plan hash `0bb99aec044610b9f2c47c802b55f259dd04e0344933d784e96ab9eeb66d898d`, registry hash, per-product contiguous source segments and page arithmetic. ROOT plan `runs/multiasset-expansion/acquisition-manifest-v2.json`: **29,121 new pages**, **1,166 reused LTC pages**, **29,179 minimum total attempts**, **5,821 reserve attempts**, **87,421 unconstrained worst-case total attempts**, **8.493625h minimum spacing time** excluding transport. The worst case cannot fit the35,000 cap; full completion is not guaranteed.

## Findings and limits

No blocking acquisition correctness defect found within this scope. The budget is precharged durably before transport, including metadata/retries/failures, under the same shared cache-root process lock held through transport. Initialization cannot reset surviving state/evidence; missing/corrupt state fails closed. Retryable HTTP failures have three attempts maximum, 30-second urlopen timeout and bounded existing backoff; URLError stops the shared discovery path. The1.05-second shared spacing works across processes using the same canonical root; operators must keep all milestone runs on that shared root. Tests verify cross-process accounting and exhaustion. A crash can consume a charge conservatively.

Pages stage before atomic directory publication; unsuccessful staging/failure evidence survives. Published raw hashes, sidecars, scope, immutable product manifests and registry hashes are checked on reuse/read. Raw end-inclusive/pre-start timestamps are trimmed, identical duplicates deduplicate, conflicting duplicates fail, sparse missing candles stay NaN. Product identity explicitly binds base/USD, venue and base-volume unit; no cross-asset substitution. Unsupported404, API error, shared environment error and successful empty history remain distinguishable.

Important boundary disclosure: Coinbase returned a candle at exactly `2025-07-01T00:00:00Z` in each of the12 late raw samples. Immutable raw responses preserve those12 end-inclusive overflow rows; all12 are excluded by half-open trimming. Requests end at the approved boundary, retained source timestamps remain strictly earlier, and there was no H2 target materialization/scoring. Therefore a claim that no H2 raw bytes were retrieved would be inaccurate. This is disclosed provider boundary behavior, not evidence of scored holdout use. Prior LTC pages with request end beyond the cutoff are excluded before raw reads; existing LTC cache is read-only.

Launch-day lower bounds for ADA/DOGE/SOL/DOT/LINK use preserved primary conditional hints plus preceding-empty/current-observed samples and retain the entire launch UTC day. Exact listing dates remain unknown. XRP suspension and ambiguous AVAX/ATOM historical evidence are recorded in ROOT `runs/multiasset-expansion/historical-market-metadata.json`; full early windows remain for unproven bounds. Empty samples never establish exact prelisting or complete unavailability. The candidate set is deliberate and not survivorship-free.

The configured estimate fits only the minimum path. Bulk remains **NOT STARTED**, pending a matching overseer estimate approval and applicable network execution permission. The code's approval/hash checks do not grant network or paid-provider authority. Full cache coverage, actual first observations, outages/gaps, per-asset60-day eligibility, feature-store build and final completion are pending. No GPU job, model/checkpoint load, training, paid API call or order was performed for this review.
