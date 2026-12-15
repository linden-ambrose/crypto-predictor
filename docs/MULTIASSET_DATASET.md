# Expanded own-history dataset: implementation and acquisition

**Latest check: acquisition failed on its first asset; no expanded feature stores are complete.**
See [current job status](MULTIASSET_JOB_STATUS.md). Launch details below are historical.

No training, GPU job, checkpoint change or final-holdout scoring. Preserved LTC
selected39/latest352 remain prior results; larger data does not establish skill.

## Verified implementation

Shared contract `crypto_predictor/multiasset_contracts.py` fixes twelve explicit
Coinbase Exchange USD spot candidates,60-day5m own-asset history,880 buckets,
10 values+10 missing flags,17,600 flattened dimensions,hourly origins and
3/24/168h horizons. Registry IDs are metadata, not trainable embeddings. Existing
LTC-only feature/model/quantile artifacts are unchanged. Perasset normalization
fits eligible mature-label fit rows only; target scales are fit-only RMS,minimum
1e-4. DEV/CAL/H1 boundaries are shared; H2 is not materialized. Later-listed assets
must have60days after first observed source close, independent of the95% gate.

Ingestion and store implementations independently reviewed/formallyPASS under the
user's dataset-only STANDARD exception, actualgpt-6.1-sol/medium.20 ingestion
checks (including existing regressions),25 store checks,six independent formula
calculation groups and34 real raw-page independent checks passed. ROOT integration
ran40 new-file checks, allPASS. No unchanged GPU/model/loss suites were rerun.
Routing was fallback:no_key with zero provider attempts; live GLiDE was unavailable
to these request processes. This is disclosed, not represented as hosted routing.

## Acquisition scope and estimates

Current identities/base/USD units and bounded early/late samples verified for
all twelve. Exact listing dates and full historical coverage are NOT established
by two-hour samples. Conditional announcement-day lower bounds are corroborated
forADA,DOGE,LINK,SOL,DOT; other uncertain histories retain a conservative earlier
request range. XRP's documented suspension is an interruption, not prelisting.
This chosen registry is not survivorship-free; no complete historical delisted
universe was reconstructed. Supplementary official evidence lives in
`runs/multiasset-expansion/historical-market-metadata.json`.

| Product | Requested source start UTC (not a listing date) | Earliest-window observed5m rows/24 | Late-window observed5m rows/24 | New pages estimated | Full coverage/split counts |
|---|---|---:|---:|---:|---|
| LTC-USD | 2018-11-01 23:55 | 24 | 24 | 1755 | pending |
| BTC-USD | 2018-11-01 23:55 | 24 | 24 | 2920 | pending |
| ETH-USD | 2018-11-01 23:55 | 24 | 24 | 2920 | pending |
| BCH-USD | 2018-11-01 23:55 | 24 | 24 | 2920 | pending |
| XRP-USD | 2018-11-01 23:55 | 0 | 24 | 2920 | pending |
| ADA-USD | 2021-03-18 00:00 | 0 | 24 | 1880 | pending |
| DOGE-USD | 2021-06-03 00:00 | 0 | 24 | 1787 | pending |
| LINK-USD | 2019-06-26 00:00 | 0 | 24 | 2637 | pending |
| SOL-USD | 2021-06-17 00:00 | 0 | 24 | 1770 | pending |
| AVAX-USD | 2018-11-01 23:55 | 0 | 24 | 2920 | pending |
| DOT-USD | 2021-06-16 00:00 | 0 | 24 | 1772 | pending |
| ATOM-USD | 2018-11-01 23:55 | 0 | 24 | 2920 | pending |

Earliest requested predecessor is2018-11-01T23:55Z; training origins begin2019
or later valid history. Late sample ends2025-07-01; Coinbase returned one
end-inclusive boundary candle per product. All12 overflow rows stay immutable
raw evidence but are excluded from retained grids/features/labels. No assertion
is made that no out-of-scope raw bytes arrived; no H2 outcome is scored.

Manifest `acquisition-manifest-v2.json` is immutable at plan hash
`0bb99aec044610b9f2c47c802b55f259dd04e0344933d784e96ab9eeb66d898d`.
It reuses1,166 old verified LTC pages, estimates29,121 new pages,799MB raw and
349MB source grids plus metadata overhead. Minimum29,179 total attempts includes
58 discovery charges (46 hostsuccesses+12 preserved sandboxDNS failures), leaving
5,821 retry charges within the35,000 hardcap. Every metadata/page/retry is charged
before transport; shared1.05s spacing remains. Unconstrained3retry estimates exceed
the limit and are not authorized spending. Exhaustion stops incomplete acquisition.

Minimum pacing time8.49h excludes network latency, retries and featurebuilds.
Full12 feature-store worst-case estimate30.17GB; sequential working estimate269MB
perasset excluding interpreter/OS pagecache. Actual perasset CPU/RAM/disk and sample
counts become available only after completed builds. No full dataset QA is claimed
before those artifacts exist.

## Reproduction and resume

FromROOT after approved source integration, for each candidate product:

```bash
.venv/bin/python -m crypto_predictor.multiasset_ingestion   --cache-root data/coinbase-expanded-5m-v1 acquire   --plan runs/multiasset-expansion/acquisition-manifest-v2.json   --approval runs/multiasset-expansion/acquisition-approval-v2.json --product LTC-USD
.venv/bin/python -m crypto_predictor.multiasset_store   --cache-root data/coinbase-expanded-5m-v1 --output data/multiasset-history-60d-v1   --products LTC-USD --chunk-size 32
```

Replace product explicitly; use the samecache/budget/plan to resume acquisition,
never reset the budget. Stores are immutable: verify/load an already complete
store instead of rebuilding it into the same directory. Partial failed stores
need preserved evidence and explicit recovery, never silent overwrite. Supported
host network permission remains required; the plan approval does not grant it.

Future asset-balanced fit draws uniformasset then uniformfitrow withreplacement,
PCG64SeedSequence([seed,epoch]); epochdraws=K*largestassetfitcount. No oversampled
evaluation. Full proposal in docs/experiments/MULTIASSET_DATASET.md: preserved
LTC-only39 vs one52-update shared-model pilot (seed7,matchedLTC eligible targets,
perasset and macro metrics,block comparisons), pending separate modelidentity and
training approval. Unequal history/compute/exposure and repeatedly inspected DEV
must be disclosed. No gains, transfer or profitability assumed.

## Active acquisition

Supported host execution launched the fixed reviewed-CLI sequence at
2026-10-19T22:39:17.700017+00:00; PID2782067, tool session31338.
Current snapshot: acquire / LTC-USD; 139 charged attempts.
Read `data/coinbase-expanded-5m-v1/http-budget.json` for the authoritative live
count; phase status is `runs/multiasset-expansion/pipeline-v2.status.json`.
Final exitcode is written to `pipeline-v2.exitcode`; no file yet means not
completed, not success. The earliest pacing-only end is2026-10-20T07:08:55UTC;
latency and feature builds add time. Code/sample QA has passed; full historical
coverage/build/real-data QA remains pending. Do not launch a duplicate pipeline.
