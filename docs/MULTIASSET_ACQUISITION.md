# Coinbase USD own-history acquisition

Dataset-only implementation: no model, GPU, targets, backtests or orders. The
explicit registry is LTC/BTC/ETH/BCH/XRP/ADA/DOGE/LINK/SOL/AVAX/DOT/ATOM with USD
quote currency on Coinbase Exchange. This chosen set is not survivorship-free.
`multiasset_contracts.py` is the shared contract. Source candle opens are bounded
by 2018-11-01T23:55Z and the exclusive 2025-07-01T00:00Z cutoff.

`load_asset_grid(cache_root, product_id)` verifies registry identity, manifest
scope/version, each raw SHA256 and exact metadata sidecar before returning a
`HighResGrid`. Metadata includes `asset`, `product_id`, venue
`coinbase_exchange`, `verified`, `first_verified_open`, and source/manifest/registry
hash provenance. `first_verified_open` means first observed valid cache candle,
not a verified listing date. Missing grid rows stay NaN. The consumer must require
its own complete 60-day lookback after first observed history; an empty leading
cache grid does not establish actual available history. No returns bridge gaps.

The implementation reuses `coinbase_highres._page`, its row validator, and its
bounded public transport. The original downloader's callers retain default
behavior. New acquisition stages whole page directories and publishes with an
atomic directory rename. Failed staging directories and transport failures remain
as evidence. Published pages are immutable and resumable; corrupt published
pages fail closed. Final per-product and acquisition-plan manifests are immutable.

A project-shared `http-budget.json` and `http-budget.lock` live under the shared
cache root. Every actual attempt, including metadata, DNS failures and retries,
is durably precharged against 35,000 while holding the same process lock through
the transport. Spacing is at least 1.05 seconds across processes/worktrees;
retryable HTTP429/500/502/503/504 gets at most three attempts with existing
backoff. Missing/corrupt state blocks requests. Crashes after precharge count
conservatively. `attempts/NNNNN.json` preserves outcome evidence. Initialization
cannot reset prior attempt evidence. A shared transport failure stops discovery;
product-specific unsupported/error outcomes remain separate from historical
availability. Product metadata proves USD/base identity and base-volume units;
current trading status does not determine historical inclusion.

Discovery requests metadata plus bounded early/late samples for each product.
ADA/DOGE/SOL/DOT/LINK additionally use primary conditional launch announcements and bounded
preceding-day/launch-day samples. Their conservative source lower bounds cover the
entire announced launch UTC day when the preceding sample is empty and the launch
sample observed. These are not exact listing dates. Other unknown histories retain
the approved early source window. Empty responses mean no ticks or unavailable
history; neither an exact prelisting assertion nor an API error. XRP suspension
gaps require this distinction too. Historical announcements are in
`runs/multiasset-expansion/historical-market-metadata.json`; API semantics and
primary links are in `official-api-guidance.json` in that same evidence directory.

Before bulk, the immutable plan records samples/registry hash, source segments,
validated LTC reuse, expected candles, pages, raw/grid disk estimates, spacing
lower-bound duration and timeout/retry upper estimate. It distinguishes minimum
attempts from worst-case retry attempts. A retry reserve cannot guarantee full
completion: the shared hard cap always wins. The plan suggests one product at a
time and never raises that cap. A matching overseer approval JSON must contain
`{"approved": true, "plan_sha256": "<published plan hash>"}`. Router admission
and this estimate check do not replace sandbox/network permission or independent QA.

From the data worktree, using the existing ROOT environment:

```bash
ROOT=/home/linde/Desktop/crypto-predictor
"$ROOT/.venv/bin/python" -m crypto_predictor.multiasset_ingestion --cache-root "$ROOT/data/coinbase-expanded-5m-v1" discover
"$ROOT/.venv/bin/python" -m crypto_predictor.multiasset_ingestion --cache-root "$ROOT/data/coinbase-expanded-5m-v1" plan --output "$ROOT/runs/multiasset-expansion/acquisition-manifest-v2.json"
"$ROOT/.venv/bin/python" -m crypto_predictor.multiasset_ingestion --cache-root "$ROOT/data/coinbase-expanded-5m-v1" acquire --plan "$ROOT/runs/multiasset-expansion/acquisition-manifest-v2.json" --approval "$ROOT/runs/multiasset-expansion/acquisition-approval-v2.json" --product LTC-USD
```

Existing matching LTC pages are read in place from the sibling
`coinbase-ltc-5m` cache after request scope, raw hash and sidecar validation.
Pages whose request end exceeds the cutoff are excluded before raw reads. Prior
LTC pages/results/checkpoints are untouched. Reuse follows existing boundaries so
unaligned earlier cache cadence does not cause duplicate good raw downloads.

## Actual sample/plan milestone

All twelve identities and early/late samples completed on 2026-10-19. There were
46 successful host attempts (including the later DOT/LINK corroboration) and
12 earlier sandbox DNS failures, all counted: 58 actual attempts. The shared DNS failures remain in attempt/failure evidence;
they are environment failures, never historical unavailability. The final code
now stops after the first shared transport failure.

The first immutable v1 plan is retained as evidence; DOT/LINK corroboration
produced `runs/multiasset-expansion/acquisition-manifest-v2.json` with plan hash
`0bb99aec044610b9f2c47c802b55f259dd04e0344933d784e96ab9eeb66d898d`.
The v2 plan validates 1,166 prior LTC pages and estimates 29,121 new pages,
minimum 29,179 total attempts, worst-case 87,421 total attempts, 8.493625 hours
minimum pacing (excludes network latency), 777.773375 hours worst-case
timeout/retry duration, 799,413,890 raw bytes and 348,835,152 float64-grid bytes.
Sidecars/registry/temp failure evidence and feature-store files add disk overhead.
The raw estimate uses 110 bytes per expected candle; it is an estimate, not
measured full-cache disk usage. Minimum pages fit the cap; worst-case retries do
not. Bulk remains blocked pending independent QA and an overseer matching
estimate approval. This is an executable/sample milestone, not completed
historical acquisition and not predictive performance evidence.

DOT launch-day sample contains 22 candles and the preceding sample zero; LINK's
June27 16–18UTC sample contains17 and the preceding June25 22–24UTC sample zero.
LINK's conservative start covers June26, when the primary announcement allowed
transfers at10amPT and at least12h before matching. These observations corroborate
bounded day hints without claiming exact first trading time. XRP/AVAX/ATOM retain
the full early source window where primary evidence does not settle a safe bound.
