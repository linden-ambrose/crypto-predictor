# Coinbase hourly pilot data

The fixed research universe is Coinbase Exchange BTC-USD and ETH-USD, quoted
in USD, with hourly candle opens from 2023-01-01 00:00 UTC inclusive to
2026-01-01 00:00 UTC exclusive. This deliberately small universe is selected
before comparisons; it is not selected using today's liquidity rankings.
It cannot establish results for delisted assets or a broader universe.

## Official API verification

Verified the current official documentation on 2026-10-10:

- [Get product candles](https://docs.cdp.coinbase.com/api-reference/exchange-api/rest-api/products/get-product-candles):
  fields are bucket start, low, high, open, close, volume; close is the last
  trade in the bucket. Hourly granularity is 3600 seconds. A request is limited
  to 300 candles; responses can precede the requested start. No-tick intervals
  may be absent. Request both start and end explicitly.
- [Exchange REST rate limits](https://docs.cdp.coinbase.com/exchange/rest-api/rate-limits):
  public requests are limited per IP to 10/s with bursts up to 15; excess
  requests receive HTTP 429. This client uses at most one request per second.

The Jan 1, 2023 historical sample returned HTTP 200 for each asset, with 25
rows in descending order, including the end-boundary bucket. Trimming to the
half-open 24-hour requested range produced exactly 24 distinct hourly opens
per asset. Descending order and inclusive end are observations from this
sample, not guarantees inferred from the documentation. Parsing sorts by
integer timestamp and filters requested global bounds.

## Immutable shared cache

Use the main checkout's `data/coinbase-pilot`; every worktree references this
same directory. It is excluded from Git. Requests cover at most 240 hours,
about 220 requests for the complete three-year dataset. Existing pages are
verified and reused, never overwritten. Raw JSON preserves original response
bytes. Separate metadata records URL, asset, requested range, granularity,
request/receipt timestamps, HTTP status, response headers, and SHA-256.
Transient HTTP failures are preserved with their response bodies before at
most three attempts. DNS/network failures propagate to the caller.

`manifest.json` records asset identifiers, global half-open bounds, candle
semantics, raw-page references/hashes, observed/missing counts and identical
overlap counts. Its data version hashes the ordered asset/page/raw-hash list.
The loader rehashes raw responses and validates OHLCV constraints. Conflicting
duplicates or nonfinite returned values fail; absent intervals become all-NaN
candles on a complete hourly grid. Identical page-boundary overlaps are allowed.
No forward fill or nearest-endpoint substitution is performed.

## Causal features and endpoints

`build_pilot_arrays` uses UTC Unix seconds. A returned candle timestamp is its
OPEN; its completed CLOSE is open+3600. Historical publication times are not
available. Forecast and label availability assume close+60 seconds; this is
an explicit latency assumption, not historical publication evidence. Price
labels are exact close-to-close log returns for 3, 24 and 168 elapsed hours.
Missing origins and missing endpoints invalidate their labels. A late forecast
cannot imply an executable fill at its earlier origin close; this milestone
does not evaluate executions or trading returns.

Features are vectorized over ordered disjoint buckets: newest 3 hours,
preceding 21 hours, preceding 144 hours. Within each bucket, first and last
observed hourly returns preserve ordering. The ten columns are first/last/
minimum/maximum return, sum of observed returns, realized volatility,
mean log1p volume, return coverage, available cache-history hours, and mean
relative high-low range. Zero values representing unavailable summaries have
explicit missing masks. Coverage and cache history distinguish warmup/outages;
cache history is not asset age. No scaler is fitted by this builder.

Trailing hourly volatility uses the last 24 hourly log returns, population
standard deviation and at least 12 observed returns. Neither feature windows
nor volatility substitute returns across gaps. Early/missing volatility is NaN.
Features and target masks share each origin across both assets. Split and
calibration consumers must purge using `label_available`, rather than merely
label endpoint timestamps.

## Reproduce

Run from the main checkout with its project-local environment:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m crypto_predictor.coinbase --cache-dir data/coinbase-pilot --sample
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m crypto_predictor.coinbase --cache-dir data/coinbase-pilot
```

The first command checks the small historical sample. The second resumes
verified pages and emits the immutable manifest only after the complete pull.
Use `build_pilot_arrays('data/coinbase-pilot')` to load vectorized arrays;
`build_arrays` supplies a pure fixture helper for independent QA. The legacy
`load_market` adapter expresses close times in hour units and contemporaneous
assumed availability solely for the old synthetic builder. It cannot represent
the 60-second assumption; use the second-based pilot arrays for real evaluation.

## Recorded initial pull and builder checks

The completed pull used 220 pages. Dataset version is
`40ac82549ca10016347472311f3376b979a7db92d86ff8adfeaa154b251689c6`.
Each asset has 26,296 observed of 26,304 expected hours, with eight absent
candles and 109 identical page overlaps. No conflicting duplicates were found.
Both assets omit candle opens 2023-03-04 18:00–20:00 UTC inclusive and
2025-10-25 16:00–20:00 UTC inclusive. These are missing API observations;
the cause has not been established. They remain NaN and invalidate exact
endpoint labels; they are not replaced with nearby prices.

The full vectorized load/build produced `[26304,2,3,10]` features in 1.46 seconds
with 214.6 MiB peak process RSS using one CPU thread. Builder sanity checks
passed finite features, masked-zero invalid labels, exact dense close grid,
close+60 forecast and label availability, and offline immutable cache reuse.
Controlled fixtures additionally passed prefix-truncation and future-value
mutation invariance, exact 3/24/168-hour labels, missing origins/endpoints,
early volatility masking, timezone enforcement, duplicate-conflict rejection,
nonfinite/alignment/OHLC rejection. These are implementation-author checks;
independent QA is required before using the integrated experiment results.

The first sandbox sample attempt failed DNS resolution. Rerunning with network
approval succeeded. No packages were installed globally and no GPU jobs were
launched by this data worker.

“Fixed ex ante” in the cache manifest means fixed before these engineering
comparisons. It does not describe a historical point-in-time universe-selection
algorithm and does not eliminate survivorship bias.
