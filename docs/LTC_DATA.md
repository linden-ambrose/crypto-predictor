# LTC-only Coinbase data scope

The new pilot explicitly requests `assets=('LTC-USD',)` in `fetch_sample`,
`fetch_history`, `load_candles`, and `build_pilot_arrays`. Omitting this keyword
preserves the legacy BTC-USD/ETH-USD universe. Mixed LTC/peer scopes and other
products are rejected. Existing sample reports and manifests must match the
requested universe before a cache can be read or extended.

Use the separate ignored cache `/home/linde/Desktop/crypto-predictor/data/coinbase-ltc`.
Raw JSON and request/response metadata remain immutable, SHA-256 verified, and
resumable. Data version derives from the ordered product/page/raw-hash triples.
The data version is unavailable until history has been successfully fetched.

The collection range is `[2023-01-01T00:00:00Z, 2026-01-01T00:00:00Z)` in
hourly candle opens. LTC is the sole feature and target asset. The existing
3/24/168-hour horizons, exact endpoint masks, assumed close+60-second
availability, causal feature windows, and chronological split cutoffs remain
unchanged. Missing hours are all-NaN candles and never forward-filled. Ingestion
and fixture tests perform no fitting, model selection, or holdout scoring.

## Documentation verification

Verified the official [Coinbase Exchange candle endpoint documentation](https://docs.cdp.coinbase.com/api-reference/exchange-api/rest-api/products/get-product-candles)
on 2026-10-12: the endpoint accepts 3600-second candles; each response is limited
to 300 candles; rows may precede the requested start; intervals without ticks
can be absent. Response fields specify bucket start, low, high, open, close,
and volume. Existing 240-hour pagination and range filtering are retained.

The official [REST rate limits](https://docs.cdp.coinbase.com/exchange/rest-api/rate-limits)
state a public limit of 10 requests/second/IP, with bursts up to 15. The existing
ingester remains below one request per second and bounds transient HTTP retries.

## Attempt and verification

The first public 24-hour LTC request on 2026-10-12 failed before receiving an
HTTP response: `URLError: [Errno -2] Name or service not known`. No retry or full
history request followed this DNS failure. Thus live LTC coverage for 2023-2025
is **unverified**, not absent. No alternative venue was used.

Evidence in the main checkout (ignored artifacts):

- `runs/ltc-scope/data-sample.log`: sample command traceback.
- `data/coinbase-ltc/raw/failure_4f21afea6e574420b5e755571e5b0524.json`:
  immutable URL, request timestamp, failure and attempt number.
- `runs/ltc-scope/data-tests.log`: 20 passing offline ingestion/feature checks.

The fixture integration tests exercise LTC-only requests, multi-page assembly,
missing-hour handling, exact horizons and latency, prefix feature invariance,
immutable resume and tampering detection, legacy defaults, and cross-scope cache
rejection. Fixture results demonstrate implementation behavior only and provide
no evidence of predictive performance or real historical coverage.

## Commands

Run from the integrated main checkout after the network becomes available:

```bash
.venv/bin/python -m crypto_predictor.coinbase --cache-dir data/coinbase-ltc --assets LTC-USD --sample
.venv/bin/python -m crypto_predictor.coinbase --cache-dir data/coinbase-ltc --assets LTC-USD
.venv/bin/python -m pytest -q tests/test_ltc_data.py tests/test_real_data.py tests/test_real_features.py
```

The full collection command should follow a successful sample. Do not promote a
pilot until the manifest, missing-hour statistics, and independently reviewed
chronology checks have been verified on the actual LTC data.
