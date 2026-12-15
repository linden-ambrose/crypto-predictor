# Own-history multiasset feature store v1

`crypto_predictor.multiasset_store` implements the dataset-only contract in
`multiasset_contracts.py` and `docs/experiments/MULTIASSET_DATASET.md`. It imports
`highres_features.FeatureBuilder` unchanged. Registry IDs are descriptive metadata,
never learned embeddings. Every feature and target comes from the named asset's
verified Coinbase Exchange USD source grid. Existing LTC results are unchanged.

## Interface and materialization

`build_asset_store(grid, output, product_id, chunk_size=32)` writes one immutable
asset directory and returns read-only memmaps. Ingestion supplies
`load_asset_grid(cache_root, product_id) -> HighResGrid`, whose metadata includes
`product_id`, identical `asset`, `venue='coinbase_exchange'`, `verified=True`,
`first_verified_open`, and nonempty `provenance` containing acquisition/registry
hash evidence. The loader is responsible for verifying source files, HTTP manifests,
identity and approved scope before asserting `verified`. The store requires the
verified first open to match the first observed positive close. Leading empty
source-grid rows do not count as prelisting history.

After acquisition and independent verification, invoke from the main repository:

```bash
.venv/bin/python -m crypto_predictor.multiasset_store \
  --cache-root data/multiasset-coinbase-5m \
  --output data/multiasset-history-60d-v1 --chunk-size 32
```

The cache-root argument must match the acquisition artifact actually verified by
the data worker. Materialize once in the shared repository data directory;
worktree copies of datasets are unnecessary. The CLI streams assets sequentially.
A nonempty destination is rejected. Failed or insufficient outputs stay explicit
and must be inspected, rather than silently overwritten or reused. No network,
GPU, weights, training or trading operations occur in this module.

## Chronology and preprocessing

Hourly origins begin in 2019. Admission requires a complete sixty-day cache grid
plus the predecessor row, sixty days since the first verified observed candle,
a positive finite current close, and at least 95% valid adjacent five-minute
returns over the window. Missing closes never bridge returns. No H2 2025 origins
or observed targets are materialized. Source candles end by July 1, 2025.

The four shared chronological partitions are fit before July 2024, DEV Q3 2024,
calibration Q4 2024 and validation H1 2025. DEV has already been inspected.
Forecast availability is origin+60 seconds, an explicit assumption. Each label
uses exactly close(T+h)/close(T), with a positive finite exact endpoint. Its
endpoint+60-second assumed availability must be strictly before its partition
cutoff. Failed labels remain zero with `validlabels=False`; future endpoint
*timestamps* remain descriptive metadata even when no target is retrieved.

Per-asset, bucket, feature means and population standard deviations use only
admitted fit rows having at least one mature valid fit label. Missing values are
excluded from moments; standardized missing values are zero. Standard deviations
at or below 1e-8 become one. Every horizon must have valid fit labels. Saved target
scales are fit-only RMS per horizon with floor 1e-4, matching
`scripts/highres_probe.target_scales`. Missing fit rows or a horizon with no fit
labels produces status `insufficient_fit_or_horizon_labels`, `complete=False` and
no usable feature store. There is no substituted scaler, asset or history.

## Storage, iteration and integrity

Each admitted row holds `[880,10]` FP32 standardized values and `[880,10]` boolean
missing flags. `load_batch(store, rows, flatten=True)` creates the 17,600-value
bucket-major vector on demand: ten values then ten flags for each bucket, oldest
E through newest A. Persistent flags use one byte, never FP32. The batch includes
all shared sample fields: identity, venue, origin/availability, data/layout version,
values/masks, targets/validity, endpoint/availability, partition and eligibility.
Only admitted feature rows are stored; origin exclusion causes are aggregated in
the manifest by asset and partition. Label cause counts distinguish cutoff,
out-of-source and missing exact endpoints, and disclose overlapping counts.

`load_asset_store` verifies the atomic completion marker, canonical layout,
registry/source identity consistency, manifest hash, every payload hash and array
shape/dtype, and preprocessing hash before opening read-only memmaps. Hashes
protect immutable artifact integrity; they do not authenticate a malicious writer
with access to all files. No partial arrays load through the public interface.
Manifest provenance includes source metadata/version/hash, layout hash, fitted
preprocessing hash and all payload hashes.

`balanced_epoch(stores, batch_size, seed, epoch, flatten)` yields bounded lists of
single-row CPU samples. Each draw chooses a sorted eligible asset uniformly, then
an eligible fit row uniformly **with replacement**. The generator is precisely
`Generator(PCG64(SeedSequence([seed, epoch])))`, consuming asset then row per draw.
Draw count is K times the maximum eligible per-asset fit-row count; the final
partial batch keeps its actual size. `evaluation_batches` visits each eligible
DEV/calibration/validation row once in sorted asset and origin order, retaining
per-horizon validity flags. No cross-asset feature normalization or concatenation
occurs. Overlapping origins and related assets are not independent observations.

## Resources and evidence

`estimate_resources` runs before source preprocessing and checks available disk
and RAM. With full 2019–June 2025 history, the upper bound is 56,952 origins and
700,705 source rows per asset. Default chunk size 32 estimates 2,514,226,432 bytes
of disk and 269,281,600 bytes of peak working RAM per sequential asset. Twelve
full-history assets would require at most 30,170,717,184 estimated feature-store
bytes (about 28.1 GiB), excluding acquisition caches and Python/environment overhead.
Later listings and exclusions reduce disk demand. The estimate includes source
arrays and builder summaries; chunk work is bounded. Read-only memmaps still use
OS page cache. Loader verification rereads payloads to hash them, so verification
I/O scales with store size.

Each manifest records CPU/wall seconds, process-lifetime peak RSS (Linux bytes;
not isolated per-asset incremental RSS), payload disk bytes, estimates and chunk
size. Actual full-source CPU time is unknown until a verified real build runs.
Synthetic tests establish correctness only and provide no prediction or profit
claims. The implementation can complete before acquisition; dataset completion
requires actual verified acquisition and successful materialization markers for
all intended assets, with explicit unsupported/failed/insufficient statuses.
