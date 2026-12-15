# Independent QA: completed multiasset raw/source/store artifacts

**Verdict: PASS** (2026-10-25 UTC). Task `multiasset-artifacts-v1-qa`, independent review of
producer `multiasset-artifacts-v1`. The review found no temporal leakage, no label crossing a
partition cutoff, no invalid completion, no filled prices and no final-holdout materialization.
The scoped limitations and non-blocking contract deviations listed below still apply. This is a
dataset-integrity attestation for the exact hashes below. It makes no predictive-performance
claim, and it is not a claim from synthetic tests.

## Identity, scope and boundaries

- Reviewer: requested `claude-opus-5-5`, reasoning effort `high`, effective tier advanced, per the
  router handoff `runs/claude-adapter/dataset-qa-prepare.handoff.txt`
  (sha256 `a1aaf08e11212b6ca0ea174b21ced7a543477ad6e44e1be70a5fb60546ec83f5`). The observed model
  self-reported by the runtime environment is `claude-opus-5-5` (Opus 5.5). This worker cannot
  independently observe its reasoning-effort setting; the overseer should record that from runtime
  metadata. This was not a standard-tier review, so no dataset standard-review exception was used.
- The reviewer did not author the producer code, the artifacts or the index. Its only writable
  output was this report. Scratch scripts, logs and results (small JSON only, with no dataset
  copies) are in `runs/multiasset-expansion/qa-claude/`.
- No network access, downloads, GPU use, training or model loading took place. Nothing was written
  to `data/` or to `runs/` outside the scratch directory. There were no git mutations and no task
  or record edits. Credentials were not read.
- The final holdout (2025-07-01 to 2026-01-01) was not materialized and was not inspected. Rows
  timestamped at or after 2025-07-01 in raw pages were counted only. The old LTC cache's H2 pages
  were never read.
- Producer revision: worktree `.worktrees/router-systems` at HEAD
  `646722a4a810cba884d4169f720bb7e881c34189`. The index `docs/MULTIASSET_ARTIFACT_INDEX.json` is
  an untracked file, published 2026-10-20T19:37:27Z, with sha256
  **`6d253175387d9e67e5860bec4183e51ea0adb3891d2448316c4f07644123c136`**. It matches the frozen
  snapshot.

## Transitive graph verified (exact hashes)

| Artifact | SHA-256 | Result |
|---|---|---|
| Index (frozen) | `6d253175…c123c136` | matches |
| Receipt `runs/multiasset-expansion/resume/c7384102-8981-4f31-b775-568a5a97ae2f/receipt.json` | `1044ae91632eec67a23f308520827ac101aa37f04f509ce3c2c2bb4e8c841dfc` | matches the index; `status.json` is byte-identical; outcome `complete`, 12/12 products `complete`, no failure fields |
| Plan file `acquisition-manifest-v2.json` | `43bd5c74b3eb9ee6242aa8a8477bd4b48e3da733b45b9d10cc6c8180ef5e57ac` | matches |
| Plan canonical digest (`plan_sha256`, recomputed independently) | `0bb99aec044610b9f2c47c802b55f259dd04e0344933d784e96ab9eeb66d898d` | matches the index, receipt, approval and all 12 source manifests |
| Approval `acquisition-approval-v2.json` (pinned in the receipt) | `ffc3cc7789d424cc63b616d00048c73eb5a260785d83a707108b716f3d8f2891` | `approved:true`, bound to the plan digest, limit 35000, minimum 29179 ≤ 35000 |
| Source freeze `reliability-source-freeze.json` (pinned in the receipt) | `4bac1b0ab2853e53c89c5d60b5dd331b9c3e4324016ba55a47d4bcadd408a4b1` | equals receipt/index `source_sha256`; all 10 files in main `crypto_predictor/` currently match |
| Registry `data/coinbase-expanded-5m-v1/registry.json` | `ff473ba0aeda3373760348b631aa588f2550b46ccd4f8ff0d51eb6f87e201147` | matches the index, plan, receipt and manifests; `complete:true`, canonical order, all `identity_verified_samples_complete` |
| 12 × `PRODUCT/product.json` | raw response sha matches the registry `product_metadata_sha256` | id, base and quote currency match; HTTP 200; all currently `online` |
| Layout hash (recomputed from each store's layout) | `141387680de55164a4057ebc47bc8aae4be152a2a061bbfda5912af8aa7d5d04` | matches the index and the documented hash; block, feature and horizon contract checked field by field |

Executed source hashes (from the receipt; main repository files match): `coinbase.py 0a7c2eb2…`,
`coinbase_highres.py d66f0815…`, `contracts.py 0533c518…`, `highres_contracts.py 3491b88b…`,
`highres_features.py a6f6bde6…`, `multiasset_acquisition.py d10fae91…`,
`multiasset_contracts.py 2b499c45…`, `multiasset_ingestion.py 17ad0f19…`,
`multiasset_store.py 1739bc6f…`, `pilot_contracts.py 61c1b614…`.

**Scope hashed or parsed by QA:**
- 30,287 manifest-referenced raw pages and 30,287 sidecars, including 1,166 reused legacy LTC
  pages from `data/coinbase-ltc-5m`. Raw bytes total 336,930,097 and sidecar bytes 74,777,312.
  Every raw sha256 was recomputed, and every sidecar was compared for exact JSON equality with
  the manifest entry.
- 12 source manifests and 12 store `metadata.json` files. Every file hash matches the index and
  receipt.
- 168 store payload files (14 per product), 22,928,985,536 bytes, all stream-hashed. Every hash
  equals both the store metadata and the index. Each store directory contains exactly those 15
  files.
- 29,186 HTTP-ledger attempt records, all parsed.

## Raw pages and source manifests (all 12 products)

- **Coverage.** Each manifest's page sequence equals the plan entries exactly (start, end and the
  `reused` flag). Coverage is contiguous from the plan start to `end_open_exclusive=1751328000`
  (2025-07-01T00:00Z exclusive), with each page at most 300 buckets. `data_version` was recomputed
  as the canonical digest of the pages and equals the manifest, store and index values.
- **Sidecar scope.** For every sidecar, the asset, start, end, granularity 300, HTTP 200 and
  `raw_file` were checked. The URL host, path and query `start`/`end`/`granularity` equal the ISO
  forms of the page window. `returned_rows` equals the parsed length.
- **Trimming and dedup.** All responses were ordered descending. The end-inclusive row of each
  non-empty page was trimmed: 2,920 rows for LTC, 1,693 for XRP and 1,637 for AVAX, for example.
  No rows before the window start appeared. There were 0 identical duplicates within pages, 0
  conflicting duplicates and 0 cross-page duplicates. All in-window rows have finite, aligned,
  positive OHLC with low ≤ open/close ≤ high and volume ≥ 0.
- **Holdout-time rows.** Exactly 1 row per product, with open time 2025-07-01T00:00Z, was present
  in the final page's raw bytes because Coinbase includes the end boundary. It was trimmed by
  construction and is absent from the grid and stores. QA counted it and did not use its values.
- **No filled prices.** QA rebuilt each grid independently from the raw rows, with NaN for every
  absent slot. The store's `data_hash` (sha256 over the open-time and candle arrays) equals the
  QA-rebuilt grid's hash for all 12 products, which proves the stores were built from exactly
  these unfilled grids. Store `source_metadata` minus the loader-added keys equals the manifest
  JSON exactly. Its provenance, page sha list, first verified open and statistics equal the QA
  values.
- **Unreferenced page directories.** These are only bounded discovery samples, 2 per product
  (plus 2 launch samples for ADA, DOGE, LINK, SOL and DOT), each 24 buckets and all inside
  [source start, 2025-07-01]. LTC also holds the preserved staging directory `.pending-ivdpunnn`
  (old TLS failure). No unexpected files were found. Exactly 6 retry `failure_*.json` files sit
  inside page directories (LTC 1, BCH 1, XRP 1, DOT 2, ATOM 1); see the ledger section.

## HTTP budget and ledger

- **Budget state.** `http-budget.json` shows 29186/35000 with schema and limit intact. The receipt
  budget runs from 151 before to 29186 after the invocation.
- **Ledger.** Files `00001`–`29186` are contiguous, each record's number matches its file, and no
  record is left `precharged`.
  - Attempts 1–151 were charged before the invocation: 138 completed and 13 failed (12 discovery
    DNS failures plus 1 pipeline-v2 TLS failure).
  - Attempts 152–29186 fall inside the invocation: 29,029 completed and 6 failed. The 6 failures
    were `URLError` on retry index 1, and each later completed on retry 2.
- **Attribution.** Every non-reused manifest page maps to exactly one completed attempt. The
  29,029 in-invocation completed URLs are exactly the pages fetched during the invocation. The 92
  remaining LTC pages were fetched earlier by the failed pipeline-v2 run, and 92 + 29,029 equals
  the 29,121 planned new pages.
- **Scope.** No ledger URL requests data at or after 2025-07-01. No page was requested after the
  receipt.

## Store, chronology and labels (independent recomputation, all rows)

- **Origins.** QA recomputed the candidate rule from its own grid: hourly T in
  [2019-01-01, 2025-07-01); the predecessor close at T−1440h must be inside the grid; T ≥ first
  observed open + 300 s + 1440 h, so no prelisting window is used; an observed close at T; and
  valid returns ≥ 0.95 × 17,280. The resulting `origins` array equals the stored array exactly,
  and all per-partition exclusion counts equal the stored counts.
- **Forecast time, partitions and holdout.** `forecast_available_at` equals T+60. Recomputed
  partitions equal the stored ones: fit is before 2024-07-01, DEV runs July–September 2024,
  calibration covers Q4 2024 and validation covers H1 2025. There are 0 rows at or after
  2025-07-01, so no holdout payload exists.
- **Labels.** `label_endpoints` equals T + {3, 24, 168} h, and `label_available_at` equals the
  endpoint plus 60 s. `validlabels` was recomputed as maturity (endpoint + 60 s strictly before
  the partition end), endpoint inside the source and an observed endpoint close. It equals the
  stored array exactly.
- **Targets.** Recomputed as log(close(T+h)) − log(close(T)) for valid cells and 0 otherwise, the
  targets are **bitwise equal** to the stored values for all 12 products.
- **Maturity margins.** The maximum valid label availability per partition, across all 12
  products, is 2024-06-30T23:01Z for fit, 2024-09-30T23:01Z for DEV, 2024-12-31T23:01Z for
  calibration and 2025-06-30T23:01Z for validation. Each is strictly before its cutoff, so **no
  label crosses its partition cutoff.** Label-exclusion counts equal the stored metadata.
- **Fit-only preprocessing.**
  - QA independently recomputed every feature (all 880 buckets × 10 features) for every fit row
    from its own grid, following the documented E/D/C/B/A layout and feature formulas.
  - Scaler rows are the fit rows with at least one matured fit label. The counts equal the
    metadata value `preprocessing_fit_rows`, and they are 3–6 fewer than eligible fit origins.
  - Recomputed `fit_counts` equal the stored values exactly. Means agree within ≤ 2.3e-11 std
    units and population std within ≤ 1.6e-11 relative.
  - Unit-std substitutions (std ≤ 1e-8 becomes 1) agree between QA and the store. There are 880
    cells per product, all of them the constant history-hours feature, except DOGE with 883.
  - Recomputed `target_counts` equal the stored values exactly, and `target_scales` agree within
    rtol 1e-12.
  - `preprocessing_hash` was recomputed and matches.
- **Stored features, every row.** All 519,968 store rows were recomputed with QA's own fit
  scalers:
  - Missing flags equal the stored flags exactly for every row, bucket and feature.
  - Masked values are 0 and all values are finite.
  - The maximum absolute difference between QA and stored standardized values is ≤ 6.1e-6, which
    is float32 rounding.

## Per-product table (QA-recomputed; equal to the saved handoff counts table in every column)

| Product | Grid start (UTC) | First observed | Missing / expected 5m | Missing before first obs / after | Fit | DEV | Cal | Val | Scaler rows | Store rows | Longest post-first gap |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| LTC-USD | 2018-11-01 23:55 | 2018-11-01 23:55 | 471/700705 | 0/471 | 48158 | 2208 | 2207 | 4344 | 48155 | 56917 | 62 slots |
| BTC-USD | 2018-11-01 23:55 | 2018-11-01 23:55 | 333/700705 | 0/333 | 48172 | 2208 | 2207 | 4344 | 48169 | 56931 | 55 slots |
| ETH-USD | 2018-11-01 23:55 | 2018-11-01 23:55 | 267/700705 | 0/267 | 48176 | 2208 | 2207 | 4343 | 48173 | 56934 | 54 slots |
| BCH-USD | 2018-11-01 23:55 | 2018-11-01 23:55 | 3066/700705 | 0/3066 | 47671 | 2206 | 2207 | 4343 | 47668 | 56427 | 5.27 d from 2018-11-15 (context) |
| XRP-USD | 2018-11-01 23:55 | 2019-02-26 17:00 | 294616/700705 | 33613/261003 | 22286 | 2208 | 2206 | 4344 | 22280 | 31044 | **905.1 d, 2021-01-19 → 2023-07-13** |
| ADA-USD | 2021-03-18 00:00 | 2021-03-18 16:05 | 347/451008 | 193/154 | 27357 | 2208 | 2206 | 4344 | 27354 | 36115 | 60 slots |
| DOGE-USD | 2021-06-03 00:00 | 2021-06-03 16:10 | 311/428832 | 194/117 | 25510 | 2208 | 2206 | 4344 | 25507 | 34268 | 60 slots |
| LINK-USD | 2019-06-26 00:00 | 2019-06-27 16:30 | 1302/632736 | 486/816 | 42429 | 2208 | 2207 | 4344 | 42426 | 51188 | 65 slots |
| SOL-USD | 2021-06-17 00:00 | 2021-06-17 16:05 | 316/424800 | 193/123 | 25175 | 2208 | 2206 | 4344 | 25172 | 33933 | 60 slots |
| AVAX-USD | 2018-11-01 23:55 | **2021-09-30 19:00** | 307801/700705 | 306373/1428 | 20776 | 2208 | 2207 | 4344 | 20773 | 29535 | 62 slots |
| DOT-USD | 2021-06-16 00:00 | 2021-06-16 16:10 | 464/425088 | 194/270 | 25192 | 2206 | 2206 | 4343 | 25189 | 33947 | 62 slots |
| ATOM-USD | 2018-11-01 23:55 | **2020-01-14 18:15** | 130070/700705 | 126364/3706 (2,991 runs) | 33994 | 2194 | 2204 | 4337 | 33991 | 42729 | 61 slots |

A slot is one 5-minute candle. The common 54–65-slot gap starting 2023-03-04 ≈ 17:00Z is shared
across products, which suggests a venue-wide outage.

**Coverage caveats.**
- XRP, AVAX and ATOM must **not** be described as continuous coverage. XRP has a 905-day hole.
  AVAX history starts in 2021-09 and ATOM in 2020-01, and ATOM has thousands of short interior
  gaps.
- Missing slots before the first observation are unavailable or prelisting slots, not outages.
- For the five launch-hint products, the first observation is strictly after the grid start, so
  no observed data inside the requested window was left-censored. Listing dates remain unknown,
  and history before the requested start was never requested.
- The deliberately chosen 12-product universe of currently `online` products is **not
  survivorship-free.**

## Populated balanced sampler (real store)

The test ran the executed `multiasset_store.load_asset_store` on all 12 real stores, which rehashed
every payload in 23.4 s, followed by `balanced_epoch(batch_size=32, seed=7)` for **two full epochs**
(0 and 1).

- **Draw count and batching.** Each epoch makes 578,076 draws, which equals 12 × max fit rows
  (ETH, 48,173). That gives 18,065 batches, with a final partial batch of 28 kept.
- **Sequence.** For both epochs, the emitted (product, origin) sequence equals **exactly** an
  independent replay with `Generator(PCG64(SeedSequence([seed, epoch])))`: draw the asset
  uniformly from the sorted assets, then draw a fit row uniformly with replacement.
- **Item checks.** Every drawn item is a fit row with a valid label, label availability before
  2024-07-01, finite `[1,880,10]` features, matching layout hash and data version, and
  `forecast_available_at` = T+60.
- **Uniformity and duplication.** Asset uniformity gives χ²(11) = 9.39 and 6.35. Because draws are
  with replacement, unique-row coverage per epoch is 63% for the largest assets and up to 90% for
  AVAX. Small assets are therefore heavily oversampled, as designed. Rows are independent; this is
  not a synchronized attention-set sampler.
- **Determinism, flattening and seed sensitivity.** Repeating the first 200 batches reproduces the
  sequence. With `flatten=True`, the `[1,17600]` layout equals bucket-major values followed by
  flags. Seed 8 and epoch 1 produce different sequences.

## Sole-supervisor ownership and preserved failures

- **Single invocation.** Exactly one receipt exists under `runs/multiasset-expansion`. The launch
  record shows PID 3326889, and the prelaunch check found no existing supervisor.
- **Lock and timeline.** `acquisition-supervisor.lock` (inode 47714443, size 0) was created at
  2026-10-20T10:59:49.48Z, just before the receipt start. Product logs show strictly sequential
  start/complete events. All 29,035 invocation attempts fall inside the owning product's log window
  and target that product's manifest pages. Each store's `metadata.json` mtime falls inside its
  product window, so every store was built by this invocation. No supervisor process is running
  now (pgrep exit 1).
- **Preserved old failures.**
  - The pipeline-v2 failure is kept: exit 1, `pipeline-v2.status.json` with phase `failed`, and
    its logs.
  - The LTC staging record `LTC-USD/pages/.pending-ivdpunnn/raw/failure_1e96…json` is kept (TLS
    failure at 2026-10-19T22:40:54Z).
  - All 12 product-level DNS failures from discovery (`*/failure_*.json`, 2026-10-19T22:21Z) are
    kept.
  - The 13 pre-invocation failed ledger attempts are kept, and the budget was never reset.
- The routing-registration failures (`failed-job-audit*.route.json`, the pre-admission length
  failure) are present and unchanged.

## Findings

| # | Severity | Finding |
|---|---|---|
| F1 | Low (non-blocking contract deviation) | The index has no `verification:{verified_at_utc,commands,evidence_paths}` block and no top-level `approval`/`source_freeze`, although `docs/MULTIASSET_ARTIFACT_LIFECYCLE.md:73-79` requires them. The executed `multiasset_acquisition.py:197-206` never emits them, and it publishes the index automatically when the receipt is complete (`:193`) rather than "after successful full verification". Approval and source freeze are hash-pinned transitively in the index-pinned receipt (`:121`), and this QA independently verified the whole graph, so integrity is not affected. Either update the lifecycle doc to the implemented contract, or treat this report as the verification record. |
| F2 | Info | The receipt directory is `runs/multiasset-expansion/resume/<UUID>/` rather than the lifecycle doc's `invocations/<UUID>/` (`LIFECYCLE.md:28`), because the launch used `--run-root …/resume`. The content schema matches. |
| F3 | Info | The index records counts, exclusions and scales only transitively, through store-metadata hashes and the hashes of the `mean`/`std`/`fit_counts`/`target_scales` payloads, not inline. This QA reconciled them against independent recomputation. |
| F4 | Info | Each product's final raw page (and the end-boundary discovery sample) contains one end-inclusive candle with open time 2025-07-01T00:00Z, which is H2-timestamped. It is trimmed and never enters the grid or stores (`multiasset_ingestion.py:341`). Anyone using the raw cache must keep the half-open trim. |
| F5 | Info | `CLAUDE_CODE_HANDOFF.md` §4 says raw-page and payload hashes "were NOT recomputed"; that statement is now superseded by this review for the exact hashes above. The handoff counts table is reproduced exactly. |

No Critical, High or Medium findings. Temporal leakage: none. Label availability: strict.
Missingness: preserved with explicit flags. Provenance: complete. Final holdout: absent.

## Commands, exit codes and logs

All commands ran under `nice -n 10 ionice -c3` with OMP, MKL and OPENBLAS threads set to 1,
`.venv/bin/python`, and at most 4 concurrent processes. Logs and JSON results are in
`runs/multiasset-expansion/qa-claude/`.

| Command | Exit | Log / result |
|---|---|---|
| `python -I audit_product.py XRP-USD` (raw → grid → store, no `crypto_predictor` import) | 0 | `log_XRP-USD.txt`, `result_XRP-USD.json` (59 s, 2.2 GB RSS) |
| `xargs -P4` of `audit_product.py` over the other 11 products | 0 for 10; **1 for DOT-USD run 1** | `log_<P>.txt`, `result_<P>.json`, `exitcodes.txt` (50–180 s, ≤ 3.2 GB RSS each) |
| `python -I debug_dot.py` (stored masks vs stored `fit_counts` over fit rows) | 0 | `log_debug_dot.txt`: 0 differing cells |
| `audit_product.py DOT-USD`, runs 2 and 3 | 0, 0 | `log_DOT-USD.run{2,3}.txt`, `result_DOT-USD.run2.json`, `result_DOT-USD.json` (identical) |
| `python -I audit_global.py` | 1, then 0 | `log_global.txt`, `result_global.json`. The first run failed only on a QA-side check that assumed ≥ 1.0 s between `charged_at` stamps. Stamps are written after the fsync, so the true minimum is 0.90 s and the median 1.050 s; the check became informational. |
| `python audit_sampler.py full` (imports the executed `multiasset_store`) | 0 | `log_sampler.txt`, `result_sampler_full.json` (144 s) |
| `aggregate.py` | 0 | `aggregate.txt` |

## Limitations

- **DOT-USD run 1 anomaly.** The first DOT-USD run reported one `fit_counts` cell off by 1, which
  shifted the mean by 5.8e-6 std units and the std by 1.9e-5 relative. In the same run, payload
  hashes and exact per-row mask equality still passed, and stored masks reproduce the stored
  counts exactly. Two reruns were identical and passed. The anomaly is a non-reproducible
  QA-process transient during the parallel run; no MCE or EDAC errors were logged. It is not an
  artifact defect.
- **Sampler RSS.** The sampler process peaked at 17.9 GB RSS, above the brief's ~8 GB guidance. The
  figure is dominated by file-backed memmap pages from random row reads across the 22.9 GB stores.
  Anonymous memory was not measured separately. No artifact was affected.
- **Ownership evidence.** Sole ownership of the supervisor is established from a single receipt,
  lock-file timing, strictly sequential ledger and log windows, the prelaunch process check and
  store build times. Past flock state cannot be proven retroactively.
- **Unmeasured assumptions.** The 60 s publication latency is an assumption, not measured. Coinbase
  retrieval-revision effects (see `LTC_TARGET_ALIGNMENT.md`) are not assessed here.
- **Attestation lifetime.** This attests only the exact hashes above. Consumers must re-verify
  current transitive hashes before use. Any change to an artifact invalidates this PASS
  operationally.
