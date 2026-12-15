# Reliable multiasset resume

This change is executable dataset infrastructure only. Independent code review
must PASS before any resumed data dispatch. No live-network verification, complete
historical dataset approval, training, predictive claim or order execution follows
from mocked tests. Preserve old plans, logs, discovery pages, partial staging,
source freezes and checkpoints39/352. The existing shared35,000-attempt ledger
must never be initialized again or reset for a resume.

## Transport and recovery

`coinbase_highres._request_bytes` is the sole retry loop: at most3 actual HTTP
attempts for one window, each precharged through `AttemptBudget.attempt` before
transport. Retryable HTTP statuses are429/500/502/503/504. Known temporary
connection resets/aborts/refusal, timeouts, temporary DNS and TLS handshake timeout
are retryable; unknown URL errors, permanent DNS, certificates, other TLS errors,
authentication and malformed payloads fail closed. Failures retain UUID evidence
files and original root causes. Exponential delay plus uniform0–1s jitter is
capped at8s. A valid Retry-After can raise the pause up to60s; invalid/nonfinite or
larger values stop for an explicit later resume instead of silently shortening
provider guidance. The existing minimum1.05s spacing and30s request timeout remain.

Acquisition validates planned contiguous source coverage and all existing pages
before downloading. Cached pages must contain valid raw bytes and sidecars;
corrupt or incomplete published directories are integrity failures and are never
silently refreshed. Staged failure evidence is preserved. `AcquisitionWindowError`
exposes product, half-open window, root cause, attempt count, exhaustion and evidence
paths. No asset manifest is published until every planned page is validated.

The supervisor holds one nonblocking `flock` at
`CACHE/acquisition-supervisor.lock` across all plans using that cache, through
source acquisition, store build/validation and terminal receipt publication.
Use this supervisor for bulk resume; the legacy single-asset CLI is retained for
compatibility and does not itself hold the supervisor lock. Avoid concurrent
legacy/manual acquisition or store builds against these operational roots.
The budget and cache writer additionally retain their existing shared locks.

The supervisor tries each requested product once per invocation. After a window
exhausts its3 temporary attempts, it marks that asset failed and continues other
products. It never refreshes that failed window again within the invocation.
Budget exhaustion, ledger errors, permanent transport errors, malformed data,
invalid provenance, cache integrity and store integrity stop remaining products,
which remain explicitly `unattempted`. A later authorized invocation can resume
from verified pages without charging cache hits. Complete stores are loaded with
payload/preprocessing hash verification and must match the source data version
and provenance. Existing partial stores require explicit recovery; no overwrite
or automatic cleanup is provided. Insufficient new store history is explicit and
cannot produce a completed dataset index.

## Reviewed source binding and invocation

After independent review, the overseer writes a **new** source-freeze JSON map
with the exact keys and SHA256 values returned by
`multiasset_acquisition.source_hashes()`. It covers supervisor, transport,
ingestion, store, both contracts, features and their Coinbase/contract dependencies.
The source-freeze must match the loaded modules' files exactly before any network
request or feature build. A source change requires renewed affected review and a
new freeze. Do not overwrite `acquisition-source-freeze.json` or
`dependency-snapshot.json`; those describe historical revisions.

Example after review and separate supported host-network permission:

```bash
.venv/bin/python -m crypto_predictor.multiasset_acquisition \
  --cache-root data/coinbase-expanded-5m-v1 \
  --store-root data/multiasset-history-60d-v1 \
  --plan runs/multiasset-expansion/acquisition-manifest-v2.json \
  --approval runs/multiasset-expansion/acquisition-approval-v2.json \
  --run-root runs/multiasset-expansion/resume \
  --source-freeze runs/multiasset-expansion/reliability-source-freeze.json \
  --producer-task-id DATASET_ARTIFACT_PRODUCER_TASK \
  --chunk-size 32
```

The default requests all12 canonical products; `--products LTC-USD BTC-USD` is an
explicit bounded subset. CLI exit0 means all requested products completed;
exit2 means the durable result is partial or failed. Uncaught preflight/lock
failures also exit nonzero. Successful subset execution does not complete the
12-asset milestone. The matching plan approval grants no network permissions.

## Durable evidence and artifact boundary

Every admitted invocation creates a fresh UUID directory beneath `--run-root`
with per-asset logs, atomically updated `status.json`, and immutable terminal
`receipt.json` (`multiasset-acquisition-receipt-v1`). Old invocations are preserved.
Status points at the authoritative `http-budget.json`; it is not a realtime copy
of the attempt counter while a long asset is acquiring. Terminal receipts record
before/after charged counts,35,000 limit, producer/invocation identity, UTC
start/finish, complete/partial/failed outcome, all requested product statuses,
canonical cache/store/lock paths, dataset version, partitions/source endpoint,
plan/registry/source/layout hashes, source-manifest/store-metadata hashes,
preprocessing/payload hashes, failure evidence and resource measurements.
Process peak RSS is the process-lifetime high-water mark, not per-asset allocation.
Cancellation attempts to write a failed terminal receipt before propagating;
SIGKILL/power loss can leave only running status and charged attempt evidence.

At the separately registered dataset artifact producer boundary, optionally pass
`--artifact-index docs/MULTIASSET_ARTIFACT_INDEX.json`. It requires every canonical
product complete, validates the same source/store evidence, and publishes an
immutable index with an atomic exclusive link. Existing destinations are refused.
Partial results never publish that index. The index pins the terminal receipt,
plan/registry, operational roots, version/layout/partitions/source endpoint,
source manifests and store metadata with payload/preprocessing hashes. Dataset QA
must independently follow and verify the transitive hashes; a code PASS or file
existence alone does not approve the completed dataset.

All source requests remain within the approved pre-H2 window. Boundary overflow
raw bytes stay evidence and are excluded from retained grids. Existing60-day own
history, fit-only normalization, label maturation and untouched H2 outcomes remain
requirements of the canonical dataset contract.

## Focused CPU verification

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q \
  tests/test_multiasset_acquisition.py tests/test_multiasset_ingestion.py
```

Fixtures exercise transient/permanent classification, bounded retry counts,
Retry-After policy, shared budget exhaustion, process lock exclusion, resume and
store provenance, corruption without refresh, per-asset continuation, fatal
stops/unattempted statuses, source-freeze admission, terminal cancellation evidence
and complete-only immutable artifact index publication. They make no real market
requests and establish no forecasting performance.
