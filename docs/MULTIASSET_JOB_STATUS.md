# Expanded acquisition — COMPLETE; dataset independently verified (2026-10-25)

Corrected 2026-10-25 from receipts (overseer, Claude Code). Supervisor invocation
`c7384102-8981-4f31-b775-568a5a97ae2f` finished 2026-10-20T19:37:27.031719Z with
outcome `complete`, all 12 products complete. Authoritative ledger
`data/coinbase-expanded-5m-v1/http-budget.json`: **29186/35000** attempts (5814
remaining; this invocation 151 -> 29186). Receipt sha256 `1044ae91…41dfc`;
wall 31057.463s, CPU 633.990s, peak RSS 2912944128 bytes. No supervisor process or
kernel lock is held (host check 2026-10-25). **Do not restart or rerun it.**

On 2026-10-25 the overseer verified receipt/index/registry/plan/approval/freeze and all
24 per-product manifest/metadata hashes plus executed-source hashes (no drift), then ran
router `finish`; after independent QA PASS (docs/QA_MULTIASSET_ARTIFACTS.md, sha256 751638a6…) `multiasset-artifacts-v1` is **verified**. The
reviewed supervisor's index (`.worktrees/router-systems/docs/MULTIASSET_ARTIFACT_INDEX.json`,
sha256 `6d253175…`) has no `verification` block, unlike the lifecycle-doc schema;
full transitive verification belongs to linked QA `multiasset-artifacts-v1-qa`.

Everything below is the historical 2026-10-20 launch snapshot
(PID 3326889, counter 242) kept for provenance; it is not current state.

Reliability code independently approved:47 focused producer tests,17 independent
checks;42 ROOT integration checks. Exact report: [QA_MULTIASSET_RELIABILITY.md](QA_MULTIASSET_RELIABILITY.md).
Output producer `multiasset-artifacts-v1` remains invoked; separate linked
`multiasset-artifacts-v1-qa` is pending actual completed artifacts. Code approval is
not data approval. No full-window gap/split/scaler results exist yet.

Read the atomic status at `runs/multiasset-expansion/resume/c7384102-8981-4f31-b775-568a5a97ae2f/status.json` and authoritative
`data/coinbase-expanded-5m-v1/http-budget.json`. Fresh outer log:
`runs/multiasset-expansion/resume-outer-20261020T105949Z-ec6fec65.log`. Each asset has its own log inside
the same UUID directory. Terminal receipt will record timings/peak RSS; these are
not yet measured final resource totals. No GPU jobs or model/checkpoint changes.

The job is detached and continues without this conversation. Do not run another
supervisor while it is active. After an explicit later resume is needed, this exact
normal-terminal command uses the same caches, plan, freeze, producer and budget,
fresh outer/UUID logs and a lock that rejects duplicates:

```bash
cd /home/linde/Desktop/crypto-predictor
log="runs/multiasset-expansion/resume-outer-$(date -u +%Y%m%dT%H%M%SZ)-$$.log"
set -o noclobber
nohup env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /home/linde/Desktop/crypto-predictor/.venv/bin/python \
  -m \
  crypto_predictor.multiasset_acquisition \
  --cache-root \
  /home/linde/Desktop/crypto-predictor/data/coinbase-expanded-5m-v1 \
  --store-root \
  /home/linde/Desktop/crypto-predictor/data/multiasset-history-60d-v1 \
  --plan \
  /home/linde/Desktop/crypto-predictor/runs/multiasset-expansion/acquisition-manifest-v2.json \
  --approval \
  /home/linde/Desktop/crypto-predictor/runs/multiasset-expansion/acquisition-approval-v2.json \
  --run-root \
  /home/linde/Desktop/crypto-predictor/runs/multiasset-expansion/resume \
  --source-freeze \
  /home/linde/Desktop/crypto-predictor/runs/multiasset-expansion/reliability-source-freeze.json \
  --producer-task-id \
  multiasset-artifacts-v1 \
  --artifact-index \
  /home/linde/Desktop/crypto-predictor/.worktrees/router-systems/docs/MULTIASSET_ARTIFACT_INDEX.json \
  --chunk-size \
  32 > "$log" 2>&1 < /dev/null &
echo "PID=$! log=$log"
```

Retry policy, incomplete-asset behavior and limitations: [MULTIASSET_RESUME.md](MULTIASSET_RESUME.md).
The below report remains historical evidence of the original failed invocation.

---

# Existing multi-asset job: failed, dataset not ready

This check performed no network requests, retries, job launches, ledger resets,
training, model loading or checkpoint changes. Checkpoints39/352 and all old
artifacts remain untouched. The saved HTTP counter remains151.

## Status and exact failure

PID2782067 no longer exists; saved exit code1 and phasefailed agree. The wrapper
ran2026-10-19T22:39:17.700017Z–22:41:24.633190Z (126.933seconds), stopped on LTC,
and completed no asset. The underlying urllib.error.URLError reports
`_ssl.c:983: The handshake operation timed out` on the request for the half-open
2019-01-17T15:55Z–2019-01-18T11:55Z source window. This is a connection/TLS error,
not an HTTP response, historical availability finding, budget exhaustion or model
failure. No HTTP status was obtained for that attempt. Root cause of the handshake
stall is not established without another diagnostic; no diagnostic request was made.
The existing transport does not retry URLError automatically. All later assets
were correctly left unattempted by the fail-fast sequence.

151chargedattempts reconcile to138transport completions and13failures:12old
sandboxDNS failures plus this TLS timeout. The newbulk stage used93attempts,
92successful and1failed. There are34,849 charges remaining under35,000; cached
successes and failure staging are preserved. No counter was reset or extended.

## Actual data availability

126published rawpage SHA256 values match sidecars, with asset/granularity/status
scope checked. This is an overseer integrity check of saved partial pages, not
independent full-dataset approval or proof of provider historical completeness.
One failed staging directory is retained. Among those126pages are34discovery
pages and92bulkLTC pages. The latter cover2018-11-01T23:55Z–2019-01-17T15:55Z:
22,073retained candles and7missing grid slots out of22,080requested. Missing
source slots are not imputed. For unrequested intervals, missingness is unknown;
absence of a completed dataset is not evidence of no trading.

The1,166priorLTC pages remain separately reusable per the reviewed plan; they were
not downloaded or rehashed in this status check. Discovery-only assets below have
no measured full-window gap/exclusion counts. Samples do not establish coverage.

| Asset | New bulk pages saved/planned | Prior pages reusable | Expanded feature store | Split counts/scales |
|---|---:|---:|---|---|
| LTC-USD | 92/1755 | 1166 | not built | not available |
| BTC-USD | 0/2920 | 0 | not built | not available |
| ETH-USD | 0/2920 | 0 | not built | not available |
| BCH-USD | 0/2920 | 0 | not built | not available |
| XRP-USD | 0/2920 | 0 | not built | not available |
| ADA-USD | 0/1880 | 0 | not built | not available |
| DOGE-USD | 0/1787 | 0 | not built | not available |
| LINK-USD | 0/2637 | 0 | not built | not available |
| SOL-USD | 0/1770 | 0 | not built | not available |
| AVAX-USD | 0/2920 | 0 | not built | not available |
| DOT-USD | 0/1772 | 0 | not built | not available |
| ATOM-USD | 0/2920 | 0 | not built | not available |

All12candidate identities remain verified from prior discovery. No completed asset
source manifests or new feature-store directories exist. Therefore full coverage,
fit/DEV/calibration/validation sample counts, exclusions, store data/layout hashes,
and actual fitted target scales cannot be approved. The expected code layout hash
is`141387680de55164a4057ebc47bc8aae4be152a2a061bbfda5912af8aa7d5d04`; it is not a hash of a completed data artifact.
Current reviewed ingestion/store source hashes match their approval snapshots.
Per-asset fit-only scaling and deterministic uniform-asset/with-replacement sampling
remain previously code-reviewed; actual populated-store sampling cannot be checked
with zero completed stores. No unchanged test suites were rerun.

## Independent QA

Completed-dataset QA: NOT PERFORMED / NOT READY. The old code/sample PASS reports
remain valid within their original scopes and are not promoted into data approval.
A distinct independent follow-up was attempted. Initial admission required a
linked task; corrected admission linked to`multiasset-acquisition-v1` failed with
`QA requires a completed implementation to review` because the producer is already
verified rather than in the gate's required implemented state. No new independent
audit or approval was claimed, no attempt limits reset, and no router change made.
Rejections are preserved as`failed-job-audit.route.json` and
`failed-job-audit.corrected.route.json`. This is an additional formal-review
registration blocker for a future full-data review, separate from the TLS failure.

## Resources and credentials

Elapsed to failure126.933seconds. New cache logical file size
1,526,057bytes (~1.46MiB), excluding existing
LTC caches, filesystem allocation overhead and logs. No feature arrays were built.
Peak RAM and CPU time were not recorded for this failed acquisition; they remain
unknown. Feature-build estimates from the earlier plan are not measurements.

Credential diagnostics only: session nonempty=false; request subprocess
nonempty=false; whitespace-free=false in both (false here because absent, not
because whitespace was detected). Established launcher exists=true and contains
its environment loading/export procedure. No key, fragment, hash, header or.env
content was printed; stored key validity was not tested and no paid call made.
Immediate`fallback:no_key`cause is missing inherited environment in both processes;
why it was absent at session launch is not proven from those booleans alone.
For subsequent sessions, use the established normal-terminal launcher:

```bash
start-crypto-predictor
```

No current environment was repaired, and acquisition was not interrupted by this
check (it had already exited). Do not rerun the old fixed wrapper blindly: it
refuses existing phase-log filenames. Any later authorized resume should reuse
the same cache/ledger/plan, retain old logs/staging, and choose a fresh invocation
log. This check did not request or execute a resume.

## Conditional pooled-training proposal — no launch

After complete source/store verification and independent dataset QA, compare
A=preservedLTC-only selected39 againstB=shared model with separately reviewed
asset identity mapping. Seed7,52complete updates,effectivebatch256,microbatch1,
uniform-asset draws withreplacement; this is a fixed-update pilot, not a complete
expanded-data epoch. Preserve the reviewed objective/gradient separation and GPU
controls. DEVselection at0/13/26/39/52, earliest ties and initialization eligible;
repeatedly inspected DEV is not a fresh test. Time budget requires a separate
measured schedule/approval, not reuse/reset of an exhausted historical window.

Fit calibration onQ42024 only; evaluate H12025 once afterselection, perasset and
horizon with macro means. Compare A/B on identical canonical LTC cells and use
matched simple baselines for other assets. Report MAE/RMSE,GaussianNLL,coverage,
width,sigma/floor saturation, resources and cross-asset-dependent time-block
uncertainty. Unequal history, compute and asset exposure are explicit confounds.
No profitability, transfer gains or independent sample-size gains are assumed.
H22025 feature-store materialization and scoring remain disabled. Raw API boundary
overflow remains preserved evidence but is excluded from retained datasets.
