# Independent multiasset store v1 code review

- Verdict: **PASS for the frozen feature-store code/fixture scope only. Real dataset approval: PENDING.**
- Review time: 2026-10-19T22:25:44Z (UTC; report completion time).
- QA task: `multiasset-store-v1-qa`; producer: `multiasset-store-v1`.
- Independent reviewer: `/root/multiasset_store_v1_qa_6e786c7b`; requested and observed `gpt-6.1-sol`, `medium`, STANDARD. This uses the explicit current-user dataset-only STANDARD exception; it does not change global policy or authorize training.
- Normal invocation recorded against genuine runtime session `01a15643-ed90-7391-8ab5-3abb9244a9cf`, observed at `2026-10-19T22:24:16.122Z`, client `0.163.0`. Routing provenance is the admitted offline `fallback:no_key` route, zero paid calls; no live provider verification is claimed.

## Exact reviewed inputs

Producer worktree: `/home/linde/Desktop/crypto-predictor/.worktrees/model`.

| Path | SHA-256 |
| --- | --- |
| `crypto_predictor/multiasset_store.py` | `1739bc6fd7ebc55dd406262318cbf319bf52f478f82bbf7d6abc725b12d8731f` |
| `tests/test_multiasset_store.py` | `47f1bbbd335cb2edcb954ab72484f1710a9b2c04fff278339ec1c12d038139f7` |
| `docs/MULTIASSET_STORE.md` | `7118c7b412f76a5110e98baea68e0714db93568286d03de07abe0aa7df2267fe` |
| ROOT and producer `crypto_predictor/multiasset_contracts.py` | `2b499c4503cf91b0fcc91d089ddac9040fa62d5110248585ac00a9c917d0798a` |

The shared contract was independently inspected against ROOT `docs/experiments/MULTIASSET_DATASET.md`: twelve explicit Coinbase Exchange USD candidate products; 2019 start and own 60-day history; 3/24/168h labels; July 2024, October 2024, January 2025 and July 2025 cutoffs; 60-second assumed latency; no H2 2025 target materialization. Registry metadata is descriptive identity, with no embedding/model adaptation.

ROOT and producer `highres_features.py` match SHA-256 `a6f6bde6c279248ba2d29424344f2312d7e9ccdef998b3bfc3f22b5743621993`. Existing feature-builder/model/loss GPU evidence is reused for unchanged scope; no model or loss claims are added here.

## Checks actually run

All commands ran in the exclusive QA worktree `/home/linde/Desktop/crypto-predictor/.worktrees/router-qa`; explicit Python `sys.path` selected the producer tree for tests, and ROOT for the routing helper. Environment used ROOT `.venv/bin/python`, with CPU thread limits. No dependency installation, network requests, GPU operation, checkpoint loading, training or scoring occurred.

1. Read architecture QA responsibilities, workflow, routing usage, canonical dataset spec, shared contract and all three frozen producer files. Verified the hashes above.
2. Independently reran producer tests: `python -c 'import sys;sys.path.insert(0,"/home/linde/Desktop/crypto-predictor/.worktrees/model");import pytest;sys.exit(pytest.main(["-q","/home/linde/Desktop/crypto-predictor/.worktrees/model/tests/test_multiasset_store.py"]))'`. Exit 0: **25 passed in 2.24s**. Log: `runs/multiasset-store-qa/producer-tests.log`.
3. Ran independently authored `runs/multiasset-store-qa/independent.py` using ROOT Python. Exit 0: **six check groups passed**. Log: `runs/multiasset-store-qa/independent.log`. The script and logs are ignored local evidence, not production changes.

Independent calculations covered 33 bucket cells across three origins and all five age blocks, including block edges and newest observations. Direct loops derived all ten features and flags from own-asset five-minute candles: first/last/min/max adjacent log returns, sum, square-root sum of squares, mean log1p volume, adjacent-return coverage, grid duration and mean relative range. Fixtures included missing candles and separately missing volume/range. Independent canonical-boundary fixtures tested each horizon at endpoint=cutoff and endpoint=cutoff-1h across all four real partition cutoffs; only endpoint+60s strictly before cutoff was valid. Future timestamps in boundary fixtures are descriptive test inputs only, not acquired or stored H2 data.

Three separate LTC/ETH/SOL compact stores independently checked eligible fit-only masked means, population standard deviations/counts and horizon RMS target scales against direct calculations. Read-only memmaps, boolean persisted flags, 17,600 bucket-major values/flags order, invalid-target zeroing and upper origin bounds were verified. Unequal fit-row populations checked deterministic replacement sampling, documented epoch length and epoch-dependent sequence; every eligible evaluation origin was visited exactly once. A changed boolean payload was rejected by hash verification.

Producer checks additionally covered future perturbation invariance, identity rejection, absent exact target endpoints, no return bridging over gaps, complete predecessor/60-day admission, leading empty later-listing history, coverage/current-close exclusions, missing-data scaler counts, manifest/payload/identity tampering, no-fit and individually absent 168h fit labels, and deterministic sampler identity mapping. These checks were actually rerun, not inferred from the producer log.

## Findings and limits

No blocking correctness finding in this frozen code scope. Candidate origins require index>=17,280, their own first observed close plus 60 days, positive current close and >=95% adjacent-return coverage. Masked observations do not enter scaler moments; fit rows require at least one matured valid fit label. Each horizon requires a nonzero eligible fit count, otherwise the store reports explicit insufficiency. Labels use the exact own-asset endpoint, and availability+partition purge is enforced before reading target values. Partition timestamps beyond the approved endpoint may exist as metadata; future target values are never materialized by the builder.

Sampling selects a sorted eligible asset uniformly then a fit row uniformly with replacement. Epoch length is K times the largest eligible per-asset fit-row count; there is no assumption that this is one pass through all rows. Evaluation retains horizon masks. Features/scalers are never pooled across assets.

Storage writes feature/mask chunks to per-asset memmaps; source/grid summaries and O(number of origins) labels are held in RAM. Resource estimates and free disk/RAM checks precede builder allocation; OS page cache and process-lifetime RSS semantics are disclosed. Atomic completion metadata, canonical layout/schema and source identity checks, manifest/payload/preprocessing hashes reject incomplete or altered artifacts. Hashes ensure immutable artifact consistency, not malicious-writer authentication. The trusted ingestion loader remains responsible for validating HTTP manifests and source provenance before asserting `verified=True`.

Actual acquisition and full materialization are **not ready for approval**. This review does not certify twelve-product availability, listing dates, full real-data coverage, actual source provenance, real missingness, production resource measurements or the acquisition shared 35,000 HTTP-attempt ledger. Acquisition implementation/request accounting is a separate linked data-review scope. After actual acquisition, independently audit manifests, provenance, shared attempt counts, coverage/exclusions, per-asset fit/horizon sufficiency and real build completion before declaring the dataset complete. No predictive performance or experiment promotion is established by synthetic fixtures. No H2 evaluation, model adaptation or compute launch is authorized.

## Execution corrections retained

The first invocation command used `python -m crypto_predictor.task_router` from the QA worktree. Python selected its older local helper and returned exit 2, `JSON input exceeds budget`. Selecting ROOT explicitly through `sys.path` resolved the import issue; the current helper recorded the genuine normal invocation successfully, without modifying routing code or state limits. An initial test command similarly imported the QA worktree package and failed collection with missing `multiasset_contracts`; explicit producer-path precedence resolved it. The successful checks above cover the intended frozen source. These were command/import corrections, not producer correctness failures.
