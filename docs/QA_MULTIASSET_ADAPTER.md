# QA: synchronized multi-asset set adapter

**Verdict: PASS_WITH_CONDITIONS** (2026-10-25 UTC). Task `multiasset-sync-adapter-v1-qa`,
independent review of producer `multiasset-sync-adapter-v1` (distinct actor
`claude-code:7fb51195-ef91-41d0-9f45-25f60874ebc5/agent-adab9879b7c5720f0`). CPU only. No
training, no GPU or CUDA, no Phi-4 load, no routing commands. Producer files were not edited.

## Reviewed snapshot (verified before and after review, unchanged)

| File | sha256 |
|---|---|
| crypto_predictor/multiasset_sets.py | `cc011c749a787c5266d7914a53ff596b9f4a54cef54d0f85adfd00f6687f56dd` |
| tests/test_multiasset_sets.py | `a4d632f57ceb2a5704e19d44b6f1a8c46679777f264cc6008334dba51fe4d69f` |

I found no temporal leakage, no input mask derived from labels, no use of the final holdout and
no contamination of the loss. The adapter adds no features, scalers or labels of its own. It
reads the approved stores' admitted rows, `validlabels`, and fit-only scalers and target scales.

## Findings

1. **Medium (condition): evidence mode does not rehash the large payloads.**
   `multiasset_sets.py:114-118` checks only the headers and sizes of `features.npy` and
   `missingness.npy`. A corruption that keeps the file size goes undetected (the producer
   documents this at `tests/test_multiasset_sets.py:311-318`). STATUS.md:38-40 says "Re-verify
   data hashes on read" because of a possible host-memory fault. Step 4 says not to repeat a
   full rehash when valid evidence can be reused. These two instructions conflict; I report the
   conflict rather than choose between them. **Condition:** before any pilot uses these
   payloads, run `open_stores(..., verify='full')` once on the selected stores (BTC/ETH,
   about 5 GB), or the overseer records an explicit decision to waive it. The dataset approval
   is bound by constants in the code (`multiasset_sets.py:40-42`); the code does not query
   router state at runtime.
2. **Low (condition): the adapter's identity registry is not bound to the model's registry.**
   `to_model_inputs` (`multiasset_sets.py:386-396`) does not compare
   `batch['metadata']['registry_keys']` with `model.registry.keys`. I passed IDs built from a
   reversed registry to a model built on the canonical registry, and the model accepted them
   silently. The default canonical registry matches the model. **Condition:** pilot code must
   assert that the two registries are equal.
3. **Low, informational: the "at least one valid target" eligibility rule selects on label
   availability.** The rule is at `multiasset_sets.py:243-248`. An origin's label can be
   invalid for two reasons: (a) maturation, which is a deterministic function of T and the
   split end and reveals no future information; (b) an unobserved endpoint close, which does
   depend on the future. The rule never feeds `input_available` or attention. It removes only
   origins that would give zero gradient and cannot be scored. It matches the store's own
   convention (`multiasset_store.py:240`). On the real store, all 12 no-target exclusions are
   case (a); none depend on the future. **Condition:** comparators must use the same
   `eligible_origins` and report the exclusion counts.
4. **Low: one batch can contain the same origin twice.** `batch()` accepts duplicates
   (`multiasset_sets.py:299-311`), which would double-weight that origin in the loss.
   `iter_batches` never produces duplicates.
5. **Low, informational: unavailable slots are filled with zero values and zero missing
   flags** (`multiasset_sets.py:315-349`), so they look like observed data. This is safe
   because the model masks on `input_available` (check G). A consumer that ignores that mask
   would misread the data.
6. **Low: test portability and coverage.** The tests hard-code absolute paths
   (`tests/test_multiasset_sets.py:20-22`) and skip when they are absent. The approved index
   exists only in the `.worktrees/router-systems` worktree, so cleaning that worktree breaks
   the binding. The real-store test (`:401-432`) does not assert the reported eligibility
   numbers; I reproduced them independently below.
7. **Informational: loss normalization.** The loss is pooled over valid cells
   (`asset_set_model.py:124-128`, `mean_variance.py:46-50`), so assets with more valid cells
   carry more weight. The pilot proposal must state this. The universe is disclosed as not
   survivorship-free (`multiasset_sets.py:19-20,44`).

## Checks run

- **Focused tests** (exact command from the brief, `.venv-backbone`, `CUDA_VISIBLE_DEVICES=`):
  **81 passed, 0 skipped**, about 16 s. Log:
  `/tmp/claude-1000/-home-linde-Desktop-crypto-predictor/7fb51195-ef91-41d0-9f45-25f60874ebc5/scratchpad/focused_tests.log`.
- **Independent eligibility recomputation from the raw `origins` and `validlabels` arrays**
  (split bounds hard-coded from the spec; adapter not used). Every count matches the producer
  and the adapter:

  | Split | Candidates | No input | No target | Eligible (12 assets) | Eligible (BTC/ETH) |
  |---|---|---|---|---|---|
  | fit | 48192 | 16 | 3 | 48173 | 48173 |
  | dev | 2208 | 0 | 3 | 2205 | 2205 |
  | calibration | 2208 | 1 | 3 | 2204 | 2204 |
  | validation | 4344 | 0 | 3 | 4341 | 4341 |

  Exclusions that depend on the future: 0. Origins where all 12 assets are available:
  5254 / 2188 / 2199 / 4331. BTC/ETH IDs are [1, 2].
- **Dataset approval binding.** The index sha256 is `6d253175…c123c136`. It equals the router
  approval snapshot for `multiasset-artifacts-v1` (read from `runs/task-router/state.json`;
  router not run). The QA report sha256 `751638a6…` matches at the approval's `report_path`.
  All 12 store `metadata.json` hashes equal the index entries.
- **Adversarial checks, 25/25 PASS**
  (`/tmp/claude-1000/-home-linde-Desktop-crypto-predictor/7fb51195-ef91-41d0-9f45-25f60874ebc5/scratchpad/qa_adversarial.py`,
  my own fixture):
  - **A.** Each label equals log(close[T+h]) − log(close[T]) taken from the raw closes, divided
    by the stored fit scale.
  - **B.** Perturbing or removing the endpoint closes changes only the affected target cells.
    Features, `input_available` and IDs stay the same, and the asset stays available as context.
  - **C.** Perturbing every candle after T, including the one closing at T+300, leaves all
    origins ≤ T unchanged (rows, features, masks and labels matured by T). Changing the close
    at T changes only that asset's features. A missing close at T makes only that asset
    unavailable, with zero features and NaN targets.
  - **D.** No late-listed rows appear before listing + 300 s + 60 days.
  - **E.** Maturation edges at FIT_END−4h and FIT_END−3h behave correctly. Cross-split
    origins, the holdout, non-hour origins and unknown splits are rejected.
  - **F.** IDs follow the registry key, not the array slot. A joint permutation reorders every
    per-asset field. A registry missing a selected asset is rejected.
  - **G.** Garbage features or IDs in an unavailable slot do not change the available outputs.
    The loss equals the mean over valid cells, and gradients stay finite with NaN invalid
    targets. CUDA was never initialized.
  - **H.** Evidence mode rejects a mismatched product directory and tampered `validlabels`,
    and requires the index.
  - **I.** At the real dev end: T−24h has only 3h valid; T−4h has only 3h; T−3h has none. All
    labels at the first calibration origin are valid and mature before CAL_END. The real
    stores are memory-mapped.
- **Code trace.** The adapter checks `asset_origin == T` and `forecast_available_at == T+60`
  (`:338-341`). `_validate_store` recomputes partitions, endpoints, maturation and fit-only
  scales (`:153-192`). All-unavailable inputs and zero-valid batches fail deterministically.
  Batches are capped at 64 origins, with bounded memmap reads.

## Environment classification (checked by reading)

The 41 asset-set failures (`No module named 'transformers'` in `.venv`) are environmental and
resolved by `.venv-backbone`. The 5 `ltc_approval_config` failures are a fixture problem: the
fixture's task dict (`tests/test_ltc_approval_config.py:47-50`) lacks `task_id`, so
`Router._approved` (`task_router.py:549-550`) catches a `KeyError` and returns `False`. This
does not affect the adapter. I did not recheck the DNS (7), highres_process_continuation (2)
or task_brief (1) failures, which are outside this task's scope.
