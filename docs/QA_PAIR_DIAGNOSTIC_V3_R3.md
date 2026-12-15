# QA: pair diagnostic v3 code, revision r3 (narrow review)

Task `pair-diagnostic-v3-code-r3-qa` (review of `pair-diagnostic-v3-code-r3`), by the same independent reviewer as
`QA_PAIR_DIAGNOSTIC_V3.md` and `QA_PAIR_DIAGNOSTIC_V3_R2.md`. Both earlier reports are unchanged.

Restrictions: CPU only (CUDA_VISIBLE_DEVICES empty); no GPU, network, secrets, weights or launch; no producer,
receipt, manifest or `runs/` edits.

**Scope.** Only the diff against the bytes I reviewed in r2, plus confirmation that the rest is unchanged.

**Verdict: PASS_WITH_CONDITIONS.** The code, criteria and tests are correct, and the four user-required corrections
are made. One required condition remains. It is a process step that needs no code edit and no re-freeze: archive
the prior plan texts verbatim (C1).

**Disclosure.** The r2 overclaims ("for any locally smooth loss r ≤ 0.5 is the expected result"; "exactly 0.1 x …
along the identical direction") came from the wording of my own first-review condition R2. The r2 report then
accepted them. The r3 text corrects my wording, and this review supersedes it.

## Hashes (sha256; identical before and after this review)

| File | r3 | vs r2-reviewed |
|---|---|---|
| crypto_predictor/pair_diagnostic_v3.py | a0a5d7ecca114352311fa5c47fa28fb9c80b7a0dcb4974c796c73e5f667be2bf | changed |
| crypto_predictor/pair_diagnostic_v3_instrument.py | f1d6fb88ce625af7c668a828240c5c0ec660debf90abad670a71c3ca7feb9457 | unchanged |
| scripts/pair_diagnostic_v3.py | 05c05783c61dfb3a56bde1392cbe9053926bb0c3a30a5e592b7ac7b6e5da7952 | unchanged |
| tests/test_pair_diagnostic_v3.py | b48ba838131a7d2ee5567e9ba10c58d890d0320fc1398e3fd57684f2097fb0e3 | changed (additions; one test's phrases updated) |
| docs/PAIR_DIAGNOSTIC_V3_PLAN.md | 9679fed96c43aa38734e0ff5e998ea9e638404990b42e7769dcc43a7550cacaf | changed |

- The worktree holds only these 5 untracked files.
- The reused main-checkout `crypto_predictor/` and `scripts/` are byte-identical to my scratch copy (`diff -rq`).

## Runs

**Tests.** `tests/test_pair_diagnostic_v3.py` and `tests/test_pair_diagnostic.py` gave **87 passed**, 0 skipped:
85 + 2 new. The run used a fresh scratch tree outside the worktrees with the same read-only evidence copies as r2.

**CPU dry-run with the double.** It passed: the double completed, reset-equal, with every in-run gate true. Its
digests equal the producer's claims:
- frozen-plan content `c7062e78b8241862bed3c75ff2cdff093abed830593051825c4868eeb6512e5a`;
- config `ee1a38c1c19c1f0d55f3ae2b7c3e99839d71d40c61d78e834d6362784041d729`;
- plan `6d5bc4967fba82b53f55d0e5b9c1d5798da36da68d169238eb80116dac472687`;
- criteria `f4f3c41eb3bf6f38f435dc88bc746b6a96c774865b5b23a465c6c45225b1e0d6`.

## Findings on the changed scope

### 1. No smoothness guarantee; fp non-proportionality; thresholds are heuristics (done)

- **Claims text.** `DECISION_CRITERIA['claims']` and plan §1 now say:
  - "approximately lr·g/(|g|+eps)";
  - clip invariance is only approximate, because eps breaks it;
  - "only APPROXIMATELY 0.1 x";
  - fp AdamW updates "need not be exactly proportional" (per-element fp32 rounding, eps, changes that round to zero);
  - r ≤ 0.5 is "a plausible heuristic expectation … nothing guarantees it, and it is not assumed".
- **Thresholds.** The new `primary.thresholds_status` calls the thresholds 2.0/0.95/0.5/0.8 and the tolerances
  1e-4/1e-6/2e-2 experiment-specific heuristics with no significance level.
- **Overclaim grep.** I searched all 4 changed files and the launcher for: smooth, "exactly 0.1", "identical
  direction", one-dimensional, "expected result", guarantee and preregist. The superseded phrasing now appears
  only in the labelled verbatim quotes in §14.
- **Benign remaining uses.** "C is exactly 0.1 x B" in §3 and in `rate_arithmetic` refers to the IEEE learning-rate
  product, which is exact. "Smoothing of r" means that no smoothing is applied to r.
- **Test coverage.** A test asserts that the r2 phrases are absent from the claims and from the current plan text,
  outside the history section.

### 2. r is now defined precisely (done; consistent with the code)

- **Definitions.** `primary.metric` defines L_before and L_after on update-1 subset positions 0–31, with the same
  origins, labels and mask in both branches, and gives S1 = L_after/L_before. `primary.reduction` gives
  r = (S1_C − 1)/(S1_B − 1).
- **Edge cases.** `primary.edge_cases` states each one, and each matches `_rule`/`evaluate`:
  - L_before = 0 gives `invalid` through the `primary_ratio_defined` gate;
  - r is computed only when S1_B ≥ 2, so E_B ≥ 1;
  - S1_B < 2 gives `inconclusive_b_not_severe`;
  - r < 0 counts as ≤ 0.5;
  - r is never clipped;
  - M1 is computed on monitor positions 512–543.
- **Tests.** One new test covers S1_B = 2 exactly (E_B = 1, r = −0.5 → `smaller_update_supported`). Another covers
  S1_B = 1.999 (no r → `inconclusive_b_not_severe`).

### 3. Absolute losses for both branches, point primary, uncertainty separate (done; tested)

- **`same_example`.** It now carries the following, and r2's ratio fields are kept:
  - `point_delta` and `uncertainty_delta` for the subset;
  - for the monitor: point and uncertainty deltas from the previous state and from initialization, and
    `uncertainty_previous`.
- **`decision.absolute_losses`.** It is a pure read of those records and includes:
  - per branch, the monitor at initialization (point, uncertainty, valid cells);
  - per completed update, the subset before/after/delta (point and uncertainty), the monitor
    initial/previous/after/deltas, origin hashes and valid cells, and the training-mode accumulation, labelled
    separately;
  - `C_minus_B` differences of the after values, and a note that ratios are never reported alone.
- **Test.** `test_absolute_losses_and_deltas_are_reported_for_both_branches` checks every field on a full CPU-double
  run against the raw measurements, including the monitor "previous" chain and the C − B differences. The test also
  confirms the record serializes as strict JSON.

### 4. `first_update_ratio` is descriptive only (confirmed)

- It is computed in `evaluate` and returned beside `absolute_losses`.
- It is not referenced by any gate, by `failed`, by `outcome` or by `finalize_decision`. Its grep hits are the
  definition, the return statement and the claims text.
- Probe: I forced the encoder C/B ratio to 7.0 (`within_descriptive_tolerance` false). The outcome stayed
  `smaller_update_supported` with no failed gates.
- Edge cases are guarded: a zero or missing B norm gives `None`.
- On the CPU double the ratios are within 5% of 0.1 per group (test).

### 5. Thresholds and outcome logic unchanged (confirmed)

- **Criteria objects.** I loaded the r2 and r3 modules side by side. These are equal: the primary numeric
  thresholds, `gates`, `reproduction`, `outcomes`, `order`, `reading_rule`, `secondary`, `status`,
  `OUTCOME_NAMES` and `CLIP_IDENTITY_TOLERANCE`. Only `version`, `primary.metric`, `primary.reduction`, the new
  `primary.edge_cases` / `thresholds_status` and `claims` changed.
- **Synthetic grid.** I ran both `evaluate` functions on 720 synthetic reports: 12 × 12 S1_B/S1_C values, each with
  no mutation and with reset-failure, frozen-failure, incomplete and zero-baseline variants. Outcome, gates,
  failed gates, primary, monitor, reproduction and metrics were identical in all 720. The only new keys are
  `absolute_losses` and `first_update_ratio`.
- **Run loop and launcher.** The run loop is unchanged; the module diff touches only `same_example_record` and
  `evaluate`'s return. The launcher is byte-unchanged.

### 6. Version history (faithful, but incomplete as preservation → C1)

- **Accuracy.** I checked §14 against my retained byte copies of the earlier plans. It is accurate:
  - the r2 plan sha is given in full (`8a8dd615…`);
  - the r2 §1 passage, the r2 claims sentence and the r2 §6 primary paragraph are quoted verbatim;
  - the v3.1 change list is correct;
  - it states that no threshold or outcome rule changed, which holds.
- **Gap 1.** The original v3 plan hash is truncated (`6428e807…04d9`). The full value is
  `6428e807166dd083e690413d33fa40acdb998d3500a30f2cecd2f240bdf504d9`.
- **Gap 2.** The opening sentence says previous texts "can be recovered from the quoted passages … and from the
  sha256 values". That holds for r2, apart from the title, the §6 heading version and one §12 table row. It does not
  hold for the original v3: the v3 → r2 changes (§2 table, §6 outcome table and prose, §10, §12) are summarized,
  not quoted. A hash alone cannot recover a text.

## Conditions

**Required:**

- **C1 — archive both earlier plan texts verbatim before the freeze.** Add both texts as hash-verifiable archive
  files, for example under `docs/archive/`:
  - the v3 plan, sha256 `6428e807166dd083e690413d33fa40acdb998d3500a30f2cecd2f240bdf504d9`;
  - the r2 plan, sha256 `8a8dd61580f5518a9bf85b087ac8c1ad492679c9298198c393e38f4c3112ff6b`.

  Then record both paths and full hashes in STATUS or in the integration record. This makes the "preserved"
  requirement true without changing any frozen source; the archive files are outside `SOURCES`.

  I hold byte copies that I verified against these hashes:
  - `/tmp/claude-1000/-home-linde-Desktop-crypto-predictor/7fb51195-ef91-41d0-9f45-25f60874ebc5/scratchpad/qa_v3/docs/PAIR_DIAGNOSTIC_V3_PLAN.md`
    (v3);
  - `/tmp/claude-1000/-home-linde-Desktop-crypto-predictor/7fb51195-ef91-41d0-9f45-25f60874ebc5/scratchpad/qa_v3_r2/docs/PAIR_DIAGNOSTIC_V3_PLAN.md`
    (r2).

  Re-check the sha of any copy before archiving it.

**Minor (only if the plan is edited again for another reason, because an edit forces a re-freeze):**

- **N2.** Give the full v3 hash in §14. Reword the recoverability sentence to point to the archived files.
- **N1 (carried from r2, still non-blocking).** `outcome_of_record(None)` raises instead of returning `invalid`. An
  absent manifest must be read as `invalid`.
- **N3 (observation).** `absolute_losses` and `first_update_ratio` run inside `evaluate`. An unexpected exception in
  them would turn a run into a terminal failure, recorded as `invalid`. They are guarded, and they were exercised on
  the full CPU double and the dry-run without error, so no change is requested.

## Remaining process before launch (unchanged from r2)

1. Router approval of `pair-diagnostic-v3-code-r3`, byte-bound to the r3 code files.
2. A PASS receipt binding all 37 `SOURCES` at the r3 hashes, with `open_conditions: []`, after C1 is closed.
3. Byte-exact integration.
4. A main-checkout dry-run. With identical sources and evidence, it should give content `c7062e78…2e5a` and criteria
   `f4f3c41e…e0d6`.
5. GPU task, operator, and v3 authorization (integrity disclosure, C1/C2 of v2, BTC/ETH re-verification statement).
6. Fresh user authorization and host approval.
7. Renewed review after any further change.

The host-integrity prerequisite stays unresolved and disclosed. The R1 residual stays open and is not a blocker.

This review exercised no GPU or real-model numerics and is not launch authorization.
