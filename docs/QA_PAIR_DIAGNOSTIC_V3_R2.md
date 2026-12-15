# QA: pair diagnostic v3 code, revision r2

This is the renewed review for task `pair-diagnostic-v3-code-r2-qa`, which reviews `pair-diagnostic-v3-code-r2`. It
was done by the same independent reviewer as the first review, `docs/QA_PAIR_DIAGNOSTIC_V3.md` in
`.worktrees/pair-diagnostic-v3-qa`, which is left unchanged.

Restrictions observed: CPU only (CUDA_VISIBLE_DEVICES empty). No GPU, network, secrets, weight reads or launch. No
edits to producer files, receipts, manifests or `runs/` evidence.

**Revision verdict: PASS.** R1, R2 and M1–M7 from the first review are resolved. No code condition remains open.
One non-blocking observation is listed (N1). The steps still needed before the freeze and the launch are listed
at the end. They are process bindings, not code defects.

## Producer files (sha256; identical before and after this review)

| File | sha256 | vs first review |
|---|---|---|
| crypto_predictor/pair_diagnostic_v3.py | 8bbdb6d6dffdda7f4a7d9b4d32fe49b7ca5c1a7f7e8db3e0572d76a51e95e739 | changed |
| crypto_predictor/pair_diagnostic_v3_instrument.py | f1d6fb88ce625af7c668a828240c5c0ec660debf90abad670a71c3ca7feb9457 | unchanged |
| scripts/pair_diagnostic_v3.py | 05c05783c61dfb3a56bde1392cbe9053926bb0c3a30a5e592b7ac7b6e5da7952 | changed |
| tests/test_pair_diagnostic_v3.py | d0e208134d8ba1971e45cf20d6a53ad292a77eb2ca61f8ce67cd74baf811e5f6 | changed |
| docs/PAIR_DIAGNOSTIC_V3_PLAN.md | 8a8dd61580f5518a9bf85b087ac8c1ad492679c9298198c393e38f4c3112ff6b | changed |

The worktree still contains only these 5 untracked files. The reused main-checkout sources under
`crypto_predictor/` and `scripts/` are byte-identical to my first-review scratch copy.

## Method

- I built a fresh scratch tree outside every worktree. It has the same layout and the same read-only evidence
  copies as the first review, with the revised files overlaid.
- I diffed every revised file against the first-review bytes.
- I ran the focused tests and the CPU dry-run with the double.
- I probed `finalize_decision` and `outcome_of_record` directly, and compared the old and new criteria and config
  objects.

## Results

- `tests/test_pair_diagnostic_v3.py` and `tests/test_pair_diagnostic.py`: **85 passed**, 0 skipped. This is 79 plus
  6 new tests, which matches the producer's claim.
- `dry-run --with-double` passed. It reported:
  - `cuda_initialized: false`, GPU output absent, `prior_v3_launch_evidence: []`;
  - 37 sources;
  - v2 plan `b99a86fa…` and batches `086a54ea…` / `800a2d69…`;
  - the double complete, reset-equal, with every in-run gate true.
- The dry-run digests equal the producer's claims:
  - frozen-plan content `d96ff9ede4ea44618334006c37340a5a74eb09651ef1708c8524377268de6086`
  - config `fa38ed3cadcaaac0f45cd9170fa4aef4382ef2da7c93b11eeff327c142a51c30`
  - plan `f5918631c743e489a47159b6d6256023f298766d276176d69c87e2a328aa64b5`
  - criteria `9e3320e38706111bdbcd737361eab4814e7d5957982efa7c2eef675048c4032a`
- The frozen-plan file sha in my scratch run was `bb8f778c…`. It contains `frozen_at` and is not expected to
  match any other run.

## Resolution of the first-review conditions

### R1: failure-to-outcome mapping (resolved)

**Frozen text.** In `DECISION_CRITERIA`:
- `incomplete` is now "admission/budget stop ONLY … final status stopped_*".
- `invalid` covers any terminal failure, a cleanup failure, a failed gate, an undefined ratio, final status
  `failed`, and a manifest that is not passed/stopped_* or that lacks a final-stage decision.
- `order` begins with the status check.
- A new `reading_rule` names the outcome of record.

Plan §6 says the same. Its table lists the status-level `invalid` row before `incomplete` and the gate-level
`invalid` row after it, which is consistent with first-match order.

**Code.** `finalize_decision` runs in the child's `finally`, after cleanup errors have turned the status into
`failed`, and immediately before the last commit. I probed it directly:

| Status | Decision before | Recorded decision |
|---|---|---|
| passed | final | kept |
| passed | in-run only | `invalid` (`no_final_stage_decision`) |
| failed (cleanup) | final `smaller_update_supported` | `invalid` (`cleanup_failure`, `superseded_outcome` kept) |
| running (non-Exception exit) | any | `invalid` (`final_status_running`) |
| stopped_* | final `incomplete` | kept |
| failed | final `invalid` | kept, with the reason preserved |

`outcome_of_record` returns `invalid` in these cases:
- the status is not one of passed or stopped_*;
- there is no final-stage decision;
- the outcome is not one of the names in `OUTCOME_NAMES`.

This covers a hard kill.

Other paths:
- A direct-I/O failure before any update now records `invalid` (test).
- `KeyboardInterrupt` records `running` and `invalid` (test).
- A budget stop before the load records `no_conclusion('incomplete', …)` with stage `final`, and that is kept.

### R2: AdamW first-step disclosure (resolved)

The disclosure is now in `DECISION_CRITERIA['claims']` and is therefore bound into the config's `interpretation`,
the criteria digest and the frozen plan. It is also in plan §1. Its content matches my wording: lr·g/(|g|+eps),
clip-invariant, decay inactive, a one-dimensional evaluation at one tenth of the step, r ≤ 0.5 expected,
r ≥ 0.8 informative.

**Thresholds are unchanged.** I loaded the old and new modules side by side. These are equal:
- `primary`: 2.0 / 0.95 / 0.5 / 0.8;
- `gates`;
- `reproduction` (1e-4);
- `OUTCOME_NAMES`;
- `CLIP_IDENTITY_TOLERANCE` (1e-6);
- `LIMITS`, `STOP_RULES`, `INTEGRITY`, `V2_REFERENCE`, `RATE_SOURCE` and `EXPECTED_RATES`.

The config differs from the first-review config only in `decision_criteria_sha256` and `interpretation`. The rates
are unchanged: B = 2.9999999999999997e-05 / 2.9999999999999997e-05 / 1e-05 and C = 3e-06 / 3e-06 /
1.0000000000000002e-06.

### Minor items

- **M1 (resolved).** Plan §10 now gives the stop receipt as `runs/ltc-highres/stop-receipt.json` with sha `e93ce677…`
  and names the six `STATUS_APPROVALS` IDs.
- **M2 (resolved).** `decision_in_run` (stage in-run) is kept. `decision` is a copy that the final-stage evaluation
  replaces (test).
- **M3 (resolved).** On a complete comparison, an undefined primary ratio fails a `primary_ratio_defined` gate,
  which gives `invalid` (test).
- **M4 (resolved).** The module docstring now says "pre-specified (self-attested, hash-frozen; not preregistered)".
- **M5 (resolved).** The `open_sets` index fallback is declared in the launcher docstring and in plan §2.
- **M6 (resolved).** The update-2 reproduction requirement is stated in the frozen claims and in a plan §6
  reporting note.
- **M7 (resolved).** The entry is committed as `committed_in_memory`, `counted: True`, before the accumulation
  summary is computed. A summary failure after the step therefore leaves the counts consistent: the entry is
  counted and `scratch_updates` is 1 (test). The commit is durable JSON I/O, so there is no numeric effect.

## Nothing else changed in substance

- **Module diff:** limited to the items above. The run loop is otherwise the same as in the first review; the only
  change is the M7 reordering of the record and commit.
- **Launcher diff:** the shared `no_conclusion` replaces the private helper; `finalize_decision` is added in
  `finally`; the docstring is updated.
- **Unchanged:**
  - caps, lock, freshness, admission and the no-retry rule;
  - bindings, the frozen-plan mechanics and the integrity disclosure;
  - the instrument module;
  - every reused source.
- **Tests:** only additions. The 79 earlier tests are unchanged and pass.
- **B path:** it remains bitwise equal to v2 B (the unchanged test passes).

## Observation (non-blocking)

- **N1.** `outcome_of_record(None)` raises `AttributeError` instead of returning `invalid`. That happens when no
  manifest exists, for example after a child precheck failure, which writes only `child-precheck-failure.json`.
  The launcher never calls the function this way, and the frozen reading rule already says a missing final-stage
  decision is `invalid`. Whoever reads the result should treat an absent manifest as `invalid`. Using
  `(manifest or {})` in both places would be a one-line hardening, but it would require a new review and freeze, so
  it is not requested.

## Remaining steps before freeze and launch (from plan §10; process, not code)

1. Router approval of `pair-diagnostic-v3-code-r2`, byte-bound to the revised 4 code files in
   `.worktrees/pair-diagnostic-v3`.
2. A PASS receipt `runs/pair-diagnostic-v3/code-qa-receipt.json`. It must bind all 37 `SOURCES` at the hashes above,
   with `open_conditions: []`. Its report path must not be a v1/v2 QA report.
3. Byte-exact integration into the main checkout.
4. The main-checkout dry-run. It writes `frozen-plan.json` and then `dry-run.json`. With identical sources and
   evidence, the content sha should be `d96ff9ed…6086` and the criteria sha `9e3320e3…`.
5. GPU task `pair-diagnostic-v3-gpu` (systems), an operator record, and `gpu-authorization.json` (schema v3). The
   authorization carries:
   - the integrity disclosure;
   - the v2 conditions C1 (`key_wrapper_actual_behaviour`) and C2 (report path);
   - a statement on the BTC/ETH re-verification record.
6. Fresh user authorization (the v2 one is consumed) and host approval.
7. Any code change after this PASS needs renewed review and a new freeze.

The host-integrity prerequisite stays unresolved and disclosed: the buffered load is not attested, the shard-3
discrepancy is unexplained, and the risk was accepted by the user. The R1 residual stays open as a non-blocker for
this diagnostic.

## Limits

No GPU, timing or real-model numerical behaviour was exercised. CPU double results are mechanics only. This review
is not launch authorization.
