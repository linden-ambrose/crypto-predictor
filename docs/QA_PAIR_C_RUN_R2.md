# QA: pair C-rate run preparation, revision r2 (router task `pair-c-run-qa-r2`, review of `pair-c-run-code-r2`)

Independent, narrow renewed review, 2026-11-01. Reviewer: Claude Code subagent, distinct from the implementation
owner. Preparation review only: no GPU, launch, network, staging or commit. No secret was read or printed (`.env`
was not opened). This report is the only file written in the project tree. The earlier full review is
`docs/QA_PAIR_C_RUN.md` (r1, PASS_WITH_CONDITIONS, C1/C2, A1-A9); what it verified is not redone unless a
changed line touches it.

**Verdict: PASS.** C1 and C2 are fixed and probed. A1-A6 and A9 are addressed; A7 (STATUS link) and A8 remain
overseer / informational items as before. Two new informational notes (N1, N2) carry no condition. Proposed
receipt: `open_conditions []`.

## 0. Subject (root bytes equal `.worktrees/pair-c-run`, and the hashes in `runs/pair-c-run/qa.r2.prepare.json`)

| File | r1 sha256 (QA_PAIR_C_RUN.md) | r2 sha256 |
|---|---|---|
| `crypto_predictor/pair_c_run.py` | `543c1bf3…` | `35203d87f6865414da6e501de82bcf098e644f99d96391a0d52256094065bacd` |
| `scripts/pair_c_run.py` | `13dcabde…` | `aab1dd50cac5c850694775d56d12c09eb377abe478883cc49abcf0025eda444a` |
| `tests/test_pair_c_run.py` | `39d75298…` | `6acc05279b316384bf768e04dc58813f51ef1f895eefb81b769f76981254f540` |
| `docs/PAIR_C_RUN_PLAN.md` | `03745f9d…` | `390d42a588773d09377cbb6154660052b47da39691c4088133b54bec64d1d822` |
| `docs/PAIR_RECORD_CORRECTIONS_2026-11-01.md` | `7a896721…` | `48e481fb44d7edd48baece8ac1a2b131d2227afae4e6a798e5af8a6e098d2807` |

The r1 bytes were taken from the r1 QA scratch tree (`scratchpad/qa-tree`); all five recompute to the r1
hashes above, so the diff below is against the exact reviewed r1. The owner worktree contains only these five
untracked files on clean HEAD `646722a`.

## 1. Full r1 -> r2 diff (no unrelated change)

Every hunk was read; all map to the owner's changed-line list:
- `crypto_predictor/pair_c_run.py`: task ids `-r2`; `STOP_CRITERIA.hard[0]` wording; `classify` exact
  `ValueError` mapping; `DISCLOSURES.trainer_config_optimizer_field` names `latest.json`/`best.json`
  `bindings.objective.optimizer` and `memory_backend.preset`; `BUDGET.rationale`; checkpoint-count comment.
  No behavioural change other than `classify`.
- `scripts/pair_c_run.py`: docstring (accurate-wrapper scope, manifest-JSON check, batch validation not carried
  over); `WRAPPER_BEHAVIOUR` boolean clause; `verify_wrapper` returns the accurate text; manifest-JSON comparison
  in `verify_reverify_identities` plus a result field and note.
- `tests/test_pair_c_run.py`: id updates; 3 classify assertions; 3 new tests (NaN-mu stop, forged manifest
  refusal, accurate-wrapper-only); C1 assertions on `gpu-launch.json`, `bindings.key_wrapper`, and on the
  manifest/launch/dry-run records of the admission-stop launch test.
- Plan: 9 hunks (ids, A3 disclosure, A2 file count, A5 rationale, C2 stop wording, A1 manifest check, A4 batch
  validation, A6 window replacement and host-approval clause, A2 open condition 3). Corrections: 3 hunks (id,
  A7 row 2 wording, A9 row 4 boolean, A1 §2 wording).

## 2. Tests and dry-run (scratch tree, CPU only)

- Tree `/tmp/claude-1000/-home-linde-Desktop-crypto-predictor/7fb51195-ef91-41d0-9f45-25f60874ebc5/scratchpad/qa2-tree`:
  copies of the root code, `data/` and `weights/` symlinks, only the small bound evidence files under `runs/`
  (byte-compared to root). `CUDA_VISIBLE_DEVICES=` (empty), `.venv-backbone` python, pytest from `.venv`.
- **`tests/test_pair_c_run.py`: 37 passed, 0 skipped, 0 failed (66.9 s).** 34 r1 tests + 3 new; the real-evidence
  tests (schedule, zero-return, v3 baselines, re-verification identities and manifests, wrapper bytes) ran.
- **`scripts/pair_c_run.py dry-run --with-double`: passed (62.7 s, `cuda_initialized false`).** Double: status
  completed, 12 updates, dev at 0/4/8/12, files u0/u4/u8/u12 + latest/best, `schedule_equal`, `reload_ok`,
  `production_optimizer_refused` true. Zero-return pooled point 0.33730761623193123 on 2,205 origins
  (`eb0227e5…`) / 12,858 cells; runtime table unchanged from r1 (post-load needed 2,013.6 s, margin 386.4 s,
  worst within caps 2,630.3 s, sequence 1,946.9 s). Task ids in config and frozen plan: code
  `pair-c-run-code-r2`, qa `pair-c-run-qa-r2`, gpu `pair-c-run-gpu`. Scratch outputs (frozen-plan content
  `a326249b…`, config `cddca8c3…`) are QA evidence only, not a binding (code root is the scratch tree).

## 3. Checks requested

**(1) C1 fixed.** `verify_wrapper` still runs the reviewed v2 bytes check (symlink/sha refusal) and returns
`path`, `sha256`, the accurate `WRAPPER_BEHAVIOUR` and `historical_gap` (which contains no wrapper behaviour
claim). `scripts/pair_c_run.py` has no remaining use of `V2.WRAPPER_BEHAVIOUR`. Probe: `grep -r "reads only"`
over the QA dry-run report, frozen plan and double outputs: no match; `dry-run.json.key_wrapper.behaviour`
starts "reads every line …". The suite asserts the same for `gpu-launch.json` (`key_wrapper`,
`bindings.key_wrapper`) and the run `manifest.json`. The text matches `runs/pair-trainer-v1/with_key.py`
(`49a419ac…`) as reviewed in r1, now with the A9 nuance.

**(1) C2 fixed.** `classify(ValueError('valid predictions and targets must be finite'))` -> `stopped_nonfinite`;
`ValueError('available features must be finite')` -> `failed`; the same text as `RuntimeError`, or with a
trailing space, -> `failed` (exact match only). The end-to-end test poisons μ during update 3 on the CPU double:
status `stopped_nonfinite`, error text exact, `latest.json` at update 0, files `best.json`, `ckpt-u0000-e1.pt`,
`latest.json`. The message reaches `classify` unwrapped (`mean_variance.py:48` via `set_mean_variance_loss`).

**(2) No hiding, no weakened stop.** The only status move is one exact `ValueError` from `failed` to
`stopped_nonfinite`. Both end the window with no retry and keep committed state. In the child, the final
frozen-base check still runs after a `stopped_nonfinite` return and overrides it with `stopped_integrity` if the
base changed. Input-feature defects stay `failed`. Non-finite valid targets in the store are refused at
`open_sets` in `child_precheck` (outside `classify`, written as a precheck failure). No stop threshold, cap,
guard, deadline or integrity check changed. See N1 and N2.

**(3) A1: JSON only, fail-closed, no hashing.** The new block reads `weights/phi4/download-manifest.json` and
the two store `metadata.json` files, builds the 36-entry map (8 Phi-4 + 28 payloads), and requires exact dict
equality with the record's `expected_sha256` values before the stat loop. No file is hashed except the record
itself, which was already hashed in r1. Probes on scratch copies refused, with `ValueError`: an extra or dropped
manifest entry, an extra payload, a changed payload sha. A missing manifest raised `FileNotFoundError`. A forged
record was refused at its pinned sha256. The unmodified baseline passed. Under the lock, the check runs inside
`static_bindings` in `child_precheck`, so any exception there is a precheck failure. The comparison mirrors the
v3 2026-10-29 binding check ("no manifest file uncovered").

**(4) Tests and dry-run.** 37/37 passed; the dry-run with the double passed (section 2).

**(5) Reused sources and ids.**
- `C.SOURCES` has 42 unique entries, the 5 subject files plus 37 reused files. That reconciles "37 reused"
  with "42 SOURCES".
- All 37 reused files are byte-equal to the `source_hashes` of the v3 PASS receipt
  `runs/pair-diagnostic-v3/code-qa-receipt.json` (`7eeeb6b8…`), which binds no file outside `C.SOURCES`.
- These files are untracked in the main checkout and absent from the owner worktree, which holds only the 5
  subject files. That is expected: `CODE_FILES` binds only the three code files.
- The ids are consistent everywhere: `C` constants, the launcher aliases, `BYTE_BOUND_APPROVALS`,
  `expected_authorization()`, `verify_qa`, `validate_gpu_task` (dependency on `pair-c-run-code-r2`), the tests,
  plan §0/§8/§10, the corrections header, the QA dry-run frozen plan, and the router tasks
  (`runs/pair-c-run/code.r2.task.json`; `qa.r2.task.json` `review_of pair-c-run-code-r2`).
- No `pair-c-run-code`/`-qa` id without `-r2` remains in the five files.

**(6) Corrections still true.**
- Row 2's new wording is accurate. The v3 authorization's `btc_eth_reverification.checked_2026_10_29` lists the
  stat identities and the manifest bindings, `result: "PASS"`. The record's own `all_pass` is false, which the
  current check returns as `record_all_pass: False`.
- Row 4's boolean nuance and §2's "checks both" now match the code.
- Unchanged and still verified: the v3 authorization `09c68c7d…3eee42`, reverify `86a69358…`, wrapper
  `49a419ac…`. No file under `runs/pair-diagnostic-v1/-v2/-v3` or `runs/pair-trainer-v1` is newer than
  2026-10-31.
- The disclosure (A3) and the budget rationale (A5: 1,048 / 453 / 2,014 / 2,630 s) match the dry-run numbers.
- The "reachable maximum is 4" statement (A2) is consistent: a complete run gives u0/u4/u8/u12, and so does an
  admission stop that leaves update 12 committed without its dev evaluation.

**(7) No launch requested.**
- The plan still opens "Preparation only. Nothing here is authorized to run".
- §10 is the text the user would need. Its new host-approval clause says that an automatic policy accept is not
  claimed as interactive approval and that the user decides whether it counts. The 2,400/3,000 s limits are
  stated to replace 600/1,500 s for this one window only.
- `runs/pair-c-run/` holds only task, brief and prepare records: no `actual-run`, launch, operator or
  authorization file.

## 4. Findings

1. **C1: closed** (section 3 (1)).
2. **C2: closed** (section 3 (1)-(2)).
3. **A1, A2, A3, A4, A5, A6, A9: addressed** as described. **A7:** row 2 is addressed; the STATUS link remains
   for the overseer at integration. **A8:** informational, unchanged.
4. **N1 (info, no condition):** the exact message `valid predictions and targets must be finite` also fires for
   non-finite *valid targets*. That is a data defect, and it would be labelled `stopped_nonfinite`. The code
   comment ("model output/objective") and plan §5 describe the case slightly more narrowly than it is. It is not
   reachable from on-disk data: `multiasset_sets` refuses non-finite valid targets at open, before the lock
   window, and scaling uses a finite fit-only scale of at least 1e-4. Optional wording fix at the next edit.
5. **N2 (info, interpretation):** a `stopped_nonfinite` outcome alone does not separate optimisation divergence
   from a bad buffered weight load. The post-load fingerprint shows consistency, not equality, and the host has
   a history of buffered-read mismatches. The final frozen-base check catches only in-window change. Results
   write-ups should not attribute such a stop to the C rates without that caveat.

## 5. Receipt guidance

The PASS receipt should bind all 42 `SOURCES` at the r2 bytes. That includes the five subject hashes in
section 0, the plan and the corrections document, with `open_conditions []`. N1 and N2 may be carried as
disclosed notes. Any edit after this PASS needs a renewed review and a new freeze. The main-checkout dry-run,
fresh bindings and the user authorization in §10 are still required before any launch.
