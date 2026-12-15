# QA: pair C-rate run preparation (router task `pair-c-run-qa`, review of `pair-c-run-code`)

Independent preparation review, 2026-11-01. Reviewer: Claude Code subagent (distinct from the owner). No GPU,
launch, network, staging or commit. No secret was read or printed; the key wrapper's source was read, `.env` was
not. This report is the only file written in the project tree.

**Verdict: PASS_WITH_CONDITIONS.** Two required conditions (C1, C2) must be fixed, then the changed lines need a
narrow renewed review and a new freeze before a PASS receipt with `open_conditions []` can be issued. The
remaining findings are advisory.

## 0. Subject and reused sources

Subject files (root bytes equal to `.worktrees/pair-c-run`, sha256):

| File | sha256 |
|---|---|
| `crypto_predictor/pair_c_run.py` | `543c1bf3f18cb27e74455685693f1934afb3ea571ac91c4fb5db8b8d622dd091` |
| `scripts/pair_c_run.py` | `13dcabde1674bc83fda5f3968bbb881b0a5c5f257eac03bd73eaf3a0ef55410b` |
| `tests/test_pair_c_run.py` | `39d752989fe263dc5715b821f244d29ea8aef4721b046b96122d8306385ddf32` |
| `docs/PAIR_C_RUN_PLAN.md` | `03745f9de1913848bf6fac7dc78e8b85dcaf7074f61ad420d03aa3c258baf419` |
| `docs/PAIR_RECORD_CORRECTIONS_2026-11-01.md` | `7a8967211952083e38a1a5288bc55f56bebacbf01faddc68e3cb01107ab5ca4d` |

Reused sources:
- `C.SOURCES` has 42 entries: the 5 subject files plus 37 reused files.
- All 37 reused files are byte-equal to the `source_hashes` of the v3 PASS receipt
  (`runs/pair-diagnostic-v3/code-qa-receipt.json`, report `QA_PAIR_DIAGNOSTIC_V3_R4.md`).
- The v3 receipt binds no file outside `C.SOURCES`.
- This covers `pair_trainer.py`, `pair_diagnostic_v3*.py`, `pair_preflight.py` (crypto_predictor and scripts),
  `scripts/pair_trainer.py`, `scripts/pair_diagnostic_v3.py`, `scripts/probe_asset_set.py` (GuardedWatchdog),
  `scripts/highres_probe.py`, `highres_memory.py` and `scripts/gpu_job.py`. None is modified.

## 1. Tests and dry-run (scratch tree, CPU only)

- **Tree.** `/tmp/claude-1000/-home-linde-Desktop-crypto-predictor/7fb51195-ef91-41d0-9f45-25f60874ebc5/scratchpad/qa-tree`
  holds copies of the root code. `data/` and `weights/` are symlinks. Only the small bound evidence files under
  `runs/` were copied. Settings: `CUDA_VISIBLE_DEVICES=` (empty), `.venv-backbone` python, pytest via `.venv`
  site-packages.
- **`tests/test_pair_c_run.py`: 34 passed, 0 skipped, 0 failed (65.9 s).** The real-evidence tests ran and did not
  skip: real schedule and zero-return baseline, v3 manifest baselines and membership, and the re-verification stat
  identities on the main checkout.
- **`scripts/pair_c_run.py dry-run --with-double`: passed (61.5 s, `cuda_initialized false`)**, on the real
  BTC/ETH stores at effective batch 256.
  - The CPU double completed all 12 updates, with dev at 0/4/8/12 and checkpoints u0/u4/u8/u12.
  - `schedule_equal`, `reload_ok` and `production_optimizer_refused` were all true.
  - The scratch outputs (frozen plan content `6a1aadbe…`) are QA evidence only. They are not a binding, because
    their code root is the scratch tree.
- **QA probe** (scratch only, not a subject file): a NaN fit-forward output on the double. See C2.

The following plan numbers were reproduced by the dry-run or the tests:
- fit eligible origins 48,173; permutation `78b61e4a`; 3,072 distinct origins; fraction 0.06377;
- update origin hashes and valid cells: u1 `086a54ea` 1532, u2 `800a2d69` 1526, then u3–u12 as in plan §3
  (1534 ×5, 1530, 1536, 1534, 1534, 1532); 512 asset presentations each; no partial batch;
- dev: 2,205 origins, `eb0227e5…`, 12,858 valid cells;
- zero-return pooled point **0.33730761623193123**, with the per-cell values and the 2205/2184/2040 counts of
  plan §5 (exact equality);
- runtime table: post-load raw 1,564.5 s; with contingency 1,953.6 s; needed before the watchdog 2,013.6 s; margin
  386.4 s; overall expected 1,854.8 s; worst within caps 2,630.3 s; overall margin 369.7 s; sequence estimate
  1,946.9 s; full estimate before the load 2,124.9 s.

## 2. Findings

### Required before the QA receipt

**C1 (medium): the inaccurate key-wrapper text reappears in the new C-run records.**
- `scripts/pair_c_run.verify_wrapper` returns `scripts/pair_diagnostic.verify_wrapper(...)`. Its `behaviour` field
  is the old `V2.WRAPPER_BEHAVIOUR` text ("reads only the FASTINO_API_KEY line …").
- That dict is stored as:
  - `dry-run.json` `key_wrapper` (observed in the QA dry-run);
  - `bound['key_wrapper']`, and so in `gpu-launch.json` `bindings.key_wrapper` and in the GPU manifest `bindings`;
  - `gpu-launch.json` `key_wrapper`.
- The accurate text sits only in sibling fields (`key_wrapper_behaviour`) and in the authorization.
- This repeats the exact v3 pattern that correction row 4 fixes: a known-false statement next to an accurate one.
- The new binding in `expected_authorization()` is accurate, and the launcher refuses the old text there (tested).
  The new records it produces are not accurate.
- Fix: return the accurate `WRAPPER_BEHAVIOUR` as `behaviour` from the C-run `verify_wrapper`. The old string may
  be kept under an explicit `superseded_inaccurate_text` field. Add a test that no C-run record carries
  `V2.WRAPPER_BEHAVIOUR` as a `behaviour` value.

**C2 (medium): a non-finite fit-forward output is classified `failed`, not `stopped_nonfinite`.**
- Path: `pair_trainer.train_update` → `set_mean_variance_loss` → `mean_variance_loss` raises
  `ValueError('valid predictions and targets must be finite')`. `C.classify` matches only the substring
  `nonfinite`, so it returns `failed`. `run_experiment` then re-raises, and the GPU child exits 1 with status
  `failed`.
- QA probe on the CPU double (NaN μ from update 3): `C run failed: ValueError: valid predictions and targets must be
  finite`.
- The frozen `STOP_CRITERIA.hard[0]` declares a non-finite fit objective a predefined `stopped_nonfinite`.
- Safety is not affected: the window still ends, and committed checkpoints and the manifest are preserved. The
  outcome label contradicts the frozen rule, though, and `failed` reads as a terminal invalid run.
- The existing non-finite test (`test_nonfinite_parameter_stops_the_window`) covers only the CPU-master path, via
  `nonfinite CPU Adam weight`.
- Fix: map this exact loss message (predictions non-finite) to `stopped_nonfinite`, and add a test. Keep
  non-finite input features (`available features must be finite`, a data defect) as `failed` or
  `stopped_integrity`, stated explicitly.

### Advisory (no receipt block)

- **A1 (low): the precision of "manifests unchanged".**
  - `verify_reverify_identities` checks the record sha, the 36 stat identities (dev, ino, size, mtime_ns,
    ctime_ns), before == after, and expected == direct.
  - It does not compare the recorded `expected_sha256` values with the current manifests. It also does not stat
    `weights/phi4/download-manifest.json` or the store `metadata.json` files.
  - The manifests are covered indirectly. The BTC/ETH metadata is pinned through the approved index
    `6d253175…` (`multiasset_sets.APPROVED_INDEX_SHA256`, evidence-mode open). The Phi-4 manifest is checked by the
    in-child direct-I/O verification, which fails closed.
  - QA compared JSON only: all 36 recorded expected hashes equal the current manifest values today (8 Phi-4,
    28 store payloads).
  - Recommendation: add that cheap JSON comparison, which needs no file hashing, or reword plan §7 and corrections
    §2 so they say which check covers the manifests.
- **A2 (low): admission gap and file count.**
  - The admission of an update reserves update + checkpoint but not the following dev evaluation. That is true at
    every dev boundary (4, 8 and 12), not only update 12 (plan §12.3).
  - The reachable maximum is 4 retained checkpoint files; "at most 5" is a safe upper bound.
- **A3 (low): the A-preset text has more locations than disclosed.**
  - Besides progress `config` and `bindings.objective`, the A-preset text is also in `latest.json`/`best.json`
    `bindings.objective.optimizer`. Those pointers carry no C rates, only `config_sha256`.
  - The optimizer metadata `memory_backend.preset` also states A rates (with a `preset_note`).
  - Name these locations in the disclosure.
  - A silent wrong-rate resume or a production acceptance is not possible:
    - `load_resume` requires the C-run `config_sha256` (C-run kind, 12 updates, dev 0/4/8/12) and equal bindings;
    - `load_set_checkpoint` requires `memory_backend == optimizer.metadata()` (C metadata carries
      `learning_rates`);
    - `CRateCheckpointAdamW._validate_native` requires the C rate per native group.
  - Refusal in both directions and forged lr/order refusals are tested.
- **A4 (low): batch validation dropped.** The v3 dry-run batch validation (`V3.validate_batches`, all consumed
  tensors checked before launch) has no C-run counterpart. In-run checks fail closed: finite available features,
  frozen origin hash per update, and binding equality of the sampler and dev population. This is not among the
  listed integrity checks, but the launcher docstring's "Changed" list should name it.
- **A5 (low): budget rationale.** "12 updates fixed from runtime" is asserted (`BUDGET.rule`), but no one-line
  rationale ties 12 to the §6 window arithmetic. Add one line. It is not results-driven: the number is fixed in
  config and frozen by hash.
- **A6 (overseer/user): authorization text.**
  - Plan §10 does not say how host approval is obtained or what counts (R2 and open condition 7 leave this to the
    user). Add an explicit clause, so that the next record does not repeat the v3 ambiguity.
  - The text does give 2,400/3,000 s. It could also say that this replaces the reviewed 600/1,500 s window, a 4×
    post-load watchdog budget.
- **A7 (info): correction wording and STATUS.**
  - Correction row 2: the v3 authorization `btc_eth_reverification.result: "PASS"` records the 2026-10-29
    binding check. The precise correction is that this summary omits the record's own `all_pass: false`.
  - STATUS lines 84–85 already carry the corrections but should link `PAIR_RECORD_CORRECTIONS_2026-11-01.md`
    after integration (overseer).
- **A8 (info): estimate conservatism.**
  - The final-fingerprint time (8.3 s) is reserved twice, in the sequence estimate and in the work deadline. That
    is conservative.
  - The dev prediction recorder adds about 20 tiny float64 device ops per origin, which the dev extrapolation does
    not include. This is negligible against the 386 s margin.
- **A9 (info): meaning of the wrapper's boolean.** The wrapper prints `found`, which is true when a matching line
  exists even if its value is empty. The accurate text could say "whether a matching line was found".

## 3. Requirement-by-requirement verification

### 3.1 Record corrections: PASS (C1 pending)

**Permission.**
- `runs/pair-diagnostic-v3/gpu-authorization.json` (`09c68c7d…3eee42`, unchanged) has `host_approval`
  "requested through the host permission prompt …" and `host_approval_note`.
- `gpu-launch.json` `host_approval` equals `pair_preflight.HOST_APPROVAL`.
- Correction row 1 cites the classifier accept from `QA_PAIR_DIAGNOSTIC_V3_ARTIFACTS.md` §3 item 3 / R2. It says
  that the fact was not re-derived, claims no manual approval, does not certify the mechanism, and keeps this
  separate from the user's 2026-10-29 experiment authorization (quoted in `user_authorization`, which includes
  "Normal host approval still applies").
- The new `HOST_APPROVAL` wording is neutral and accurate.

**2026-10-28 record.**
- `runs/pair-diagnostic-v1/reverify-2026-10-28/reverify.json` is 24,834 bytes, sha `86a69358…`, as bound in
  `btc_eth_reverification.evidence`.
- Its contents: `all_pass false`, `mismatches []`, 36 files (8 Phi-4 + 28 data), buffered weights
  `FAIL … model-00002`, BTC-USD and ETH-USD `pass`.
- `repeat.json` (`8a7662e3…`) shows shard 5 failing. `followup.md` (`337aff0e…`) records shards 1/2/3/5 across
  time.
- The originals are untouched. No file under `runs/pair-diagnostic-v1`, `-v2`, `-v3` or `runs/pair-trainer-v1`
  has an mtime or ctime after 2026-10-31. The only Nov-1 files under `runs/` are the pair-c-run task/brief files
  and router state.

**Authorship.**
- Operator `claude-code:7fb51195-…/agent-a0532b881245cb69a` (`gpu-operator.json` `09f1ce6b…`); `written_by` names
  the systems operator.
- Row 3 states the operator authorship, the overseer relay and that the consent is not machine-verifiable (M2).

**Key wrapper.**
- `runs/pair-trainer-v1/with_key.py` is `49a419ac…`. It iterates every `.env` line, so the last match wins. It
  strips `export` and quotes, sets the value in its own environment and so in the exec'd launcher's, prints one
  boolean line, chdirs and calls `os.execv(argv[1], argv[1:])`.
- The child filter `scripts/pair_trainer.child_environment` removes KEY/TOKEN/SECRET/PASSWORD/CREDENTIAL names.
- Row 4 and the new `WRAPPER_BEHAVIOUR` are accurate (A9 is a nuance). `expected_authorization()` carries the
  accurate text and refuses the old text (tested). See C1 for the other new records.

**Not edited.** No signed ledger, receipt, manifest or failure evidence was edited. The recorded hashes recompute
equal: v3 manifest `3417f555`, preflight `d664eee3`, stop receipt `e93ce677`, host boundary `b055d4ff`, scoped
config `d5f77ccc`, full-verify `dba46564`, wrapper `49a419ac`. No secret appears in any subject file.

### 3.2 Experiment definition: PASS

- **Rates.** `rates()` asserts that `ADAMW_PRESET` equals `V3.AUTHORITATIVE_A_RATES`, and that
  `V3.rates('C')` equals `EXPECTED_RATES` and `V3.EXPECTED_RATES['C']`: 3e-06 / 3e-06 / 1.0000000000000002e-06.
  The optimizer asserts its rates again, and `check_membership` asserts the group lrs.
- **Groups.**
  - Membership is read from `optimizer.group_names` (`set_parameter_groups`) and checked by prefix rule in every
    run.
  - Counts are checked against `EXPECTED_RATE_GROUPS`. The test shows these equal the v3 manifest instrumentation
    and the `param_groups` [173, 2, 2].
  - encoder group 173 tensors / 105,974,784 elements = encoder 100,629,504 + identity 10,240 + token_norm 10,240 +
    Q_A/Q_B/K_A 1,638,400 each + K_B 409,600. mean and variance are 15,363 each. LoRA total 5,324,800; trainable
    total 106,005,510.
  - No conflict was found. A conflict stops the run (`stopped_integrity`) before update 1.
- **Unchanged contract.** `T.check_config` is applied to the C trainer config: objective, clipping 1.0/1.0, AdamW
  betas/eps/decay, effective batch 256, microbatch 1, seed 7. The model build is byte-identical to v3. No warm-up,
  scheduler, cap, sweep or architecture change.
- **Fresh start.**
  - `torch.manual_seed(7)` immediately precedes construction.
  - The initial-trainables hash must equal `9a67e694…`, which is v3's C reset hash and the trainer verification's.
  - No resume path exists in `run_experiment`, and it is disclosed.
- **Sampler.**
  - `T.fit_order`, epoch 0, without replacement.
  - u1/u2 are asserted equal to `V3.EXPECTED_BATCH_SHA256`, which equals the v3 manifest B/C update hashes and the
    v3 frozen plan.
  - u3–u12 continue the permutation, with 12 distinct hashes, all origins before `FIT_END`, and a per-update hash
    check in the run.
- **Budget.** 12 updates are fixed in config and frozen by hash (A5).

### 3.3 Evaluation, checkpoints and stops: PASS (C2 pending)

**Dev evaluation.**
- `T.evaluate_development` is used on `sets.eligible_origins('dev')` at 0/4/8/12. The zero-return comparator is
  the same function with `model=None`: same targets, masks and reductions, and the identical population.
- The population is bound by the dev origins sha and cell count (binding check) plus per-record count equality.
- Per asset × horizon point and valid cells are recorded. Uncertainty diagnostics are kept separate. Nothing is fit
  on dev.

**Selection.**
- The trainer's strict-improvement, earliest-tie selection treats the initialization as a candidate. This is
  reported as such (`initialization_is_best`).
- A report-only `trained_best_derived` is added (tested).

**Instrumentation.** Per update: fit objective (total/point/uncertainty), pre-clip norms and clipped flags,
per-rate-group update magnitudes and finiteness from the inherited v3 CPU instrumentation. Per dev evaluation: the
prediction recorder. Telemetry windows.

**Stops.**
- Hard stops and "not stops" are separated.
- The thresholds (2.5× fit point, 3.0× pre-clip, 2.0× max(dev u0, zero-return)) were recomputed from v3 values:
  - B u2: 4.48× and 3.38× → stop;
  - C u2: 0.86× and 0.80× → no stop;
  - fit-monitor analogy: 4.63× and 1.007×.
- The disclosure that they are heuristics set with v3 results known is adequate (plan §5, `STOP_CRITERIA.status`,
  open condition 4, frozen plan "NOT externally preregistered").
- The tight 3.0 versus B's 3.38 is visible in the calibration column.

**Checkpoints.**
- The reviewed `commit_checkpoint` writes an exclusive hard-link publication, then `latest.json`, then
  `best.json`.
- Contents: trainables, native AdamW state with C metadata, RNG, preprocessing, fingerprint, progress (sampler,
  counters, histories, best) and bindings/lineage with C limits.
- An interrupted save leaves no half file (tested). Outputs are confined to `runs/pair-c-run/actual-run`.
  Protected directories include `runs/ltc-fast-manual` (production checkpoints 39/352) and `runs/ltc-highres`.
- The GPU-resume limit is stated correctly: CPU-only coverage.
- On the A-preset text, see A3: it is disclosed and cannot cause a silent wrong-rate resume.
- On the update-12 admission gap, see A2.

### 3.4 Execution window: PASS

**Measured numbers.** Every cited number matches the records:
- v3: exec wall 582.34, post-load 402.02, direct verification 81.86, load 83.48, fingerprint 6.61, construction
  1.51/1.40, C updates 87.37/87.18;
- trainer: dev slice 13.13 s, save 11.08/11.05, hash 0.75, destroy 0.62, reload 10.28, load 83.62, buffered check
  53.17, updates 85.53/83.46, checkpoint 1,272,316,595 bytes.

The pre-lock 15.0 s is a residual of measurements; recomputing the frozen plan adds only about 2 s (QA timing).
Dev is labelled EXTRAPOLATION, and the 1.25 contingency is applied.

**Caps.**
- `schedule()` reproduces the `P.schedule` reserves (12 + 8 + 30) with 3,000 s, and `work_deadline` is
  `P.work_deadline`.
- Child deadline = opened + 2,950. Watchdog = loaded + 2,400, which binds unless pre-load exceeds about 550 s.
- Work deadline = min − 60 − 8.3. In-run admission of 1,947 s against about 2,320 s available leaves a margin of
  about 375 s.

**Watchdog subclass.**
- It defines only `__init__`. It accepts only `float == POSTLOAD_SECONDS ≤ 2400`, constructs the reviewed class
  with 600, and sets `seconds`.
- `arm()` sets deadline = loaded + 2400. `_expire` writes `timeout.json` (`postload_budget_seconds` 2400) and calls
  `os._exit(124)`. The guard thread writes `guard-failure.json` and calls `os._exit(125)`. Both paths are tested
  with a faked `os._exit`.
- `finish()` and the 0.1 s guard polling are inherited. Nothing else reads `seconds`, and no other job uses the
  subclass.
- The cap cannot be exceeded in-process except by host stalls, which `P.schedule` discloses. The one deliberate
  relaxation is the authorized 600 → 2400 s budget. I found no other weakening.

**Unchanged guards.**
- The 11,100 MiB cap, 3 s freshness (`DeviceGuard`) and 512 MiB spare are unchanged.
- The child is launched through `gpu_job.py --nonblocking` and the inherited `.gpu.lock`.
- The pre-lock and under-lock integrity checks are the v3 set with C bindings, all stopping on mismatch. The
  exception is batch validation (A4). The child is rechecked by the bindings digest.
- The child environment is filtered (tested with fake values). Disk admission is 12.7 GB (711 GB free now).

**Integrity statements.** Direct reads do not attest the buffered load; an unchanged fingerprint means
consistency, not equality; Oct-28 evidence is reused only with unchanged identities; there is no new hashing
campaign; the host risk is carried. All are stated. A1 covers the manifest precision point.

### 3.5 Authorization text: PASS (A6)

- Plan §10 matches the code: arm, rates, 12 updates, dev 0/4/8/12, at most 5 files, caps, 11,100 MiB, 3 s,
  `pair_c_run_stop_v1`, a single `gpu_job`/lock launch, the wrapper bound by sha with accurate text, no retry or
  extension, no calibration/validation/holdout access.
- §8 lists the bindings to renew.
- The plan states "Preparation only. Nothing here is authorized to run". No text requests or implies host launch
  approval or execution now.

## 4. Conditions for the receipt

- Fix C1 and C2 in the owner's worktree.
- Have a distinct reviewer check the changed lines and the new tests. Re-run `tests/test_pair_c_run.py`.
- The PASS receipt must then bind all 42 `SOURCES` at their new bytes, including the plan and corrections documents
  if they are edited for A1–A3.
- Advisory items A1–A9 may be addressed in the same edit or carried as disclosed open notes outside the receipt's
  `open_conditions`.
