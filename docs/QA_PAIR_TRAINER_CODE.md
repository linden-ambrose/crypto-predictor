# QA: pair trainer code (pair-trainer-code-v1-qa)

Outcome: **PASS_WITH_CONDITIONS**. The frozen code cannot launch as it stands (C1). A narrow re-review must close C1 and C2 and issue a plain PASS before the receipt is written.

Reviewer: independent `qa`, router invocation `claude-code:7fb51195-ef91-41d0-9f45-25f60874ebc5/agent-ad04f6f482f4df51c`. This is a different actor from the producer `…/agent-ab3e6c23f37e43759`. Spec: `runs/pair-trainer-v1/spec.txt`, sha256 `a2fd9147b456cf7cccd737a0475122269b6aef38f0f8030c09575c6b6be96d27`, parts 2-6.

## Frozen files (verified first)
- `crypto_predictor/pair_trainer.py`: `04fa0b57fca37206c3f3af00994815e4935561d1249956d8fa7c1f4102b19c31`
- `scripts/pair_trainer.py`: `bab979ca89993ea13248c5dfcc065ef277fafcbf681bbec0f0a44382e3995528`
- `tests/test_pair_trainer.py`: `383535019a125a02ac9475fa3044e7286d73b78c48261f24a7a0353a151f6aea`

The QA worktree and the producer worktree hold identical copies. None of the three files exists in the root yet. The other 24 bound `SOURCES` are byte-identical across the root, the QA worktree and the producer worktree.

## Findings
1. **High (launch blocker, fails closed before the lock): the proposal is byte-bound.** `scripts/pair_trainer.py:66` inherits `P.BYTE_BOUND_APPROVALS`, which includes `docs/ASSET_SET_PAIR_PILOT_PROPOSAL.md`. `verify_approvals` (`:217-221`) requires the root bytes of that file to equal the `.worktrees/multiasset-preflight-rev` copy.
   - Root copy: `4f4d9f6a2c9c874b69f598eb61dcb28aabddbb82c1020ce4ef18e7d75eef6d92`. Approved copy: `d476ec218af668778c44c987fc9918cf28e42b1e2813ddda68de4ede490d4cb5`.
   - I replayed the comparison on the main checkout and it raises "root source differs".
   - Spec part 7 also requires the proposal to be revised after the GPU run, so binding a doc contradicts `T.SOURCES`, which excludes docs.
   - The tests copy the current repo files into fake approved worktrees (`tests/test_pair_trainer.py:808-814`), so they cannot catch this.
   - Nothing is written and no GPU is touched, but the single launch cannot succeed.
2. **Medium: an interruption inside `optimizer.step()` leaves state that can later be committed as if consistent.**
   - `highres_memory.CPUAdamW.step` calls `progress_callback`, which is `check()`, after the native AdamW step, while it copies weights to the model. If `check` raises there, `train_update` (`pair_trainer.py:600`, `:628-635`) still has `optimizer_stepped=False`. It zero-grads and re-raises with the masters and moments already stepped.
   - Reusing the same objects, as `test_deadline_stops…` does at `:495`, then commits a wrong state. My scratch demonstration: committed `updates=1`, restored AdamW steps `[2]`. `load_resume`/`validate_progress` accept it, because nothing checks optimizer step count against `progress['updates']`.
   - The verification run is not affected, because every exception there is terminal. The pilot would be affected.
3. **Low: a crash between the two pointer writes blocks resume.** `commit_checkpoint` writes best before latest (`:451`). A crash between the two writes leaves `best.json` newer than `latest`, and `begin_window` (`:503-510`) then raises `ResumeMismatch`. This fails clearly and is safe, but the lineage cannot be resumed without manual action. It is untested (mutation M7 survived).
4. **Low: `begin_window` does not tie the parent to the resumed progress.** It hashes the parent's `latest.json` but does not check that its `progress_sha256` equals the resumed progress, so a wrong `parent_output` is possible.
5. **Low: test coverage gaps.** These mutations survived: M6 (`load_resume` without `validate_progress`; tampering is only tested on the function directly) and M10 (the `begin_window` best-pointer check removed). M2 and M12 (availability term dropped from the cell masks) also survived, but they are equivalent on real data: I counted 0 cells that are target-valid but input-unavailable in fit and dev, and the batch/plan cross-checks fail closed. They are not defects.
6. **Low: reload checks are partial.** They verify the torch CPU RNG only (`:1100`). The CUDA, NumPy and Python RNG states are restored by the reviewed checkpoint but not checked during verification. With dropout 0, the effect is nil. They should still be reported.
7. **Low (secrets): the child inherits the full environment.** `launch` passes the full `os.environ` to the child (`scripts/pair_trainer.py:634`), so `FASTINO_API_KEY` reaches `gpu_job`, the child and the telemetry worker. Nothing records environment values: the manifest, logs, tracebacks, `failure_diagnostics` and `systems` metadata hold versions only. The child needs no network router. Recommendation: drop secret variables from the child environment.
8. **Info: the producer's pre-existing failures are artefacts.** `test_real_dry_run_cpu_only` fails because `runs/pair-preflight-v1/actual-preflight` legitimately exists. The '10.2' test now passes. In the first combined run, one setup error ("reused allocation reference manifest differs") appeared in a `test_pair_preflight` script fixture. It did not reproduce in isolation, with `-k`, or in two full reruns (one with a private `--basetemp`). It is attributed to the shared `/tmp/pytest-of-linde` basetemp; preflight sources are byte-identical to the approved copies.

## Verified (no defect)
- **Atomicity:** temp file, fsync, `os.link` exclusive publish, durable pointers last, directory fsync. An update is committed only at update boundaries. Interrupted accumulation zero-grads with no step and no sampler or counter advance (tested; M5 and M8 caught). The sampler is derived from the event log and cannot repeat or skip origins (M3 caught). Resume works only from a `latest` pointer.
- **Strict restore:** bindings (9 keys), pointer bytes, checkpoint metadata, frozen fingerprint, trainables, AdamW moments, timings, all four RNGs, preprocessing, progress digest, counters, dev history and best state.
- **Window lineage and outputs:** lineage is append-only, the prior window is never rewritten, and `reserve_output` is single-use. Scratch output uses fixed `runs/pair-trainer-v1/actual-verification` with `exist_ok=False` and `ckpt-u*.pt`/`*.json` names. These cannot collide with the production `latest.pt`/`best.pt` (updates 352/39).
- **Arm isolation:** `manual_seed(7)` before each build, plus a fresh optimizer, progress and report per arm. The architecture binding blocks cross-arm loads, and I found no shared mutable state. The independent-arm contract (one shared model, one-token sets, pooled valid cells) is defined and its differences are disclosed.
- **Development evaluation:**
  - Streamed at microbatch 1, with only a [5,N,H] float64 accumulator kept.
  - Training modes and RNG are restored (M4 and M11 caught). NaN targets are masked (M1 caught). Ties keep the earliest checkpoint (M9 caught).
  - Uncertainty diagnostics are kept separate from selection.
  - Only `fit`/`dev` are referenced (grep); there is no calibration, validation or holdout path.
- **Harness, pre-lock checks:** QA receipt, recomputed dry-run plan and batches, authorization and scoped-router approvals all run before route and lock, and are rechecked under the lock (bindings digest, route/identity hashes, approvals, invocation). The test of the forged dry run asserts no route, invocation or process.
- **Harness, budget:** the sequence estimate is 275.5 s. The work deadline is 600 − 60 = 540 s post-load (264.5 s margin). The before-load check is 111.4 + 275.5 + 60 s. The preflight's measured times (56 s weights + 89 s load) fit within the child deadline of 1,450 s.
- **Harness, run limits:** exactly two updates on `perm[0:256]` and `perm[256:512]`. The check origin is outside both. The destroy step is proven with weakrefs, and the backbone is not patched (`asset_set_checkpointed`). Tolerance is 1e-5 with no bitwise claim. The dev slice is 256 origins with 16 warm-up origins inside it, and scores are discarded. Prior evidence refuses a second launch, and promotion is false throughout.

## Checks run
- **Six-file CPU suite** (command from the brief): 124 passed, 1 failed (finding 8). The first run also had the transient error from finding 8.
- **CPU dry-run with the double** (`--with-double`): passed, `cuda_initialized=false`.
  - Report: `/tmp/claude-1000/-home-linde-Desktop-crypto-predictor/7fb51195-ef91-41d0-9f45-25f60874ebc5/scratchpad/qa-dry-run.json`, sha256 `070ee6047b1d2945744d9fb9d18149026db6aaff46017427f82f4d32ffaf7178`.
  - Config `2c1c614094ccdbdab59f9d52f6d25c24a0962fcb32c35a8309153cbd2183cefa`, plan `06cb02ba4bd6709fdbc13349637959483d3a77f0f995eed01bed13dea3438d57`.
  - Reload checks all true; update 2 consumed positions 256-512 with steps `[2]`; all three arms timed.
  - It was produced from the QA worktree, so it is not launch-valid.
- **12 scratch-copy mutations:** 7 caught, 5 survived (findings 3 and 5).
- **Scratch demonstration** for finding 2.
- **Read-only scoped router `status`** (config `d5f77ccc…0b9`):
  - verified and approved: `multiasset-pair-preflight-revision-v2`, `multiasset-pair-preflight-code-v1`, `multiasset-sync-adapter-v1`, `asset-set-model-v1`, `asset-set-probe-code-v1`, `asset-set-checkpointed-v1`, `asset-set-memory-probe-code-v1`, `asset-set-allocation-code-v1`.
  - `pair-trainer-code-v1`: implemented, not approved.
  - `pair-trainer-code-v1-qa`: invoked.
  - `pair-trainer-gpu-verify-v1`: unknown to the router.

## Closeable conditions
- **C1:** bind only code files for the preflight revision approval (exclude `docs/`), or bind a router-approved snapshot of the current proposal. Add a test that uses the real approved-worktree mapping.
- **C2:** mark the update as stepped before calling `optimizer.step()`, and refuse reuse after an exception. Assert at commit and at resume that the AdamW step count is `[updates]` (or empty at 0), with a regression test.
- **C3 (optional):** address findings 3-7 in the same diff, or record them as accepted.

## Overseer steps before launch
1. Have the producer fix C1/C2 in the same task's worktree, then run a narrow renewed QA that ends in PASS.
2. Run the router `finish` for `pair-trainer-code-v1` and `review` for `pair-trainer-code-v1-qa` under the scoped config, so that both show verified and approved, with reviewer ≠ producer.
3. Integrate the three trainer files into the root, byte-identical to `.worktrees/pair-trainer`.
4. Run the dry-run from the main checkout with `--with-double` to `runs/pair-trainer-v1/dry-run.json`.
5. Write `runs/pair-trainer-v1/code-qa-receipt.json` with: PASS, `open_conditions: []`, the task ids, `reviewer_actor` equal to the router's QA agent, all 27 source hashes, and the report path and sha.
6. Create the systems GPU task `pair-trainer-gpu-verify-v1` (gpu true, dependency `pair-trainer-code-v1`) in `gpu.task.json`, plus `gpu-operator.json`.
7. Write `gpu-authorization.json` matching `expected_authorization` (dry-run, QA and preflight digests, operator id). Then get host approval for the exact launch command.
8. Confirm that no launch evidence exists, then run a single `scripts/pair_trainer.py launch`, with no retry.
