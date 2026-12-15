# QA: pair trainer code, attempt 2 (pair-trainer-code-v1-qa2)

Outcome: **PASS**, with open code conditions: none. C1 and C2 are closed, and findings 3-7 are fixed and covered by tests. The launch is still blocked by missing overseer artefacts and integration steps, listed at the end. None of them requires a code change.

Reviewer: independent `qa`, router invocation `claude-code:7fb51195-ef91-41d0-9f45-25f60874ebc5/agent-ac4221133f71b6633`. This actor is distinct from the producer `…/agent-ab3e6c23f37e43759` and from the reviewer of attempt 1, `…/agent-ad04f6f482f4df51c`. Spec: `runs/pair-trainer-v1/spec.txt`, `a2fd9147b456cf7cccd737a0475122269b6aef38f0f8030c09575c6b6be96d27`, parts 2-6. Previous review: `docs/QA_PAIR_TRAINER_CODE.md`. Its verified areas are reused for code that has not changed.

## Frozen files (verified first; the QA worktree is identical to `.worktrees/pair-trainer`)
- `crypto_predictor/pair_trainer.py`: `36e2d226b0345abac12fd61b132c79fd2182119da8fbf25088dd0359dbdec5f5`
- `scripts/pair_trainer.py`: `71a5c82539c3a3fae8b78da19a9f9a1e3aaa5c1c5abca0f3c0aa4befc521fb14`
- `tests/test_pair_trainer.py`: `6a8ff8a27df76cb28489fa267ff5714cbbfb18cdecbbef31df6c568dd6955965`

I reviewed the full diff against the bytes from attempt 1 (`04fa0b57…`/`bab979ca…`/`38353501…`). The only other script change is `QA_TASK_ID = 'pair-trainer-code-v1-qa2'` (`scripts/pair_trainer.py:62`), and it is correct for this task.

## Findings
1. **C1, closed.** The byte binding now covers code only (`scripts/pair_trainer.py:67-69`), and `verify_byte_bindings` (`:233-247`) refuses any `docs/` entry or missing file. I replayed it in scratch against the real root, the real approved worktrees and the real scoped router:
   - The preflight bindings pass on the real root (5 files). The old binding, which included the proposal, still fails as expected.
   - The trainer binding fails on the root, because the three files are not integrated yet. `.worktrees/pair-trainer` and this worktree compare equal (3 files).
   - The other 24 sources are byte-identical between the root and this worktree.
   - Scoped config, host boundary, preflight evidence (peak 10727981056 B), full-verify and stop receipt all pass.
   - The router state hash was unchanged afterwards (`683f4db6…`).
2. **C2, closed.** The update is marked stepped before `optimizer.step()` (`pair_trainer.py:652`). The step count must be exactly before+1 afterwards (`:654-656`). A failure after the step marks the model and optimizer failed (`:684-686`). Every exception in a window marks both (`:864-868`), and reuse is refused at `:864` and `:466`. `check_step_count` runs at commit (`:467`), at resume (`:522`) and at window start (`:878`).
   - I tried three bypasses in scratch, and none led to a commit or a resume:
     - With the failure mark disabled, the step-count check alone refused both the commit and the run.
     - Resuming into marked objects was still refused.
     - Raising `InsufficientBudget` inside `step()` was refused at save when `since_save>0`.
   - **Info:** with `since_save==0`, that last case returns `status='stopped'` (`:954-956`) and writes nothing. The objects stay marked. In the child, `check()` raises only `TimeoutError` or guard errors, so this path is unreachable there.
3. **Finding 3, closed.** `latest.json` is now written before `best.json` (`:490`). Recovery (`:553-557`) needs three things: the resumed best names latest's own checkpoint, `latest.best` matches, and the file hash verifies. A label is then recorded; it is `recovered=None` otherwise. I checked the other crash points in scratch. A crash on the latest write leaves the old latest/best pair consistent, and it resumes with no recovery. Pointer writes are atomic, so a partial `best.json` cannot occur.
4. **Finding 4, closed.** The parent's `latest.progress_sha256` must equal the resumed progress (`:540-543`).
5. **Finding 5, closed.** Scratch-copy mutations: 13 mutations, all killed except M21. Killed: M6, M7, M10, the parent check removed, the step-count check removed at resume, the commit guards removed, the stepped flag set after the step, the window refusal removed, the recovery branch removed, the NumPy RNG check removed, the environment filter removed, and docs re-bound.
   - **Info:** M21 survived. It makes the environment filter case-sensitive, and lowercase secret names are untested.
6. **Finding 6, closed.** The NumPy, Python and CUDA RNG states are now saved and compared (`:1133-1137`, `:1174-1196`).
   - CUDA must be `True` when it is initialized and `None` only on the CPU double. This is consistent with `asset_set_checkpoint`'s `get/set_rng_state_all`, and `_predict` restores the CUDA RNG.
   - The test kills the mutation for both NumPy and Python.
7. **Finding 7, closed.** `child_environment` (`scripts/pair_trainer.py:250-255`, `:660`) drops names that contain KEY, TOKEN, SECRET, PASSWORD or CREDENTIAL. It keeps PATH, HOME, `CUDA_VISIBLE_DEVICES` and the thread variables.
   - `CRYPTO_GPU_LOCK_FD` is set later, by `gpu_job` (`systems.py:63`).
   - The child's only router use is `Router.status` with no client, which reads `ledger.key` but no environment variable. `FASTINO_API_KEY` is read only by `prepare`, which runs in the unstripped launcher.
   - Non-secret matches in torch, transformers, bitsandbytes and hf_hub (`TOKENIZERS_PARALLELISM`, `HF_HUB_DISABLE_IMPLICIT_TOKEN`) are irrelevant, because there is no tokenizer and loading uses `local_files_only`. `git`, which `project_root` calls, needs no matching names.
   - **Info:** the filter is a name denylist, so secrets named otherwise (`*_PAT`, credentials embedded in URLs) pass through. No environment value is recorded.
8. **Nothing else loosened.** Unchanged: budget 600/1500 s, admission of 275.5 s, two updates, the destroy proof, the one-launch refusal, scoped-router approvals, the distinct reviewer and the reload conditions. Config `2c1c6140…cefa` and plan `06cb02ba…8d57` match attempt 1.

## Checks run
- **Six-file CPU suite** (command from the brief, private basetemp): 132 passed, 1 failed, 0 skipped. The failure is `test_real_dry_run_cpu_only`, the known artefact that `runs/pair-preflight-v1/actual-preflight` exists. The real approved-worktree test ran and was not skipped.
- **CPU dry-run with `--with-double`** from this worktree, so not valid for the launch: passed, `cuda_initialized=false`. All reload checks are true (NumPy and Python true, CUDA None), and all three arms are timed.
  - Report: `/tmp/claude-1000/-home-linde-Desktop-crypto-predictor/7fb51195-ef91-41d0-9f45-25f60874ebc5/scratchpad/qa2-dry-run.json`, sha256 `7d3eccbdf84ff1e51e22bda4bd53d72f2c8439e3e6f8bc7b9ac96c1121b10bf0`.
- **Read-only router status** under the scoped config:
  - verified and approved: all 8 preflight and asset-set dependencies.
  - `pair-trainer-code-v1`: implemented.
  - `pair-trainer-code-v1-qa`: failed.
  - `pair-trainer-code-v1-qa2`: invoked.
  - `pair-trainer-gpu-verify-v1`: unknown.
- **Missing launch artefacts:** `code-qa-receipt.json`, `gpu-authorization.json`, `dry-run.json`, `gpu.task.json` and `gpu-operator.json`. No launch evidence exists.

## Overseer steps before launch
1. Run the router `finish` for `pair-trainer-code-v1`, then `review --qa-id pair-trainer-code-v1-qa2` with this report, under the scoped config. Confirm that both show verified and approved.
2. Integrate the three files into the root, byte-identical to the hashes above. Then rerun `verify_byte_bindings()`, which must pass for 8 files.
3. From the main checkout, run with `CUDA_VISIBLE_DEVICES=` `scripts/pair_trainer.py dry-run --with-double --report runs/pair-trainer-v1/dry-run.json`.
4. Write `code-qa-receipt.json` with:
   - `status=PASS` and `open_conditions: []`
   - `task_id=pair-trainer-code-v1` and `qa_task_id=pair-trainer-code-v1-qa2`
   - `reviewer_actor` equal to the router-recorded actor above
   - all 27 root source hashes
   - `report_path` and `report_sha256` of a byte-identical copy of this report
5. Create `gpu.task.json` (owner systems, gpu true, dependency `pair-trainer-code-v1`) and `gpu-operator.json`.
6. Write `gpu-authorization.json` equal to `expected_authorization`, then get host approval for the exact command.
7. Confirm that no launch evidence exists, then run `scripts/pair_trainer.py launch` exactly once, with no retry.
