# QA: pair LR-stability diagnostic code (pair-diagnostic-code-v1)

**Outcome: PASS_WITH_CONDITIONS.** One pre-launch condition, closeable without any code edit. No correctness defect.

Task `pair-diagnostic-code-v1-qa`. Reviewer: the router-recorded QA invocation `claude-code:7fb51195-ef91-41d0-9f45-25f60874ebc5/agent-a6b56c19b678ad5ce`, which is distinct from producer `…/agent-abff75e659eb0084d`. Spec: `runs/pair-diagnostic-v1/spec.txt`, parts 1–5. The review was CPU only: no GPU, no gpu_job, no router mutation, no `.env` read, no producer edits.

## Frozen bytes (verified; QA worktree = producer worktree)
- `crypto_predictor/pair_diagnostic.py` `a3014718ed3ab0f7b4e68f365456ed0f01e9737d155de652c8dfb5ebd7933302`
- `scripts/pair_diagnostic.py` `c491efa7ffc03d82e70d65f1b33dfaefde7a3fd8dbba769bebeb8d989affdd02`
- `tests/test_pair_diagnostic.py` `5b7ed871163b95708953ab88e5c01188715f9b70e8cc857dd419c016c46f344e`
- `runs/pair-trainer-v1/with_key.py` `49a419ac24094df2bd10d794845560048ab960e95860d97b14aed29f314c0f95`
- The other 27 files in `D.SOURCES` are byte-identical in the QA worktree, the producer worktree and the main checkout. The three diagnostic files are not yet in the main checkout.

## Independent audit (own scratch scripts, real stores read-only, CPU double)
- **(a) Gradient paths.** The point gradient is bitwise unchanged when the variance-head bias is shifted by ±15. The uncertainty gradient is exactly zero on every non-variance trainable, LoRA included. The variance head receives only the uncertainty gradient (`mean_variance.py:32` detaches the shared path).
- **(b) Normalization.** I accumulated 16 microsteps with unequal valid cells (4 and 6) and compared against one pooled float32 backward: max relative error 3.8e-6, valid cells 68 = 68. There is no double normalization and no summation.
- **(c) Clipping.** `clip_grad_norm_` runs exactly twice per update, even when `gradients()` is called twice. The groups are mean_shared (every non-variance trainable including LoRA) and variance (the two variance-head tensors). Together they partition the trainables.
- **(d) Learning rates.**
  - The production pair path (`scripts/pair_trainer.py:449`) uses `SetGPUAccumulatedCPUAdamW` with the default preset. Its group rates are encoder 3e-4 (this group covers identity, token_norm and the Q/K LoRA), mean 3e-4 and variance 1e-4.
  - `DiagnosticSetAdamW` uses the same rates at scale 1.0. At scale 0.1 it uses 2.9999999999999997e-05 / 2.9999999999999997e-05 / 1e-05.
  - Weight decay 1e-4, betas (.9, .999), eps 1e-8, amsgrad/foreach False, the clip limits (1, 1) and group membership are all identical.
  - `ADAMW_PRESET` is not mutated, and a production optimizer built after the diagnostic is unchanged.
  - `state_dict` and `load_state_dict` raise. Nothing in the production trainer imports the diagnostic.
  - On the first step the median per-tensor B/A update ratio is 0.1000. The update is about lr·sign(g): `update_rms_over_lr` is 1.0 for the dense families.
  - With zero-initialized LoRA B, A receives a zero gradient at step 1 and changes by decay only. B moves (relative update 1.0).
  - The exact low-rank ‖ΔW‖ equals a dense recompute to 1e-9 relative.
- **(e) Stale and partial state.** A stale gradient is refused before any change. A `KeyboardInterrupt` during accumulation leaves the fingerprint unchanged, the moments empty and the gradients discarded.
- **(f) Masks.** `forward(features, asset_ids, input_available)` takes no target or mask argument. The SDPA mask comes from availability only (producer test).
- **(g) Prior reload claim.** `pair_trainer.py:1186` computes `prediction_exactly_equal` as max-abs == 0 per tensor (μ, ρ) on one probe origin. The manifest records `[0.0, 0.0]`, a tolerance of 1e-5 and "no bitwise" for that claim. This is value equality and was never byte-checked. The diagnostic itself reports `max_abs`, `values_equal` and `bytes_equal` separately, which is correct.

## Findings
1. **Low (provenance). `scripts/pair_diagnostic.py:71`.** `WRAPPER_BEHAVIOUR`, which is bound into the authorization, says the wrapper "reads only the FASTINO_API_KEY line". In fact `with_key.py` iterates over every `.env` line in memory and keeps only the last `FASTINO_API_KEY` match. It also execs any `argv[1:]`, so it would hand the key to whatever command it is given. **Condition C1** covers this.
2. **Low. `scripts/pair_diagnostic.py:109-116`.** `any_prohibited_present=False` means only that no variable name contains KEY, TOKEN, SECRET, PASSWORD or CREDENTIAL. It uses the same rule as the stripping (`scripts/pair_trainer.py:250`). A credential stored under another name (`*_AUTH`, `DATABASE_URL`) would be reported as absent and would also be passed to the child. The `known_names_present` booleans, including FASTINO_API_KEY, are exact. Artifact QA must word the result as marker-based.
3. **Low. `scripts/pair_diagnostic.py:527-536`.** If an exception occurs, for example the hard post-load timeout, the run ends `status=failed` without a `comparison` label. Measurements are preserved. Artifact QA should treat a missing label as incomplete.
4. **Info (audit).** PyTorch decoupled decay (`torch/optim/adam.py:405`, `param.mul_(1-lr*wd)`) applied to FP32 masters is a no-op whenever lr·wd ≲ 3e-8. That covers the production variance group and all of branch B. For A's encoder and mean groups it applies at most 1 ulp. So "B = 0.1×" holds for the rates, not for the effective decay. Over two updates the effect is negligible (~1e-7 relative). This is pre-existing behaviour, not a diagnostic defect. Disclose it for the pilot.
5. **Info. `crypto_predictor/pair_diagnostic.py:786`.** The in-accumulation reserve (about 9 s) excludes the gradient transfer and CPU step (about 3 s). The per-update admission, measured ×1.25, is the real gate. The worst case overruns the work deadline by seconds and lands inside the 60 s finalization reserve.
6. **Info.** The launcher's own subprocesses (the router's `git ls-files` and nvidia-smi during cleanup) inherit the key. This was already true in the prior launch.
7. **Info (interpretation, part 6).** At proposal line 347, "One AdamW step … therefore moved the fit loss up by roughly a factor of ten" overreaches: the two losses come from different origin sets (spec part 1). At line 292, "exactly equal (tolerance 1e-5 …)" should read "max |Δ| 0.0 for μ and ρ on one probe origin (value equality; bytes not compared; acceptance tolerance 1e-5)".
   - A plausible mechanism to test, not to claim: Adam's first step is sign-like (about lr per element across 100.6M encoder weights). Clipping cannot bound that step, because Adam normalizes the gradient scale out. `update_rms_over_lr` together with the same-example losses will test this.
   - The code docstrings make no such causal claim.

## Diagnostic and launcher checks
- **Plan.**
  - The two batches' sha256 values were recomputed independently from the read-only stores: `086a54eac826082c4720c6ecea9808f2f9c8cadd5121c8664657aa781cf3d7d5` and `800a2d6982c3a2fc0d64200ba45014599d6b5609bb698d94a0668193d8d80021`. They contain 1532 and 1526 valid cells.
  - The monitor set is permutation[512:544]: 32 distinct origins, 192 cells, disjoint from the 512 training origins. All 32 lie within 168 h of a training origin, which is disclosed in the plan (no independence claim).
  - The subsets are the first 32 origins of each batch, 192 cells each. The plan holds IDs, UTC times and counts only.
  - The dry-run writes the plan, the authorization binds its sha, and the run commits `plan_sha256` before any measurement.
- **Branches.** Each branch is built with `torch.manual_seed(7)` and a fresh optimizer, with RNG restored. The reset proof is strict: trainables sha, empty moments, no gradients, 0 hooks, RNG before and after, param groups except lr. B raises on any mismatch. The frozen base is checked between branches and again at the end.
- **Mutation tests** (scratch copies; the producer files were not touched):
  - Caught: no RNG restore in `measure`, no mode restore, instrumentation touching gradients, the hook altering outputs, B's rate off by 1%, an aliased snapshot, monitor/training overlap, and RNG divergence before B.
  - Not caught: removing the inter-branch `restore_rng` alone, because the seed-7 reconstruction makes it redundant.
- **Memory.** No device gradient copies are made. At production size (106M trainables, one thread) the CPU instrumentation measured 2.4 s against a 5 s budget.
- **Admission.**
  - Estimates: per update 117.75 s, branch 241.0 s, total 500.25 s.
  - The post-load budget leaves about 522 s after the 60 s finalization and 8.25 s final-check reserves.
  - Branch A must fit before it starts. B is admitted from A's measured time ×1.25, and every update is admitted separately.
  - An unaffordable accumulation is discarded and never stepped. There is no smaller batch and no partial update. The child refuses to load if the full estimate (671.6 s) does not fit before `child_deadline`.
- **Launcher.**
  - Prior-evidence refusal comes first, then wrapper bytes, the QA receipt (source scope and reviewer), the dry run (main checkout, sources, plan recompute, batch validation, double), the authorization, the host boundary, the scoped config and the stop receipt. The scoped-router approvals and byte bindings follow, then the operator, the route and the invocation. All of this happens before the lock.
  - Under the lock, the child rechecks the schedule, the route/identity hashes, the full bindings digest, the approvals and `invoked`.
  - The wrapper is re-verified at cleanup.
  - The child environment is stripped and the names-only diagnostic is recorded. No env values are logged anywhere. Output is scratch only, and the cleanup fails if any `*.pt` is present.

## Tests and dry run
- The pytest command as specified gives **137 passed, 0 skipped** (79 s).
- CPU dry run with `--with-double` (QA worktree, written to the scratchpad): passed. Double comparison complete, reset_equal True, initial predictions byte-equal, 4 scratch updates. config `7b0a9f72b33ad899bf8b9f8d2f307c037f836d34e3e7d44d5c5c2c9d07bafdd1`, plan `b99a86fa3a4ef6fdc44ed81b00dff20c7dd54a1341cbaf66c20bbc803a690521`. This is not valid for launch, because the code root is the worktree.

## Required approvals (read-only `status`, scoped config `d5f77ccc…b0b9`)
- **Verified now:**
  - multiasset-pair-preflight-revision-v2
  - multiasset-pair-preflight-code-v1
  - pair-trainer-code-v1
  - multiasset-sync-adapter-v1
  - asset-set-model-v1
  - asset-set-probe-code-v1
  - asset-set-checkpointed-v1
  - asset-set-memory-probe-code-v1
  - asset-set-allocation-code-v1
- **Pending:**
  - pair-diagnostic-code-v1 (implemented)
  - pair-diagnostic-code-v1-qa (invoked)
  - pair-diagnostic-gpu-v1 (absent)
- Root bytes match the approved worktrees for every byte-bound task except the three diagnostic files, which are not yet installed.

## Condition
- **C1 (pre-launch, no code change):** add an extra field to `gpu-authorization.json` stating the wrapper's actual behaviour (finding 1). `verify_authorization` permits extra keys.

## Overseer steps before launch
1. Record this review in the router (`review` for `pair-diagnostic-code-v1-qa`) so that code-v1 and the QA task become verified.
2. Copy the three files byte-exact from `.worktrees/pair-diagnostic` into the main checkout and check their hashes.
3. Run the dry run from the main checkout with `--with-double` to `runs/pair-diagnostic-v1/dry-run.json`.
4. Write `code-qa-receipt.json`: status PASS once C1 is closed, `open_conditions` [], `reviewer_actor` = the reviewer above, `source_hashes` covering all 30 `D.SOURCES`, plus this report's path and sha256.
5. Write the authorization (incl. C1), `gpu.task.json` (systems, depends on code-v1) and `gpu-operator.json`.
6. Obtain host approval for the exact wrapper command.
7. Launch once, with no retry.
