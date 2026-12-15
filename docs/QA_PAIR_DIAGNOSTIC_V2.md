# QA: direct-I/O Phi-4 verifier and v2 pair-diagnostic launcher (pair-diagnostic-v2-direct-weights-code)

**Verdict: PASS_WITH_CONDITIONS.** No correctness defect in the decision path. The verifier fails closed and
has no buffered fallback. The v2 launcher refuses v1 evidence and leaves science, caps and admission unchanged.
The conditions are about the authorization, receipt and claims. None needs a code edit.

Task `pair-diagnostic-v2-direct-weights-code-qa` (review_of `pair-diagnostic-v2-direct-weights-code`).
Reviewer: independent Claude Code QA agent, distinct from the producer. Date 2026-10-28.
Scope: CPU only. No GPU and no gpu_job. No router mutation and no `.env`. No reads or hashes of weight shards.
No producer edits. My own probes used tiny tmp fixtures only.
Disclosure: the specified producer test run includes `test_real_plan_reproduces_the_prior_scratch_batches`,
which opens the approved BTC/ETH stores read-only (fit-period origins only). That is producer behaviour; I did
not run it separately. I read only small metadata outside the code: the weights `download-manifest.json` (for
the byte total), prior run manifests, and the `reverify.json`/`gpu-authorization.json` under `runs/pair-diagnostic-v1/` (unchanged).

## Frozen bytes (verified before review; producer worktree `.worktrees/pair-diagnostic-v2`)
| File | sha256 |
|---|---|
| crypto_predictor/weights_direct.py | `9ea2ac96f1e137b472dc894e23461c3f20984b8621a0a42b9d39d0209f42e0fa` |
| tests/test_weights_direct.py | `f35a963f06cd032e8b07aa4b7b35d3129d898ac82b838c701ac499f6ba73a25c` |
| crypto_predictor/pair_diagnostic.py | `dc0bd237c78be8e9e0c984e446425d3705cfa8e7ce9380e938e80797e21c6936` |
| scripts/pair_diagnostic.py | `a129d1da958d066afafcb29b11e863d8dea8f258647c8c45d275c7f43b440a07` |
| tests/test_pair_diagnostic.py | `529586da09ea80fbb982cc3c5ae1dec7bf7d81f610ce7c9afa249dbf46a7ba4b` |

- The v1 root baselines match `docs/QA_PAIR_DIAGNOSTIC_CODE.md`: `a3014718…`, `c491efa7…` and `5b7ed871…`.
- `crypto_predictor/pair_diagnostic.py` differs only in `DIAGNOSTIC_SOURCES`, which gains `weights_direct.py` and its test.
- `scripts/pair_diagnostic.py` differs only in the v2 constants, path guards, binding set, authorization
  fields and the child verifier call.
- The other 27 `D.SOURCES` are byte-identical to root.
- `scripts/highres_probe.py` is the **root** version `792901258e4e…`. The verifier-diag edit (`390b0d7a…`) is NOT integrated.

## (1) Verifier predicate and manifest policy: equivalent
- The constants are equal: REVISION `2db69c1c…` (== highres_probe == pair_preflight), repo `microsoft/phi-4`, the
  same 8 names, and the same `len(manifest['files']) != 8` / name-set check text and exception.
- The deciding line is byte-identical to `highres_probe.verify_official_weights`:
  `size != entry['bytes'] or digest != entry['sha256'] or (entry.get('official_lfs_sha256') and digest != …)`.
  Here `size` comes from `path.stat()` after close, as before.
- Everything evaluated before that line uses `.get`, so KeyError order is preserved: `bytes` always,
  `sha256` only when the size matches.
- The manifest is still read buffered, as before. It is the source of expected values, not a weight file.
- Probes:
  - The producer's 120-trial fuzz against the old function passes.
  - My probes for a missing `name`, missing `files`, `files` as a dict, a string entry and a duplicate name give
    identical exception type and args.
  - **Divergence (Low, fail-closed both):** a directory in place of a shard raises `OSError(EINVAL)` at
    O_DIRECT open instead of `IsADirectoryError`. The diagnostics then label it "O_DIRECT refused". The decision
    class (raise) is the same.

## (2) O_DIRECT read loop
- **Correct:**
  - The buffer is one anonymous mmap whose address is checked to be 4096-aligned. The host page size is 4096 and
    the logical block size of sda is 512.
  - Every request has an aligned offset and a 4 MiB length.
  - Resuming from the aligned floor skips bytes already hashed, so nothing is hashed twice and no unaligned request
    is issued.
  - EOF is a 0-byte return, or a no-new-byte transfer with `fstat` size ≤ position.
  - Partial transfers without progress fail with EIO after 64 retries.
  - fds are closed on every path. The original exception stays primary.
  - O_DIRECT must appear in F_GETFL.
  - No retry pass is made and there is no buffered path anywhere.
- **Probes** (tmp on the same ext4 `/` as the weights):
  - Random partial transfers with garbage after `count` give an exact digest, the right `bytes_read`, no fd leak and no false reject (25×8 files).
  - A zero return mid-file is a digest mismatch (fails closed).
  - EIO mid-read propagates with stage `read`, `direct_io_refused=False` and the fd closed.
  - The buffer is released after a mismatch (no BufferError masks the error).
  - The kernel really rejects unaligned O_DIRECT reads here, so "accepted" is meaningful.
- **Low (diagnostic only):** `shrank_during_read = count < skip` is also set when the tail probe gets a short
  partial transfer of bytes already hashed and the file did not shrink. In the fuzz, 48 of 200 passing checks were
  flagged `read_consistent=False` for this reason alone. This is unlikely on real ext4, and the decision is unaffected.
- **Low:** any EINVAL, including a mid-file one, is labelled `direct_io_refused`.
- **Info:** the `InterruptedError` retry is unbounded. Under PEP 475 it is unreachable (Python retries EINTR
  itself; a raising handler such as HostTermination propagates), so `interrupted_reads` will be 0.
- **Info:** a close-stage error is labelled `read_error` (carried nit).
- **Child reads:** nothing in the child reads the weights before or instead of this check.
  - `child_precheck` and `static_bindings` touch only receipts, stores and evidence JSON.
  - `probe_asset_set` imports the old verifier but does not call it.
  - Probe: with `highres_probe.verify_official_weights` patched to raise and `io.open`/`os.open` spied, the child
    reaches its admission gate with zero opens under `weights/phi4`.
- **Cache claim:** there is no overclaim of cache bypass. IO_NOTE and WEIGHTS_VERIFIER claim only "opened with
  O_DIRECT and the kernel accepted it". ext4 can silently fall back to buffered I/O in some inode modes, so that
  limit is right.

## (3) v2 launcher
- **Paths, IDs and schemas:**
  - All paths are under `runs/pair-diagnostic-v2`, which is currently an empty real directory.
  - The IDs are code `pair-diagnostic-v2-direct-weights-code`, QA `…-qa` and GPU `pair-diagnostic-v2-gpu`, with worktree `.worktrees/pair-diagnostic-v2`.
  - The authorization, dry-run and launch schemas are `_v2`.
  - The binding set is static and equality-checked in the dry run.
- **v1 refusal:**
  - Every input and output passes through `require_v2_path`.
  - v1 paths are refused by both abspath and realpath, in this checkout and in the shared checkout.
  - The v1 QA report path is refused.
  - Probes:
    - A v2 directory symlinked to v1 is refused.
    - A v1 receipt (task IDs), a v1 authorization (no schema/IDs) and a v1 dry run (no schema/binding_set) are refused by content.
    - The v1 GPU task is refused.
    - All four binding-set variants I tried are refused.
    - The v1 directory snapshot is unchanged.
- **Low gaps (path-based guard):**
  - The byte-identical v1 report copy at `.worktrees/pair-diagnostic-qa/docs/QA_PAIR_DIAGNOSTIC_CODE.md`
    (`4ea5c394…`) is accepted as a `report_path` (see C2).
  - A v2 run directory symlinked to a non-v1 location is accepted. The current directory is a real directory.
- **Authorization template:** it adds `schema`, `qa_task_id`, `run_dir`, `weights_verifier` and `superseded`. Every
  v1 field is unchanged, and extra keys are allowed.
- **Byte binding:** the byte-bound entry is `{v2 code task: (.worktrees/pair-diagnostic-v2, 5 DIAGNOSTIC_SOURCES)}`. The v1 code task is no longer required.
- **Child manifest:** it commits `weights_verifier` before the check. It then records the full verifier result, or
  `{status: failed, error_type, diagnostics}`, plus the seconds (in `finally`), and re-raises as a terminal failure.
- **Before and under the lock:** pre-lock and under-lock checks are the same `static_bindings`, both with
  `require_v2_layout`. `run()` re-checks the layout before writing anything. There is one launch with no retry, and
  prior-evidence refusal comes first.
- **Unchanged:** the caps (600 s, 1500 s, 11,100 MiB, 3 s), the reserves, the plan and batch shas, the rates, the
  wrapper sha `49a419ac…`, the child secret stripping and the names-only diagnostic.
- **Admission:**
  - Full estimate 671.6 s; child deadline at +1450 s, so slack is 778.4 s.
  - The verification time is not part of the pre-lock estimate. The v1 launch got from open to verifier failure in 29 s, so pre-lock plus under-lock checks take ≲ 29 s.
  - The prior dd O_DIRECT re-verify ran at about 13.6 s per 4.9 GB, about 81 s for 29.3 GB. Serial SHA-256 measures about 2 GB/s.
  - Expect about 80–100 s for verification, against 53–56 s buffered. That is roughly 30–45 s more, with a margin of about 7×.
  - Worst cases:
    - Verification over about 750 s ends in a clean `stopped_not_admitted` (probe: 800 s fake leads to a stop before torch is imported).
    - Over about 1420 s, the host SIGTERM raises HostTermination inside the CPU read, and the status becomes `failed`.
    - A D-state hang leads to SIGKILL, leaving a `running` manifest with `weights_verifier` recorded.
  - None of these initializes CUDA. The GPU lock is held during verification, as in v1.

## (4) v1 review conditions still hold
- C1 was closed in v1 by the extra authorization field `key_wrapper_actual_behaviour`. `WRAPPER_BEHAVIOUR`
  is unchanged and still inaccurate, so the field must be carried into v2 (see C1 below).
- v1 findings 2 (marker-based name diagnostic), 3 (no `comparison` label after an exception), 5 (in-accumulation
  reserve) and 6 (launcher subprocesses inherit the key) are unchanged and still apply.
- The plan, rates and optimizer audit are unchanged (no diff in the science code).

## (5) Tests and probes
- Producer tests (cwd the producer worktree, `CUDA_VISIBLE_DEVICES=`, root `.venv-backbone`): `tests/test_pair_diagnostic.py tests/test_weights_direct.py` give **67 passed** in 15.5 s.
- QA probes in my scratch space give 19 passed plus 1 failure. The failure is the documented directory exception-type divergence.
- The CPU dry run was not run here, because it reads the stores. The overseer must run it from the main checkout,
  with `--with-double`, to `runs/pair-diagnostic-v2/dry-run.json`. It must show:
  - `schema` `pair_diagnostic_dry_run_v2` and a `binding_set` equal to `binding_set()`
  - 32 `sources`, `cuda_initialized: false` and `gpu_output_absent: true`
  - the double complete with reset_equal
  - `v2_layout.prior_v2_launch_evidence: []`
  - the batch shas `086a54ea…` and `800a2d69…`

## (6) Source-hash chain the v2 receipt, dry-run and launch must bind
- **`D.SOURCES` (32), via receipt `source_hashes` and dry-run `sources`:**
  - the 5 files above;
  - the 27 reused root files, unchanged: `pair_trainer` (3), `pair_preflight` (3), `multiasset_sets` (+test),
    `multiasset_contracts`, `multiasset_store`, `highres_contracts`, `highres_features`, `asset_set_*` (5),
    `highres_model`, `mean_variance`, `highres_memory`, `highres_telemetry`, `systems`, `gpu_job`, `gpu_probe`,
    `probe_asset_set`, **`scripts/highres_probe.py` `792901258e4e…` (root, not verifier-diag)** and `highres_continuation`.
- **Launch `binding_sources`:** the 27 non-test files.
- **Fixed evidence shas:**
  - full-verify `dba46564…`
  - preflight manifest `d664eee3…`
  - host boundary `b055d4ff…`
  - scoped router config `d5f77ccc…`
  - wrapper `49a419ac…`
  - the stop receipt (current sha)
- **Receipt to authorization to launch:**
  - The receipt carries `report_path`/`report_sha256` (this report) and `reviewer_actor`.
  - The authorization carries `dry_run_sha256`, `qa_receipt_sha256` and `plan_sha256`/`config_sha256`.
  - The launch carries `bindings_sha256` and the route/identity shas.
- Integrating the verifier-diag `highres_probe.py` later would make every v2 receipt stale.

## Conditions
- **C1 (pre-launch, no code):** the v2 `gpu-authorization.json` must include `key_wrapper_actual_behaviour`,
  with the v1 wording, alongside the template fields.
- **C2 (pre-launch, no code):** the receipt's `report_path` must be this v2 report once integrated (for example
  `docs/QA_PAIR_DIAGNOSTIC_V2.md` in the main checkout). It must never be any copy of the v1 report: the guard is
  path-based, and the copy in `.worktrees/pair-diagnostic-qa` is accepted.
- **C3 (claims):** the check attests only the bytes returned by O_DIRECT reads. `Phi3Model.from_pretrained` then
  reads the weights through the page cache (safetensors mmap). That is the buffered path that produced the three
  mismatches, and the check does not cover it. A pass must not be reported as "loaded weights equal the
  manifest". Read `shrank_during_read`/`read_consistent` and `direct_io_refused` as diagnostics only.
- **C4 (integration):** do not land the verifier-diag `highres_probe.py` while v2 receipts are live. v2 does not
  need it.
- **C5 (decision, not code):** the user's precondition also names uncached re-verification of the BTC/ETH
  artifacts. The v2 launcher opens the stores in `evidence` mode, which is buffered. The overseer must cite
  `runs/pair-diagnostic-v1/reverify-2026-10-28/reverify.json` (dd `iflag=direct`, BTC/ETH pass) or decide otherwise.
- Then copy the 5 files byte-exact into root, run the dry run, write the receipt (32 sources), get a new user
  authorization and launch once. Any code change after this PASS needs renewed review.
