# QA: revised BTC/ETH pair profiling preflight

**Verdict: PASS** (2026-10-25 UTC). Task `multiasset-pair-preflight-revision-v1-qa`, reviewing
`multiasset-pair-preflight-revision-v1`. I am a distinct `qa` actor. CPU only. I edited no
producer file. The earlier report `docs/QA_PAIR_PREFLIGHT_CODE.md` is preserved.

## Reviewed bytes (unchanged before and after)

| File | sha256 |
|---|---|
| crypto_predictor/pair_preflight.py | `0e41be70dafba38be71978ed2f8756e5b0421930e3e6ffb2b0cd3d4943705f64` |
| scripts/pair_preflight.py | `ccc27b357115ff8f1d6ac4afffc2602efec0f85cc2ddcbacd22f3ba4d03a1193` |
| tests/test_pair_preflight.py | `b6a7c79bce5747e900eb42187570100cbe5dc399ecb96430421b03cefa71b45b` |
| docs/ASSET_SET_PAIR_PILOT_PROPOSAL.md | `d476ec218af668778c44c987fc9918cf28e42b1e2813ddda68de4ede490d4cb5` |
| crypto_predictor/multiasset_sets.py (approved) | `0cb4080b6eaf118a1a159bd1bb69e46e16f284b54c000bd74628166984d4d6d9` |
| tests/test_multiasset_sets.py (approved) | `ca83167f345c9649f98696a63a1bc2d89efece98d526ad1611a014a811c3be47` |

The other 18 `SOURCES` files are identical here, in the producer worktree and in the main
checkout. In the main checkout only the four producer files still differ, because they are
not yet integrated. `verify_approvals` refuses to launch until they match
(`scripts/pair_preflight.py:256-260`).

## Verified

- **Order and origins.** The order is fixed: LoRA, frozen, independent
  (`pair_preflight.py:61-63`). The 32 origins are distinct (`:280-283`), bound in the plan
  and shared by every arm. Loss never chooses them. Every artifact is labelled effective
  batch 32 / `UPDATE_KIND`.
- **Normalization.** Each microstep's loss × its valid cells, summed and divided by the total
  (`asset_set_optim.py:74-107`). Point and uncertainty losses share one mask. The count is
  cross-checked (`pair_preflight.py:487-489`).
- **Independent arm.**
  - The [1,2] set is reshaped to [2,1], with pairing preserved.
  - Loss, optimizer and seed are the same as the joint arms, as in proposal (b).
  - Sets, sequences and asset presentations are counted separately.
- **Isolation.**
  - Each arm gets a fresh seed, a fresh optimizer (`:446`, `:659`) and its own output.
  - Initial trainables and forecasts must equal the first arm's untrained state (`:661-674`).
  - The backbone is never patched.
- **Interruption.** On a budget stop or any exception, gradients are zeroed and atomic
  evidence is committed. Nothing is stepped or promoted, and checkpoints are exclusive.
- **Deadlines.**
  - The monotonic clock starts at launch entry. The child stops at 1450 s, and the host
    sends SIGTERM at 1480 s with an 8 s shutdown allowance.
  - The cleanup queries are bounded by the time remaining. Host stalls are disclosed.
  - The guard, watchdog and lock are unchanged.
- **Checks before the lock.**
  - Exact QA receipt (no open conditions).
  - The dry run, recomputed from sources and stores.
  - The authorization, bound to the dry-run, receipt and host-boundary sha256 values.
  - 8 router approvals, byte equality with approved worktrees, and a distinct verified
    reviewer equal to the receipt actor.
  - Route and invocation, checked last.
  - The child repeats all of these under the lock, using a digest comparison and the
    route/identity sha256 (`scripts:407-425`).
- **Host approval.** `ApprovedHostRouter` is the pinned existing boundary, used exactly as in
  `approved_probe_once.py`. No CLI proof of approval is written (`pair_preflight.py:95-96`).
  Router `enforce` also requires the dependencies to be complete and the GPU to be free.
- **One launch.** Any prior evidence refuses a launch. Outputs are scratch in
  `runs/pair-preflight-v1`. The reference is copied byte for byte with provenance.
- **10.2 s figure.** Removed from the proposal, the config and `estimates()`.
- **Guards.** The registry and duplicate-origin guards are intact.

**Prior findings:**

| # | Disposition |
|---|---|
| 1 | Closed |
| 2 | Superseded |
| 3 | Closes once `copy-evidence` runs (the launch requires it) |
| 4 | Closed (`:185`, before the lock) |
| 5 | Mitigated |
| 6 | Closed (`pair_preflight.py:557-558`) |
| 7 | Closed |

## Findings (none blocking)

1. **Low: code runs before it is hashed.** The import at `scripts/pair_preflight.py:36` comes
   before hashing (`:152`), and the lazy imports (`:469-478`) follow the precheck. Accidental
   drift is caught before CUDA; a deliberate swap-and-restore is not. The root checkout is
   owned by the overseer, so the residual risk is accepted.
2. **Low: router and trust modules are not hash-bound** (`pair_preflight.py:98-109`). This
   covers `task_router`, `routing_policy`, `routing_contracts`, `claude_runtime`,
   `routing_provider` and the host boundary's transitive imports (`scripts:242-243`). Earlier
   approved launches had the same exposure, and the router state is HMAC-signed, so I accept
   it. Recommendation: record their sha256 values in the GPU handoff.
3. **Low: the dry run's CPU-double block is self-reported** (`scripts:182-184`). Check q6
   shows that a fabricated block is accepted. The control is that the overseer writes the
   authorization only from a dry run it ran itself.
4. **Low: a narrow race can consume the single launch.** The route and identity are written
   before the lock (`:286-288`), so a lock race at `gpu_job` blocks a relaunch (q7). This
   fails closed and is consistent with "stop and report".
5. **Low: the real router path is only exercised through a fake** (`tests:431-446`). The
   signatures match by reading (`task_router.py:577,727,870`). With the Claude client,
   `launch` must run in the bound session (`task_router.py:256-258`).
6. **Info: wording mismatch on estimates.** Proposal:173 says there is "no estimate" for
   unmeasured arms. `estimates()` (`pair_preflight.py:760-764`) adds a labelled partial
   extrapolation for an arm stopped by the budget. Align the wording in the results update.
7. **Info: the real plan has a uniform 6 valid cells per origin** (192 in total). The GPU
   cannot exercise mixed counts; the weighting is tested instead (`tests:244-285`, q2).

## Checks run

- **Focused suite** (brief command): 92 passed, 0 skipped.
- **Dry run with `--with-double`:** passed.
  - `cuda_initialized=false`; config `14b0448b…41bd5`; plan `8b68578d…c8f5f`; report
    `a8b0aa69…b6656`.
  - 48173 eligible; 3 arms in order, 32 microsteps each, parity 0.0.
  - The reference was non-durable, so this report is not usable for authorization.
- **Adversarial checks:** 11 of 11 passed (`qa_rev_adversarial.py`, sha `c0005248…a7cdb`).
  - A shared backbone causes no carryover.
  - Mixed counts are handled in `run_arms`.
  - SIGTERM and checkpoint failures leave honest evidence.
  - Admission below 180 s is refused.
  - Source and dry-run substitution is caught under the lock.
  - The schedule arithmetic holds and the reshape preserves pairing.
  - A fabricated double block is accepted (finding 3), and a busy lock consumes the launch
    (finding 4).

Evidence: `/tmp/claude-1000/-home-linde-Desktop-crypto-predictor/7fb51195-ef91-41d0-9f45-25f60874ebc5/scratchpad/rev/`.

The code enforces these steps before launch, and they are not open conditions:
1. Integrate the exact bytes.
2. Run `copy-evidence`.
3. Run the main-checkout dry run with `--with-double`.
4. Write the receipt, authorization and operator files.
