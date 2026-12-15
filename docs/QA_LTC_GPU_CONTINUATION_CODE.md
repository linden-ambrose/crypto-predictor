# Independent code QA: explicit CP27 GPU continuation

**PASS for the exact frozen adapter/config/plan and fixed host callsite below.**
No continuation was launched by this reviewer. This code review does not establish
predictive performance, successful run completion or a right to retry/extend.

## Task, identity and boundary

- `task_id`: `ltc-highres-gpu-continuation-code-qa`
- `review_of`: `ltc-highres-gpu-continuation-implementation`
- Actual independent reviewer `/root/gpu_accumulation_qa`, distinct from systems
  producer `/root/gpu_accumulation_impl`. Actual/requested model `gpt-6.1-sol`,
  reasoning effort `medium`, client `0.163.0`, STANDARD under the exact user
  transition review/developer-admission exception. Logical advanced floors and
  global policy are unchanged. This is not advanced review.
- Overseer reports the current-client helper successfully registered actual
  invocation from genuine session `01a141ab-6ad3-7bf1-a05a-f3d0493e37bd`, observed
  `2026-10-18T22:27:55.081Z`, and recorded the current snapshot-bound exception at
  `22:28:35Z`. Genuine runtime path:
  `/home/linde/.codex/sessions/2026/10/15/rollout-2026-10-15T18-25-15-01a141ab-6ad3-7bf1-a05a-f3d0493e37bd.jsonl`.
  Reviewer read the durable registered identity at MAIN
  `runs/ltc-highres/gpu-continuation/qa.identity.json`; actual model/effort and
  runtime observation match the above. This report does not infer runtime identity
  from route recommendations. Final linked review registration is performed after
  report delivery.
- Read admitted route and compact handoff at MAIN
  `runs/ltc-highres/ltc-highres-gpu-continuation-code-qa.route.json`. Its source is
  `fallback:api_error` after a current authentication failure, not live GLiDE
  success. The user exception records actual STANDARD review separately from
  logical route floors. No further provider call was made by QA.
- Worktree `/home/linde/Desktop/crypto-predictor/.worktrees/router-qa`; sole owned
  output is this report. Applicable AGENTS, architecture QA/systems roles and
  workflow remain applicable. No producer/core/MAIN/ledger/STATUS edit, GPU job,
  model load, parent/weight hash, package change or baseline audit occurred.

## Exact reviewed hashes

Five source files under `/home/linde/Desktop/crypto-predictor/.worktrees/systems`;
all independently hashed and matching the admitted frozen snapshot:

| Source | SHA256 |
| --- | --- |
| `crypto_predictor/highres_continuation.py` | `dbb23006b17f70705f4bfdb557795797f2379832bde073c7c4e5972553a0ee6d` |
| `configs/ltc_gpu_continuation.json` | `f149f3430ff6221a3c9db6d16a6f69eb4dcf1f394aa77e44c9cc06d68d6358cf` |
| `configs/ltc_gpu_continuation_plan.json` | `6a5f6bd23ea00b5e3048853bcc8b3a53a132288ef1b465ce96a5e16ec06a8929` |
| `tests/test_highres_continuation.py` | `5f40160617e756b09be4366db27809b195bbc457686d4a6895a22c9dedcb0fb9` |
| `docs/experiments/LTC_GPU_CONTINUATION.md` | `49cd4f71d6642eb605aa5f6d4a8e867ddbd9525009b7ead39bdeeda684ae99bb` |

Fixed MAIN `runs/ltc-highres/gpu-continuation/approved_training_once.py` SHA256:
`b077ea747b8e8074dda54965c8205a297e935ff088a736a60a95bd5ef4701ed7`.

## Checks actually performed

Read complete adapter, both configs, tests, design and fixed host source; inspected
unchanged `attempt_limits`, resume-preflight/model-ready/strict identity,
update/selection/selected-reload and deadline interfaces. Hash/read commands exited0.

Independent focused CPU command, exit0: **3 passed, 4 deselected in 2.54s**:

```sh
/home/linde/Desktop/crypto-predictor/.venv/bin/python -c 'import sys;sys.path.insert(0,"/home/linde/Desktop/crypto-predictor/.worktrees/systems");import crypto_predictor.highres_continuation as m;print("reviewed_module="+m.__file__);import pytest;raise SystemExit(pytest.main(["-q","/home/linde/Desktop/crypto-predictor/.worktrees/systems/tests/test_highres_continuation.py","-k","ordinary_resume or new_window or invalid_transport","-p","no:cacheprovider"]))'
```

It printed the exact SYSTEMS candidate module path. Checks cover retained earlier
best on a tie, equivalent continued model/moments through a partial tail, preserved
lineage, immutable/second-transition rejection, output refusal, expired ordinary
resume and nonextension of committed phase/overall deadlines.

Inspected/reused producer `runs/ltc-highres-gpu-continuation/tests.log` in SYSTEMS:
**7 passed in 3.15s**. No broad or unchanged core suite was repeated. Reuse approved
`docs/QA_LTC_GPU_ACCUMULATION.md`, `docs/QA_LTC_GPU_ACCUMULATION_BENCHMARK.md`
and their unchanged data/loss/repair/core dependencies.

Additional independent standard-library assertions, exit0, checked candidate
schedule equals the original with only backend changed; recomputed all twelve
current core source pins; recomputed small original/config/authorization/core-QA/
alignment/oracle plan pins; checked authorization 2400/3600; parsed host AST and
verified its sole `prepare` explicitly has `authorize_live=False`; recomputed
`13116-27*256=6204`, `52-27=25`, `6204=24*256+60`. These checks did not execute
the host, hash parent weights/checkpoints or audit baseline prediction files.

## Findings

No blocking code finding in this revision. The new adapter is a separate,
source-bound CPU staging boundary; all approved model/loss/optimizer/performance
core source hashes remain unchanged. Config changes only native accumulation
backend. No rate, clipping, scheduler, data, model, target, split or selection
criterion change is admitted. Existing 11100 MiB sampled total-device cap,
allocator/freshness/headroom guards and canonical shared GPU lock remain required.

Only original committed latest27 and selected best26 with fixed full hashes and
paths are accepted. Benchmark scratch states cannot be input. Runtime staging
hashes both originals read-only, validates original schedule/source archive/current
core pins, data/scalers/alignment/model/telemetry/oracle identities, finite custom
weights/native moments and original CUDA RNG presence. Existing strict checkpoint
restore validates optimizer groups/rates/order, full sampler/progress/update and
DEV/selection history. Saved CUDA RNG is retained and subsequently restored by
the actual GPU runner; CPU shell validation does not claim to replay CUDA.

Derived copies preserve original custom weights, native moments/timings, RNG,
sampler/offset/counts, earlier best score/update, selected flag and histories.
Only approved optimizer transport metadata, execution contract, derived identity
and explicitly new active budget change. Identity validation preserves all
non-transition immutable fields. Complete original identity/budget/contract,
original parents, authorization/plan/adapter/QA hashes and prior CPU update history
remain in continuation lineage. The unchanged save path retains lineage later.
Original latest27 and best26 must agree on identity and DEV0/13/26 selection
history. Best26 stays eligible; strict earliest tie selection can retain it.
Only DEV 39/52 remain, with final update 60 origins/178 valid cells. Completed
continuation uses unchanged selected-model calibration/H1/replay checks and no H2
scoring. No result is claimed from the synthetic transition tests.

Exactly one explicit new window is created: train/dev 2400s after actual model
readiness, overall 3600s with internal hard end 3590s after adapter start and 10s
cleanup reserve. Staging time counts against overall; old expired budgets are
recorded verbatim and receive no 1941s credit. The outer existing Caps watches the
absolute new overall deadline through staging and delegated execution. Inner
ordinary preflight restores that deadline before loading; model-ready starts the
train/dev cap. Later restore of staged train_end=None does not clear this active
cap; commits persist the finite phase deadline and later ordinary restore can
only tighten it. Existing ordinary expired-parent resume remains invalid.

Output creation is atomic/exclusive and refuses partial prior output; fixed host
log creation is exclusive. No retry/restaging/automatic extension exists. Before
the first new commit, staged train_end=None would not preserve phase start under
an arbitrary manual invocation; such a retry is explicitly unauthorized and
blocked by this adapter's existing-output barrier. This review does not authorize
direct invocation of the general runner to evade that barrier.

The fixed host requires formal continuation/core/benchmark/target/repair approvals,
current source receipt, signed consent, actual runtime invocation and exact new
authorization. It verifies its own source hash before launching the fixed command
through existing ApprovedHostRouter and gpu_job shared-lock boundary. After the
documented authentication failure it explicitly disables further live requests;
normal local fallback/admission and effective STANDARD guard still apply. A
fallback that fails those guards blocks launch; nothing grants permission or
relaxes global policy. Parent/operator/command/output/budget overrides are absent.
Host wait 3590s plus at most 8s cleanup fits within 3600s and tightens the child cap.

## Limitations and handoff

This is code approval only. Current official-weight integrity, actual original
parent hashes and strict identities, memory/telemetry, CUDA execution and complete
results still require the runtime gates and separate independent results QA.
The earlier single-pair throughput projection is not a continuation deadline
guarantee. Any deadline, OOM, stale telemetry, missing/nonfinite gradient or
integrity failure ends this attempt without extension/retry. The earlier zero-DEV
CPU comparator is external reporting evidence and does not affect selection.

The overseer/systems registrar must bind this report and exact five source/host
hashes in the approval receipt and formal linked review before the single
authorized launch. Relevant edits invalidate this PASS. Shared status and final
integration remain overseer responsibilities.
