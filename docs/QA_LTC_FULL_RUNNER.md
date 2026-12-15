# Independent QA: full-data runner and selected-prediction oracle

Outcome: **PASS after bounded affected provenance correction** (2026-10-14).
Initial FAIL/report/attempt history is preserved in main QA_LTC_FULL_RUNNER_INITIAL.md
and formal task evidence. R1 is closed; independent oracle and unchanged numerical/
integration evidence remain valid. No GPU job occurred in this review and PASS
alone does not grant execution permission.

## Task, identity and exact reviewed scope

Task `ltc-highres-full-qa-runner`; producer `ltc-highres-full-runner`.
Registered owned files: this report and `tests/qa_ltc_full_predictions.py` only.
Commands ran in `/home/linde/Desktop/crypto-predictor/.worktrees/router-qa`.
Reviewer did not change runner, root bridge, schedule or policy and launched no
GPU, provider/network call, refetch or unchanged model/data/probe suite.

Live GLiDE standard/qa/single/none; actual reviewer STANDARD `gpt-6.1-sol`, medium,
communicated and formally recorded by overseer under the current exact full-runner/
target-comparison user review/developer exception. Global/logical advanced floors
remain unchanged; this is not advanced review or a permission grant. Independent
runtime identity telemetry was not supplied to this worker. Read applicable
AGENTS/workflow/architecture, current interfaces/spec and approved target review.

| Reviewed scope | SHA-256 |
| --- | --- |
| `crypto_predictor/highres_full.py` | `c9a8e16952fc540311aae477efc53e0ae41493625a6d822ca65613686c5f5fc2` |
| `tests/test_highres_full.py` | `c5b17b91f50ac4cfd409bedcb3babc4dbdc851e1183c34d74a36feb658b57202` |
| independent `tests/qa_ltc_full_predictions.py` | `081238dc0d941fa83c0d5ad3ea30ec62a4c78a8852833cd6675fda2d531fa3b2` |
| main `full-data-plan/approved_training_once.py` | `a587360eb62e088c2d2223ff77852e563670dcd2b4d30776f5c68a0db0650f46` |
| main `full-data-plan/schedule.json` | `0ae3fd500ed625aca40406c05b77b5f5f8c65cde4d7a7c5542ee68e45734f64d` |
| main `full-data-plan/interfaces.md` | `32550e088bf09c95425dfa7047af4aa98458cd246a2c4716135ac00813ad9db4` |
| main `docs/experiments/LTC_HISTORY_60D_FULL.md` | `8b997d5f8b47d60b4b6373661eb7f86ae38f9622ddf0970f39e175294dc5af9d` |

Full-data-plan paths are under main `runs/ltc-highres/`. Root bridge/spec/schedule
are separately reviewed integration dependencies, not producer-owned source.
Approved target source `8416110167b483809269d9ee80b3377c78583c37be696131c0289f3e112a2d21`
and unchanged data/loss/model/systems/host-guard approvals are reused.

## Closed R1 and affected retry

Initial source emitted training_cutoff=1719792000 but fit_cutoff=1727740800,
incorrectly using the development end for fit provenance. Actual fitting was
correctly fit-only; this was recorded as a blocking provenance defect, not waived.
The admitted correction changes only streamed fields to
`training_cutoff=fit_cutoff=1719792000` and separate
`selection_cutoff=1727740800`. The exact corrected source/tests above were reviewed.
The independent oracle remains unchanged and enforces these same declarations.

Affected reproduction command (the retained producer log gives results, not its
exact command prefix):

```text
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. /home/linde/Desktop/crypto-predictor/.venv/bin/python -m pytest -q tests/test_highres_full.py -k streamed_fit_and_selection_cutoffs_are_distinct
```

Actual retained log
`.worktrees/systems/runs/ltc-highres/full-data-plan/runner-cutoff-correction/tests.log`:
**2 passed, 20 deselected in 1.33s**. Original numerical, resume, deadline, resource,
streaming and oracle-hook evidence was not repeated.

Independent CPU stdin check executed actual corrected stream_predictions with
both calibration and validation fixture rows, observing 5 raw calibration and 12
raw/calibrated validation records. Every record has fit/training July1 and
selection October1, with the corrected cutoff ordering. Exit0, CUDA hidden;
complete command body/output is in task execution evidence. No actual numerical
training or another GPU replay occurred. No remaining blocking finding in this
bounded runner/oracle/integration scope.

## Passing runner and integration review

Independent actual mask/sampler check confirms **13,116 trainable fit rows**, only
three all-invalid fit origins excluded from 13,119 input rows; NumPy default_rng(7)
permutation yields 51 full 256-row updates plus 60 rows, **52 updates**. Last window
has 178 valid cells (60/60/58). Full dev has 2205 origins/6429 valid cells;
calibration has 2204 origins and 2203/2182/2038 cells. This check reads masks only,
not another feature construction or fit.

Each microstep loss mean is weighted by its actual valid-cell count divided by
the actual accumulated update count, including the final partial window. Invalid
NaNs are masked before scaling/loss arithmetic. Microbatch1 loops release outputs,
loss references and graphs after backward. Explicit Adam lr.001, coupled
weight_decay.0001, foreachFalse, separate mean/variance families and clippingNone
match the fixed approved preset. Detached variance features/residuals preserve
the reviewed accuracy-first objective; frozen backbone gradients remain absent.

Full point-only dev events occur at 13/26/39/52, minimum delta 1e-4, earliest tie.
Calibration/validation never enter stopping, selection, gradients or target-scale
fitting. Checkpoint commit contains custom weights/Adam/RNG/sampler/offset/counts,
pending dev event, phase timing, immutable identity and persisted monotonic caps.
Pending dev resumes before any further update; incomplete accumulation/OOM retains
previous atomic latest, completed-not-durable status is separate, and no automatic
retry/resume or new budget is granted. Best is written only after qualifying dev.

Overall hard deadline 8390s preserves 8400s host budget with 8s cleanup/2s allowance;
train/dev/checkpoint cap 6300s begins at full model-ready. Daemon caps and existing
launcher cleanup remain independent of worker availability. Resource admission
requires 11301MiB fresh free, no competing GPU process, host 8GiB/disk 6GiB; observed
actual free is used for the 512MiB first-update safety gate. Finite unsafe update
may be durably saved before abort, with no further fitting/scoring. Accumulated
nonzero-decay memory is still unmeasured until that approved first update.

Selected reload releases live gradients and Adam first, then copies custom CPU
weights into the same backbone. Calibration and validation stream micro1 no_grad
predictions to CPU/files, atomically publish only complete phases, preserve raw Q4
records/quantile factor inputs, and freeze those factors for common 4176 H1 origins.
Canonical comparison preserves old forecasts/targets separately. Partial/OOM/time-
cap/failed-oracle runs cannot claim full-comparison completion. H2 is inaccessible
to eligible_rows and prediction phases. No actual full fit has run in this review.

Fixed root host bridge checks current formal prerequisites, source/evidence hashes,
main/worktree equality, signed live consent, standard-only nested approved-route
admission before actual runtime invocation, and fixed canonical GPU commands.
The command pins the exact main QA oracle path/hash from reviewed receipt; loader
compiles those hashed bytes and rechecks before callback. Root host STOP uses
existing precise PID/start ticks; previous independently reviewed STOP evidence is
reused, not repeated. Receipt checks grant no permissions. This fixed entrypoint
still needs explicit external command authorization and final formal QA gates.

## Independently authored oracle and bounded checks

`verify_predictions(model,store,scales,selected_checkpoint,calibration_path,
validation_path,output_path,caps,device)` reloads selected custom weights into the
same existing backbone. It binds checkpoint format/data/model/layout/scaler/scale/
source identity; checks complete cal/val record populations, exact phase/timestamps,
label maturity, canonical targets and fit/selection provenance; independently
reproduces full Q4 factor quantiles/counts/ratios/source hash.

For first/middle/last eligible calibration and common validation origins (six
origins), it independently rebuilds bucket-major values/missing flags, explicit
linear/GELU/separate LayerNorm/residual encoder, identity/history/query two tokens,
native backbone call and linear mean/variance heads. It compares saved mu/sigma,
raw/calibrated 80% bounds, raw variance/floor flags and scales using 1e-4 standardized
prediction tolerance (canonical target tolerance 1e-12). Every forward is micro1
no_grad; no second model/backbone or GPU launch exists. PASS receipt is native JSON,
durable, returned and written identically. Existing receipts cannot be reused.

Independent CPU fixture command (exit0):

```text
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. /home/linde/Desktop/crypto-predictor/.venv/bin/python /tmp/test_full_prediction_oracle.py
```

Temporary fixture uses a small deterministic CPU backbone/encoder, actual 880x10
inputs, masked NaN, partially valid calibration tail and saved record generation.
The initial independent CPU oracle fixture applied intended corrected provenance
to saved fixture rows; the affected check above now verifies actual corrected
streamed provenance directly. It perturbs live
head bias after saving selected weights, confirms oracle restoration and six-origin
parity with max error 0.0, and rejects an altered saved sigma without a PASS receipt.
It checks exact returned/written JSON equality. This is surrogate correctness
evidence, not official Phi-4 numerical replay. The actual six-origin oracle runs
only inside a separately approved full job; it is sample-only parity, not full
numerical prediction replay or full CUDA optimizer trajectory equivalence.

Independent actual admission check, exit0, used read-only Python stdin with
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.` and `.venv/bin/python`;
complete body/results are retained in task execution evidence. Producer handoffs
reported 18 original focused CPU checks PASS 3.10s plus 2 QA-hook checks PASS 1.37s.
No exact log path was retained in those handoffs; none is invented here. Source/
test cases were inspected and unchanged suites were not rerun for bookkeeping.

Next bounded milestone: register current formal approvals and exact oracle/source/
evidence receipts, then only the systems worker may invoke the fixed host entrypoint
under its existing explicit authorization and fresh resource admission. This PASS
permits declaring implementation readiness, not measured full-run completion.
Accumulation/weight-decay memory safety, actual six-origin GPU replay, full-pass
results and final artifacts require subsequent actual-run QA. Relevant edits need
renewed affected review; no extra run, extension or policy change is granted.
