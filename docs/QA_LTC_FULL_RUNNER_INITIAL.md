# Independent QA: full-data runner and selected-prediction oracle

Outcome: **FAIL** (2026-10-14). One blocking forecast-provenance defect remains:
new records declare the development end as their fit cutoff. Actual fitting is
restricted to the correct fit partition. Independent prediction oracle implementation
and bounded CPU checks are complete; this report does not authorize launch.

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
| `crypto_predictor/highres_full.py` | `80d2f692fea1c8e282109eab8ef647d08186a4f1f1a5be1d65ffd8953a74c8b6` |
| `tests/test_highres_full.py` | `ddb3cc46eebd5595fe4082be354b6ef681d73f7e6afcab5363fb920cf5be2700` |
| independent `tests/qa_ltc_full_predictions.py` | `081238dc0d941fa83c0d5ad3ea30ec62a4c78a8852833cd6675fda2d531fa3b2` |
| main `full-data-plan/approved_training_once.py` | `a587360eb62e088c2d2223ff77852e563670dcd2b4d30776f5c68a0db0650f46` |
| main `full-data-plan/schedule.json` | `0ae3fd500ed625aca40406c05b77b5f5f8c65cde4d7a7c5542ee68e45734f64d` |
| main `full-data-plan/interfaces.md` | `32550e088bf09c95425dfa7047af4aa98458cd246a2c4716135ac00813ad9db4` |
| main `docs/experiments/LTC_HISTORY_60D_FULL.md` | `8b997d5f8b47d60b4b6373661eb7f86ae38f9622ddf0970f39e175294dc5af9d` |

Full-data-plan paths are under main `runs/ltc-highres/`. Root bridge/spec/schedule
are separately reviewed integration dependencies, not producer-owned source.
Approved target source `8416110167b483809269d9ee80b3377c78583c37be696131c0289f3e112a2d21`
and unchanged data/loss/model/systems/host-guard approvals are reused.

## Blocking finding R1: contradictory fit cutoff in every forecast record

`stream_predictions` emits `training_cutoff=1719792000` (2024-07-01T00:00Z), but
`fit_cutoff=1727740800` (2024-10-01T00:00Z). The latter is the development selection
cutoff. Every new calibration/validation record therefore incorrectly declares
fitting through the development period. Actual fit rows, target normalization and
training updates are correctly limited to Jan2023-Jun2024; this finding is a
provenance contract defect, not evidence of actual development gradient fitting.

Require bounded admitted producer correction: use fit_cutoff=1719792000 and retain
selection cutoff separately as selection_cutoff=1727740800. Add a focused streamed
record provenance check. Do not relabel actual fit chronology or weaken the oracle.
The independent oracle already rejects the incorrect field and requires the
separate selection cutoff. Relevant corrected source/tests need renewed affected
review; unchanged numerical/row/deadline evidence can be retained.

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
Only intended corrected provenance was applied to fixture rows. It perturbs live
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

Next bounded milestone: formal FAIL and admitted R1 provenance correction, then
renewed affected review. Preserve this initial report/attempt evidence and oracle.
No runner/GPU/full-fit promotion follows from this FAIL.
