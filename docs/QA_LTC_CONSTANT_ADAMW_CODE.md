# Independent QA: constant AdamW code amendment

Outcome: **PASS for the reviewed amendment and fixed host-bridge wiring.** This is code admission, not an experiment result or training launch. Final receipt generation, current formal approval, byte-identical integration and host execution approval remain required. No GPU/model load was performed; CPU resume equality is not CUDA trajectory parity.

## Scope, exception and identity

Task `ltc-highres-constant-adamw-code-qa`, linked to `ltc-highres-constant-adamw-implementation`; isolated worktree `/home/linde/Desktop/crypto-predictor/.worktrees/router-qa`; exclusive output `docs/QA_LTC_CONSTANT_ADAMW_CODE.md`. Read current task/route, experiment specification, actual changed source, focused tests and integration artifacts. Previously read AGENTS/architecture QA role/WORKFLOW instructions remain applicable. Existing approved loss/data/features/telemetry/checkpoint-integrity evidence is reused unchanged; no broad hardware or historical hash investigation was reopened.

Genuine GLiDE recommended `standard/qa/single/none`. Local logical QA floor remains advanced; scoped model mapping is `gpt-6.1-sol/medium`, with **actual STANDARD review**, not an actual advanced reviewer. The overseer confirmed this task's actual `gpt-6.1-sol/medium` at `2026-10-15T15:34:45.164Z`, genuine session `01a13ff0-3c3a-79a1-ab35-790978619dbf`. Runtime observation is separate from the immutable original route's null actual fields. The overseer confirmed the signed exact current-user constant-AdamW amendment STANDARD exception including developer admission; global floors/permissions remain unchanged. The route's historical generic exception wording is not the scope authority.

Review covers only hashes below. Relevant edits after PASS require renewed review. MAIN means `/home/linde/Desktop/crypto-predictor`; integration artifacts were copied from MAIN into this review worktree. Earlier failed experiments remain intact. User acceptance of historical reliability risk without RAM/offline testing is not an integrity/telemetry/permission bypass.

## Optimizer and call site

Actual `CPUAdamW` constructs three strict named families: encoder/query/asset identity lr0.0003; mean head lr0.0003; variance head lr0.0001. `named_parameters(remove_duplicate=False)` plus seen-object identity rejects duplicate aliases; every trainable is classified once and unknown families fail. Frozen backbone is skipped; a trainable backbone parameter fails classification. Empty family and non-FP32 custom parameter checks fail closed. Actual highres-model query/identity names match the accepted prefixes.

Native optimizer is `torch.optim.AdamW` over FP32 CPU shadow parameters, betas0.9/0.999, weight_decay0.0001, eps1e-8, foreachFalse. It reuses already reviewed synchronous microstep CPU-gradient accumulation and copyback; no new backbone offload or precision policy. AdamW's decoupled decay is an intentional change from legacy Adam. Legacy CPU/GPU Adam remains selectable under its original preset. The production `run_updates` call site selects AdamW only for its new backend contract. Existing loss gradient separation and frozen backbone checks are unchanged; no clipping call or scheduler was added.

Every step and state serialization validates actual native group names, rates, membership and execution options. Resume validates exact metadata, groups/rates and parameter order before loading. No saved learning-rate override or scheduler restoration is accepted. Rates remain constants at first/last update and across resume; no warmup/plateau/decay mechanism exists in this amendment.

## Initialization, selection, resume and logs

Production schedule validator admits only development updates0,13,26,39,52, with initialization eligible, zero minimum delta, earliest exact tie, no scheduler and fixed experiment identity. `constant_contract` pins optimizer/sampler/selection settings into checkpoints; production validation is stricter than the intentionally reduced CPU test configs.

Before fit, durable latest is saved with pending dev0. Full development point loss is evaluated before any update, initializes best.pt/latest.pt, and remains eligible. Only strict lower point loss replaces best; exact ties keep the earlier checkpoint, including0. No calibration or validation statistic participates in selection; selection requires the complete pass. Existing point-development and prediction paths remain graph-free/microbatch1 with partition guards. Unchanged selected-prediction oracle accepts best_update0 and binds selected model/source/data identity.

Resume validates saved constant contract, native preset, permutation, offset, examples/microsteps/actual valid cells, committed update sequence, pending scheduled event, development event population/criterion, initial baseline and recomputed strict-best decisions before restoring RNG. Pending dev0 or later scheduled evaluation replays before additional fit. Changes to saved rates, sampler, RNG payload, counts or selection history are rejected by focused tests.

Each completed durable update logs all three rates, weighted point/uncertainty/total losses, per-parameter and grouped gradient norms, explicit no-clipping, origins/microsteps/valid cells, cumulative examples, sigma mean/min/max/floor saturation, update/CPU transfer-optimizer timings and memory callback evidence. Sigma statistics use valid cells only; loss normalization uses actual update-valid count, including tail60origins/178cells in production. Development events report point change from initialization. Latest atomic checkpoint precedes publishing the committed update log; partial updates are not promoted. Checkpoint state carries logs for reconstruction on resume. CPU transfer timings are cumulative backend counters, while update seconds and phase state provide execution timing; they are not independent CUDA performance measurements.

## Verification actually performed

Independently verified exact source sizes/SHA256 against `implementation.json`, and producer focused-log hash `9424d892bf7c7c8cc23a2a47f36fe022c99cd4d68780a05db7d103fb0c09d640`. Reused its exit0 command/result:

```text
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/linde/Desktop/crypto-predictor/.venv/bin/python -m pytest -q tests/test_highres_constant_adamw.py tests/test_highres_full.py tests/test_highres_memory.py
75 passed in 8.51s
```

Read those amendment tests and relevant existing tests. They cover direct native CPU AdamW trajectory through52steps with resume, groups and adverse preset changes, initial eligibility/ties/tiny improvements, pending dev0/later resume, logged actual tail counts, invalid saved progression and exact production boundaries. Initial `.venv-backbone` missing-pytest environment failure is preserved; no dependency was installed.

Independent additional check ran via the existing `.venv/bin/python` with OMP/MKL threads1 in this worktree, exit0. A small synthetic CPU fixture used103fit origins, effective2,52updates, final1origin, production event sequence0/13/26/39/52 and all tied point scores. Interrupted at pending dev13, resumed latest, and compared every final model state tensor bit-for-bit to uninterrupted CPU execution; PASS. Event histories matched exactly, earliest best remained0, all52 committed log entries retained constant rates, and tail count matched actual valid cells. Temporary fixture artifacts: `/tmp/constant-adamw-independent-qa-w66le_z8`. This closes the exact52-event/pending13 integration gap without repeating the75test suite or loading Phi-4. It provides no predictive-performance evidence.

Additional standard-library assertions verified schedule fixed events/cap, exact budget-file equality to authoritative remaining-budgets, and source hashes; parsed bridge AST without execution; PASS. Whitespace validation of this report passed. No GPU, model load, full-weight hash probe, network, package, hardware command or training launch occurred.

## Host bridge and integration requirements

Reviewed actual fixed `approved_training_once.py`, schedule, budget, bridge-checks and exception records. Bridge requires current independent approvals for model/features/data/systems/host guard/full targets, repaired shard1 and this implementation; hashes reviewed source/evidence and checks executable bytes match SYSTEMS. It records runtime identity through router admission/invocation, then launches canonical `scripts/gpu_job.py --nonblocking` from SYSTEMS using the reviewed local runner and source-pinned unchanged oracle. Shared launcher lock, current official checkpoint verification and11100MiB total-minus-actual-free telemetry/allocator guards remain in the runner.

CLI caps are5960s train/dev and8060s overall. Original schedule6300/8400 values remain the experiment contract; explicit CLI debited limits govern this execution. Authoritative budget arithmetic remains6300−278−62=5960 and8400−278−62=8060. Host wait8050s plus8s cleanup leaves2s within8060; inner process limit reserves10s. Extra initialization evaluation consumes the same budget. Fresh output mkdir with `exist_ok=False` unless explicit resume, exclusive host log creation and no retry loop prevent silent overwrite/automatic rerun. No `--resume` is supplied by this bridge. This is a newly authorized configuration, not erasure of failed attempts.

Final `code-receipt.json` is intentionally absent pending PASS/current formal approval; bridge blocks without it. The overseer must generate it binding these exact source/config/budget/spec hashes, final QA report/current formal approval and retained repaired-checkpoint evidence, then verify SYSTEMS/MAIN byte equality. That final receipt is not claimed reviewed before it exists. Approval of host execution remains separate. Future experiment artifacts need distinct results QA, including selected0 replay, completeness/budget/telemetry and untouched final-holdout constraints.

No blocking code finding remains for this revision. GPU throughput/fit completion remains unmeasured; CPU test equality does not prove CUDA parity or system reliability. No rate adjustment, budget reset or automatic retry is allowed. Overseer owns STATUS/integration.

## Exact reviewed hashes

| Source / integration artifact | SHA256 |
| --- | --- |
| `crypto_predictor/highres_memory.py` | `43a4387767ee8ee638daf825f19bb82b8f6944afeb5767a8a12a3c3891cae728` |
| `crypto_predictor/highres_full.py` | `1504a71968973bcb538bb168f5f57439177d612d36cf5b2e6e396b101a6f5002` |
| `tests/test_highres_constant_adamw.py` | `6b91bdd52413ebbba19c3d127a69e9a1559611ef1ae269b92769cdad84668327` |
| `tests/qa_ltc_full_predictions.py` | `081238dc0d941fa83c0d5ad3ea30ec62a4c78a8852833cd6675fda2d531fa3b2` |
| `docs/experiments/LTC_CONSTANT_ADAMW.md` | `737ee7d0d877dab7a53bcddbb3019377266c5ab9d11745fa2847ea68e9d769dc` |
| `runs/ltc-highres/constant-adamw/approved_training_once.py` | `b055d4ff14a6e31e2efddb4fa8d89b078f9eac8a72df2ef174a914cde6378337` |
| `runs/ltc-highres/constant-adamw/schedule.json` | `0e27b354efcb96c22a30d2e37b75547418f3a515a32210ec26fe0f2bc7639626` |
| `runs/ltc-highres/constant-adamw/budget.json` | `71ac893d69ab0b43f48959fe1f6f916c44b19c189f27d1c24be9f94408042168` |
| `runs/ltc-highres/constant-adamw/bridge-checks.json` | `45f1e54a4fcbaf06260896bfe9e8d82d3f4118676ad72d9bac185b2399b2b6ed` |
| `runs/ltc-highres/constant-adamw/review-exception.json` | `08db1d7c48f28256aff2c9b85cf34bf2b6892d1d8dfca9921a3820a5efcde0a6` |
| `runs/ltc-highres/constant-adamw/implementation.json` | `948ef3596a1c950b8fad45dbc9cbce647e53f5233746cddb32b6254495dead98` |
| `runs/ltc-highres/constant-adamw/highres_memory.py.patch` | `4e8f7d3ba760aef04e82c711714731d1add0a073c03780d6fc5cb5107935aaf8` |
| `runs/ltc-highres/constant-adamw/highres_full.py.patch` | `c2e402d5f0ecc9898d37ea587ae2875ea56ba7cf5d69a8c2fef499333fe09ec5` |
| `runs/ltc-highres/constant-adamw/tests.log` | `9424d892bf7c7c8cc23a2a47f36fe022c99cd4d68780a05db7d103fb0c09d640` |
| `MAIN/runs/ltc-highres/constant-adamw/code-qa.task.json` | `4443ea29706d2e250b667e7591ac7679ea9e050b3f5812f4a1220a8c3cecc5de` |
| `MAIN/runs/ltc-highres/ltc-highres-constant-adamw-code-qa.route.json` | `ba99e12542c11e437ffa85266e4070f128952985109c9e48e286f960fabd6a39` |

Review completed UTC: 2026-10-15T15:37:03.534829+00:00.
