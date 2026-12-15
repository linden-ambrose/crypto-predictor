# QA: pair diagnostic v3 code, revision r4 (narrow review)

Task `pair-diagnostic-v3-code-r4-qa` (review of `pair-diagnostic-v3-code-r4`). The reviewer is the same independent
reviewer as the v3, r2 and r3 reports, which are all unchanged.

**Restrictions.** CPU only (CUDA_VISIBLE_DEVICES empty). No GPU, network, secrets, weights or launch. No edits to
producer files, receipts, manifests or `runs/`.

**Scope.** The diff against my r3-reviewed bytes, plus the QA-receipt contract the launcher enforces.

**Verdict: PASS.** No condition remains open. r3 C1 is closed. r3 N1 is fixed. r3 N2 is done. r3 N3 remains a
non-blocking observation and is unchanged. Two wording observations (O1, O2) need no change.

## Hashes (sha256; identical before and after this review)

| File | r4 | vs r3-reviewed |
|---|---|---|
| crypto_predictor/pair_diagnostic_v3.py | 62b9ecc89c6f360047d0bf8a3547fdcf72db8370b719182cd2ba405ab969425a | changed (`outcome_of_record` only) |
| crypto_predictor/pair_diagnostic_v3_instrument.py | f1d6fb88ce625af7c668a828240c5c0ec660debf90abad670a71c3ca7feb9457 | unchanged |
| scripts/pair_diagnostic_v3.py | bf9ec6159e50d82fc762ecc3c561226acb476428e25c9c4c174f80ab2172f44d | changed (task IDs only) |
| tests/test_pair_diagnostic_v3.py | 20ba682713bc29a3f83061d584c6150f100aa333a5fd6b5306260d99bf7e9332 | changed (IDs, title, 2 tests added) |
| docs/PAIR_DIAGNOSTIC_V3_PLAN.md | 304cf9cc00318c37566e5198bcb7dd25c193e3bfd32a3938c3140ff02441769f | changed (v3.2 header, §10, §14) |

The producer worktree holds only these 5 untracked files. The reused main-checkout `crypto_predictor/`, `scripts/`
and `tests/` are byte-identical to my scratch tree (`diff -rq`).

## Runs (fresh scratch tree outside the worktrees; same read-only evidence copies as before)

**Tests.** `tests/test_pair_diagnostic_v3.py` and `tests/test_pair_diagnostic.py` give **89 passed**, 0 skipped: 87
from r3 plus 2 new.

**CPU dry-run with the double.** It passed. Its digests are:

| Digest | Value |
|---|---|
| Frozen-plan content | `30b9039730308fdf179373be0125576b929e28f9355108463b1a217320c010e8` (equals the claim) |
| Config | `ee1a38c1c19c1f0d55f3ae2b7c3e99839d71d40c61d78e834d6362784041d729` |
| Plan | `6d5bc4967fba82b53f55d0e5b9c1d5798da36da68d169238eb80116dac472687` |
| Criteria | `f4f3c41eb3bf6f38f435dc88bc746b6a96c774865b5b23a465c6c45225b1e0d6` |

- Config, plan and criteria are **equal to r3**, so no criteria, config or plan content changed.
- The frozen-plan content differs from r3 only through the source hashes and the binding set (task IDs). That
  difference is expected.

## Findings

### 1. Task IDs and every dependent check (correct)

`CODE_TASK_ID` is now `pair-diagnostic-v3-code-r4` and `QA_TASK_ID` is `pair-diagnostic-v3-code-r4-qa`. Every use
derives from these two constants. Checked locations:

- `binding_set` (dry-run binding);
- `expected_authorization` (`code_task_id`, `qa_task_id`);
- `verify_qa` (receipt `task_id` and `qa_task_id` must equal them);
- `BYTE_BOUND_APPROVALS[CODE_TASK_ID]`, bound to the worktree and its 4 code files;
- `verify_approvals`: router approval of the code task, a verified QA invocation distinct from the producer, and
  equality with the receipt reviewer;
- `validate_gpu_task`: the dependency must include `CODE_TASK_ID`.

No hard-coded old ID remains in the code. A new test shows that receipts naming any superseded v3 code or QA ID are
refused. It also shows that a GPU task depending only on a superseded code ID is refused.

### 2. `SUPERSEDED_V3_TASK_IDS` in `PRIOR_TASK_IDS` (correct; the overlap is intentional)

- The six superseded v3 IDs are appended to `PRIOR_TASK_IDS`.
- `PRIOR_TASK_IDS` is recorded in the authorization's `superseded` field and in the dry-run `prior_refused` field,
  so it is bound by both.
- None of the superseded v3 IDs is a required approval (test).
- The only intersection of `PRIOR_TASK_IDS` with `BYTE_BOUND_APPROVALS` is the v2 code task
  `pair-diagnostic-v2-direct-weights-code`. This is intentional and correct. That approval still binds the reused,
  unchanged v2 bytes (`pair_diagnostic.py`, the v2 launcher and its tests, and `weights_direct`). Its 32 hashes in
  the v2 receipt still equal the main checkout.

### 3. N1 fixed: `outcome_of_record`

`outcome_of_record` now returns `invalid` for `None` and for any non-dict value. `{}` was already `invalid`. A test
covers `None`, `[]`, `'passed'`, `0` and `{}`. No other logic changed.

### 4. Plan v3.2, §10 and §14 (correct; archives verified)

The two archive copies hash as follows:

| Archive copy | sha256 | Matches |
|---|---|---|
| `docs/archive/PAIR_DIAGNOSTIC_V3_PLAN.v3.2026-10-29.md` | `6428e807166dd083e690413d33fa40acdb998d3500a30f2cecd2f240bdf504d9` | the reviewed v3 plan |
| `docs/archive/PAIR_DIAGNOSTIC_V3_PLAN.r2.2026-10-29.md` | `8a8dd61580f5518a9bf85b087ac8c1ad492679c9298198c393e38f4c3112ff6b` | the reviewed r2 plan |

Both archives are in the main checkout. They are outside `SOURCES`, which is correct.

§14 now:
- gives full hashes for v3, r2 and v3.1 (`9679fed9…`);
- points to the archives;
- records r3 as PASS_WITH_CONDITIONS;
- describes v3.2 accurately ("criteria unchanged; no logic or threshold changed"), which the equal digests confirm.

The recoverability sentence was rewritten ("archived byte-exact … identified by full sha256"). That rewrite closes
r3 C1 and N2.

### 5. Observations (no change needed)

- **O1.** Plan §10 says a receipt or GPU-task dependency "that names one of them is refused".
  - The mechanism is exact equality with or inclusion of the r4 IDs, not a lookup in `PRIOR_TASK_IDS`.
  - A GPU task listing both r4 and an old ID would pass the launcher's own check. It still needs the router's
    approved-dependency check to pass at `prepare`.
  - The overseer should write `gpu.task.json` with `dependencies: ["pair-diagnostic-v3-code-r4"]` only.
- **O2.** `PRIOR_QA_REPORTS` lists only v1/v2 reports. The earlier v3 QA reports (`QA_PAIR_DIAGNOSTIC_V3.md`, `_R2`,
  `_R3`) would not be refused as `report_path`. The receipt must therefore point at **this** r4 report.

## QA-receipt contract (what the launcher enforces)

**Path.** The receipt is `runs/pair-diagnostic-v3/code-qa-receipt.json` in the main checkout. It must be a regular
file, not a symlink, and must lie under `runs/pair-diagnostic-v3`.

**`verify_qa` checks, before the lock and again under it:**

| Field | Requirement |
|---|---|
| `status` | Exactly `"PASS"` |
| `open_conditions` | Exactly `[]` |
| `task_id` | Exactly `"pair-diagnostic-v3-code-r4"` |
| `qa_task_id` | Exactly `"pair-diagnostic-v3-code-r4-qa"` |
| `reviewer_actor` | A string. In `verify_approvals` it must equal the router-recorded invocation `agent_id` of task `pair-diagnostic-v3-code-r4-qa`. That task must have status `verified`, and its agent must differ from the agent of `pair-diagnostic-v3-code-r4`. |
| `source_hashes` | Object keyed by **exactly** the 37 `SOURCES` paths below. It must equal the sha256 of the main-checkout files at check time, so integration must be byte-exact first. |
| `report_path` | Path to this report. It must not be a v1/v2 run dir or a v1/v2 QA report, and must be a regular file. Use an **absolute** path: it is resolved against the process working directory. If the report is copied into the main checkout, point at that copy and re-check its sha. |
| `report_sha256` | sha256 of the file at `report_path` |

**Ordering and other fields.**
- Extra fields are allowed. The v2 receipt also carried `carried_claim_limit`, `closed_conditions` and
  `reviewer_verdict`.
- The receipt file's own sha256 is bound into `gpu-authorization.json` (`qa_receipt_sha256`). Write the receipt
  before the authorization, and never touch it afterwards.

**Schema:**

```json
{
  "status": "PASS",
  "open_conditions": [],
  "task_id": "pair-diagnostic-v3-code-r4",
  "qa_task_id": "pair-diagnostic-v3-code-r4-qa",
  "reviewer_actor": "<router-recorded agent_id of pair-diagnostic-v3-code-r4-qa>",
  "source_hashes": { "<37 entries below>": "<sha256>" },
  "report_path": "/home/linde/Desktop/crypto-predictor/.worktrees/pair-diagnostic-v3-qa4/docs/QA_PAIR_DIAGNOSTIC_V3_R4.md",
  "report_sha256": "<sha256 of that file>",
  "reviewer_verdict": "PASS",
  "closed_conditions": ["r3 C1 (plan archives)", "r3 N1 (outcome_of_record(None))", "r3 N2 (full v3 hash, recoverability wording)"],
  "carried_claim_limit": "mechanics-only CPU review; no forecasting, convergence or policy claim; loaded weights not attested equal to the manifest; host integrity unresolved"
}
```

### The 37 sources and the sha256 they must bind

The values are the r4 producer files plus the current main-checkout files. I recomputed them, and they equal
`pair_trainer.source_hashes` on my scratch tree, in `SOURCES` order. The 32 reused entries equal the v2 receipt.

| # | Path | sha256 |
|---|---|---|
| 1 | `crypto_predictor/pair_diagnostic_v3.py` | `62b9ecc89c6f360047d0bf8a3547fdcf72db8370b719182cd2ba405ab969425a` |
| 2 | `crypto_predictor/pair_diagnostic_v3_instrument.py` | `f1d6fb88ce625af7c668a828240c5c0ec660debf90abad670a71c3ca7feb9457` |
| 3 | `scripts/pair_diagnostic_v3.py` | `bf9ec6159e50d82fc762ecc3c561226acb476428e25c9c4c174f80ab2172f44d` |
| 4 | `tests/test_pair_diagnostic_v3.py` | `20ba682713bc29a3f83061d584c6150f100aa333a5fd6b5306260d99bf7e9332` |
| 5 | `docs/PAIR_DIAGNOSTIC_V3_PLAN.md` | `304cf9cc00318c37566e5198bcb7dd25c193e3bfd32a3938c3140ff02441769f` |
| 6 | `crypto_predictor/pair_diagnostic.py` | `dc0bd237c78be8e9e0c984e446425d3705cfa8e7ce9380e938e80797e21c6936` |
| 7 | `scripts/pair_diagnostic.py` | `a129d1da958d066afafcb29b11e863d8dea8f258647c8c45d275c7f43b440a07` |
| 8 | `tests/test_pair_diagnostic.py` | `529586da09ea80fbb982cc3c5ae1dec7bf7d81f610ce7c9afa249dbf46a7ba4b` |
| 9 | `crypto_predictor/weights_direct.py` | `9ea2ac96f1e137b472dc894e23461c3f20984b8621a0a42b9d39d0209f42e0fa` |
| 10 | `tests/test_weights_direct.py` | `f35a963f06cd032e8b07aa4b7b35d3129d898ac82b838c701ac499f6ba73a25c` |
| 11 | `crypto_predictor/pair_trainer.py` | `36e2d226b0345abac12fd61b132c79fd2182119da8fbf25088dd0359dbdec5f5` |
| 12 | `scripts/pair_trainer.py` | `71a5c82539c3a3fae8b78da19a9f9a1e3aaa5c1c5abca0f3c0aa4befc521fb14` |
| 13 | `tests/test_pair_trainer.py` | `6a8ff8a27df76cb28489fa267ff5714cbbfb18cdecbbef31df6c568dd6955965` |
| 14 | `crypto_predictor/pair_preflight.py` | `ee312e28bf0ef465349035400ec6a7512c3fdef9a6b1848372afd39e7a98136b` |
| 15 | `scripts/pair_preflight.py` | `b7cb759410e97808fc6283a76c48986f0e08509be3f76aa6f8e93724d7a05f22` |
| 16 | `tests/test_pair_preflight.py` | `229b3be643d8787b62a1b84cb3f6280a11a73b4c81d00a71ca5396f23c2b6ac1` |
| 17 | `crypto_predictor/multiasset_sets.py` | `0cb4080b6eaf118a1a159bd1bb69e46e16f284b54c000bd74628166984d4d6d9` |
| 18 | `tests/test_multiasset_sets.py` | `ca83167f345c9649f98696a63a1bc2d89efece98d526ad1611a014a811c3be47` |
| 19 | `crypto_predictor/multiasset_contracts.py` | `2b499c4503cf91b0fcc91d089ddac9040fa62d5110248585ac00a9c917d0798a` |
| 20 | `crypto_predictor/multiasset_store.py` | `1739bc6fd7ebc55dd406262318cbf319bf52f478f82bbf7d6abc725b12d8731f` |
| 21 | `crypto_predictor/highres_contracts.py` | `3491b88ba8897abb65557097410cf21d1f965fdb8685aa3865985d103c785113` |
| 22 | `crypto_predictor/highres_features.py` | `a6f6bde6c279248ba2d29424344f2312d7e9ccdef998b3bfc3f22b5743621993` |
| 23 | `crypto_predictor/asset_set_model.py` | `03749159f0667ba836e0f26fbdd07be294c735acf409fa318b7091075e336c4d` |
| 24 | `crypto_predictor/asset_set_attention.py` | `b3e16ea0b274488931ff6b16c29f827711caabd3966a4abf9c9f1a96e7c2b6a9` |
| 25 | `crypto_predictor/asset_set_checkpointed.py` | `5fd9d443485d57af0cf2510c533ab1017afd5f7e8ffe64c60647033f9dfcd006` |
| 26 | `crypto_predictor/asset_set_optim.py` | `e26b6a45965b28263763dd182b7d9c1ed64b77da39448cf9dbe3987d708e0b82` |
| 27 | `crypto_predictor/asset_set_checkpoint.py` | `58249901b8a3de838229e79cff5237f45df80ec26706cab8b9a16a4190b81530` |
| 28 | `crypto_predictor/highres_model.py` | `900e60d9cc17c839ed59951faa75049c3addde3bae297c7205c31eff25525bed` |
| 29 | `crypto_predictor/mean_variance.py` | `72bebfbe0602fab84ccc1f16dbc94ad6f62bf4629118d56d80a8fb64fd075ba0` |
| 30 | `crypto_predictor/highres_memory.py` | `0bf3877e1a28a3673ba0907ba63d3de44ecca436e72a62edec38b31f5b6243cc` |
| 31 | `crypto_predictor/highres_telemetry.py` | `2d72a4c0a67e65e0f9dcddc3a077009ff8714fa18940de46239e47c4cd9e3d38` |
| 32 | `crypto_predictor/systems.py` | `da5cff23bf2caea46df3b72a535cd371533200fef4eed418ae00c8ab0ae12b5a` |
| 33 | `scripts/gpu_job.py` | `a1b22a29bb2bd03bf28b492bf9adab4016e7abb6cefe367838997f2136f7903b` |
| 34 | `scripts/gpu_probe.py` | `39db0e27477feedbbb8f6d4f938af9b23d1163f00bdadf6bc306c04165d7d550` |
| 35 | `scripts/probe_asset_set.py` | `a1a0a5133f068e1aaf4ec0330cdf150063fa905392e0d1081912ee7bf1a99f67` |
| 36 | `scripts/highres_probe.py` | `792901258e4e5e5fa279b5cd39791576a980db9fe071f5195695d2a7575c113c` |
| 37 | `crypto_predictor/highres_continuation.py` | `dbb23006b17f70705f4bfdb557795797f2379832bde073c7c4e5972553a0ee6d` |

A machine-readable copy of this mapping is at
`/tmp/claude-1000/-home-linde-Desktop-crypto-predictor/7fb51195-ef91-41d0-9f45-25f60874ebc5/scratchpad/qa_v3_r4_out/source_hashes.json`.
Recompute it from the main checkout after integration rather than copying it blindly. The launcher compares it with
the live files.

## Remaining process before launch

1. Router: approve `pair-diagnostic-v3-code-r4` and record the `-r4-qa` invocation as verified, with an agent distinct
   from the producer.
2. Integrate byte-exact into the main checkout, then write the receipt.
3. Run the main-checkout dry-run. With identical sources and evidence, the frozen-plan content should be `30b90397…`,
   config `ee1a38c1…`, plan `6d5bc496…` and criteria `f4f3c41e…`.
4. Prepare `gpu.task.json` (systems, `gpu: true`, dependency `pair-diagnostic-v3-code-r4`), the operator record and
   `gpu-authorization.json` (schema v3). The authorization carries the integrity disclosure, v2 C1/C2 and the BTC/ETH
   re-verification statement.
5. Obtain fresh user authorization and host approval.
6. Renewed review after any further change.

The host-integrity prerequisite stays unresolved and disclosed. The R1 residual stays open and is not a blocker.

This review exercised no GPU or real-model numerics and is not launch authorization.
