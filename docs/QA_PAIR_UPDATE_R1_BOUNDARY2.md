# QA (final boundary): pair update R1

Task `pair-update-r1-v1-qa2` (qa role, `review_of pair-update-r1-v1`). Routed opus/high. I am a reviewer
distinct from the producer and from the earlier reviewer (`docs/QA_PAIR_UPDATE_R1.md`).

That earlier review's boundary was invalidated because the report text changed after it. This review takes the
**final bytes** as a new boundary. It is a full check, not a diff: both scripts were rerun, and every number
and claim listed in the brief was rechecked against the rerun outputs, the manifest, the bound code and
rev 3 of `docs/PAIR_UPDATE_ANALYSIS.md`.

Scope and discipline:
- CPU only (`CUDA_VISIBLE_DEVICES=`, `python -I`; both scripts also refuse to run if CUDA is visible).
- No GPU, network, `.env` or other secrets, no Phi-4 weights or checkpoints.
- FIT rows only (< 2024-07-01). No dev, calibration, validation or holdout value was used.
- The producer worktree was read-only. The reruns wrote only under
  `/tmp/claude-1000/-home-linde-Desktop-crypto-predictor/7fb51195-ef91-41d0-9f45-25f60874ebc5/scratchpad/qa2_r1/`.
- This file is the only file I wrote in a worktree.

## Verdict: PASS

The final report's numbers reproduce exactly. Its claims stay within what the evidence supports, and its
limits and failures are disclosed. There are no required conditions.

Three standing limits carry forward. They are not conditions on this report:
1. **The C3 residual stays open and blocks promotion.** C3 is closed only for the ~44 % explanation.
2. **Host reliability is unresolved** (diagnostic QA C1).
3. **The replay validates mechanics only.** It used synthetic gradients on a 494,278-element fixture.

## 0. Integrity of the frozen producer files

| file | brief | before review | after review |
|---|---|---|---|
| `docs/PAIR_UPDATE_R1_REPORT.md` | `3afc48f51a4430d225cc95d5d8a6b9ac72e8d9b1c59d691ca0c6db320c823169` | same | same |
| `docs/PAIR_UPDATE_R1_COLUMNS.json` | `9a247033b78a1f20b71f10b1aa05a1dadfa4a058828d88deb954e742843513ea` | same | same |
| `scratch/r1_measure_columns.py` | `1491569fc4d62c6f7a7d15a2ed01c2350e7012da80794dad84319a97bf52edfe` | same | same |
| `scratch/r1_replay.py` | `614341b6c8cb8cc2dd34a941eca84b81f778f316a1034f5c7a155529b5de2f26` | same | same |

- The producer worktree status shows only its own untracked `docs/PAIR_UPDATE_R1_*` and `scratch/`.
- The diagnostic manifest `runs/pair-diagnostic-v2/actual-diagnostic/manifest.json` hashes to
  `cba475cb188e1efc11c08d1ffc2959c463eb2b1c934e18c38eb31ac5c67d0e4b`, the value the columns JSON records.

## 1. Reruns

Both scripts were copied byte-identically into the scratch directory, so the hashes above apply. They were
run from there, so `WORKTREE` resolved to the scratch copy and nothing was written into the producer tree.

| run | result |
|---|---|
| `r1_measure_columns.py` | Wrote the regenerated `docs/PAIR_UPDATE_R1_COLUMNS.json`, **byte-identical** to the frozen file (`9a247033…513ea`). 2.6 s wall, peak RSS 0.66 GB. |
| `r1_replay.py --tmp <scratch>/tmp`, run twice | Read the regenerated columns JSON (it records `columns_json_sha256` = `9a247033…`). Both output files are identical (file sha256 `788a01e5…dea5`). The content sha256 over `json.dumps(sort_keys=True)` with `seconds` removed is `da6291c2eb324298847decd9ba89fe8ffcf8adb594f19a12f1dd5dd81f0a68dc`, **equal to the brief's full hash**. The temporary resume checkpoint was deleted. |

The replay run took 9.4 s wall (7.7 s internal) with a peak RSS of 0.60 GB, measured by `/usr/bin/time`.
The report says 0.52 GB and about 8 s. This is a resource note, not a result. The difference probably comes
from how RSS was measured. No action is needed.

## 2. Batch identity and FIT-only access

Each item below is checked by the script, which stops on any mismatch, and I read each value from the rerun
output:
- **Plan digest.** The rebuilt digest `b99a86fa3a4ef6fdc44ed81b00dff20c7dd54a1341cbaf66c20bbc803a690521` equals the
  manifest `plan_sha256`.
- **Data binding.** It equals the manifest `bindings.data`.
- **Source modules.** 10 bound `crypto_predictor` modules match the manifest by sha256. Only `__init__.py` is
  unbound, and its hash is recorded.
- **Batch 1.** Origins `086a54ea…d7d5`. Input [512, 17600] float32, all finite. 1,532 valid label cells,
  [256, 256, 254] per horizon for each of BTC and ETH. Input sha256 `d0476bb9…879b`.
- **Batch 2.** Origins `800a2d69…0021`. 1,526 valid label cells, [256, 255, 252] per horizon for each asset.
  Input sha256 `900d07e8…65f6`.
- **Trainer records.** Both valid-cell totals and both per-asset/horizon splits equal the trainer records.
  Both batch hashes equal the A and B branch records in the manifest.

**FIT-only access.** I read the bound `multiasset_sets` code.
- `_index_split('fit')` indexes the hourly times in [1546300800, 1719792000), that is 2019-01-01 to
  2024-07-01 exclusive.
- `batch` rejects any origin outside the split.
- Only the fit index is built.
- The scale check reads targets and validity at FIT rows only.
- Label validity already enforces maturation before the split cutoff. The fit counts drop by about 166
  origins at 168 h (BTC: 48,150 → 47,984), consistent with that.
- No later-split value is used.

**Reproduction status.** The report states that this is a reproduction from the same bound code and stores,
**not** a bitwise comparison with the tensors the GPU consumed (no input hash was recorded). That is correct,
and the gap is carried in the C3 residual.

## 3. Column counts

All counts below come from the rerun JSON, and every one equals the report §2.

| quantity | value | arithmetic check |
|---|---|---|
| Z₁ (all-zero, batch 1) | 8,678 | 2,352 + 6,326 |
| Z₂ (all-zero, batch 2) | 8,860 | 2,352 + 6,508 |
| intersection | 8,282 | 2,352 + 5,930 |
| union | 9,256 | 8,678 + 8,860 − 8,282 |
| structural zeros | 2,352, zero in both batches | 1,760 = 880 × 2 never-set flags, plus 592 = 120 + 184 + 96 + 192 width values in blocks E/D/C/B |
| constant nonzero | 288 in both batches, only the block-A width columns | value 2.4835269e-9 |
| maskable flags with ≥ 1 missing value, b1 / b2 / union | 714 / 532 / 1,110 | 7,040 − 6,326, 7,040 − 6,508, 7,040 − 5,930 |
| varying, b1 / b2 | 8,634 / 8,452 | 7,920 value columns (880 × 9) + 714 / 532 flag columns |

Other §2 claims I checked:
- Every value column outside channel 8 is nonzero in ≥ 509 of 512 presentations, has at least 2 distinct
  values, and none is constant.
- Channel-8 value columns are either nonzero in all 512 presentations (block A) or in none.
- Each flag column is set in at most 3 presentations.
- The flag combinations are 450,388 / 13 / 159 (b1) and 450,447 / 21 / 92 (b2). No other combination occurs.
- Presentations with any flag: 22 (b1) and 27 (b2).
- Flagged buckets lie in block A 140 / 71 times and never in block E.
- Exactly one nonzero column apart from the 288 has max|x| < 1e-2.
- The input-scale figures match: ‖x‖₁ median 3,877 / 3,913 and max 8,877 / 16,180; ‖x‖₂ max 352 / 473;
  max|x| 67.0 / 78.8; σ_pre 0.0825 / 0.0911.

## 4. Population arithmetic, denominators and K1

**Denominators** (recomputed in double precision):
- 17,600 columns.
- 90,112,000 = 17,600 × 5,120 projection weights.
- 100,629,504 encoder elements, the manifest `families.encoder.elements`.
- 106,005,510 trainables in all. This is the sum of the manifest families: encoder, identity 10,240,
  token_norm 10,240, Q_A / Q_B / K_A 1,638,400 each, K_B 409,600, mean and variance 15,363 each.
- The conversion factor is 90,112,000 / 100,629,504 = 0.8954829.

**Shares:**
- Structural zeros: 2,352 columns = 13.36 % of columns = 12,042,240 weights = **11.967 % → 11.97 % of encoder
  parameters**.
- 9,392 columns = 53.36 % of columns = 47.79 % of the encoder.
- 8.95 % (9,011,200), 3.01 %, 35.82 % and 1.47 % of the encoder are correct.
- 2,640 columns = 15.00 % of columns = 13.43 % of the encoder.
- Batch-specific zeros are 32.19 / 33.11 / 30.17 % of the encoder.
- The recorded unmoved shares 44.18 % and 42.16 % are correct.
- The report's statement that rev 3 printed 8.96 % and that its §1.4 header already says "share of encoder"
  matches rev 3 lines 145–152.

**K1** (rev 3 §3, approved rule):

| row | U (recorded unmoved) | 5,120·Z | excess E | E / 5,120 | E ≤ allowance |
|---|---|---|---|---|---|
| B u1 | 44,461,063 | 44,431,360 | **29,703** | 5.80 | yes |
| B u2 | 42,429,906 | 42,403,840 | **26,066** | 5.09 | yes |

- The allowance is 1,474,560 = 288 × 5,120. Rev 3 named it in advance, in §1.6 and the K1 row, so it is not
  post hoc.
- The A unmoved counts (3,071 / 3,726) and the B moved count (56,168,441) come from the manifest.
- Both hard bounds hold, and the split agrees with the structural counts. **"Consistent" is the correct
  application of the rule**, and the report says that consistency is not proof of attribution.
- Coverage of the unmoved set is 99.933 % (u1) and 99.939 % (u2). The u1 remainder is 0.067 % of the unmoved
  set, 0.030 % of the encoder and 2.0 % of the 1,474,560 block-A weights.
- Since 6 × 5,120 = 30,720 > 29,703, up to 5 whole nonzero-input columns cannot be excluded. The report
  states this.

**C5 consistency check:**
- The ratio E₁ / U_A1 = 9.672 is set against a predicted ≈ 10. The prediction follows from a 10-ulp window
  at B against a 1-ulp window at A; fp32(1 − 3e-8) = 1 − 2⁻²⁴.
- The synthetic ratios 9.63 and 9.85 reproduce at the assumed g_bias scales.
- The u2 ratio (7.0) is correctly not predicted.
- "Expected count ≪ 1" is marked [H] with its smooth-density assumption.
- Attribution is explicitly a hypothesis.

## 5. C3 scope

Report §3 heads the C3 block "the ~44 % is explained (closed for that scope only). C3 is not fully closed; a
residual stays open and blocks promotion." This is correct:
- The explanation rests on measured, identically zero input columns. Their gradients are exactly zero by
  algebra, which is a correct gradient path, not a missing one.
- The open residual is listed as promotion-blocking under "missing gradients block promotion", and as not
  blocking reviewed diagnostic work. It covers:
  - the 29,703 / 26,066 / 3,071 / 3,726 unattributed elements;
  - the unmeasured exact-zero gradient counts;
  - the ≤ 5-column breakage bound;
  - the missing bitwise comparison with the run's inputs.
- The report says STATUS must not describe C3 as fully closed.

## 6. Replay: mechanics only

Every replay figure in report §4 equals the rerun output:

- **Fixture.** 23 tensors and 494,278 elements. 1,760 columns from 88 buckets, of which 28 are block-A width
  columns. The tiny zero columns number 854 (b1) and 888 (b2).
- **Synthetic gradient regime.** Moved fraction 0.514; mean-square step/lr 0.938 among moved elements and
  0.967 by calibration; Q_B / K_B rms/lr 0.62 / 0.73, against 0.507 / 0.623 recorded. That mismatch was left
  untuned.
- **T1.** Closed-form relative errors 3.5e-7 and 3.0e-7; realized deviation 0.99 ulp.
- **T2.** At A, 218,624 / 218,624 zero-column weights moved, and Q_A, K_A and the nonzero/zero-grad tensor
  moved fully. At B none of these moved. The zero-init tensor stays at 0, and Q_B / K_B move at both rates.
- **T3.** Factors exactly 0.25 / 0.5 / 0.75 / 1, and bitwise equal to torch at every step.
- **T8.** Bitwise equal to torch AdamW, parameters and state, at A and B.
- **T7b.** PASS.
- **T9 / T9b.** Steps 4–10 bitwise equal, logs equal, 18 activations after the resume, and a mismatched
  configuration refused.
- **T4 (K4).**
  - The intended norm is ≤ cap(1 + 1e-6) everywhere. Never-capped tensors and the moments are bitwise equal to
    plain AdamW.
  - Maximum realized/cap is 1.00013 at B (N_w = 4) and 1.0011 at B (no warm-up), so the pre-registered 1e-4
    tolerance **FAILS at B**.
  - At A the excess is 1.75e-5 / 2.17e-5 (no warm-up) and 2.2e-7 (N_w = 4).
  - The post-hoc rounding-aware check gives a worst ratio of 0.70.
  - Activations: 12 / 230 (P1, N_w = 4), 64 / 230 and 71 / 230 (no warm-up).
  - No-warm-up step-1 scales: 0.50 on dense tensors, 0.72 on `input_projection`, 0.808 / 0.684 on Q_B / K_B.
  - Rev 3's K4 reads ‖Δθ_t‖ ≤ cap_t·(1 + 1e-6). The report restates it against that wording: the cap covers
    the Adam displacement, and the realized tolerance of 1e-4 is looser than rev 3's 1e-6.
- **T5 (K5).** Minimum step-1 scale 1.0 at N_w = 4, so the check is disclosed as vacuous. Negative-control
  factor 0.12 on the fixture and 2e-4 · 103.303 / 2.18197 = 0.0095 at real shape (manifest norms).
- **T6 (K6).**
  - The reference values 0.744 / 0.484 / 0.976 / 2.514 match the closed form.
  - P1 holds the isolated rare tensor to 0.50·lr.
  - In the embedded case at k = 1,000, P1 lets the column step 2.51·lr. The tensor is within its L2 cap
    (applied 0.0149 against cap 0.0192, scale 1.0), so P1 passes by rev 3's letter and fails by intent, as
    the report says.
  - P2 holds the embedded column to 1.00·lr.
- **T7 (K7).** 32.3σ / 53.3σ; N_w ≥ 323 / 533; the P1 L2 bound is 6,079σ / 7,390σ. **FAIL at N_w = 4**, disclosed.

**Disclosures I checked:**
- The deviations from the rev 3 R1 design are listed. They match rev 3 lines 307–309 and 360–364: fixture
  instead of real shapes, C-init not attempted, P1 as the absolute-only case of max(τ_rel‖θ‖, δ_abs), and the
  [H] calibration target.
- The pre-registration is labelled self-attested.
- The four post-run changes are disclosed, and no cap, warm-up, γ, τ or κ constant differs from the script
  header.
- K8, K9 and K10 are listed as not run.

The claims stay at the level of mechanics.

## 7. Claim boundaries, host reliability and the next experiment

- **Claims.**
  - There is no forecasting, prediction-spread, policy-stability or full-model claim. Line 12 and §4 say so
    explicitly.
  - Synthetic results are labelled [S] and hypotheses [H].
  - The K7 fix wording is correct: an elementwise clamp at γ = 1 does not tighten the bound.
- **Host reliability.** It is stated as unresolved (diagnostic QA C1), and the user's decision to skip offline
  memory testing is unchanged. The proposed re-run is stated to be conditional on it.
- **Next experiment.** A B u1 instrumentation re-run.
  - It is marked "not launched, not authorized", and needs its own code review first.
  - GPU only via the systems role, `scripts/gpu_job.py` and `.gpu.lock`.
  - One update, with instrumentation only after `finalize_gradients()`.
  - No full gradient capture (R2 stays separate), no A branch, pilot or checkpoint.
  - Zero-gradient columns are defined as all 5,120 rows exactly zero.
  - Predictions are judged on the run's own U′ and E′. Per-tensor unmoved counts outside `input_projection`
    are counted as part of E′. A match with 44,461,063 is a non-blocking determinism observation.
  - The scope is bounded and discriminating for C5 and column breakage. The report says it does not test H1′
    or the policy.

## 8. Non-blocking observations (not conditions)

1. **Replay resources.** The replay's peak RSS is stated as 0.52 GB; I measured 0.60 GB with `/usr/bin/time`.
   This is informational only.
2. **Integration of the columns JSON.** `docs/PAIR_UPDATE_R1_COLUMNS.json` (856 KB) holds per-column and
   per-presentation aggregates of FIT inputs, not raw features. Whether it is committed under `docs/` or
   kept outside Git as evidence is an overseer decision.
3. **Proposed rev 3 corrections.** The report's §6 corrections to rev 3 are proposals and were not applied.
   Applying them to `docs/PAIR_UPDATE_ANALYSIS.md` would need its own review.

## 9. Reproduction artifacts (QA scratch, outside Git)

All paths are under
`/tmp/claude-1000/-home-linde-Desktop-crypto-predictor/7fb51195-ef91-41d0-9f45-25f60874ebc5/scratchpad/qa2_r1/`.

| artifact | sha256 |
|---|---|
| `scratch/r1_measure_columns.py` (copy) | `1491569fc4d62c6f7a7d15a2ed01c2350e7012da80794dad84319a97bf52edfe` |
| `scratch/r1_replay.py` (copy) | `614341b6c8cb8cc2dd34a941eca84b81f778f316a1034f5c7a155529b5de2f26` |
| regenerated `docs/PAIR_UPDATE_R1_COLUMNS.json` | `9a247033b78a1f20b71f10b1aa05a1dadfa4a058828d88deb954e742843513ea` (byte-identical) |
| `replay_1.json`, `replay_2.json` | file `788a01e51a78f2ed58c5b617bf4554f103f66136365a08be823687dec564dea5` (both); content excluding `seconds` `da6291c2eb324298847decd9ba89fe8ffcf8adb594f19a12f1dd5dd81f0a68dc` |
| `check_cols.py` (QA extraction) | `85196f0622b97f5fcf8a7efa31ca2e9c481bbc3f03a9c90460c215b4f656c9ff` |
| `check_replay.py` (QA extraction) | `5e5cca5002ecdc82df23f6f4c168b346975fd11b58c7a195ffa0ba30b062a579` |

Commands, run from the scratch directory:
- `CUDA_VISIBLE_DEVICES= /home/linde/Desktop/crypto-predictor/.venv/bin/python -I scratch/r1_measure_columns.py`
- `CUDA_VISIBLE_DEVICES= /home/linde/Desktop/crypto-predictor/.venv/bin/python -I scratch/r1_replay.py --tmp <scratch>/tmp`
  (run twice)
