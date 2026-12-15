# QA: pair update R1 (measured input columns and CPU replay of the cap mechanics)

Task `pair-update-r1-v1-qa` (qa role, `review_of pair-update-r1-v1`). Independent reviewer, distinct from
the producer. Routed opus/high.

Scope of the review:
- CPU only. No GPU, no network, no `.env` or other secrets, no Phi-4 weights or checkpoints.
- FIT rows only (< 2024-07-01). No dev, calibration, validation or holdout value was parsed.
- Producer files were read-only. Every rerun wrote outside the producer worktree, under the session
  scratchpad `/tmp/claude-1000/-home-linde-Desktop-crypto-predictor/7fb51195-ef91-41d0-9f45-25f60874ebc5/scratchpad/qa_r1/`.
- This file is the only file written in a worktree.

## Revision recheck (report sha256 `3afc48f51a4430d225cc95d5d8a6b9ac72e8d9b1c59d691ca0c6db320c823169`)

**Revision verdict: PASS.** This supersedes the original verdict below.

This recheck was text-only, read-only and in the same scope as the original review.

**Hashes after the revision:**
- The report changed from `e1d52c15…fdfbfc5` to `3afc48f5…823169`.
- `docs/PAIR_UPDATE_R1_COLUMNS.json` is unchanged: `9a247033…513ea`.
- `scratch/r1_measure_columns.py` is unchanged: `1491569f…2edfe`.
- `scratch/r1_replay.py` is unchanged: `614341b6…5de2f26`.
- The replay content hash `da6291c2…68dc` is still cited.

Because the scripts and data are unchanged, every reproduced number in sections 1–4 below still stands.

I compared the revised report line by line with the version I first reviewed (`e1d52c15…`):

| item | resolved | where (revised report) |
|---|---|---|
| R1 deviations from the rev 3 design | yes. It lists the fixture instead of real shapes, C-init not attempted ("no result is init-bound"), P1 as the absolute-only case of max(τ_rel·‖θ‖, δ_abs), and the [H] 0.967 calibration target | §4 "Deviations from the rev 3 R1 design" |
| R2 K4 against rev 3's wording | yes. It covers the Adam displacement with decay excluded, intended 1e-6 and realized 1e-4 (looser than rev 3), and failures at 1e-6: B in all four configurations, A in both no-warm-up ones (1.7e-5 and 2.2e-5; I had measured 1.75e-5 and 2.17e-5), with A passing only at N_w = 4 (2.2e-7). The rounding-aware check is labelled post hoc | §4 T4/K4 |
| R3 C3 wording | yes. "closed for that scope only", the residual is listed as promotion-blocking but not blocking diagnostics, and STATUS must not say fully closed | §3 C3 block |
| M1 pre-registration self-attested | yes | §4 Policy |
| M2 K5 vacuous at N_w = 4 | yes | §4 T5, §6 item 6 |
| M3 K6 verdict per policy | yes. P1 passes by letter and fails by intent; P2 passes | §4 T6 |
| M4 "≪ 1" marked [H] with its assumption | yes | §3 C5 bullets |
| M5 K7 wording | yes. It says the elementwise clamp at γ = 1 does not tighten the bound, and K7 needs warm-up, γ < 1 or a row-wise cap | §6 item 6 |
| M6 8.95 %; rev 3 header already said "share of encoder" | yes | §2, §3, §6 |
| M7 next experiment | yes. It defines the zero-gradient column as all 5,120 rows zero, judges on the run's own U′/E′, counts per tensor outside `input_projection`, treats a match with 44,461,063 as a non-blocking determinism observation, and states the dependence on host reliability | §5 |
| conversion constant | corrected from 0.89549 to **0.89548**. 90,112,000 / 100,629,504 = 0.8954829, so the earlier value was a rounding slip. I did not flag it in the original review; it is fixed now | §2 |

**Nothing else changed in substance.**
- Every number in §1, §2, the K1 table and the T1–T9 results is identical.
- The open list in §5 is unchanged.
- The C3 residual list gained "no bitwise comparison with the run's own inputs", which was already an open
  item.

**No new unsupported claims.**
- §6 item 6 (K6) now says "an elementwise cap does" bound an embedded rare column. That is supported by T6:
  P2 holds it to 1.00·lr, as a synthetic mechanics result.
- The added K4 excess figures match my rerun.

There are no remaining required or minor conditions. Two standing limits are not conditions:
- the C3 residual stays open and blocks promotion;
- host reliability (diagnostic QA C1) is unresolved.

---

*Original review below (superseded verdict; text kept as written).*

**Original verdict (superseded): PASS_WITH_CONDITIONS.** The measurements, the arithmetic and the replay results reproduce exactly,
and an independent code path confirms them. Before the report is cited, three required conditions need text
corrections: R1 states the deviations from the rev 3 design, R2 restates the K4 tolerance against rev 3, and
R3 narrows the C3 wording. None of them changes a number.

## 0. Producer file integrity

| file | sha256 before review | sha256 after review |
|---|---|---|
| `docs/PAIR_UPDATE_R1_REPORT.md` | `e1d52c15761c9044a2c7a74c4396dc70c21e50d2f3fdbbd16dc7801e1fdfbfc5` | same (see section 8) |
| `docs/PAIR_UPDATE_R1_COLUMNS.json` | `9a247033b78a1f20b71f10b1aa05a1dadfa4a058828d88deb954e742843513ea` | same |
| `scratch/r1_measure_columns.py` | `1491569fc4d62c6f7a7d15a2ed01c2350e7012da80794dad84319a97bf52edfe` | same |
| `scratch/r1_replay.py` | `614341b6c8cb8cc2dd34a941eca84b81f778f316a1034f5c7a155529b5de2f26` | same |

All four matched the brief. The diagnostic manifest `runs/pair-diagnostic-v2/actual-diagnostic/manifest.json`
is `cba475cb…0e4b`, which is the hash the columns JSON records.

## 1. Fit-batch identity, bindings and FIT-only access (check 1)

**Producer rerun.** I copied both scripts unchanged into the scratchpad, with the same sha256, and ran
`CUDA_VISIBLE_DEVICES= .venv/bin/python -I scratch/r1_measure_columns.py`. It took 2.7 s with a peak RSS of
0.65 GB. The output JSON is **byte-identical** to the producer's (`9a247033…3ea`). That covers:
- plan digest `b99a86fa…0521` equal to the manifest `plan_sha256`;
- data binding equal to the manifest `bindings.data`;
- 10 bound `crypto_predictor` modules verified, with only `__init__.py` unbound and its hash recorded;
- origins `086a54ea…` and `800a2d69…`;
- valid cells 1,532 (256/256/254 per asset) and 1,526 (256/255/252), equal to the trainer records;
- input sha256 values `d0476bb9…879b` and `900d07e8…65f6`.

**Independent path** (`qa_independent.py`, sha256 `1ca4da57…dea4f`). It uses the approved evidence-mode
opener only. Everything else is my own code:
- FIT eligibility recomputed from store timestamps and validity at FIT rows: 48,173 eligible origins.
- Own `PCG64(SeedSequence([7, 0]))` permutation.
- Own memmap row gather, masking and `[values, flags]` bucket-major flattening.
- Classification by per-column min/max instead of nonzero and distinct counts.

Results:
- Both origin hashes match the manifest.
- Both valid-cell counts and their per-asset/horizon splits match the trainer records.
- Both input sha256 values match the producer exactly.
- The latest origin used is 1719741600 (2024-06-30 10:00 UTC), inside FIT.

**Preprocessing, masks and normalization.** I read the bound code:
- `SynchronizedSets.batch` applies `flatten_inputs`, zeroes unavailable assets and does no per-batch
  normalization.
- `to_model_inputs` and `arm_inputs('joint')` follow.
- `AssetSetPhi4Model.forward` applies `torch.where(input_available, …)` and then `HistoryEncoder`, which has
  no input normalization before `input_projection`.

The trainer (`pair_trainer.py`) builds each micro-step through the same `sets.batch('fit', [origin])` and
`P.arm_inputs` path. The producer's 64-origin chunking cannot change values, because the batch has no
cross-origin statistic. The store values are the stored standardized features, with no refit.

**FIT-only access.** The fit-only `SynchronizedSets` builds only `_index_split('fit')`. Its scale check reads
targets and validity at FIT rows only. `preprocessing_record` reads metadata only. This is stricter than the
run's own `__init__`, which validated every split.

**Honesty.** Report §1 states that this is a reproduction from the same bound code and stores, and **not** a
bitwise comparison with the tensors the GPU child consumed. That is correct: the manifest has no input hash.
My independent path strengthens the reproduction but does not change that status. Note (no action needed):
the zero pattern does not depend on the dtype cast on the GPU side, because exact zeros stay zero and the
smallest nonzero constant, 2.48e-9, is far above the fp32/bf16 underflow limit.

**Check 1: PASS.**

## 2. Column classification (check 2)

Every count is confirmed by both the producer rerun and the independent min/max path:

| quantity | report | QA |
|---|---|---|
| Z₁ (all-zero, b1) / Z₂ (b2) | 8,678 / 8,860 | 8,678 / 8,860 |
| intersection / union | 8,282 / 9,256 | 8,282 / 9,256 |
| structural zeros (1,760 ch 7/8 flags + 592 ch 8 width values in E/D/C/B), zero in both batches | 2,352 | 2,352, all zero in both |
| constant nonzero, b1 = b2 | 288, only the block-A width columns, value 2.4835269e-9 | 288, single location (value, ch 8, A), same value |
| varying b1 / b2 | 8,634 / 8,452 | 8,634 / 8,452 |
| maskable flags with ≥ 1 missing value, b1 / b2 / union | 714 / 532 / 1,110 | 714 / 532 / 1,110 |
| batch-specific zero flags, b1 / b2 / both | 6,326 / 6,508 / 5,930 | same |
| zero value columns outside the structural set | none | 0 in both batches |

Cross-checks:
- 714 = 6·91 + 2·84 (channels 0–5 share a pattern, as do channels 6 and 9), and 532 = 6·69 + 2·59.
- Every value column outside channel 8 is nonzero in at least 509 of 512 presentations.
- The minimum distinct count is 2.
- Unmasked exact-zero values occur only in `width_hours`: 303,104 = 592 × 512.

**Check 2: PASS.**

## 3. Population arithmetic, denominators, K1 and C3 (check 3)

I recomputed everything in double precision:
- 17,600 × 5,120 = 90,112,000 projection weights, which is 0.895483 of the encoder (100,629,504; the
  `elements` value in the manifest).
- 2,352 columns = 13.3636 % of columns = 12,042,240 weights = 11.9669 % of the encoder.
- 9,392 columns = 53.36 % of columns = 47.786 % of the encoder.
- 2,640 columns = 15.00 % of columns = 13.432 % of the encoder.
- 6,326 / 6,508 / 5,930 columns = 32.19 / 33.11 / 30.17 % of the encoder.
- All rows of the report §2 table are correct.
- The recorded unmoved counts are integers, `elements − moved_elements`; recovering them from
  `moved_fraction` is exact at this size. They are 44,461,063 (44.18 %) and 42,429,906 (42.16 %).
- 5,120·Z₁ = 44,431,360 and 5,120·Z₁₂ = 42,403,840. Both hard bounds hold.
- E₁ = 29,703 (5.80 columns' worth) and E₁₂ = 26,066 (5.09). Both are ≤ 1,474,560 = 288 × 5,120, which is
  the allowance rev 3 §1.6 named in advance in a QA-passed document, so it is not post hoc.
- The structural split agrees with the counts.
- **K1 "consistent" is the correct application of the approved rule.**
- Coverage is 99.933 % / 99.939 % of the unmoved set. The residual is 0.0668 % of the unmoved set and
  0.0295 % of the encoder, and 2.01 % of the 1,474,560 block-A weights.
- 6 × 5,120 = 30,720 > 29,703, so up to 5 whole nonzero-input columns cannot be excluded. The report states
  this.

**Semantics** (from the code): `_delta_stats` counts `(new − old) != 0` exactly in fp32 on the CPU master, with
no threshold. The optimizer is CPU `torch.optim.AdamW(foreach=False)` with wd 1e-4.

**The decay rounding claims hold:**
- fp32(1 − 3e-8) = 1 − 2⁻²⁴, so every nonzero weight moves by 1 ulp at A.
- fp32(1 − 3e-9) = 1.0, so B decay is a no-op.
- T2 confirms both on CPU torch 2.6. The run used 2.7.1, but the manifest's own Q_A/K_A moved-0 at B is
  consistent with them.
- Rate A sits barely above the rounding boundary: 2.98e-4 already rounds to 1.0. This is worth knowing for
  any rate change.

**The 9.67 ratio argument.**
- At B, an element of a near-constant column stays put iff |step_B| < ½ ulp, that is |step_A| < 5 ulp: a
  window of 10 ulp.
- At A, decay first moves it by exactly 1 ulp, and the Adam step restores it only for step ∈ (0.5, 1.5) ulp
  in the opposite direction: a window of 1 ulp.
- For a locally flat step density the ratio is ≈ 10.
- The measured 29,703 / 3,071 = 9.672.
- U_A1 ≤ E₁ is a genuine necessary condition. Update 1 has identical init, batch and post-clip gradient norm
  (0.99716824…) in both branches, and every A-unmoved element is also B-unmoved.
- The report labels this correctly as consistency evidence, not attribution. The u2 ratio is correctly not
  predicted.

**C3 status (diagnostic QA C3: "explain the roughly 44 %").**
- The 44 % explanation is closed. The unmoved population is now explained to 99.93 % (B u1) and 99.94 %
  (B u2) by **measured** identically zero input columns. Their gradients are exactly zero by algebra: a
  correct gradient, not a missing one.
- A **narrowed residual stays open**:
  - 29,703 / 26,066 B elements and 3,071 / 3,726 A elements, not attributed per element;
  - exact-zero gradient counts, never measured;
  - up to 5 whole columns of possible breakage, which the counts cannot exclude.
- Because "missing gradients block promotion", that residual must remain a named open item before any
  promotion. It does not block reviewed diagnostic work.
- Report §3 says "proposed closed" and lists these items as "not closed". The substance is right, but the
  heading invites the reading that C3 is fully closed (condition R3).

**Check 3: PASS** (numbers). C3 is closed for the 44 % explanation only.

## 4. R1 replay code and results (check 4)

**Rerun.** `r1_replay.py --tmp <scratch>` took 9.4 s with a peak RSS of 0.60 GB. Its output content hash,
taken over `json.dumps(sort_keys=True)` with `seconds` removed, is `da6291c2…68dc`. That equals the producer's
`r1_replay_out_1.json`, and the full output is identical apart from `seconds`. The producer's earlier
`r1_replay_out.json` differs only in `columns_json_sha256` (`892018a4…`, an earlier columns JSON) and
`seconds`. Its `preregistered` block and every result are the same.

**Pre-registration.**
- The constants N_w = 4, ρ = 0.5, γ = 1, τ = 2e-4, κ = 0.1, the seeds and the tolerances are module-level
  constants and appear unchanged in every output.
- `GRAD_RMS` comes from manifest norms, and the 0.967 target comes from rev 3.
- No value was tuned: Q_B/K_B rms/lr are 0.62/0.73 against 0.507/0.623 recorded, and the mismatch was left
  as it is.
- That the constants were fixed *before the first run* is self-attested by the script header. No hash was
  recorded before the first run, and the first-run outputs are not preserved (minor condition M1).
- The four post-run changes are disclosed. Change 1, the T1 metric, also adds a 1e-6·|step| slack.

**Mechanics verified from code and output:**
- **AdamW and fp32 decay (T1, T2):**
  - closed-form error 3.5e-7 / 3.0e-7;
  - realized deviation 0.99 ulp;
  - zero-gradient tensors and zero-column weights move at A (218,624 / 218,624) and not at B;
  - zero-init/zero-grad tensors stay 0;
  - Q_B/K_B move at both rates.
- **Warm-up (T3):**
  - factors are exactly 0.25 / 0.5 / 0.75 / 1;
  - the wrapper is bitwise equal to torch AdamW with the per-step group lr at all 10 steps;
  - decay uses lr_k.
- **Cap-inactive equivalence (T8):** bitwise, parameters and state, at A and B.
- **Per-tensor cap (T4):**
  - s = min(1, cap/‖u‖), with s = 1 when ‖u‖ = 0;
  - cap = ρ·lr_base·√n, absolute, with no parameter norm;
  - decay is uncapped;
  - the intended norm is ≤ cap(1 + 1e-6) everywhere;
  - never-capped tensors are bitwise equal to plain AdamW;
  - **moments are bitwise equal to plain AdamW at every step**, which is the stated no-feedback semantics.
- **Realized tolerance (T4):** the pre-registered realized tolerance cap(1 + 1e-4) **fails at B**, with
  maxima of 1.00013 for P1/P2 and 1.0011 for the no-warm-up configurations. The cause is genuine fp32
  resolution: the post-hoc rounding-aware check passes, with worst ratio 0.70. Both facts are reported as
  such.
- **Paired comparisons:** identical init, gradient list and fresh state come from the same `params` and
  `grads` objects in every pairing.
- **Activations:** 12/230 (P1, N_w = 4), 64/230 and 71/230 (post-hoc no-warm-up), as reported. The no-warm-up
  step-1 scales are 0.50 on dense tensors, 0.72 on `input_projection`, and 0.808 / 0.684 on Q_B / K_B, as
  reported.
- **K5 (T5):** the real-shape negative control factor is 2e-4·103.30/2.182 = 0.0095. The fixture value is
  0.12.
- **K6 (T6):**
  - the reference matches the closed form (0.744, 0.484, 0.976, 2.514);
  - P1 bounds the isolated rare tensor at 0.50·lr;
  - P1 leaves the embedded column at 2.51·lr while the tensor stays within its L2 cap;
  - P2 bounds it at 1.00·lr.
- **K7 (T7):**
  - 32σ / 53σ;
  - N_w ≥ 323 / 533;
  - the P1 L2 bound is 6,079σ / 7,390σ;
  - FAIL at N_w = 4, disclosed.
- **T7b:** zero norms give s = 1, finite.
- **Resume (T9, T9b):**
  - checkpoint at step 3, inside warm-up, holding k, the config and its sha, per-tensor step and moments,
    and the cap log;
  - loaded with `weights_only=True`;
  - steps 4–10 bitwise equal, logs equal, 18 activations after the resume;
  - a mismatched ρ is refused.
- **C5 synthetic (T2b):** ratios 9.63 / 9.85 at the assumed g_bias sd of 1e-4 / 3e-4.

**Disclosed failures.** The K4 realized-tolerance failure at B and the K7 failure at N_w = 4 are reported
plainly. The no-warm-up runs are labelled post hoc in the code and in the report.

**Gaps against the rev 3 design.** Rev 3 is the QA-passed spec. The report does not state these deviations
explicitly (conditions R1 and R2):
1. Rev 3 specifies C-opt "at the **real encoder shapes** (100.6M params)" and a C-init reproduction. The
   replay ran K2–K6 on a 494,278-element fixture. Real shapes enter only in T2b, which uses a [5,120 × 288]
   block, and in the T5/T7 arithmetic. C-init "not attempted" appears in §5, but the shape reduction is never
   presented as a deviation.
2. Rev 3 K4 reads "‖Δθ_t‖ ≤ cap_t·(1 + 1e-6)". The producer made two interpretation choices:
   - it caps and tests the **Adam displacement** with decay excluded;
   - it split the tolerance into intended (1e-6) and realized (1e-4).

   Under rev 3's letter (realized, 1e-6), the realized check fails at B in all four configurations and at A
   in both no-warm-up configurations (1.7e-5 and 2.2e-5). It passes at A for P1/P2 with N_w = 4 (2.2e-7).
3. Rev 3's cap form is max(τ_rel·‖θ_t‖, δ_abs,t). P1 is its absolute-only instance (τ_rel = 0,
   δ_abs = 0.5·lr·√n). That is a legitimate simplification, but it should be named as one.
4. K5 under the pre-registered N_w = 4 is **vacuous**, not just near-tautological: every step-1 scale is 1.0
   because the cap is inactive. The informative evidence is the post-hoc no-warm-up run, with a minimum
   scale of 0.50 (M2).
5. K6 has no explicit per-policy verdict (M3). By rev 3's letter, "‖Δ‖ ≤ its cap", P1 passes because the
   embedded tensor stays within its L2 cap. By intent, P1 does not bound the rare element (2.51·lr), and this
   contradicts rev 3 §1.5 ("a delta cap does"). Report §6 item 6 handles this correctly in substance.

**Check 4: PASS with conditions R1 and R2.** The code is correct for what it claims, and no tuning was found.

## 5. Claims, the next experiment and host reliability (check 5)

**Claims.**
- No forecasting, prediction-spread or policy-stability claim is made. "Mechanics only" is stated for the
  replay, and synthetic results are labelled [S].
- The statement that ordinary columns would need |G| ≲ 1e-14 is [D]. Its rider, "expected count ≪ 1 over
  56M elements", rests on an assumed smooth gradient density near zero, since gradients are unrecorded. It
  should be [H] or carry that assumption (M4).
- Proposed rev 3 fix 6 ("an elementwise or row-wise functional cap is needed" for K7) overstates the role of
  the elementwise clamp. At γ = 1 it adds nothing to the first-step Δpre bound (the T7 note itself says so).
  K7 needs a small lr_eff (warm-up), γ < 1, or a row-wise functional cap (M5).
- The criticism that rev 3 printed 11.97 % "in a column table" is overstated. The rev 3 §1.4 table header
  already reads "share of encoder". Adding a "% columns" column is still useful (M6).
- §3 lists "8.96 % … correct", but 9,011,200 / 100,629,504 = 8.9548 %, which rounds to 8.95 %, as the
  report's own table shows (M6).

**Next experiment** (B u1 instrumentation re-run). It is the right size:
- one update at the B rate on the recorded batch;
- instrumentation only after `finalize_gradients()`;
- no full gradient capture (R2 stays separate);
- no A branch, pilot or checkpoint;
- GPU only via the systems role, `scripts/gpu_job.py` and `.gpu.lock`;
- its own code review first;
- explicitly "not launched, not authorized";
- the budget matches the manifest timings (forward/backward ≈ 90 s).

It needs these refinements (M7):
- The prediction "U = 44,461,063 reproduced" assumes a deterministic GPU forward/backward. Judge C5 and
  column attribution on the instrumented run's **own** U and E, and treat exact reproduction of the recorded
  U as a separate, non-blocking determinism observation.
- Define a "zero-gradient column" as all 5,120 rows having `grad == 0`.
- Count the B-unmoved elements outside `input_projection` (other encoder tensors) per tensor, as part of E.

**Host reliability.**
- The report keeps diagnostic QA C1 open and leaves the user's decision on offline memory testing unchanged.
  That is correct.
- The proposed GPU re-run goes through the same weight-load path, so its results would also be conditional
  on host reliability. One sentence saying so would make this explicit (M7).

**Check 5: PASS with minor conditions.**

## 6. Conditions

**Required** (text only; these must be done before the report or its numbers are cited in STATUS or in a
rev 4 of the analysis):
- **R1:** add a short "deviations from the rev 3 R1 design" list:
  - the reduced fixture instead of C-opt at the real encoder shapes;
  - C-init not attempted;
  - P1 as the absolute-only instance of max(τ_rel·‖θ‖, δ_abs);
  - calibration to the 0.967 [H] target.
- **R2:** restate K4 against rev 3's letter:
  - the cap and test cover the Adam displacement, not total Δθ;
  - the realized tolerance was pre-registered at 1e-4, looser than rev 3's 1e-6;
  - under 1e-6, the realized check also fails at A in the no-warm-up configurations, and passes at A only for
    N_w = 4.

  Keep the rounding-aware check labelled post hoc.
- **R3:** reword the §3 C3 heading and verdict: "C3: the ~44 % is explained (closed for that scope). Residual
  open and promotion-blocking: the 29,703 / 26,066 / 3,071 / 3,726 unattributed elements, the unmeasured
  exact-zero gradient counts and the ≤ 5-column breakage bound." Do not describe C3 as fully closed in STATUS.

**Minor:**
- **M1:** note that pre-registration is self-attested (no hash was recorded before the first run, and the
  first-run outputs were not kept).
- **M2:** state that K5 is vacuous at N_w = 4, with all step-1 scales 1.0.
- **M3:** give K6 per-policy verdicts: P1 passes by letter and fails by intent for embedded columns; P2
  passes.
- **M4:** mark "expected count ≪ 1" as [H], or state the gradient-density assumption.
- **M5:** correct the wording of fix 6 for K7 (the elementwise clamp at γ = 1 does not tighten the bound).
- **M6:** 8.95 %, not 8.96 %. Rev 3's table header already said "share of encoder".
- **M7:** for the next experiment, use self-referential U/E criteria, define the zero-gradient column, count
  per tensor outside `input_projection`, and state its dependence on host reliability.

## 7. Reproduction (QA)

Scratch directory: `/tmp/claude-1000/-home-linde-Desktop-crypto-predictor/7fb51195-ef91-41d0-9f45-25f60874ebc5/scratchpad/qa_r1/`.

| artifact | sha256 |
|---|---|
| `scratch/r1_measure_columns.py` (unchanged copy) | `1491569fc4d62c6f7a7d15a2ed01c2350e7012da80794dad84319a97bf52edfe` (= producer) |
| `scratch/r1_replay.py` (unchanged copy) | `614341b6c8cb8cc2dd34a941eca84b81f778f316a1034f5c7a155529b5de2f26` |
| regenerated `docs/PAIR_UPDATE_R1_COLUMNS.json` | `9a247033b78a1f20b71f10b1aa05a1dadfa4a058828d88deb954e742843513ea` (byte-identical) |
| replay output `replay_qa.json` | file `788a01e5…dea5`; content without `seconds` `da6291c2…68dc` (= producer) |
| independent check `qa_independent.py` | `1ca4da57337b6ef552e371d46165c83b17b6f57bb031a3b0585f18aac8bdea4f` |

Commands, from the scratch directory, with `CUDA_VISIBLE_DEVICES=` and `/home/linde/Desktop/crypto-predictor/.venv/bin/python -I`:
- `scratch/r1_measure_columns.py`
- `scratch/r1_replay.py --tmp tmp`
- `qa_independent.py`

## 8. Post-review integrity

I recomputed the producer hashes after writing this report. They are unchanged, as listed in section 0, and
the producer worktree status still shows only its own untracked `docs/PAIR_UPDATE_R1_*` and `scratch/`.
