# Pair update R1: measured input columns and CPU replay of the cap mechanics

Task `pair-update-r1-v1` (model role). CPU only. It builds on `docs/PAIR_UPDATE_ANALYSIS.md` rev 3 (QA PASS) and
does not edit that document or its QA report; the corrections it needs are listed in section 6.

Scope:
- FIT split only (< 2024-07-01). No GPU, no Phi-4 weights, no checkpoints, no `.env`, no network.
- No R2 run and no recorded-gradient capture. No trainer, optimizer, launcher, watchdog, run or manifest edit.
- No dev, calibration, validation or holdout value was parsed. The approved evidence-mode store opener still
  hashes small payload files byte-wise for integrity.

Nothing here measures or claims forecasting skill, prediction spread, or stability of any policy.

Labels:
- **[M]** measured: on the reproduced FIT batches, or a manifest value.
- **[D]** derived: arithmetic.
- **[S]** synthetic: fixture or random gradients; mechanics only.
- **[H]** hypothesis.

## 1. Reproduction and bindings (Task 1)

Code path: `scratch/r1_measure_columns.py`.
- It imports the root-repo modules read-only. Every imported `crypto_predictor` module matches its sha256 in
  the v2 manifest bindings; the one exception is the unbound `crypto_predictor/__init__.py`, whose hash is
  recorded.
- `open_stores(verify='evidence')`.
- The real `SynchronizedSets` methods: `_index_split('fit')`, `epoch_order`, `batch`. The index is built for
  `fit` only.
- `pair_diagnostic.build_plan`.
- `pair_preflight.arm_inputs` (joint context), then `torch.where(input_available, features, 0)` as in
  `AssetSetPhi4Model.forward`.
- Nothing was fitted or substituted.

The fit-only index is accepted only because the rebuilt plan reproduces the manifest's frozen plan, which binds
the fit eligibility, the seed-7 epoch-0 permutation, both origin lists and their valid-cell counts.

| binding | result |
|---|---|
| rebuilt plan digest | `b99a86fa…0521` = manifest `plan_sha256` [M] |
| store data / preprocessing / manifest hashes, layout, index | equal to the manifest `bindings.data` [M] |
| fit-only target-scale check (fit rows only) | BTC and ETH pass |
| batch 1 | origins `086a54ea…`: [512, 17600] fp32 (256 origins × 2 assets); 1,532 valid label cells (BTC/ETH 256/256/254); matches the trainer record [M] |
| batch 2 | origins `800a2d69…`: [512, 17600]; 1,526 cells (256/255/252) [M] |
| input sha256 (new keys; the manifest has no input hash) | b1 `d0476bb9…879b`, b2 `900d07e8…65f6` |
| resources | peak RSS 0.66 GB; about 3 s; output byte-identical over two runs |

Reproduction is from the same bound code and stores. It is **not** a bitwise comparison with the tensors the
GPU child consumed, because no such hash was recorded.

## 2. Measured column populations and denominators (Tasks 1 and 2)

Denominators:
- **columns**: 17,600 flattened input columns;
- **projection weights**: 90,112,000 = 17,600 × 5,120 (projection width 5,120; each column owns 5,120 weights);
- **encoder**: 100,629,504 elements in the `encoder` family;
- **all trainables**: 106,005,510.

The conversion is encoder share = column share × 90,112,000 / 100,629,504 = column share × 0.89548. So
2,352 / 17,600 = **13.36 % of columns** = 12,042,240 weights = **11.97 % of the encoder**. Rev 3's 11.97 % was an
encoder-parameter share, and the rev 3 §1.4 table header already says "share of encoder". A separate
"% columns" column would still make the two denominators explicit.

| population [M on both batches unless noted] | columns | % columns | projection weights | % encoder |
|---|---|---|---|---|
| never-set flags, channels 7 and 8 (all zero in b1 and b2) | 1,760 | 10.00 | 9,011,200 | 8.95 |
| width values, channel 8, blocks E/D/C/B (exact 0.0 in both) | 592 | 3.36 | 3,031,040 | 3.01 |
| **structural zero** (code [D], confirmed on data) | **2,352** | 13.36 | 12,042,240 | 11.97 |
| width values, block A: constant nonzero 2.4835269e-9 in all 512 presentations | 288 | 1.64 | 1,474,560 | 1.47 |
| maskable flags (channels 0–6, 9) | 7,040 | 40.00 | 36,044,800 | 35.82 |
| ceiling with no missingness [D] | 9,392 | 53.36 | 48,087,040 | 47.79 |
| **all-zero, batch 1 (Z₁)** | **8,678** | 49.31 | 44,431,360 | 44.15 |
| all-zero, batch 2 | 8,860 | 50.34 | 45,363,200 | 45.08 |
| **all-zero in both (intersection, Z₁₂)** | **8,282** | 47.06 | 42,403,840 | 42.14 |
| all-zero in either (union) | 9,256 | 52.59 | 47,390,720 | 47.09 |
| batch-specific zeros: maskable flags with no missingness, b1 / b2 / both | 6,326 / 6,508 / 5,930 | 35.94 / 36.98 / 33.69 | — | 32.19 / 33.11 / 30.17 |
| maskable flags with ≥ 1 missing value, b1 / b2 / union | 714 / 532 / 1,110 | | | |
| constant nonzero, b1 = b2 = union = intersection | 288 (only the block-A width) | | | |
| varying, b1 / b2 | 8,634 / 8,452 (7,920 value columns + 714 / 532 flag columns) | | | |

The data contain no other zero or constant value column:
- [M] All value columns except channel 8 are nonzero in ≥ 509 of 512 presentations. They are zero only where
  their own missing flag is set.
- No value column outside channel 8 is constant in either batch.
- Apart from the block-A width columns, every nonzero column has max|x| ≥ 1e-4. One column is below 1e-2.

Missingness patterns [M]:
- Flags are exactly 0 or 1, and masked values are exactly 0.
- The channel 0–5 flags are identical within each bucket.
- Per bucket and presentation, the only flag combinations observed are none, {0–5}, and {0–5, 6, 9}:

  | | none | {0–5} | {0–5, 6, 9} |
  |---|---|---|---|
  | b1 | 450,388 | 13 | 159 |
  | b2 | 450,447 | 21 | 92 |

- Presentations with any flag: 22 (b1) and 27 (b2) of 512.
- Each flag column is set in at most 3 presentations.
- Flagged buckets lie mostly in block A (140 / 71) and never in block E.

Input scale (I3/I4, needed for K7) [M]:
- per-presentation ‖x‖₁: median 3,877 / 3,913, max 8,877 / 16,180;
- ‖x‖₂: median 72, max 352 / 473;
- max|x|: 67 / 79;
- σ_pre ≈ 0.001·√(Σⱼ mean xⱼ²) = 0.0825 / 0.0911.

The full per-column arrays (I1 nonzero counts, I2 distinct counts, I3 mean|x| and mean x²), I4 and the I5
hash manifest are in `docs/PAIR_UPDATE_R1_COLUMNS.json` (856 KB).

## 3. Accounting against the recorded counts (Task 2)

What each quantity measures [D from code]:
- **unchanged weights**: the recorded unmoved count, an exact fp32 inequality on the CPU master with no
  threshold;
- **exact-zero gradients**: never counted (**UNMEASURED**);
- **near-zero thresholds**: none exist in the instrumentation;
- **weight-decay rounding**: fp32(1 − 3e-8) = 1 − 2⁻²⁴ moves every nonzero weight at rate A; fp32(1 − 3e-9) = 1.0
  at rate B.

An identically zero column j gives ∂L/∂W_ij = Σ_b δ_bi·0 = 0 exactly for all 5,120 rows. With m = v = 0, Adam
adds 0, so at B these weights are necessarily bit-unchanged.

A constant nonzero column gives G_ij = c·g_bias,i. That is **not** zero. It is tiny (c = 2.48e-9).

**K1 (approved hard-bound rule, pre-registered allowance 1,474,560 only).**

| row | recorded unmoved U [M] | 5,120·Z | excess E = U − 5,120·Z | E / 5,120 | bound | E ≤ allowance |
|---|---|---|---|---|---|---|
| B u1 (Z₁ = 8,678) | 44,461,063 | 44,431,360 | **29,703** | 5.80 | holds | yes |
| B u2 (Z₁₂ = 8,282, intersection) | 42,429,906 | 42,403,840 | **26,066** | 5.09 | holds | yes |

Verdict:
- **K1 is "consistent" under the approved rule.** Both bounds hold, E is within the allowance, and the split
  agrees with the structural counts.
- Consistency is not proof of attribution.
- Measured column zeros account exactly, by algebra, for 99.933 % (B u1) and 99.939 % (B u2) of the unmoved
  elements.

**Unexplained remainder (not attributed per element; per-tensor counts UNMEASURED).**
- B u1: 29,703 elements (0.030 % of the encoder). B u2: 26,066.
- A u1: 3,071 and A u2: 3,726. These cannot be column zeros, because zero-column weights are nonzero and move
  by one ulp of decay at A. [S] T2 confirms 218,624 / 218,624 such fixture weights moved at A.

**Candidate (C5) and a quantitative consistency check:**
- [D] For elements whose step is ulp-scale with a locally smooth density, B leaves an element unmoved when
  |step_A| < 5 ulp (window 10 ulp). A leaves it unmoved when step_A lies in (0.5, 1.5) ulp against the decay
  (window 1). The ratio of unmoved counts should therefore be ≈ 10.
- [M/D] Measured: E₁ / U_A1 = 29,703 / 3,071 = **9.67**. Necessary condition: U_A1 ≤ E₁ holds.
- [S] A real-shape synthetic block [5,120 × 288] with G = c·g_bias gives ratios 9.63 and 9.85 at two
  *assumed* g_bias scales.
- The u2 ratio (7.0) is not predicted, because momentum and the u1 displacement enter.
- [D] Population: steps that small need |G| ≲ 1e-14 for an ordinary column.
- [H] Assuming a smooth gradient density near zero (gradients are unrecorded), the expected count of such
  elements is ≪ 1 over 56M elements. Under that assumption, the 288 block-A width columns are the only
  measured population where ulp-scale steps are plausible. E₁ is 2.0 % of their 1,474,560 weights.
- [H] Attribution of the 29,703 / 26,066 / 3,071 / 3,726 to those columns remains a hypothesis, because g_bias
  is not recorded.
- The aggregate counts cannot exclude up to 5 whole nonzero-input columns being unmoved (E₁ < 6 × 5,120).

**Re-verified figures (denominators as in section 2):**
- 47.79 % (encoder; 53.36 % of columns): correct.
- 3.01 %, 35.82 % and 1.47 % (encoder): correct.
- Rev 3's 8.96 % should read 8.95 % (9,011,200 / 100,629,504 = 8.9548 %), as the section 2 table shows.
- 1,474,560 = 288 × 5,120: correct.
- 288 near-constant columns at 2.4835e-9: correct, measured 2.4835269e-9.
- 1,760 + 592: correct, measured zero in both batches.
- 44.18 % and 42.16 %: correct.
- Corrected values:
  - implied 708–709 → measured 714 maskable flags with missingness (b1);
  - about 1,105 → 1,110 (union);
  - "about 32 %" → 32.19 % of the encoder (6,326 columns, 35.94 % of columns);
  - "13.4 % constant by construction" → 13.43 % of the encoder = 2,640 columns = 15.00 % of columns.

**Diagnostic-QA C3: the ~44 % is explained (closed for that scope only). C3 is not fully closed; a residual
stays open and blocks promotion.**
- The "about 44 % unmoved at B" is explained to within 29,703 elements (0.067 % of the unmoved set). The
  explanation is measured, identically zero input columns:
  - 2,352 structural;
  - 6,326 maskable flags with no missingness in batch 1.
- These give exact zero gradients by algebra. That is not a broken gradient path.
- The remainder is within the pre-registered allowance and is quantified above.
- **Open residual (promotion-blocking under "missing gradients block promotion"; not blocking reviewed
  diagnostic work):**
  - 29,703 / 26,066 unmoved elements at B (u1 / u2) and 3,071 / 3,726 at A, none attributed per element;
  - exact-zero gradient counts, never measured;
  - up to 5 whole nonzero-input columns of possible breakage, which the aggregate counts cannot exclude;
  - no bitwise comparison with the run's own inputs.
- STATUS should not describe C3 as fully closed.

## 4. R1 replay: mechanics only (Task 3)

Fixture: `scratch/r1_replay.py`. CPU, torch 2.6.0+cpu (the run used 2.7.1). 23 tensors, 494,278 elements:
- an encoder of 1,760 columns (88 buckets, every 10th, with block composition kept) → 256 → 64 → 256, with
  LayerNorms;
- identity and token_norm;
- rank-8 LoRA: Q_A/K_A nonzero; Q_B/K_B zero-initialized;
- mean and variance heads;
- two test tensors: zero-init/zero-grad and nonzero/zero-grad.

Gradients [S]:
- Exact zeros on the tiny columns that are zero in the measured pattern (854 for b1, 888 for b2, alternating
  per step).
- G = c·g_bias on the 28 block-A width columns.
- Lognormal elsewhere, calibrated to the per-element rms from the manifest and to a mean-square step/lr of
  0.967 (rev 3 [H]).
- Q_A/K_A get zero gradient at step 1.

Run hygiene:
- Init, gradients and optimizer state are identical across every paired comparison.
- The script is deterministic over two runs.
- Peak RSS 0.52 GB, about 8 s.

**Deviations from the rev 3 R1 design (§3):**
1. Rev 3 specifies C-opt at the real encoder shapes (100.6M parameters). The replay instead ran K2–K6 on the
   494,278-element fixture. Real shapes enter only in T2b (a [5,120 × 288] block) and in the T5/T7
   arithmetic.
2. C-init, a CPU reconstruction of the seed-7 initial trainables bound to `initial_trainables_sha256`, was
   not attempted. The fixture uses its own init with the same rules, so no result is init-bound.
3. Rev 3's cap form is ‖Δθ_t‖ ≤ max(τ_rel·‖θ_t‖, δ_abs,t). P1 is its absolute-only special case: τ_rel = 0,
   δ_abs,t = 0.5·lr_base·√n_t.
4. Gradients outside the zero and near-constant columns are calibrated to the rev 3 **[H]** target
   (mean-square step/lr 0.967, excluding near-constant columns). That target is a hypothesis, not a
   measurement.

Policy (fixed in the script header before the first run; no value tuned). The pre-registration is
self-attested: no hash was recorded before the first run, and the first-run outputs were not kept.
- Warm-up lr_k = lr·min(1, k/N_w), N_w = 4. This is a fixture value; decay uses lr_k.
- **P1**: per-tensor absolute L2 cap on the Adam displacement u_t: cap_t = 0.5·lr_base·√n_t,
  s = min(1, cap/‖u‖), with s = 1 when ‖u‖ = 0. It uses no parameter norm, so no LayerNorm-dominated norm.
- Decoupled decay is applied uncapped.
- **P2**: P1 plus an elementwise clamp at γ·lr_k, γ = 1.
- **Moments:** m, v and step evolve exactly as plain AdamW. The cap changes only the displacement and does not
  feed back into the moments; the tests confirm this bitwise.
- Unconstrained norm, applied norm, realized fp32 norm, scale and clamp count are logged per tensor and step.

| test | result |
|---|---|
| T1 first step | rel. error vs −lr·g/(\|g\|+eps): 3.5e-7 (A) and 3.0e-7 (B), ≤ 1e-6: **PASS**. Realized with decay ≤ 0.99 ulp(max\|w\|), ≤ 1.5: **PASS** |
| T2 / K2 decay | at A: Q_A, K_A, nonzero/zero-grad and the b1 zero-column weights all moved (fraction 1.0); at B none moved; zero-init/zero-grad stays exactly 0 at both rates; zero-init Q_B/K_B with nonzero gradient move at both: **PASS** |
| T3 / K3 warm-up | factor exactly min(1, k/4); bitwise equal to torch AdamW with group lr set per step, every step: **PASS** |
| T8 cap inactive | ρ = γ = ∞, N_w = 1: bitwise equal to torch AdamW (params and state) for 10 steps at A and B: **PASS** |
| T4 / K4 caps | see the rows below |
| T5 / K5 throttling | see the rows below |
| T6 / K6 rare event | see the rows below |
| T7 / K7 bound | see the rows below |
| T7b zero norms | ‖u‖ = 0 gives s = 1 with no NaN or inf; zero-init tensors are handled, because caps are absolute: **PASS** |
| T9 resume | see the rows below |

T4 / K4 caps:
- **Against rev 3's wording.** Rev 3 K4 reads ‖Δθ_t‖ ≤ cap_t·(1 + 1e-6). This replay made two interpretation
  choices:
  - the cap and its test cover the **Adam displacement** u_t with decoupled decay excluded, not the total Δθ_t;
  - the tolerance is split into intended (1e-6) and realized. The realized tolerance was pre-registered at
    1e-4, which is looser than rev 3's 1e-6.
- The intended ‖s·u‖ is ≤ cap(1 + 1e-6) in every configuration, at A and B: **PASS**.
- Never-capped tensors are bitwise equal to plain AdamW.
- Moments are bitwise equal to plain AdamW at every step.
- Pre-registered realized tolerance cap(1 + 1e-4): **FAIL at B**, with a maximum of 1.00013 (P1/P2) and 1.0011
  (no-warm-up runs).
- At rev 3's 1e-6, the realized check fails at B in all four configurations, and at A in both no-warm-up
  configurations (excess 1.7e-5 and 2.2e-5). It passes at A only for P1/P2 with N_w = 4 (excess 2.2e-7).
- The cause is fp32 resolution on LayerNorm weights near 1, where ulp ≈ 1.2e-7 against a step of 3e-5.
- The rounding-aware check ‖realized − intended‖ ≤ ‖½ ulp‖ + 1e-6·‖intended‖ is **post hoc**, added after the
  first run. It passes in every configuration (worst ratio 0.70).
- Activation: with N_w = 4 the cap bound in only 12 of 230 tensor-steps (P1). The disclosed post-hoc
  no-warm-up coverage runs (same ρ and γ) bound in 64 of 230 (P1) and 71 of 230 (P2). There, step-1 scale was
  0.50 on dense tensors, 0.72 on `input_projection` (51 % zero-gradient elements), and 0.81 / 0.68 on Q_B / K_B.

T5 / K5 throttling:
- P1 uses no family aggregation, so each tensor's realized factor is its own setting: **PASS**.
- Under the pre-registered N_w = 4 the check is **vacuous**: every step-1 scale is 1.0, because the cap never
  binds at step 1. The informative evidence is the post-hoc no-warm-up run, where the minimum step-1 scale is
  0.50.
- Negative control (rev-1 family cap τ = 2e-4): the factor is 0.0095 at real shape, which would fail K5 and
  confirms the C7 failure mode. On the fixture it is 0.12, because the fixture is too small to reach 10×.

T6 / K6 rare event:
- The no-policy reference matches the closed form within 1e-3 (0.744, 0.484, 0.976, 2.514·lr): **PASS**.
- P1 bounds an isolated rare tensor: 0.50·lr at k = 100 and 1,000.
- P1 does **not** bound a rare column embedded in a dense tensor: 2.51·lr at k = 1,000.
- P2 bounds it: 1.00·lr.
- Verdict per policy:
  - **P1** passes by rev 3's letter ("‖Δ‖ ≤ its cap"), because the embedded tensor stays within its L2 cap.
    It **fails by intent**: the rare element still steps 2.51·lr, contrary to rev 3 §1.5 ("a delta cap
    does").
  - **P2** passes.

T7 / K7 bound (real shape, measured I3/I4):
- First step |Δpre| ≤ lr_eff·max‖x‖₁. At lr = 3e-4 without warm-up that is 32σ (b1) and 53σ (b2).
- κ = 0.1 would need N_w ≥ 323 (b1) or 533 (b2). This is arithmetic only, not a proposed value.
- The P1 per-tensor L2 bound, cap·‖x‖₂, is about 6,000–7,400σ, so it is useless as a functional bound.
- **K7 FAIL at the fixture N_w = 4**, as expected.

T9 resume:
- Checkpoint after step 3, inside warm-up. It holds the k counter, config + sha256, per-tensor step, exp_avg,
  exp_avg_sq and the cap log.
- Steps 4–10 are bitwise equal to the continuous run, with equal logs, including 18 cap activations after the
  resume.
- A mismatched cap config is refused.
- The same holds for the no-warm-up variant: **PASS**.

| replay quantity [S] | value |
|---|---|
| ε regime, `input_projection` at B: moved fraction | 0.514 |
| ε regime: mean-square step/lr among moved | 0.938 (recorded 0.942) |
| ε regime: mean-square step/lr excluding near-constant columns | 0.967 (by calibration) |
| Q_B / K_B rms/lr | 0.62 / 0.73. Recorded 0.507 / 0.623; Gaussian gradients do not reproduce them (not tuned). |

Not run:
- K8 and K9 (surrogate loss): outside the mechanics-only scope.
- K10: needs recorded gradients (R2).

Changes made after the first run are disclosed in the script header:
1. A metric bug in T1: ulp(w_new) when w + step nearly cancels.
2. The added rounding-aware K4 check.
3. The T5 pass logic.
4. The no-warm-up coverage runs.

No cap, warm-up, γ, τ or κ value was changed.

## 5. Remaining uncertainty, and one next experiment (not launched, not authorized)

Open:
- per-element attribution of the 29,703 / 26,066 / 3,071 / 3,726 remainders (C5 is a hypothesis; g_bias is
  unrecorded);
- exact-zero gradient counts;
- whole-column breakage below 6 columns, which the counts cannot exclude;
- a bitwise comparison with the run's inputs;
- H1′ and the saturation (p < 1);
- update cosines;
- fixture gradients are synthetic, so the cap results validate implementation mechanics only;
- whether C-init can reproduce `initial_trainables_sha256` (not attempted).

Host reliability is unresolved (weight-load path; diagnostic QA C1). The user's decision to skip offline
memory testing stands; nothing here changes it.

**Recommended smallest discriminating experiment (for separate review and authorization):** a read-only
instrumentation re-run of **B u1 only**.
- Scope:
  - Branch B rate, update 1 on batch `086a54ea…` from the seed-7 initialization: the same plan, model, arm and
    code path.
  - Instrumentation is added only after `finalize_gradients()`.
- It records:
  - per-tensor counts of `grad == 0`, `d == 0` and `w == 0`;
  - per-column zero-gradient counts for `input_projection` (an int32 [17,600] array);
  - the post-clip `input_projection.bias` gradient (5,120 fp32);
  - the 288 block-A width-column weights before and after the update (1.47M fp32, about 6 MB);
  - per-tensor gradient sha256;
  - per-tensor unmoved counts for every encoder tensor outside `input_projection`, counted as part of E.
- It records no full gradient. The 360 MB R2 capture stays a separate decision.
- Definition: a zero-gradient column is one where all 5,120 rows have `grad == 0` exactly.
- Pre-registered predictions from this report, judged on the instrumented run's **own** unmoved count U′ and
  excess E′ = U′ − 5,120·Z:
  - zero-gradient columns = exactly the 8,678 measured all-zero columns;
  - the C5 hypothesis passes if the E′ elements lie in the 288 block-A columns, recomputable on CPU from the
    recorded g_bias and weights;
  - it fails if any unmoved element lies outside those columns with a nonzero gradient (including other
    encoder tensors), or if any measured zero column has a nonzero gradient.
- Whether U′ equals the recorded 44,461,063 is a separate, non-blocking determinism observation, because it
  assumes a deterministic GPU forward/backward.
- The re-run uses the same weight-load path, so its results are also conditional on the unresolved host
  reliability.
- Budget:
  - one GPU session under `scripts/gpu_job.py` and `.gpu.lock` via the systems role, within the existing
    25-minute window (load about 92 s, one update about 105 s, instrumentation < 10 s);
  - host RSS about 6–7 GB;
  - outputs about 7 MB of scratch outside Git;
  - no A branch, no pilot, no checkpoint.
- Prerequisites: an instrumentation code change with its own review.
- It would discriminate the C5 attribution and the column-breakage residual. It would not test H1′ or the
  policy.

## 6. Proposed changes to `docs/PAIR_UPDATE_ANALYSIS.md` (not applied)

1. §1.4 table, §1.5 and Summary 2: add a "% columns" column (2,352 = 13.36 %; 9,392 = 53.36 %) and label
   11.97 % and 47.79 % as encoder-parameter shares, giving the conversion ×90,112,000/100,629,504.
2. §1.4 and §1.6: replace the implied 708–709 and about 1,105 with the measured 714 and 1,110. Replace
   "UNMEASURED" with the Z₁ = 8,678, Z₁₂ = 8,282, E₁ = 29,703 and E₁₂ = 26,066 values and K1 "consistent". State
   that no value column besides the 592 + 288 width columns is zero or constant on these batches.
3. Summary 2 "about 32 % … hypothesis": change to measured 32.19 % of the encoder (6,326 maskable flags), and
   "13.4 %" to 13.43 % of the encoder (15.00 % of columns).
4. §1.4 C5: add E₁/U_A1 = 9.67 against a predicted ≈ 10, as consistency evidence only.
5. §2.3 and §2.4: replace ‖x‖₁ ≲ 7,000–7,900 with measured median 3.9k and max 8.9k / 16.2k (the E|x| ≤ 1
   assumption fails on outlier presentations). Change σ_pre ≈ 0.094 to 0.0825 / 0.0911, and the N_w ≈ 220
   placeholder to ≥ 323 / 533 (κ = 0.1, arithmetic only).
6. §3:
   - K4: make the realized tolerance rounding-aware.
   - K5: note that it is tautological for per-tensor caps (and vacuous while the cap is inactive).
   - K6: state that a per-tensor L2 cap does not bound an embedded rare column; an elementwise cap does.
   - K7: state that a per-tensor L2 cap gives no useful bound on Δpre. An elementwise clamp at γ = 1 does not
     tighten the first-step bound either. K7 needs a small lr_eff (warm-up), γ < 1, or a row-wise functional
     cap.
   - Correct 8.96 % to 8.95 %.
   - Fix the O1 wording ("K1–K6 test mechanics only" → K2–K6).
   - Note that warm-up plus a cap at ρ = 0.5 leaves the cap mostly inactive while the warm-up is under way.

## 7. Files and commands

Files:

| file | sha256 |
|---|---|
| `docs/PAIR_UPDATE_R1_COLUMNS.json` | `9a247033b78a1f20b71f10b1aa05a1dadfa4a058828d88deb954e742843513ea` |
| `scratch/r1_measure_columns.py` | `1491569fc4d62c6f7a7d15a2ed01c2350e7012da80794dad84319a97bf52edfe` |
| `scratch/r1_replay.py` | `614341b6c8cb8cc2dd34a941eca84b81f778f316a1034f5c7a155529b5de2f26` |

The replay output is scratch outside the worktree. Its canonical content sha256, excluding `seconds`, is
`da6291c2…68dc`.

Commands, from the worktree root:
- `CUDA_VISIBLE_DEVICES= /home/linde/Desktop/crypto-predictor/.venv/bin/python -I scratch/r1_measure_columns.py`
- `CUDA_VISIBLE_DEVICES= /home/linde/Desktop/crypto-predictor/.venv/bin/python -I scratch/r1_replay.py --tmp <scratch dir>`
