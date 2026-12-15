# QA: pair update analysis (unmoved encoder elements, first-step AdamW amplitude)

## Revision 3 review (current verdict)

Renewed review in unchanged scope: CPU only, read-only on the producer worktree, and only this file
written.

| file | sha256 |
|---|---|
| `docs/PAIR_UPDATE_ANALYSIS.md` | `7d3688e6…9e42`, matches the value given |
| `scratch/update_analysis.py` | `4350572a…14f6`, matches the value given |

**Script rerun.** I re-ran the script on CPU (`.venv` torch 2.6.0+cpu, `-I`, `CUDA_VISIBLE_DEVICES=` empty;
rc 0) and diffed its output against my revision-2 run:
- The only change is a new field per family, `gradient_rms_over_eps_moved_set`.
- Encoder B gives 13,305, which is the document's "≈ 13,300". Q_B gives 2.60 and K_B 4.65, matching "≈ 2.6e-8"
  and "≈ 4.6e-8".
- Every other output is unchanged.
- The script still reads only the manifest.

**Verdict: PASS.** N1–N4 are resolved, and I found no new unsupported claims. Two observations follow; they
need no action before acceptance.

**N1: resolved (§1.6 and K1).**
- The hard bounds are now computed directly from I1: 5,120·Z₁ ≤ 44,461,063, and 5,120·Z₁₂ ≤ 42,429,906 with
  Z₁₂ the intersection.
- The excess E = M − 5,120·Z is reported, and the text says it "can exceed 5,120".
- "Consistent" requires E ≤ 1,474,560 (288 near-constant columns × 5,120) plus only populations named in
  advance, and a column split that does not contradict the 1,760 + 592 structural columns.
- "Remainder below 5,120" is dropped, and K1 no longer runs through C-opt on synthetic gradients.

The allowance logic is right:
- The 288 block-A width columns are nonzero in every presentation, so I1 never counts them in Z. Their
  unmoved elements therefore fall entirely in E.
- At most all 288 × 5,120 of them can stay unmoved. Unmoved status is measured per update, so this holds at
  u2 as well.
- The allowance is about 3.3% of the B u1 zero-column mass. That is tight enough that a real
  mis-attribution, for example many fewer zero flag columns, would still fail.

**N2: resolved.**
- 9,940 is labelled as over all elements, with ≈ 13,300 over the moved set; I checked this as
  0.997/√56,168,441/1e-8.
- 0.942 is labelled as a mean square, with rms ≈ 0.970 (§2.1 and R1).
- K_B ≈ 4.6e-8 in Summary 3 and §2.1.

**N3: resolved.** The B u2 row says zero columns are the intersection and missingness is the union, which
matches Z₁₂ in §1.6.

**N4: resolved.** H1′ now reads "would be consistent with all three observations; it is not confirmed by
them".

**Observations (no action required):**
- **O1:** the §3 Limits line still says "K1–K6 test mechanics only". K1 is now a direct data-count check on
  I1, not a mechanics test. A wording leftover; it does not change any criterion.
- **O2:** at rate A the script's `gradient_rms_over_eps_moved_set` for the encoder (9,940.6) divides by a
  "moved" set that includes decay-only movers, so it is not a gradient-nonzero set. The document correctly
  quotes the B-based ≈ 13,300.

Unchanged from earlier reviews:
- Nothing in the document is a forecasting claim.
- R2 and all GPU work stay gated on a separately reviewed and approved run, and are not authorized here.
- Host reliability (diagnostic QA C1) and the rate/warm-up/clipping approval requirement (diagnostic QA C2)
  are kept.
- Diagnostic QA C3 stays open for the data-dependent ~32% until the data role measures I1.

---

## Revision 2 review (superseded by the revision 3 review above)

Renewed review in unchanged scope: CPU only, read-only on the producer worktree, and only this file
written.

**Verdict: PASS_WITH_CONDITIONS.** Revision 2 resolves C1–C7. The new replay design is proposal-only and
makes no forecasting claim. It does not authorize R2 or any GPU work. One pass/fail criterion has a
tolerance that contradicts the document's own remainder analysis (N1, required). The other findings are
minor label fixes (N2–N4).

### R2.0 Integrity
| file | sha256 |
|---|---|
| `docs/PAIR_UPDATE_ANALYSIS.md` | `17e6d361…2855`, matches the value given |
| `scratch/update_analysis.py` | `beb9c012…b174`, matches the value given |

- I re-ran the script on CPU (`.venv` torch 2.6.0+cpu, `-I`, `CUDA_VISIBLE_DEVICES=` empty; rc 0).
- It still reads only the manifest, plus constants copied from code.
- Its new sections reproduce every number in the revised document.

### R2.1 Conditions C1–C7

**C1: resolved.** I rechecked the arithmetic against the code myself (`highres_contracts.BLOCKS`,
`FeatureBuilder.features` mask writes, `multiasset_store` Welford standardization):

| quantity | value |
|---|---|
| channel-7/8 flag columns, never set | 2 × 880 = 1,760 (8.96%) |
| channel-8 widths 6 / 3 / 1 / 0.25 h | (float32(c) − c)/1 = 0.0 exactly, giving 120 + 184 + 96 + 192 = 592 columns (3.01%) |
| structurally zero | 2,352 columns = 12,042,240 elements = 11.97% |
| block A, width 1/12 h | 2.4835e-9, giving 288 columns (1.47%); 13.43% including these |
| maskable flags | 8 × 880 = 7,040 (35.82%) |
| ceiling | 9,392 columns = 47.79% |
| B u1 | 44,461,063 / 5,120 = 8,683.80, so 7,040 − (8,683.8 − 2,352) = 708.2. The script floors to 8,683 and gets 709, so "708–709" is correct |
| B u2 | 7,040 − (8,287.09 − 2,352) = 1,104.9, so "≈ 1,105" is correct |

The withdrawn statements are removed. The channel-7 caveat and the UNMEASURED status are stated in the
document and in the script's caveat.

**C2: resolved.** The claims are now limited to families with |g| ≫ eps, and Q_B/K_B (0.507/0.623 rms/lr at
moved = 1.0) and Q_A/K_A are cited as exceptions. One number is off; see N2.

**C3: resolved.** I recomputed the cross-origin std as √(RMS² − mean²) from `predicted_mean_by_asset_horizon`
and `…_rms_…`:

| state | std |
|---|---|
| before | 0.938–1.078 |
| A after | 3.739–6.676 |
| B after | 3.204–4.603 |

- The per-horizon growth is 3.0–6.7×, and the A/B std ratio is 1.18–1.45. The document's "3–7×" and
  "1.2–1.45×" are correct.
- H1 is withdrawn, the asset equalization is restated as between assets, and H1′ is marked [H] and "not
  leading". The saturation residual is listed as open.

**C4: resolved.** Hashes and norms are labelled [M], and bitwise identity is labelled as inferred and not
needed.

**C5: resolved.** The near-constant columns are named as an [H] candidate, and the cancellation window is
(0.5, 1.5) ulp.

**C6: resolved.** The closed form and torch agree: 0.7441 / 0.4844 / 0.9758 / 2.515 / 3.162 against torch
0.7441 / 0.4844 / 0.9757 / 2.514 / 3.161. The limit is 0.1/√0.001.

**C7: resolved.** The family-relative cap is replaced by per-tensor caps. The ≈ 0.021 absolute-cap
explanation is correct: input_projection is about 9.5² of 103.3², under 1% of the squared norm. K4 and K5
test that the cap does not throttle the wrong tensor.

### R2.2 New section 3 (replay design)

- **Status and claims:** sound as a proposal. It is labelled "not run" and "nothing to launch", and makes no
  forecasting claim.
- **R2 gating:** R2 is explicitly gated on "a separately reviewed and approved GPU run". Nothing here
  authorizes R2 or any GPU work.
- **Data-role inputs I1–I5:** limited to the two recorded FIT batches. They are small aggregates, with no
  raw arrays leaving the data role, no use of DEV, calibration, validation or holdout data, and
  hash-bound. I1 also discharges §1.6.
- **Limits:** stated correctly. R1 gradients are synthetic, so K1–K6 test mechanics and K7 is only a bound.
  The surrogate has no Phi-4 curvature. R2 is open loop. There is one seed and batch pair, host reliability
  is unresolved, and diagnostic QA C2 applies.
- **K2–K9:** testable and non-circular. K9 guards against K8 being passed trivially by an over-restrictive
  policy. The † placeholders are left for review.
- **C-opt memory:** about 1.6 GB for the real encoder shapes is plausible (4 × 402 MB).
- **C-init:** has an honest fallback, marking results "init not bound".

### R2.3 Findings for revision 2

- **N1 (required): the K1 and §1.6 tolerance is inconsistent.**
  - K1 fails ("attribution wrong") when the mismatch is above 5,120. §1.6 expects "a remainder below 5,120".
  - But §1.4 says the remainders are known only modulo 5,120. C5 names a candidate population of up to
    288 × 5,120 = 1,474,560 non-column unmoved elements: rows of the near-constant columns whose step falls
    below half-ulp at B. That population can exceed 5,120.
  - The non-column part also depends on real gradient magnitudes, which R1's synthetic gradients do not
    have. K1 run through C-opt is circular for that part.
  - **Fix:** make the hard criterion 5,120·Z₁ ≤ 44,461,063 and 5,120·Z₁₂ ≤ 42,429,906, computed directly from
    I1. Report the excess E = M − 5,120·Z. Call it "consistent" if E ≤ 1,474,560 plus any other named
    population, and "refuted" only if E is larger or the column split contradicts the structural counts.
    Drop "remainder below 5,120" from §1.6.
- **N2 (minor): §2.1 table and §3 R1 labels.**
  - The encoder "grad rms/eps 9,940" is over all 100.6M elements. Over the moved set it is about 13,300
    (0.997/√56.17M/1e-8).
  - "0.942 among moved" is a mean square, not an rms/lr. The rms is about 0.970.
  - K_B's gradient rms is 2.976e-5/√409,600 ≈ 4.6e-8, about 4.6·eps, not 2.6e-8. My own revision-1 text
    lumped Q_B and K_B together.
- **N3 (minor):** the B u2 row says "union over both batches". The zero columns are the intersection (zero
  in both batches) and the missingness is the union. Say so, to match §1.6's Z₁₂.
- **N4 (minor, optional):** in H1′, "All three match what is observed" should read "would be consistent
  with". This is an [H] about consistency, not a confirmation.

I found no other new unsupported claims. The §1.1 "no flush-denormal, autocast or TF32 in this path" has
the same scope as my grep of the trainer, optimizer and model files. Diagnostic QA C3 correctly stays open
for the data-dependent ~32% until I1 is measured.

---

## Review of revision 1 (superseded by the revision 2 review above)

Task `pair-update-analysis-v1-qa` (qa role, `review_of: pair-update-analysis-v1`). Independent reviewer,
distinct from the producer; actor id to be recorded by the overseer. CPU only (`CUDA_VISIBLE_DEVICES=`
empty, torch reported no CUDA). No GPU, no weights, shards, checkpoints, data stores or `.env` were read.
Only this file was written.

**Revision 1 verdict (sha `7ded79dd…`): PASS_WITH_CONDITIONS.** The core mechanism holds, and I re-derived it independently with high
certainty. Two things combine: exact-zero gradients, and fp32 rounding of the decoupled weight-decay
factor. The structural attribution "the 44% are the 8,800 missing-flag columns" is incomplete. Its
arithmetic is wrong in detail (C1). Two claims are overgeneralized (C2) and the leading loss hypothesis
conflicts with a recorded statistic (C3). None of this changes the main conclusion, and nothing here
supports a forecast claim.

## 0. Inputs and integrity

| item | result |
|---|---|
| `.worktrees/model-update-analysis/docs/PAIR_UPDATE_ANALYSIS.md` sha256 | `7ded79dd…f9d438f`: matches the frozen value |
| `.worktrees/model-update-analysis/scratch/update_analysis.py` sha256 | `f11effaf…0094a8e0`: matches |
| evidence | `runs/pair-diagnostic-v2/actual-diagnostic/manifest.json` (read-only) |
| code read | `pair_diagnostic.py` (`DiagnosticSetAdamW.step`, `_record`, `_delta_stats`, `rates`, per-asset summaries), `asset_set_optim.py`, `highres_memory.py` (`ADAMW_PRESET`, `GPUAccumulatedCPUAdamW`), `highres_model.HistoryEncoder`, `asset_set_model` forward, `multiasset_sets.batch`, `highres_features.flatten_inputs` / `FeatureBuilder.features`, `multiasset_store` standardization, `highres_contracts` (BLOCKS, GRANULARITY), `scripts/probe_asset_set.family`, torch `adamw.py` |
| producer script | I re-ran it on CPU (`.venv` torch 2.6.0+cpu, `-I`). Every number quoted in the document matches its output exactly. |
| own checks | a separate script in the reviewer scratchpad, outside Git: arithmetic and synthetic tensors only, using only constants imported from `highres_contracts` |

## 1. Re-derivation of the mechanism

### 1.1 Definition of "moved": confirmed
- The code does what the producer says. `DiagnosticSetAdamW.step` snapshots every CPU shadow after
  `finalize_gradients()` (normalization, then clipping, then the copy to CPU) and before `super().step()`.
  `_record` then calls `_delta_stats(shadow, old)`, which computes `d = b - a` in the tensors' dtype and
  adds `int((d != 0).sum())`. That is an exact inequality with no threshold.
- The measure runs on the CPU fp32 AdamW-owned masters. Two guards enforce fp32:
  `asset_set_optim.set_parameter_groups` raises `trainables must remain FP32`, and each shadow is built as
  `p.detach().to('cpu', copy=True)`.
- With IEEE gradual underflow, `x - y == 0` holds only when `x == y`. No `set_flush_denormal`, autocast or
  TF32 switch appears in the trainer or optimizer path. So the measure counts elements that are
  bit-unchanged, up to ±0.
- Family `encoder` is the prefix `encoder.` only (10 tensors, 100,629,504 elements). Identity,
  token_norm and LoRA are separate families.
- The producer is right that the measure cannot tell decay-only motion from gradient motion.

### 1.2 fp32 decay rounding: confirmed with real scalars and real torch
- The rates are `rates(scale)`: A has lr = 0.0003 and B has lr = 2.9999999999999997e-05 (manifest
  `param_groups`). wd = 1e-4, and lr·wd = 3e-8 (A) and 3e-9 (B). The rounding boundary is 2⁻²⁵ = 2.98e-8.
- numpy and torch fp32 casts give `fp32(1-3e-8) = 0.99999994 = 1-2⁻²⁴` and `fp32(1-3e-9) = 1.0` exactly.
- The torch AdamW single-tensor path applies `param.mul_(1 - lr*weight_decay)`. I read this in the venv
  copy of `adamw.py`. torch 2.7.1 routes AdamW through Adam with decoupled decay, but the arithmetic is the
  same.
- **The double-scalar path is ruled out.** On 1e6 U(±1/√5120) fp32 values, CPU `mul_` with the Python double
  moved 100% of the values at A and 0% at B, and it was bit-identical to multiplying by the fp32-cast scalar.
  If the product were formed in double and then rounded, only **0.74%** of values would move at A.
- The in-run control from the run's own torch 2.7.1 settles which path it used: Q_A/K_A u1 have
  `gradient_norm_post_clip` 0.0 and `zero_lora_a_gradient_tensors` 80, with `moved_fraction` 1.0 (A) and
  0.0 (B). The run therefore took the fp32-scalar path. This makes the producer's "A's all-moved is decay
  only" stronger than the document states it.
- Max |Δ| at A for Q_A is 9.3132e-10 = 2⁻³⁰, which is one ulp in [2⁻⁷, 2⁻⁶) and contains max|U(±0.01398)|.
  Confirmed.
- With a zero gradient, real AdamW leaves the weights bit-identical at B, for +0 and −0 gradients and for
  w ∈ {7e-4, −3e-4, 0, 1}. At step 1, m = v = 0, so the step is 0/eps = 0.

### 1.3 Update-1 identity between A and B: confirmed, with a label refinement
- [M] These match between A and B:
  - origins sha256 (`086a54ea…`);
  - `initial_trainables_sha256` (`9a67e694…`);
  - RNG hashes before and after construction;
  - pre-clip norms 152.63534545898438 and 17.720964431762695, and every family's post-clip norm, to all
    printed digits;
  - accumulation losses.
- That gradients are **bitwise** identical is inferred, not hashed.
- For the conclusion, bitwise identity is not needed. An exact zero from a zero input column (0·δ summed
  in any order) is deterministic once the inputs are identical, and the origins hash shows they are. The
  zero-gradient set is therefore the same in A u1 and B u1.

### 1.4 Arithmetic fit: confirmed
| quantity | QA value |
|---|---|
| moved elements, B u1 | 56,168,441 |
| lr_B·√moved | 0.224837 (measured 0.218197) |
| mean-square step/lr among moved | 0.94181 |
| A/B encoder update norm | 9.99999975 (lr ratio 10.000000000000002) |
| A norm if all elements took gradient steps | 2.9206 (measured 2.1820) |
| decay-only contribution at A | about 44e6·(7e-4·6e-8)², sum of squares ≈ 1e-13, negligible |

### 1.5 Explanations considered (is zero gradient the only consistent one?)
- **Update below fp32 resolution:** ruled out. The thresholds are |w| ≥ 512 (B) and ≥ 8192 (A). I re-derived
  them from half-ulp = 2^(e−24).
- **bf16 copy:** ruled out, by code and by quantity (about 2.3% predicted).
- **Measurement threshold:** none exists.
- **Zero weights:** do not explain it. Exactly zero init is limited to biases and LayerNorm biases (about
  21k elements), and those receive gradients.
- **Adam eps:** eps can shrink a step but not zero it unless |g| ≲ 1e-14 at |w| ≈ 7e-4. That is the
  "effectively zero" regime. A concrete population of this kind exists (section 2.2).
- **Exact-zero versus tiny gradient:** the LoRA control shows exact zeros give moved 0 at B. The A/B norm
  ratio of exactly 10 shows the 44% contribute nothing to A's norm beyond decay. The only consistent
  reading is that the 44% have exact or effectively zero gradients in **both** branches. **High
  certainty.**

## 2. Which elements: the layout claim is right in arithmetic but incomplete in structure (C1)

`flatten_inputs` is bucket-major [10 values, 10 flags]. So 8,800 flag columns × 5,120 rows = 45,056,000 =
44.77% is correct arithmetic. But `FeatureBuilder.features` and the store standardization make further
columns constant by construction. That holds whatever the data are:

- **Flags of channels 7 and 8 are never set.** The mask is written only for channels 0–5 (count == 0),
  6 (volumes == 0) and 9 (ranges == 0). That gives 1,760 always-zero flag columns.
- **Channel 8 is the bucket width in hours, `(b−a)·300/3600`, which is constant per bucket.** The fit mean
  of a constant computed by Welford's method is exactly c, m2 = 0, std ≤ 1e-8 is set to 1, and the value is
  `(float32(c) − c)/1`. Reproducing that arithmetic:
  - widths 6, 3, 1 and 0.25 h (E, D, C, B blocks: **592 buckets**) give exactly **0.0**;
  - the 5-minute block A (**288 buckets**) gives a constant **2.4835e-9**, because 1/12 is not exact in fp32.
- **Structurally zero:** 1,760 + 592 = 2,352 columns = **11.97%** of the encoder, with exact-zero gradients
  in every batch (high certainty from code; not checked on data). The 288 near-constant columns act as a
  bias scaled by 2.5e-9.
- **Ceiling with no missingness at all:** 2,352 + 7,040 maskable flag columns = 9,392 columns = **47.79%**.
  It is not 44.77%.
- **Consequences for the producer's numbers:**
  - B u1 (about 8,684 zero columns) means about **708** maskable flag columns saw missingness in batch 1, not
    116.
  - B u2 (intersection, about 8,287) means about **1,105**, not 513.
  - Both assume no channel-7 value column is constant over FIT. That depends on the data and would raise both
    numbers.
- **Statements to correct:**
  - "value columns are zero only if missing in every presentation" [D] is false;
  - "all or nearly all of them flag columns" is wrong: at least 592 of the zero columns are value columns;
  - the 0.6-point match between 44.77% and 44.18% is not the right comparison.
- **What still holds:** the mechanism (identically zero input columns give mathematically correct zero
  gradients, so this is not a broken path) and the §1.6 discriminating test. That test's expected split
  should be "≥ 592 value + 1,760 never-masked flags + about 6.3k maskable flags".
- **Design observation for the model and data owners (not a defect claim):** about 13.4% of encoder
  parameters (2,640 columns) see inputs that are constant by construction.

## 3. Residuals: a concrete candidate the document missed ([H], C5)

For a constant column j, `g_ij = ε_j · g_bias,i` exactly: the input-projection bias gradient, normalized and
clipped the same way. With ε = 2.48e-9 and ‖g_encoder‖ = 0.997, the step/lr = |g|/(|g|+1e-8) ≤ 0.2, and
typically ≲ 0.004. The 288 block-A channel-8 columns (1,474,560 elements, 2.6% of B u1's moved count)
therefore:

- (i) count as moved at B but contribute almost nothing to the norm. That alone accounts for 0.974 of the
  0.942 mean-square figure, so the rest of the moved set has a mean square of about 0.967;
- (ii) contain elements whose step falls below half-ulp(w) at B (rows with small |g_bias|). That plausibly
  gives the non-multiple-of-5,120 remainders, which are known only modulo 5,120;
- (iii) at A, contain elements whose Adam step is about +1 ulp opposite to the 1-ulp decay and cancels it.
  That is a plausible source of the A residuals of 3,071 and 3,726.

On (iii), the document's "sub-ulp gradient step that exactly cancels the decay" is imprecise. Cancellation
needs a step in (0.5, 1.5) ulp. The size of these populations depends on the unrecorded distribution of
g_bias. This is a hypothesis, and per-tensor instrumentation would test it.

## 4. First-step amplitude and loss response

- **Closed form:** confirmed. m̂ = g and v̂ = g², so the step is lr·g/(|g|+eps).
  - Mean head: 3e-4·√15363 = 0.037184 against a measured 0.037177. Variance head: 0.012395 against
    0.012394.
  - The producer's synthetic amplitudes match the closed form.
  - The statement that the per-group clip at 1.0 bounds the gradient, not the step, is correct.
- **Overgeneralization (C2).**
  - Summary item 3 says norms equal lr·√(nonzero-gradient elements) "to within 3%". §2.1 says
    `update_rms_over_lr` is "0.73–1.0 … in every family".
  - Both are false for Q_B and K_B at u1: rms/lr is 0.507 and 0.623, with moved = 1.0.
  - Their gradient rms is about 3.3e-5/√1.64e6 ≈ 2.6e-8, which is comparable to eps. These are exactly the
    eps-regime case the document's own formula predicts.
  - Q_A/K_A (zero gradient) also break "`update_max_abs_over_lr` ≈ 1 in every family".
  - The claim holds for encoder (among moved), identity, token_norm, mean and variance.
- **Exponent:** confirmed. p = log₁₀(ΔL_A/ΔL_B)/log₁₀(η_A/η_B) = 0.327 (subset) and 0.407 (monitor), with
  the step ratio exactly 10. It is a two-point descriptive exponent from one seed and 32 origins, and should
  be called that.
- **H1 conflicts with a recorded statistic (C3).**
  - After A u1, `predicted_mean_by_asset_horizon` (mean over the 32 origins) has magnitude 0.36–0.99, while
    the RMS is 3.81–6.69. So the cross-origin spread of μ grew from about 0.94 to about 3.8–6.6.
  - B u1 is similar: mean 0.51–0.70, RMS 3.28–4.64.
  - H1's step "final_norm and token_norm map every sample toward the same normalized direction" predicts a
    collapse across samples, which would give RMS ≈ |mean|. The data show the opposite.
  - The equalization is between assets at the same origin, not across origins.
  - H1 must be restated or re-ranked, and this residual must be listed. The ‖x‖₁ estimate should also use
    ≤ about 7,920 non-constant value columns, with E|x| ≤ 1 under unit variance. The document already marks
    it as an assumption.
- **Rare-event step (C6, strengthens the proposal).**
  - After k zero-gradient steps, the first nonzero gradient gives step/lr = 1.0 (k = 1), 0.744 (k = 2),
    0.484 (k = 10), 0.976 (k = 100), 2.51 (k = 1,000) and → 0.1/√0.001 = **3.16** as k grows (real torch
    Adam).
  - The document's 0.74 and 0.98 values are right, but "full-size" understates the later regime.

## 5. Evidence labels, limits and the proposal

- **Labels:** mostly honest; [S] work is confined to mechanics. Corrections:
  - §1.3(c): the "[M] accumulated gradients identical" label should be split as described in section 1.3;
  - §1.2/§1.4: the structural [D] statements need correcting (C1);
  - H1 to H4 are correctly [H].
- **Residuals:** stated as unexplained (A residual, B remainders, the 0.942 deficit, update cosines
  unavailable). After C3 the cross-origin dispersion must be added.
- **Proposal (§2.4):**
  - It is clearly a proposal ("for later review only", "nothing to launch", no change without review and
    approval, QA C2). It makes no forecasting claim. The host-reliability caveat (QA C1) is kept in the
    header and in the limits.
  - D1 to D3 have correct limits: a bound only, no Phi-4 curvature, open loop, and D3 needs a separately
    reviewed GPU run.
  - Note for the proposal's own review (C7): the encoder's ‖θ_f‖ ≈ 103.3 is 98% the LayerNorm ones (√10240
    = 101.2). The relative cap τ·‖θ‖ is therefore effectively an absolute cap of about 0.021 on the whole
    family, which is about 10× below B's step. Per-tensor norms, or an explicitly absolute cap, would be
    clearer.
  - C6 supports a delta cap over warm-up for sparse columns.

## 6. Conditions

All conditions are documentation corrections to the analysis. No re-run is required.

- **C1 (required):** correct the structural attribution in Summary 2 and §1.2, §1.4, §1.5 and §1.6, as in
  section 2:
  - 1,760 never-masked flags, 592 exact-zero channel-8 values and 288 constant 2.48e-9 columns;
  - a ceiling of 47.79%;
  - about 708 and 1,105 maskable flag columns with missingness;
  - remove the "value columns zero only if all missing" and "nearly all flags" statements.
- **C2 (required):** limit the "lr·√N within 3%" and "rms/lr 0.73–1.0, max ≈ 1 in every family" claims to
  families with |g| ≫ eps, and cite Q_B/K_B (0.507/0.623) and Q_A/K_A as exceptions.
- **C3 (required):** add the μ mean-versus-RMS evidence against cross-sample collapse to H1. Restate the
  common-mode claim as between assets only, and re-rank or qualify H1.
- **C4 (required, label):** split the §1.3(c) [M] label into measured hashes and norms versus inferred
  bitwise identity, and note that the zero-column set does not depend on bitwise determinism.
- **C5 (minor):** name the near-constant channel-8 columns as an [H] candidate for the residuals, and fix
  the "sub-ulp" cancellation wording.
- **C6 (minor):** state the rare-event step growth up to 3.16·lr.
- **C7 (proposal review):** address the semantics of the relative cap, which is dominated by the LayerNorm
  weights.

**On QA condition C3 of the earlier diagnostic** (explain the 44% before any pilot or promotion): this
analysis, once C1 is corrected, gives a mechanism-level explanation. The gradients are correct: zero or
constant inputs, not a broken path. Of the zero-gradient set, 11.97% of the encoder is certain from the
code. The remaining roughly 32% depends on the data and stays **unverified** until the §1.6 item 1
per-column CPU count runs on the two recorded FIT batches. Treat that condition as closed only after
that count.
