# Pair update analysis: unmoved encoder elements and first-step AdamW amplitude

Task `pair-update-analysis-v1` (model role), **revision 3** (revision 2 plus the N1–N4 fixes; section 4). This revision applies the reviewer conditions
C1–C7 from `docs/QA_PAIR_UPDATE_ANALYSIS.md`, which reviewed revision 1 with sha256 `7ded79dd…f9d438f`
(section 4 lists the changes). It also adds a design for a CPU-only replay check (section 3).

Scope: a CPU-only analysis of the frozen `pair-diagnostic-v2` artifacts and the code they bind. No GPU was
used. No weights, checkpoints, Phi-4 shards, data stores or `.env` were read. No trainer, launcher, run,
receipt, manifest or STATUS file was edited. The only evidence file read was
`runs/pair-diagnostic-v2/actual-diagnostic/manifest.json`. All arithmetic and synthetic demonstrations
are in `scratch/update_analysis.py` (CPU `.venv` torch 2.6.0+cpu; the run used 2.7.1+cu128, and its
optimizer step ran on CPU).

Labels:
- **[M]** measured: a manifest value.
- **[D]** derived: arithmetic on manifest values or on rules in the code.
- **[S]** synthetic: random tensors, mechanics only.
- **[H]** hypothesis: not established.
- **UNMEASURED**: a quantity no artifact contains.

Nothing here measures or claims forecasting skill. All results are provisional: one seed, two updates per
branch, FIT data only, a monitor that is not independent, and unresolved host reliability (the weight-load
path; diagnostic QA C1).

## Summary

1. **Unmoved encoder elements: mechanism identified, high certainty.** About 44% of encoder elements had
   an exactly or effectively zero gradient at update 1 in **both** branches. Rate A reports "all moved"
   only because AdamW's decoupled weight decay moves every nonzero fp32 weight by one ulp at lr 3e-4. At
   lr 3e-5 the fp32 decay factor rounds to exactly 1.0, so zero-gradient elements stay bit-identical. The
   resolution-limit explanation and the measurement-threshold explanation are both ruled out. The measure
   is exact, but it cannot tell decay-only motion from gradient-driven motion.
2. **Which elements.**
   - **About 11.97% of the encoder is zero by construction** (high certainty from code, not checked on
     data). These are the input-projection weights of 2,352 input columns: 1,760 flag columns of channels
     7 and 8, which are never set, and 592 bucket-width value columns that standardize to exactly 0.
   - **About 32% is attributed to missing-flag columns with no missingness in the batch** (hypothesis,
     data-dependent, **UNMEASURED**). The ceiling with no missingness at all is 47.79%.
   - Identically zero input columns give mathematically correct zero weight gradients. This is not a
     broken gradient path. The per-column count on the two recorded FIT batches is pending a data-role
     measurement (section 1.6). Until it runs, diagnostic QA condition C3 stays open for the data-dependent
     part.
3. **First-step amplitude: confirmed for families with |g| ≫ eps.** The first AdamW step is
   lr·g/(|g|+1e-8). Where per-element gradients are far above eps (encoder among moved elements, identity,
   token_norm, mean and variance heads), this is ≈ lr·sign(g), and family update norms ≈ lr·√(elements with
   nonzero gradient). This holds whatever the pre-clip norm (152.6 or 17.7), so the clip at 1.0 does not
   bound the step. **Exceptions:** the LoRA B factors, whose gradient rms (≈ 2.6e-8 for Q_B, ≈ 4.6e-8 for K_B) is comparable to eps,
   take sub-lr steps (rms/lr 0.507 and 0.623). The LoRA A factors have zero gradient and move only by decay.
4. **Loss response is strongly sublinear.** A 10× smaller step gives 0.47× (subset) or 0.39× (monitor) of
   the loss increase. As a two-point descriptive exponent from one seed and 32 origins, p ≈ 0.33 and 0.41;
   curvature alone would give p = 2. The cross-origin spread of the predicted means grows about 3–7×, so the
   earlier "collapse to a common direction" hypothesis is **contradicted** and withdrawn. A revised
   hypothesis, H1′ (a per-origin-signed amplification), is stated in section 2.3. The mechanism of the
   saturation remains open.
5. **Proposal (for later review only):** a short warm-up plus a **per-tensor** per-update delta cap (not
   the family-relative cap of revision 1; see C7), with added instrumentation. Section 3 designs a CPU-only
   replay check with pass/fail criteria. Nothing is to be launched on the basis of this document.

## 1. Question 1: why about 44% of encoder elements did not move under rate B

### 1.1 How "moved" is measured (code)
- [D] `pair_diagnostic.DiagnosticSetAdamW.step` snapshots every CPU shadow after `finalize_gradients()`
  (normalize, clip, copy to CPU) and before `super().step()`. `_record` then calls `_delta_stats`, which
  computes `d = new - old` chunk by chunk and adds up `int((d != 0).sum())`.
- [D] This is an **exact inequality with no threshold**, applied to the **CPU fp32 master**. It counts
  bit-unchanged elements, up to ±0 (gradual underflow; no flush-denormal, autocast or TF32 in this path).
- [D] Trainables are fp32 by contract. `asset_set_optim.set_parameter_groups` enforces this, and each shadow
  is `p.detach().to('cpu', copy=True)`. The encoder forward also runs in fp32.
- [D] The optimizer is `torch.optim.AdamW(foreach=False, betas=(.9,.999), eps=1e-8, weight_decay=1e-4)`. It
  applies `param.mul_(1 - lr*wd)` first and then `addcdiv_`.

### 1.2 What the encoder family contains
- [D] Family `encoder` is the prefix `encoder.`, i.e. `HistoryEncoder`. Identity, token_norm and the LoRA
  factors are separate families.
- Total 100,629,504 elements in 10 tensors, which equals [M] the manifest count:

  | tensor | elements | init |
  |---|---|---|
  | input_projection.weight [5120, 17600] | 90,112,000 (89.55%) | N(0, 0.001) |
  | input_projection.bias | 5,120 | 0 |
  | inner_norm weight / bias | 10,240 | 1 / 0 |
  | residual_in.weight [1024, 5120] + bias | 5,243,904 | U(±1/√5120), bias 0 |
  | residual_out.weight [5120, 1024] + bias | 5,248,000 | N(0, 1e-5), bias 0 |
  | final_norm weight / bias | 10,240 | 1 / 0 |

- [D] Weight magnitudes come from the init rules, not from loaded weights. The expected norm is 103.3027;
  [M] the measured `parameter_norm_before` is 103.3034. Typical |w| is about 7e-4. The norm is 98%
  LayerNorm ones (√10240 = 101.2), which matters for C7 (section 2.4).
- [D] Input layout (`flatten_inputs`): each of 880 buckets carries 10 standardized values followed by 10
  missing flags. `FeatureBuilder.features` writes flags only for channels 0–5 (`count == 0`), 6
  (`volumes == 0`) and 9 (`ranges == 0`), so the **channel 7 and 8 flags are never set**. Channel 8 is the
  bucket width in hours, constant per bucket.
- [D] The stores standardize as `(float64(float32 value) − Welford mean)/std`, where std ≤ 1e-8 is replaced
  by 1. Applied to channel 8, this gives exactly 0.0 for widths of 6, 3, 1 and 0.25 h (blocks E/D/C/B, 592
  buckets). The 5-minute block A (288 buckets) gives a constant 2.4835e-9, because 1/12 is not exact in
  fp32. This reproduces the reviewer's arithmetic.

### 1.3 Testing the three explanations

**(a) Update below representable resolution: ruled out.**
- [D] In fp32, a step of lr is lost only if half-ulp(w) ≥ lr. That requires |w| ≥ 512 (B) or |w| ≥ 8192
  (A). Encoder weights are at most about 1.
- [D] Counterfactual: even bf16 masters would leave only about 2.3% unmoved at B, not 44%. The masters are
  fp32 in any case.
- [D] Excluding decay, an element with a nonzero gradient stays put at B only if
  lr·|g|/(|g|+eps) < half-ulp(w) ≈ 3e-11. That means |g| ≲ 1e-14, i.e. effectively zero.

**(b) Artifact of the measure: A's 1.000 is the artifact.**
- [D] The decay factor is computed in fp32. fp32(1 − 3e-8) = 1 − 2⁻²⁴, so every nonzero normal w moves by one
  ulp at A. fp32(1 − 3e-9) = 1.0 exactly, so at B decay changes nothing. The boundary is 2⁻²⁵ ≈ 2.98e-8.
  (The reviewer also ruled out the double-scalar path: it would move only 0.74% of values at A.)
- [M] In-run control: Q_A/K_A have exactly zero gradient at update 1 (zero-initialized B; 80 zero LoRA-A
  gradient tensors).
  - A u1: moved 1.0, `update_max_abs` 2⁻³⁰, relative update 8.3298e-8, rms/lr 2.2397e-6.
  - B u1: moved 0.0.

  This shows that the run's own torch 2.7.1 took the fp32-scalar path.
- [S] A replica with real `torch.optim.AdamW` gives 8.3299e-8 and 2.2403e-6, agreeing to 4–5 significant
  figures.

**(c) Zero gradients: supported.**
- [M] These are identical in A u1 and B u1:
  - the origins hash `086a54ea…`;
  - `initial_trainables_sha256` `9a67e694…`;
  - the RNG hashes;
  - the pre-clip norms 152.63534545898438 and 17.720964431762695;
  - every family's post-clip gradient norm, to all printed digits;
  - the accumulation losses.
- [D] **Bitwise** identity of the gradients is **inferred**, not hashed. The conclusion does not depend on
  it, because an exact zero from a zero input column (0·δ, summed in any order) is deterministic given
  identical inputs, and the origins hash shows the inputs are identical. So the zero-gradient set from
  zero columns is the same in A u1 and B u1.
- [D] Encoder update norms are 2.18197 (A) and 0.218197 (B), a ratio of 9.99999975. rms/lr is 0.725046 in
  both. If A's extra 44.46M elements had taken gradient steps, A's norm would be ≈ 2.92.
- [D] At B, lr·√56,168,441 = 0.22484 against a measured 0.21820, so the mean-square step/lr among moved
  elements is 0.942. [H] Part of this deficit comes from the 288 near-constant block-A width columns
  (1,474,560 elements, 2.6% of the moved set): their gradients are 2.48e-9·g_bias, at or below eps, so their
  steps are far below lr. If they contribute nothing, the rest of the moved set has a mean square of
  0.942/0.974 ≈ 0.967 (reviewer's arithmetic, confirmed).
- [S] A synthetic Linear layer on the same [values, flags] layout with rare missingness gives moved 1.0 /
  1.0 (A) and 0.547 / 0.589 (B). This is a qualitative reproduction, not a fit.

### 1.4 Which elements: the column arithmetic (corrected per C1)

| quantity | columns | share of encoder |
|---|---|---|
| never-set flags (channels 7, 8) [D] | 1,760 | 8.96% |
| exact-zero width values (channel 8, blocks E/D/C/B) [D] | 592 | 3.01% |
| **structurally zero, every batch** [D] | **2,352** | **11.97%** |
| near-constant width values (block A, 2.48e-9) [D] | 288 (not zero; tiny gradients) | 1.47% |
| maskable flags (channels 0–6, 9) [D] | 7,040 | 35.82% |
| **ceiling with no missingness** [D] | **9,392** | **47.79%** |

| | unmoved [D from M] | ÷ 5,120 | implied maskable flag columns with ≥ 1 missing value [H] |
|---|---|---|---|
| B u1 | 44,461,063 (44.18%) | 8,683.80 | 7,040 − (8,683 − 2,352) ≈ **708–709** |
| B u2 (zero columns = intersection of both batches; missingness = union) | 42,429,906 (42.16%) | 8,287.09 | ≈ **1,105** (union over both batches) |
| A u1 / A u2 | 3,071 / 3,726 | — | residual, see C5 below |

- [D] For a zero input column j, ∂L/∂W_ij = Σ_b δ_bi·x_bj = 0 exactly for all 5,120 rows. Zero columns are
  of three kinds: the structural columns above, maskable flag columns with no missing value in any of the
  512 presentations, and any value column that is constant over FIT (data-dependent, for example channel 7
  coverage).
- [H] Withdrawn from revision 1:
  - "value columns are zero only if missing in every presentation" (false: at least 592 value columns are
    zero by construction);
  - "all or nearly all of them flag columns";
  - the 44.77%-versus-44.18% comparison;
  - the counts of 116 and 513 flag columns with missingness.

  The implied counts of 708–709 and 1,105 assume every non-structural zero column is a maskable flag. A
  channel-7 value column constant over FIT would raise both. **The real per-column split is UNMEASURED.**
- [H] Remainders (C5): unmoved counts are not multiples of 5,120 (remainders 4,103 and 466, known only
  modulo 5,120). One candidate is the 288 near-constant block-A columns, where g_ij = 2.48e-9·g_bias,i
  exactly:
  - (i) rows with small |g_bias| take steps below half-ulp(w) at B and stay unmoved;
  - (ii) at A, a step of +0.5 to +1.5 ulp opposite to the 1-ulp decay rounds the net change to zero. This is
    a candidate for the 3,071 and 3,726 A residuals. (Revision 1's "sub-ulp step that exactly cancels the
    decay" was imprecise: cancellation needs a step in (0.5, 1.5) ulp.)

  Population sizes depend on the unrecorded distribution of g_bias. Per-tensor counts would test this.

### 1.5 Conclusion for question 1, with certainty
- **High certainty** (code, in-run control, exact synthetic reproduction): the about 44% are elements whose
  update-1 gradient is exactly or effectively zero in both branches. The A/B difference comes only from fp32
  rounding of the decay factor. It is neither a resolution limit nor a measurement threshold.
- **High certainty from code (not checked on data):** 11.97% of the encoder (2,352 columns) has zero
  gradient in every batch by construction. A further 1.47% (288 columns) sees a constant 2.48e-9 input and
  acts as a scaled bias. In total about 13.4% of encoder parameters serve inputs that are constant by
  construction. This is a design observation for the model and data owners, not a defect claim.
- **Hypothesis, data-dependent, UNMEASURED:** the remaining about 32% (B u1) are maskable flag columns
  with no missing value in the batch.
- **Gradient-path status:** correct zero gradients from zero or constant inputs, with no evidence of a
  broken path. Diagnostic QA C3 can close only after the section 1.6 count.
- **Rare-event steps (C6).** [D/S] When an element's first nonzero gradient arrives at step k, after k−1
  zero-gradient steps, the step/lr is:

  | k | 1 | 2 | 10 | 100 | 1,000 | 10,000 | limit |
  |---|---|---|---|---|---|---|---|
  | step/lr | 1.000 | 0.744 | 0.484 | 0.976 | 2.51 | 3.16 | 0.1/√0.001 = 3.162 |

  The closed form agrees with real torch AdamW. Sparse flag columns can therefore receive steps **larger
  than lr**, up to 3.16×, when a rare gap appears late in training. Warm-up does not cover this; a delta cap
  does.

### 1.6 Pending measurements that would discriminate (CPU-only, not run here)
1. **Data role, CPU, small outputs only:** on the two recorded update batches (`086a54ea…`, `800a2d69…`)
   from the approved FIT store, report per flattened column the number of the 512 presentations with a
   nonzero input, for batch 1 and for batch 2 (two int32 [17600] arrays). Also report the number of
   columns that are constant across presentations. Expected:
   - hard bounds, computed directly from I1: 5,120·Z₁ ≤ 44,461,063 and 5,120·Z₁₂ ≤ 42,429,906, where Z₁₂
     counts columns zero in both batches (the intersection);
   - report the excess E₁ = 44,461,063 − 5,120·Z₁ and E₁₂ = 42,429,906 − 5,120·Z₁₂. These are non-column
     unmoved elements. They are known only from this subtraction and can exceed 5,120;
   - split as 1,760 never-set flags + ≥ 592 width values + about 6.3k maskable flags (batch 1).

   **Verdict rule (N1):**
   - "consistent" if both hard bounds hold, E ≤ 1,474,560 (the 288 near-constant block-A columns × 5,120,
     the C5 candidate) plus any other population named before the count, and the column split does not
     contradict the structural counts (1,760 + 592 columns zero in every batch);
   - "refuted" if a bound is violated, if E exceeds that allowance, or if the split contradicts the
     structural counts;
   - "remainder below 5,120" is no longer a criterion.
2. **Instrumentation (code change, own review):**
   - per-tensor counts of `d == 0`, `grad == 0` and `w == 0`;
   - per-column zero-gradient counts for `input_projection`;
   - moved counts that exclude decay-only motion.

## 2. Question 2: first-step AdamW amplitude and the loss rise

### 2.1 First step ≈ lr·sign(g) where |g| ≫ eps (scope corrected per C2)
- [D] At step 1, m̂ = g and v̂ = g², so the step is lr·g/(|g|+eps) plus decay. Clipping by c gives
  lr·cg/(c|g|+eps), which matters only where c|g| ≲ 1e-7. [S] Real AdamW gives |Δw|/lr = 0.999998 at A's
  clip coefficient (6.55e-3), 0.99 at |g| = 1e-6 and 0.5 at |g| = eps.
- [M/D] Families with post-clip gradient rms ≫ eps behave as lr·sign(g):

  | family | grad rms / eps | rms/lr | max/lr | lr·√N vs measured norm |
  |---|---|---|---|---|
  | encoder | 9,940 over all 100.6M elements; ≈ 13,300 over the moved set | 0.725 over all elements; among moved, mean-square step/lr 0.942 (rms ≈ 0.970), 0.967 mean square excluding near-constant columns [H] | 1.000 | 0.2248 vs 0.2182 (B) |
  | identity | 733 | 0.993 | 1.000 | — |
  | token_norm | 1,302 | 0.996 | 1.000 | — |
  | mean head | ≫1 | 1.000 | 1.000 | 0.037184 vs 0.037177 (A) |
  | variance head | ≫1 | 1.000 | 1.000 | 0.012395 vs 0.012394 (A) |

- [M] **Exceptions** (C2): Q_B and K_B have gradient rms ≈ 2.6e-8 and ≈ 4.6e-8 (≈ 2.6·eps and 4.6·eps) and take sub-lr steps, with
  rms/lr 0.507 / 0.623 at moved = 1.0 (max/lr 0.997 / 0.994). Q_A and K_A have zero gradient and move by
  decay only at A (rms/lr 2.2e-6) and not at all at B. Revision 1's "within 3%" and "rms/lr 0.73–1.0, max ≈
  1 in every family" are limited to the families in the table above.
- [D] **The per-group clip at 1.0 bounds the gradient norm, not the parameter step.** From step 2 on,
  clipping matters only through the relative weighting of g₁ and g₂ inside m̂ and v̂.

### 2.2 Loss response is non-proportional
- [M] Same 32 origins, eval mode, point loss: 1.0555 → 11.603 (A) and → 6.021 (B). Monitor: 1.1429 →
  11.746 (A) and → 5.295 (B).
- [D] The B/A increase ratio is 0.471 (subset) and 0.392 (monitor). As a **two-point descriptive exponent**
  (one seed, 32 origins, step ratio exactly 10), p = 0.33 and 0.41. A curvature-dominated quadratic would
  give p = 2. Both steps lie far outside the local-quadratic regime.
- [M/D] The predicted means after u1, written as |mean over the 32 origins| / RMS / cross-origin std, where
  std = √(RMS² − mean²):

  | state | abs mean | RMS | std |
  |---|---|---|---|
  | before | 0.18–0.28 | 0.97–1.11 | 0.94–1.08 |
  | A after | 0.36–0.99 | 3.81–6.69 | 3.74–6.68 |
  | B after | 0.51–0.70 | 3.28–4.64 | 3.20–4.60 |

  The **cross-origin spread grows about 3–7×**, while the mean stays O(1). Ten times the step gives
  only about 1.2–1.45× the spread. BTC and ETH have nearly equal RMS per horizon at the same origins (A
  4.07/4.03, 6.69/6.66, 3.86/3.81). That equalization is **between assets**, not across origins.

### 2.3 Mechanism hypotheses (not established; re-ranked per C3)
- **H1 (revision 1, "common-mode collapse through LayerNorm"): contradicted and withdrawn.** Collapse
  across samples predicts RMS ≈ |mean|. The data show RMS ≫ |mean| (section 2.2).
- **H1′, per-origin-signed amplification through the input projection** (open, not leading by evidence):
  - [D] On step 1, |Δpre_i| ≤ lr·‖x‖₁ exactly. Only ≤ about 7,920 non-constant value columns carry signal,
    and E|x| ≤ 1 under unit variance (an assumption), so ‖x‖₁ ≲ 7,000–7,900. The initial preactivation
    std is ≈ 0.001·√8800 ≈ 0.094 rather than the docstring's 0.133, because the flags are mostly zero.
  - [H] If the sign pattern sign(G_ij) aligns with a feature direction c_j shared across origins, and each
    origin b loads on it with a coefficient a_b that varies in sign and size (for example the market regime
    in that window), then Δpre_b ≈ lr·a_b·‖c‖₁·(row pattern).
  - [H] This would produce outputs that spread across origins with a small mean, a near-equal response for
    BTC and ETH at the same origin (shared a_b), and saturation once |Δpre| exceeds σ_pre, because
    LayerNorm bounds the magnitude of the representation, not its sign. This would be consistent with all three observations; it is not confirmed by them.
  - [S] How much of the bound is realized depends on how consistent the signs of x_bj are: 0.09σ (B) /
    0.87σ (A) for iid inputs, 1.8σ / 18σ with a shared component.
  - Testing H1′ needs per-presentation projections, i.e. recorded gradients (section 3, stage R2).
- **H2, head sign step:** [D] Δμ_b = −lr·Σ_i sign(G_i)·h_bi, which spreads across origins with the backbone
  output h. [H] Its size is unknown (‖h‖ not recorded). It is linear in η and cannot by itself produce
  p < 1.
- **H3, LoRA Q/K:** [M] ‖ΔW‖ is 0.112 / 0.069 at A. [H] Probably minor, since attention over two tokens can
  only re-weight between them.
- **H4, update 2 partly reverses update 1:** [M] A u2 rms/lr is 0.527 and the loss drops sharply at u2.
  [H] This fits a sign reversal of g₂ relative to g₁. Update cosines were not recorded (**UNMEASURED**).
- **Open residual:** the source of the saturation (p < 1) together with the growing cross-origin spread is
  not established. No hypothesis above is confirmed.

### 2.4 Candidate policy (proposal only; not implemented; nothing to launch)
1. **Linear warm-up:** lr_k = lr·min(1, k/N_w). N_w comes from the first-step bound lr₁·‖x‖₁ ≤ κ·σ_pre. With
   κ = 0.1, σ_pre ≈ 0.094 and ‖x‖₁ ≈ 7,000, lr₁ ≲ 1.3e-6 and N_w ≈ 220 at 3e-4. These are placeholders until
   the data role measures ‖x‖₁ and σ_pre. Warm-up alone does not cover the rare-event steps of up to 3.16·lr
   (C6) once it ends.
2. **Per-tensor per-update delta cap (main element; revised per C7).** Revision 1 capped the family:
   ‖Δθ_f‖ ≤ τ·‖θ_f‖. The encoder's ‖θ‖ = 103.3 is 98% the LayerNorm ones, so τ = 2e-4 meant an **absolute
   cap of about 0.021** on the whole 100.6M-element family. That is about 10× below B's measured step
   (0.218) and about 100× below A's (2.18), and it would mostly throttle the input projection through a norm
   that it barely contributes to. Revised candidate:
   - each matrix tensor t: ‖Δθ_t‖ ≤ max(τ_rel·‖θ_t‖, δ_abs,t);
   - LayerNorm weights and biases, and zero-initialized tensors (LoRA B, biases): explicit absolute caps
     δ_abs,t;
   - `input_projection` optionally also gets a row-wise functional cap
     Σ_j |ΔW_ij|·mean_b|x_bj| ≤ κ·σ_pre.

   Every threshold is to be set in review from the replay (section 3). None is proposed as final.
3. **Keep the gradient clip** as a numerical guard, documented as a gradient-norm bound only.
4. **Alternative, reviewed separately:** fan-in-aware Adam lr for `input_projection`.
5. **Instrumentation for any test:**
   - per-tensor zero-grad, moved and zero-weight counts;
   - decay-only versus gradient motion;
   - realized cap and warm-up factors per tensor;
   - Δpre statistics on a fixed FIT probe;
   - cosine between consecutive per-tensor updates.

## 3. Design: CPU-only replay check of the warm-up plus delta-cap proposal (not run)

**Purpose.** Before any GPU test, check on CPU that the candidate policy:
- (a) is implemented as specified;
- (b) bounds the first-step and rare-event parameter changes and the input-path functional change by the
  intended amounts;
- (c) does not throttle the wrong tensors (the C7 failure mode);
- (d) on a tiny surrogate, removes the step-1 blow-up mechanism without stalling optimization.

This checks optimization mechanics only. It makes **no forecasting claim**, and no result from it may be
cited as predictive evidence.

**Inputs the data role must supply** (CPU read of the approved FIT store; small tensors only; no raw feature
arrays leave the data role):

| id | content | shape / dtype | binds to |
|---|---|---|---|
| I1 | per column, number of the 512 presentations with a nonzero input, batch 1 and batch 2 | 2 × [17600] int32 | batch hashes `086a54ea…`, `800a2d69…`, store data/preprocessing hashes |
| I2 | per column, the number of distinct values across presentations (or a constant flag) | 2 × [17600] int32 | same |
| I3 | per column, mean\|x\| and mean x² over the 512 presentations | 2 × 2 × [17600] float32 | same |
| I4 | per presentation, ‖x‖₁ and ‖x‖₂ | 2 × 2 × [512] float32 | same |
| I5 | a manifest: sha256 of I1–I4, the producing code sha, the store hashes, the actor | JSON | — |

That is about 1 MB in total. I1 also discharges the section 1.6 measurement.

**Recorded gradients:** none exist (**UNMEASURED**). The design therefore has two stages:
- **R1 (needs only I1–I5 plus the manifest):** recorded-statistics replay. Synthetic gradients are built
  with the measured zero-column pattern (I1), exact zeros where the input is zero, and per-family post-clip
  norms equal to the [M] manifest values (encoder 0.997, identity 7.4e-4, token_norm 1.3e-3, Q_B 3.3e-5, K_B
  3.0e-5, mean 0.075, variance 1.0). Elements outside zero columns are drawn so that the eps regime matches
  the measured step statistics (mean-square step/lr 0.942 among moved encoder elements, rms ≈ 0.970; Q_B/K_B rms/lr 0.507/0.623).
- **R2 (only after a separately reviewed and approved GPU run that records them):** the clipped per-tensor
  gradients of updates 1–2 (`input_projection` ≈ 360 MB fp32) as scratch artifacts outside Git, then the
  same replay with real gradients. This stage alone can test H1′, through per-presentation Δpre on the I4
  inputs.

**Components (all in a scratch script; no trainer or launcher edit):**
- **C-opt:** a reference wrapper around `torch.optim.AdamW` with the exact preset. It computes the Adam
  update per tensor, applies warm-up and the per-tensor cap, and keeps decoupled decay separate. It is used
  on CPU fp32 masters at the **real encoder shapes** (100.6M params, about 1.6 GB with Adam state;
  CPU-feasible).
- **C-init:** a CPU reconstruction of the seed-7 initial trainables, accepted only if it reproduces
  `initial_trainables_sha256` `9a67e694…`. If construction RNG order makes that impossible, use a fresh init
  with the same rules and mark every result "init not bound".
- **C-tiny:** a surrogate built for the replay:
  - a scaled HistoryEncoder (88 buckets × 20 = 1,760 inputs → 256 → 64 → 256) that keeps the per-bucket
    channel structure, including the never-set flags and constant width columns;
  - a zero-column pattern subsampled from I1;
  - the same LayerNorms;
  - a two-token, two-layer transformer stand-in with rank-8 LoRA on Q/K (B zero-initialized);
  - a mean-variance head;
  - synthetic, autocorrelated, regime-signed inputs (a per-origin coefficient a_b) with rare missingness,
    and synthetic targets.

**Checks and pass/fail criteria** (thresholds marked † are review-set placeholders):

| check | stage | pass if | fail if |
|---|---|---|---|
| K1 accounting | I1 directly (not C-opt; synthetic gradients would make the non-column part circular) | hard bounds 5,120·Z₁ ≤ 44,461,063 and 5,120·Z₁₂ ≤ 42,429,906 hold; excess E reported; E ≤ 1,474,560 plus any population named in advance; column split agrees with the structural counts | a bound is violated, E exceeds the allowance, or the split contradicts the structural counts: attribution in §1.4 refuted |
| K2 decay semantics | R1 | with no policy, the A rate moves all nonzero zero-gradient elements and the B rate none | otherwise |
| K3 warm-up | R1 | the realized lr factor equals min(1, k/N_w) per group to fp64 precision | otherwise |
| K4 per-tensor cap | R1 | for every tensor and step, ‖Δθ_t‖ ≤ cap_t·(1 + 1e-6), and uncapped tensors are bit-identical to plain AdamW | any violation |
| K5 no wrong throttling (C7) | R1 | no tensor's realized scale factor is < 0.1†× its intended value; the report lists each tensor's factor, and `input_projection` is not capped through LayerNorm-dominated norms | the cap binds `input_projection` ≥ 10×† harder than its own per-tensor setting, or any family-level aggregation is used |
| K6 rare-event | R1 | a column that first becomes nonzero at k ∈ {2, 10, 100, 1,000} gets ‖Δ‖ ≤ its cap (no-policy reference reproduces 0.744 / 0.484 / 0.976 / 2.51·lr) | step exceeds cap, or reference mismatch > 1e-3 |
| K7 functional bound | R1 | worst-case first-step \|Δpre_i\| ≤ lr_eff·max_b ‖x_b‖₁ (from I4) ≤ κ†·σ_pre, with σ_pre ≈ 0.001·√(Σ_j mean x_j²) (I3) | bound > κ·σ_pre at the chosen N_w and caps |
| K8 surrogate blow-up | C-tiny | same-example loss increase after step 1 under the policy ≤ 10%† of the no-policy increase at the A rate, over 5 seeds | > 10%† in any seed |
| K9 surrogate no-stall | C-tiny | after 50† updates under the policy, the surrogate's synthetic FIT loss is below its initial value in ≥ 4/5 seeds | otherwise (the policy is too restrictive) |
| K10 H1′ probe | R2 only | reported, not pass/fail: per-presentation Δpre projections vs a_b-like structure | — |

**Limits:**
- R1 gradients are synthetic with matched statistics. Their signs and cross-element structure are not the
  real ones, so K7 is a bound and K1–K6 test mechanics only.
- C-tiny has no Phi-4 curvature, no real features and no real targets. K8 and K9 show only whether the policy
  removes the sign-step mechanism in a stand-in.
- R2 is open loop: gradients after a policy-modified step differ from the recorded ones, so only the first
  steps are validated. Phi-4 loss is not measurable on CPU.
- Everything is one recorded seed and batch pair, with host reliability unresolved.
- Passing K1–K9 justifies proposing a reviewed GPU test. It does not justify changing rates, warm-up or
  clipping (diagnostic QA C2).

## 4. Changes in revisions 2 and 3 (per `docs/QA_PAIR_UPDATE_ANALYSIS.md`)

- **C1:**
  - Added the structural columns: 1,760 never-set channel-7/8 flags, 592 exact-zero width values and 288
    near-constant width values. That gives 11.97% structurally zero and a 47.79% ceiling; the 44.77%
    comparison is removed.
  - Implied maskable-flag columns with missingness are now about 708–709 (B u1) and about 1,105 (B u2),
    replacing 116 and 513.
  - Removed "value columns zero only if all missing" and "nearly all flags".
  - The per-column count is stated as UNMEASURED and pending the data role (§1.4–1.6, Summary 2).
- **C2:** limited the lr·√N and rms/lr ≈ 1 claims to families with |g| ≫ eps, and cited Q_B/K_B (0.507 /
  0.623) and Q_A/K_A as exceptions (§2.1, Summary 3).
- **C3:** added the evidence that predicted-mean spread grows rather than collapsing. Withdrew H1, restated
  the common-mode observation as between assets, introduced H1′ as open, and listed the open saturation
  residual (§2.2–2.3).
- **C4:** split the label: hashes and norms [M], bitwise identity inferred; the zero-column set does not
  depend on bitwise determinism (§1.3c).
- **C5:** the near-constant channel-8 columns are named as an [H] candidate for the remainders and A
  residuals, and the cancellation wording is fixed to (0.5, 1.5) ulp (§1.4).
- **C6:** rare-event step growth up to 3.16·lr, with a table (§1.5).
- **C7:** the family-relative cap is replaced by per-tensor caps, with the ≈ 0.021 absolute-cap caveat (§2.4)
  and replay checks K4/K5 (§3).
- **Also:** σ_pre corrected to ≈ 0.094 (flags mostly zero) and the ‖x‖₁ estimate bounded by ≤ about 7,920
  non-constant value columns.
- **Script:** `scratch/update_analysis.py` gained `structural_columns_section`,
  `prediction_dispersion_section`, `family_amplitude_section` and `rare_event_step_section`. It still reads
  only the manifest, plus constants copied from code.

**Revision 3 (per the revision-2 review, N1–N4):**
- **N1:** K1 and §1.6 now use hard bounds from I1, report the excess E and allow up to 1,474,560 non-column
  unmoved elements plus any population named in advance. "Remainder below 5,120" is dropped. K1 no longer
  runs through C-opt on synthetic gradients.
- **N2:** the encoder grad rms/eps is labelled as 9,940 over all elements (≈ 13,300 over the moved set);
  0.942 is labelled as a mean square (rms ≈ 0.970); K_B's gradient rms is ≈ 4.6e-8, not 2.6e-8.
- **N3:** the B u2 row now says zero columns are the intersection of the two batches and missingness is the
  union.
- **N4:** H1′ says "would be consistent with", not "match".

**Still unresolved:**
- the data-dependent ~32% (per-column count UNMEASURED);
- the A residuals and B remainders (candidate only);
- the cause of the saturation together with spread growth (H1′ open);
- update cosines (UNMEASURED);
- whether C-init can reproduce `initial_trainables_sha256`;
- host reliability.
