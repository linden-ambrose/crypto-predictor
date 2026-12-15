# Independent QA: exact high-resolution LTC model

Outcome: **PASS for bounded CPU implementation correctness** (2026-10-14).
No blocking finding in this reviewed model scope. This is not official Phi-4
runtime feasibility, predictive performance, or authorization for fitting.

## Task and identity

QA task `ltc-highres-qa-model` reviews producer task `ltc-highres-model` in isolated
`/home/linde/Desktop/crypto-predictor/.worktrees/router-qa`. Report ownership was
registered before execution. Reviewer did not author or change producer source.

Root live-GLiDE route admitted requested `gpt-6.1-sol`, medium reasoning. Actual
identity communicated by the overseer: STANDARD `gpt-6.1-sol`, medium. This uses
the current user-authorized exact high-resolution representation STANDARD
review/developer admission exception; global advanced floors remain unchanged.
It is not an advanced review. Independently available runtime identity metadata
was not supplied to this worker; the overseer's observation is stated separately
from the request. No GPU jobs, dependency changes, new agents or orders occurred.
The overseer alone maintains shared status.

Frozen SHA-256:

| File | SHA-256 |
| --- | --- |
| `crypto_predictor/highres_model.py` | `900e60d9cc17c839ed59951faa75049c3addde3bae297c7205c31eff25525bed` |
| `tests/test_highres_model.py` | `34468ec24280236467c281b28d710ade1b130b8d9fc0220c9b47d5e2286abe16` |
| shared `crypto_predictor/highres_contracts.py` | `3491b88ba8897abb65557097410cf21d1f965fdb8685aa3865985d103c785113` |

Hashes match the final producer scope supplied at admission. Reviewed model/test
source and referenced `mean_variance.py`, root high-resolution interfaces and
shared contract. Applicable AGENTS/architecture/workflow instructions were read
on this review thread and remain in force.

## Evidence and acceptance

Producer command evidence reused from
`.worktrees/learned-model/runs/ltc-highres-model/tests.log`: **4 passed in 11.20 s**,
with no skipped full-size gate in the final log. The source test performs a real
CPU full-size forward/backward and Adam step, not merely a meta shape fixture.
Every trainable parameter has finite nonzero total-loss gradients; encoder
parameters update, the frozen backbone parameter fingerprint remains exact,
and uncertainty-only backward leaves encoder/query/identity/mean head gradients
absent. Custom checkpoint restoration reproduces predictions exactly. Restoring
Adam state reproduces the uninterrupted next-step outputs and sampled encoder
weights exactly, and optimizer steps equal two. The fake frozen causal backbone
is explicitly a correctness fixture.

Independent additional command (review worktree; exit 0; CPU only):

```text
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. /home/linde/Desktop/crypto-predictor/.venv-gpu/bin/python /home/linde/Desktop/crypto-predictor/runs/ltc-highres/qa-model/independent_check.py
```

Artifacts: `runs/ltc-highres/qa-model/independent_check.py` and `checks.log`.
Independent arithmetic counts 100,629,504 encoder parameters; meta construction
confirms the count and separate inner/final affine LayerNorm parameters.
Independent torch flatten parity verifies bucket-major ten values then ten flags,
17,600 inputs, masked Inf removal, and observed NaN rejection. Independent seed
837 head checks show uncertainty gradients reach only the variance branch, while
point gradients reach features/mean and leave variance unchanged.

Source and actual producer tests confirm exact encoder:
`u = GELU(Linear17600to5120(x))`, then
`FinalLN(u + Linear1024to5120(GELU(Linear5120to1024(InnerLN(u)))))`.
FP32 encoder parameters occupy 402,518,016 bytes. Initialization uses input std
`.001`, residual output std `1e-5`, zero linear biases and distinct default affine
LayerNorms. Initialization assumptions are explicitly not measured feature
statistics. There is no shrinkage, token repetition or capacity substitution.

The model adds a trainable single-row LTC identity embedding to the history token,
default initialized with std `.02`; an explicitly supplied finite LTC vector is
copied instead. A separate learned query follows history. Exactly two embeddings
are passed with an all-ones two-position attention mask to the bare backbone;
its native causal attention supplies history access to the last query. Readout
uses only the last hidden state. Hidden size must be 5120 and a vocabulary-output
embedding is rejected. `use_cache=False` is passed per call and configured when
available. Frozen backbone parameters retain the differentiable input path:
there is no surrounding no-grad or detach on history/backbone activations.
The existing head alone detaches uncertainty features and residual targets.
Three horizons remain 3/24/168 hours.

Checkpoint metadata records layout hash, exact encoder capacity, formula,
initialization, identity and token sequence. Normalization remains externally
fit-only; metadata explicitly requires persisted scaler and target scales with
checkpoints. This model module does not implement the training checkpoint/data
provenance loader, and the later systems integration must persist/validate those
external references and frozen-backbone identity. CPU test payloads do not stand
in for a full production checkpoint manifest.

## Limits and next bounded milestone

Only CPU/fake-backbone correctness passed. Native official Phi-4 causal execution,
NF4/BF16 dtype/device placement, full encoder Adam peak memory, full-step runtime,
shared GPU lock and external host-stop receipt need the separately authorized
systems probe. No official weights were loaded here and no GPU work occurred.
Data causality/real-cache coverage and feature persistence integrity have their
own independent gates; model PASS does not clear them. No actual holdout data
was accessed and no predictive or profitability claim is made.

Relevant model, head or contract changes invalidate affected review and require
new exact hashes and renewed checks. Next milestone: keep the systems probe
blocked until all independent data/features/model gates and explicit probe
admission/permission requirements are satisfied.
