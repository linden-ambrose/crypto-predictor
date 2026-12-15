# Independent QA: actual exact-encoder Phi-4 GPU artifacts

Outcome: **PASS for the two bounded measured systems probes** (2026-10-14).
The exact encoder/frozen official Phi-4 path completed measured training steps and
checkpoint reload/resume. This is not predictive performance, long-fit stability,
a profitability claim or authorization for another GPU job/full fit.

## Assignment, identity and frozen scope

Task `ltc-highres-qa-gpu`, reviewing completed synthetic and real probe artifacts;
owned report reserved before execution. Worktree
`/home/linde/Desktop/crypto-predictor/.worktrees/router-qa`. Reviewer wrote only this
report and launched no GPU, provider request, fit or repeated old test suite.

Live GLiDE recommendation standard/qa/single/none; logical advanced QA floor
remains unchanged. Requested and overseer-observed actual reviewer identity is
STANDARD `gpt-6.1-sol`, medium under the formally registered current exact
high-resolution user exception. This is not advanced review. Execution route JSON
snapshots separately show requested `gpt-6.1-sol`/medium and effective standard;
their actual model/effort fields remain null. Existing systems runtime identity
record supplies the separately observed worker identity, rather than inferring
runtime identity from requested model. Independent runtime telemetry for this
reviewer was not supplied.

Approved unchanged source reused: probe
`792901258e4e5e5fa279b5cd39791576a980db9fe071f5195695d2a7575c113c`, model
`900e60d9cc17c839ed59951faa75049c3addde3bae297c7205c31eff25525bed`, features
`a6f6bde6c279248ba2d29424344f2312d7e9ccdef998b3bfc3f22b5743621993`, shared
contract `3491b88ba8897abb65557097410cf21d1f965fdb8685aa3865985d103c785113`.
Every actual manifest source hash independently matches current systems-worktree
bytes. Prior model/loss, feature, actual-data, systems and narrow host-guard
approvals are reused; no producer source changed. Root fixed bridge/control hashes
remain `76b6d7c2329f8d61fe9031f37033ff2d0f8c95cb80f946278a9e358f413299a9`
and `81e0e1eaf8a21bf3e91645a32e26a38f5a7d1a8a26802a3cf17ab5460b43a3ee`.
Applicable AGENTS/workflow/architecture requirements remain in force.

## Actual execution and correctness evidence

Reviewed main `runs/ltc-highres/gpu-{synthetic,real}.{execution,route}.json`,
systems `runs/ltc-highres/probe-{synthetic,real}/manifest.json` and both actual
`custom-checkpoint.pt` files, plus producer measurement reports. Both canonical
locked commands exited0, have no timeout.json, and reference the shared root GPU
lock. QA/STOP/data/synthetic receipt hashes independently match actual files.

Both actual probes use official microsoft/phi-4 revision
`2db69c1c3e91a05d2c64a3185acfbaf36f744e25`, bare hidden-state loading and 160
unique verified NF4/double-quantized BF16 CUDA modules. The recorded full-current
SHA verification manifest matches the prior independently reviewed official
manifest, including all six safetensors shards totaling29,319,042,992 bytes. The
approved executed code verifies every current file hash before loading; this
review inspected that evidence and did not independently reread29GB of shards.

Actual input is [1,880,10] plus missing flags, flattened17600. Exact model execution
requires two backbone hidden positions: history plus learned LTC query, last query
readout; successful forward validates that contract. CPU inspection of saved actual
encoder weights independently counts **100,629,504 FP32 parameters**. There is no
input/capacity reduction, offload, precision substitution, vocabulary projection
or KV cache in the reviewed path.

All recorded custom gradients and sampled update-prefix norms are finite and
strictly positive for each of sixteen named tensors in all4/12 initial steps and
both resumed steps. Prefix samples contain up to1024 elements and are not full
update-tensor norms. Frozen full parameter fingerprints agree before/after in
both probes:
`dce0a6bae79aecec4085dd026f8a2599022e427b6f2fd5ce811f9f60dd04ecde`.
This is actual measured autograd/optimizer evidence through the frozen backbone,
not a newly performed reviewer GPU replay.

Both actual checkpoints were hash/size verified and loaded with
`torch.load(..., map_location='cpu', weights_only=True)`, CUDA hidden. Independent
full CPU scans verify exactly sixteen custom FP32 tensors, all expected shapes,
finite values and no saved backbone tensors. All sixteen Adam states have the
correct parameter-shaped FP32 exp_avg/exp_avg_sq, finite values, nonnegative second
moments and nonzero moments for every parameter tensor. Individual moment elements
may be zero; no claim that every scalar was updated is made. Saved optimizer steps
are4 and12, with persisted CPU/CUDA uint8 RNG states. Metadata binds exact
layout/model/revision/source hashes and synthetic or real data/scalers/scales.
Recorded actual reload prediction error is0.0 at tolerance1e-4; recorded optimizer
counters advance4→5 and12→13, completed steps5 and13. This review does not claim
an independent new GPU prediction replay or uninterrupted CUDA trajectory
comparison. Earlier full-size CPU model QA checks exact resumed next-step parity;
that does not substitute for a new CUDA shadow trajectory.

## Independently reproduced measurements

| Measurement | Synthetic | Real fit-input |
| --- | ---: | ---: |
| Launcher overall elapsed seconds | 186.793521 | 183.291053 |
| Backbone load seconds | 85.528777 | 79.785326 |
| Recorded post-load seconds | 36.136696 | 36.791181 |
| Initial steps + resumed step | 4+1 | 12+1 |
| First complete step seconds | 1.218178 | 1.256768 |
| Mean later step seconds, excluding input IO | .218188 | .213644 |
| Steady examples/sec, including input IO | 4.577119 | 4.668335 |
| All initial-step examples/sec, including first step/IO | 2.134748 | 3.321119 |
| Peak allocated bytes | 10,429,562,368 | 10,426,301,952 |
| Peak reserved bytes | 10,737,418,240 | 10,917,773,312 |
| Sampled whole-device peak bytes | 11,439,964,160 | 11,621,367,808 |
| Physical samples/errors | 872/0 | 839/0 |
| Final reported free MiB | 858 | 686 |
| Host maximum RSS KiB | 5,847,116 | 5,823,948 |
| Actual Adam state bytes | 805,363,824 | 805,363,824 |
| Custom weights/gradients bytes each | 402,681,880 | 402,681,880 |
| Checkpoint bytes | 1,208,073,773 | 1,211,051,821 |
| Checkpoint roundtrip+resume+hash seconds | 4.017813 | 3.960398 |

Independent timestamp differences pass600-second overall cap; recorded post-load
elapsed passes300-second cap. Rates recomputed from individual actual step/IO
records match producer summaries. Real steady4.668 examples/sec excludes first
step, loading, checkpoint and finalization;13 completed examples divided by full
recorded post-load elapsed is only.353examples/sec. It is a twelve-example fit-input
window, not a representative epoch throughput measurement.

Sampler counts/order/finite memory records and sampled maxima independently
match summaries. Sampling is nominal.1s, not a guaranteed instantaneous physical
peak; observed largest gaps are.809s/.774s. Allocator and physical measures are
reported separately. nvidia-smi total includes memory outside used+free accounting;
an initial audit equality assertion was corrected to valid accounting bounds,
then all final artifact checks passed. No producer artifact failed that assertion.

Microbatch2 is correctly **rejected** in both manifests: projected free898,957,312
and716,505,088 bytes are below1,610,612,736 required. Only microbatch1 was actually
run. Real final686MiB free is tight headroom, below the preferred1–2GiB margin;
these short successes do not establish long-fit stability or larger-batch capacity.
Checkpoint roundtrip rate includes reload, resume and hash, not pure disk bandwidth.

## Real data and absence of holdout training/scoring

Actual real manifest/checkpoint data metadata equals the independently approved
complete store. Persisted means/stds match all880x10 actual scaler values exactly.
Independent fit-only RMS recalculation matches
[.012423992902684968,.033891448672334255,.08536166727994092], label counts
[13110,13086,12942] over13119 eligible fit origins and the recorded normalized
initial population variances. Missing label masks are excluded; no other
partition contributes to target scale fitting.

The exact hashed source selects first twelve fit indices only, corresponding to
2023-01-01T00:00Z through11:00Z; final same batch resumes once. Those derived rows
were independently checked against actual store partition/origin arrays. Individual
runtime row IDs are not logged, so row selection is inferred from the approved
executed source and bound store, not a separate recorded input-tensor replay.
No development/calibration/validation batch or H2 batch is permitted by that path.
All H2 availability rows still have zero targets/false labels; no H2 outcome was
scored. No interval calibration, forecast validation or broad fit occurred.

## Artifact fingerprints and review commands

| Actual artifact | SHA-256 |
| --- | --- |
| Synthetic manifest | `2563216f13fe35a2953c1790ab385a6f961b2bc410ee8beecee1536a83a383b1` |
| Synthetic checkpoint | `493f9425d657fc872f0297e64adba5b7ebfed2ecc1692faaab74fc8d48639c4b` |
| Real manifest | `3ed4b33dc41d7a61f6c0343378e8db66aadca83110ee83bfc622e7e4338f286d` |
| Real checkpoint | `13f13417b0347883b95fc9f590a6fc8632e88f52b54abac15a40f7874effcc70` |
| Synthetic execution record | `f49a47c51b58daa69af46a91cbe3b77ab41f0265ec59499cd47d7dc58561ec45` |
| Real execution record | `3935a3d72b0350d7ee0c92140163e44595a5ba370f1480fdfaa4abc87cc9dc0e` |
| Synthetic route | `566c1ac0a316428c936d11e254bbeb2303484115d9c22842db3523d9ce40f5db` |
| Real route | `4900e80d4d433a648e7b3fcec810ef731927413ebf696cd095b82dd7881002de` |
| Producer synthetic report | `4675a22516c0f332e4e161dc5028fe1289aa2e405222b4948ab6a6ed809cf393` |
| Producer real report | `e765f6081a96c7a1c1da4299cd7708f4e57c03a3414566999c10bf55166c4b55` |

Independent read-only stdin audit commands used these exact prefixes from review
worktree; full bodies/results remain in task execution records:

```text
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. /home/linde/Desktop/crypto-predictor/.venv/bin/python -
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. /home/linde/Desktop/crypto-predictor/.venv/bin/python -
```

Corrected full checkpoint/manifest audit exited0, fit-only RMS/scaler/data binding
and throughput audit exited0, and route/report fingerprints/sampler timing reads
completed. No new inference/backward/GPU run or repeated old tests were used.

No remaining blocker for declaring **bounded microbatch1 gradient/optimizer and
checkpoint feasibility**. Future training requires a separately authorized budget,
preserving data/gradient/holdout gates and measured tight-memory constraints.
