# Independent actual telemetry verification QA

**PASS for this single bounded scratch verification.** Three complete effective updates28–30, checkpoint state30 and telemetry/cleanup evidence satisfy the reviewed systems scope. This does not promote scratch progress, establish predictive skill, renew production budgets or authorize production continuation.

- task_id: `ltc-highres-telemetry-process-results-qa`
- review_of: `ltc-highres-telemetry-process-verification`
- actual_reviewer: `/root/telemetry_review`; runtime thread `01a15145-c449-76c2-8f60-fb5f6d5f118c`
- requested/observed model and effort: `gpt-6.1-sol` / `medium`, **standard** under the explicit task-scoped monitoring exception including developer admission. Logical advanced consequence floors and global policy remain unchanged. This results assignment explicitly reuses the independent code reviewer's thread, preserving correction context; it is not a new fresh runtime. Exact results handoff was consumed from `runs/ltc-highres/telemetry-process/results-qa.route.json`.
- Exclusive output: this report in `.worktrees/router-qa`; no shared STATUS/source changes. Read-only producer artifacts came from `.worktrees/systems`; ROOT evidence came from `runs/ltc-highres/telemetry-process`.

## Scope and binding

Reviewed producer report `docs/LTC_GPU_TELEMETRY_VERIFICATION.md` SHA256 **cb76c296e9ab14bd511f15392e8315a47d3cd394acbe7b6b6a00183c6ca5f8e4** matched exactly. Final five source hashes matched the code receipt and actual source, and receipt/report/fixed host bindings were independently verified. Fixed host SHA256 remains `2144143eb43a362366cd09a8c010f9be4a5928aa889b485e1a446f8918989bf4`; code report SHA256 `85cb47f68bba997c950ec49758b0c4133c8d602d18c7b83454683adf93728397`. Initial code FAIL and bounded corrections remain archived; old production failure QA was not repeated.

Exact artifact SHA256 values (paths relative to their indicated directories):

| Directory / artifact | SHA256 |
|---|---|
| WORK/runs/ltc-highres-telemetry-process/verification/verification.json | 39a2696bdec5248276de66a11362a6ecc060c9a284e24bec919955d04b496a0c |
| same/completed-updates.json | 13bebf8d08caa8750349f5edcedba4938796764f08262933b6b9197a0a3a8387 |
| OUT/verification-execution.json | 4d93161d56f48efdd9fdbc51a8b0e7571b340336d592cae0d6a2ca56ba82a397 |
| OUT/verification-cleanup.json | e69c95edea12e4fd1e99ac017897e4761ce50686f50f6ae0ffbe937b57feb8a1 |
| OUT/verification.identity.json | d19a1f670c28146c53073e07e408270d97d69a8d4bec728d223b06af07dcc53e |
| OUT/verification.route.json | 71d868eb0761f7ed0b9918270cd2b7f4e94bd1d1a350cc2f0ec5443acb91f13e |
| OUT/code-qa-receipt.json | 918b5df89a068084bc76a4fdee46cf2ff37f96e8c8466b8235dc28c728da3863 |

Checkpoint inspection used CPU memory-mapped `telemetry-scratch.pt` and `original-cp27.pt`; no additional checkpoint/model-weight hash scan was run. Production unchanged-hash claims below use the saved cleanup receipt and prior pins, not a new independent production-file digest scan.

## Independent recomputation

All2336 saved records have exact consecutive sequence1–2336, received status, nonregressing request/completion/consumer clocks, valid memory integers and correctly bounded acquisition durations. Request <= completion <= publication-start <= first consumer observation holds for every record. No old record timestamp is refreshed by consumer/heartbeat events. Zero acquisition errors and all samples satisfy the11100MiB conservative cap.

| Measurement recomputed from raw records | Result |
|---|---:|
| Maximum query duration | 0.208729509s |
| Maximum consecutive successful completion gap | 0.424183238s |
| Maximum first-consumption receipt age | 0.542920950s |
| Maximum publication-start to consumer upper bound | 0.542890783s |
| Maximum previous completion to next record's first consumption | 0.679122194s |
| Peak reported used memory | 9711MiB |
| Peak total minus actual free | 10171MiB |
| Minimum actual free | 2056MiB |

The fourth measurement includes publication and consumer scheduling delay; it is not exact atomic-rename latency. Repeated guard-call times are not logged, so neither first-consumption age nor the fifth conservative inter-consumption bound is an exact maximum age at every check. The3s live freshness gate remains enforced by reviewed code. Final retained postcommit status bounds the last numbered record: completion292623.686516917, publication-start292623.686537876, postcommit status292623.686902843, first consumer292623.695783869; final diagnostic age0.026926170s. Terminal fresh acquisition passed. Earlier individual postcommit statuses are not all retained. GPU measurement instant remains unknown within each acquisition interval.

The raw completed-updates list exactly matches the three arm entries. Updates28/29/30 each contain256 origins and microsteps, finite positive recorded gradients for all16 custom tensors, unchanged learning rates and no clipping. Update times61.000355/59.276616/60.397180s and checkpoint times4.927078/4.822162/4.539811s match the producer report. All three reported interval headroom checks pass; the full raw stream independently has2056MiB minimum free. Postload230.448802s is below600s, harness total374.500831s below1200s. Host receipt records exit0 with the exact locked fixed-harness command; its outer command elapsed time includes interpreter/launcher overhead and is distinct from harness timing.

CPU checkpoint inspection independently verified state30 with offset/examples/microsteps7680, original state27 offset6912, identical13116-row permutation, its seed7 reconstruction and recorded permutation hash, and the first256 continuation origins. Valid-cell counter increase equals the three recorded update counts. All16 saved custom tensors are FP32/finite and changed from CP27; all16 AdamW moment states are finite with step30. Optimizer transport metadata, verification-only identity and reviewed source scope match. Original immutable identity, execution contract, historical budget, dev events and best_update26 remain unchanged; pending_dev and selected are false. Source budget remains started5714.359460475/train_end11827.301332973/overall_end13764.359460475. No old window was renewed.

Python/NumPy/CPU-torch RNG states were accepted by independent CPU generators. A nonempty one-device uint8 CUDA RNG state is saved. The reviewed strict restore path and actual run report record final state30 reload PASS, but this reviewer performed no GPU RNG replay or model reconstruction. Frozen-before and frozen-after evidence matches exactly: `dce0a6bae79aecec4085dd026f8a2599022e427b6f2fd5ce811f9f60dd04ecde`. This compares recorded runtime fingerprints; no new backbone fingerprint was computed.

Worker PID1539859 and launcher PID1539182 are currently absent; reviewer independently acquired and released the canonical ROOT/.gpu.lock nonblocking. Saved cleanup evidence reports host GPU compute query exit0/no rows and child normal SIGTERM exit-15. No new driver query or GPU job was launched by QA. Cleanup receipt production latest27 digest `44000843118204ce0ce798d5992e9bb788a5df0c7dcab38630ae63548d0dd6d6` and best26 digest `bf327b39b53d306b28267cebb22d78991e51f7fc07b13f4df3cb1434ab6bd3b6` agree with the source/prior authorization pins.

## Commands, limits and readiness

Commands ran in `.worktrees/router-qa`: targeted `cat`/`rg`/`sed` reads, then CPU-only inline Python with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 ROOT/.venv-backbone/bin/python -`, explicit producer import path, JSON/SHA256 validation, independent raw-stream arithmetic, `torch.load(..., map_location='cpu', mmap=True)`, generator-state validation, tensor checks and nonblocking flock. Both checkpoint inspection and complete independent recomputation exited0. No source, model weights, production files or data were changed; no paid call, training, model reconstruction or old-failure re-review occurred.

No blocking finding remains for this bounded evidence. The process sampler crossed the previous microstep57 failure boundary and completed three full updates/checkpoints in one session. One run does not prove indefinite reliability, sampled memory can miss brief spikes, and the underlying old failure cause remains unconfirmed. Scratch update30 is not production progress. Existing consumed production continuation still pins old source/contract hashes and a single-use output, so it cannot be reused. A production restart requires a separately explicit new window with reviewed current source/contract binding. No forecast, calibration, holdout, selection, profitability or promotion claim follows from this PASS.
