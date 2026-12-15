# LTC telemetry scratch verification

Task `ltc-highres-telemetry-process-verification` completed its single approved
locked GPU session with exit0 and PASS. This is bounded systems evidence; it
establishes neither predictive performance nor authorization for production
continuation. Actual systems worker `/root/telemetry_systems` ran
`gpt-6.1-sol` at medium reasoning, observed from genuine runtime session
`01a15141-825d-7d32-b52c-3ac2f54e8cc1`, client0.163.0. Routing source was
`fallback:no_key`, provider attempts0; no paid request or retry occurred.

Independent code reviewer `/root/telemetry_review` returned attempt1 FAIL for a
concurrent guard sequence-cursor race and a publication timestamp sampled before
commit. Exact attempt1 report/source artifacts remain in
`runs/ltc-highres/telemetry-process/attempt1/`. The same task's bounded
`retry_new_evidence` corrected only these findings. Revised code QA PASS and
formal signed approval preceded this GPU session. The current user explicitly
allowed standard independent monitoring review including developer-admission
QA; requested and observed identities were recorded separately, with global
policy/floors unchanged. Exact five source hashes and fixed host binding are in
`code-qa-receipt.json`; host SHA256 is
`2144143eb43a362366cd09a8c010f9be4a5928aa889b485e1a446f8918989bf4`.
The old failure QA was reused, not repeated.

The approved command was the fixed
`ROOT/.venv-backbone/bin/python ROOT/runs/ltc-highres/telemetry-process/approved_verification_once.py`.
Its normal supported host approval preceded execution through canonical
`scripts/gpu_job.py` and shared `ROOT/.gpu.lock`. The single session allowed
600s after model load and1200s overall, including cleanup reserve. Observed
postload duration was230.448802s; overall374.500831s. Model loading measured
89.545498s and was excluded from the postload budget. The run retained original
integrity/source/schedule/data checks, allocator tightening,11100MiB conservative
cap,3s freshness,2s query timeout and512MiB sampled minimum headroom.

The fixed scratch harness restored immutable CP27, sampler permutation and RNG,
then used the unchanged real next768 origins, seed7, microbatch1,
effectivebatch256, native GPU gradient accumulation, FP32 CPU AdamW parameters,
losses, learning rates and precision. Each complete update committed only to the
new scratch directory:

| Scratch update | Update seconds | Checkpoint seconds |
| --- | ---: | ---: |
| 28 | 61.000355 | 4.927078 |
| 29 | 59.276616 | 4.822162 |
| 30 | 60.397180 | 4.539811 |

Strict restoration of the final scratch checkpoint passed at update30,
offset7680. All required gradients were present/finite, no backbone gradient
appeared, and frozen backbone fingerprints matched exactly before/after:
`dce0a6bae79aecec4085dd026f8a2599022e427b6f2fd5ce811f9f60dd04ecde`.
No DEV/validation/holdout scoring, selection or production promotion ran.

The stopped sampler contained2336 genuine consecutive successful query records
and zero errors. Maximum query duration was0.208730s; maximum gap between
successful query completions0.424183s. Maximum measured age at a record's first
consumer observation was0.542921s. This is not the exact maximum age at every
guard call: those call times were not logged. Maximum publication-start to
consumer-observation upper bound was0.542891s; it includes publication and
consumer delay and is not exact publication duration. GPU measurement time
remains unknown within each request/completion interval.

Sampled peak reported used memory was9711MiB; peak conservative total minus
actual free was10171MiB, below11100MiB. Minimum observed actual free was2056MiB,
including all three update intervals, above512MiB. These sampled observations
can miss brief spikes and do not constitute a global device allocation limit.
All final-schema timings came from genuine acquisition sequences; neither
heartbeat nor consumer observation refreshed an old measurement.

Terminal fresh post-GPU acquisition passed. Final sequence2336 completed at
monotonic292623.686516917; its publication started292623.686537876,
postcommit worker status/heartbeat was292623.686902843, and its first consumer
observation292623.695783869. Diagnostics at292623.713443087 reported receipt
age0.026926s, no query in flight and no errors. Normal sampler termination
reported child exit-15 (SIGTERM). The worker PID1539859 and GPU launcher
PID1539182 no longer existed, the shared lock was independently reacquired and
released, and the read-only host GPU compute query returned no rows. An initial
sandbox query could not access the driver; the exact supported read-only host
query succeeded. No additional GPU job was launched for cleanup.

Production source CP27/latest remains SHA256
`44000843118204ce0ce798d5992e9bb788a5df0c7dcab38630ae63548d0dd6d6`.
Selected best26 remains
`bf327b39b53d306b28267cebb22d78991e51f7fc07b13f4df3cb1434ab6bd3b6`,
matching the prior continuation authorization. Historical source budgets were
preserved exactly: started5714.359460475, train_end11827.301332973,
overall_end13764.359460475. The scratch600s window never renewed those windows
or remaining production accounting. Scratch update30 is not production progress.

The earlier production failure's underlying scheduler/GIL/driver cause remains
unconfirmed. This successful process-based run crossed the former microstep57
failure boundary and exercised complete gradients, CPU AdamW and checkpoints;
a single run does not prove indefinite reliability. The existing consumed
production continuation plan still binds old source/telemetry-contract hashes
and a single-use output. Do not reuse or bypass it. Any production restart needs
an explicit new window and reviewed source/contract binding outside this scope.

Primary evidence in the systems worktree:
`runs/ltc-highres-telemetry-process/verification/verification.json`,
`completed-updates.json`, and `telemetry-scratch.pt`. Root evidence under
`runs/ltc-highres/telemetry-process/`: `verification-execution.json`,
`verification-job.log`, `verification-summary.json`, `verification-cleanup.json`,
`verification.route.json`, `verification.identity.json`, final code receipt and
frozen producer hashes. Focused CPU checks were55 PASS; code review reused them
and independently checked both corrections without repeating old failure QA.
Independent verification-results QA remains pending at report completion.
