# Independent Phi4 throughput artifact QA

Outcome: **PASS — completed short-profile artifact/report correctness and proposal arithmetic only**, 2026-10-13. No blocking findings.

QA task: `ltc-phi4-profile-evidence-review`; producer task: `ltc-phi4-throughput-profile`.
Reviewer: `/root/phi4_schedule_qa`, requested and observed STANDARD `gpt-6.1-sol` / medium, distinct from systems producer `/root/phi4_schedule_systems`. Current user's exact progress/resume/selection/profile STANDARD exception applies; references main `runs/phi4-schedule/review-exception.json` and routed `ltc-phi4-profile-evidence-review.route.json`. Runtime confirmation/registration belongs to overseer; no advanced identity claimed; global floors unchanged. Producer requested/observed identities were separately verified in `implementation.identity.json`; route preparation fields that remain null are not actual execution identity evidence.

## Exact reviewed artifacts

| Artifact | SHA256 |
| --- | --- |
| Producer `docs/PHI4_THROUGHPUT.md` | `7cc66d2bcb442f2ef24fd015b5a907f6def40beef0c660de67f1a7658e38cc15` |
| Main `runs/phi4-schedule/profile/summary.json` | `dd4ef8e23a3ae8f688bc6ec358b9df5e93c68d003791c9f3e759e844a68d0f61` |
| Main `runs/phi4-schedule/profile-execution.json` | `b27b469fcc87d5181429baa0f03ac0088f66dba8222607a5bf2391cae78725e5` |
| Source `crypto_predictor/phi4_schedule.py` | `9d103e75c4068bd0aa8c15c16c9e14881203f9407ea36536828b2dcab2b8836e` |
| Tests `tests/test_phi4_schedule.py` | `49094e97c8c9a73bcaf54d31defa8434b9a677a7d6a639be69cd5fd626f76a05` |
| Main ignored `runs/phi4-schedule/approved_profile_once.py` | `59c9d1b281eb13e86dbde30fbcda0c42bdcab4709a1ee38cc7a7cbee94056a1d` |
| Proposal `docs/experiments/PHI4_NEXT_RUN.md` | `0f31b5575b105c54a515e80c77c860f17e59a18783511502cfb4960b70c9e7fd` |

Reviewed main `profile/progress.jsonl`, `profile.route.json`, `profile-job.log`, execution and identity records, exact summary and producer report; source/bridge review reused `docs/QA_PHI4_SCHEDULE.md`. No GPU job, suite repetition, data audit, implementation edit or extra worker. Work ran in `/home/linde/Desktop/crypto-predictor/.worktrees/router-qa`.

## Checks and results

Targeted `cat`/`sha256sum` reads and two successful focused stdlib JSON/hash/math heredoc commands used `/home/linde/Desktop/crypto-predictor/.venv/bin/python - <<'PY'`, exit0. Checks were derived directly from stored artifacts:

- Execution exit0 and summary completed without failure; command wall duration recomputed from UTC start/end as223.547270s. One model load recorded147.372397s; post-load68.233364s remains below240s cooperative compute and300s total watchdog budgets. Progress monotonic postload-to-finalized agrees within0.02s; final summary includes the slightly later completion/save interval. No second shard-load sequence or failure/OOM appears in job log.
- Exactly micro1/micro2, each two complete updates,128 committed/attempted examples,128/64 microsteps, warmup1/2 examples and one warmup Adam step, zero uncommitted work. Four update events agree with summary. All128 row/index/origin/forecast records match between cases and are unique; origins lie in fit chronology and forecast times equal origin+60s. Exact starting-weight/RNG equality is enforced by the reviewed source, not independently recoverable from persisted initial-state snapshots.
- All stored first-update and warmup gradient norms finite and positive; finite updates and changed encoder/mean/variance/embeddings/query families recorded. Full frozen parameter fingerprints before/after both `dce0a6bae79aecec4085dd026f8a2599022e427b6f2fd5ce811f9f60dd04ecde`. Scratch checkpoints/directories absent.
- CUDA `mem_get_info(0)` total-minus-free sampling used0.1s waits,529 samples and no query errors. Micro2 admission recomputes2GiB requirement from twice max(measured transient,512MiB) plus1GiB safety, against observed2,832,859,136 free bytes. Overall observed peak used9,610,002,432 bytes and minimum free2,727,870,464 agree with micro2. These are sampled CUDA memory-accounting observations; allocator peak figures are separately recorded. No continuously observed physical/NVML peak or future free-memory reservation is claimed.
- Both committed and forward/backward rates recompute from128 examples and measured seconds. Measured phase totals leave0.410405s/0.265479s positive unclassified wall overhead, matching the producer's explicit limitation. Effective256 epoch estimates recompute as13119 * (forward+backward)/128 +52 * (Adam+capture+checkpoint)/2, yielding2520.409257s/1310.499168s. Direct wall scaling instead gives2577.724589s/1350.620412s; it retains effective64 IO/update frequency. No actual256 epoch is claimed.
- Fit-only eight-row inference proxy IDs0–7 and0.401716886s recompute19.914523 examples/s and110.723217s estimated full2205-row development inference. No dev phase appears; reviewed profile source never scores dev/calibration/validation/holdout outcomes. The dev count is a cost proxy, not evaluated dev performance.
- Every retained source-provenance hash recomputes against main source. Summary binds approved LTC data version `4bd80fb1f99414adab71cd0b93b3aaa4cb6a933c3c718c1e0cb584f3fc28966a`, official model revision `2db69c1c3e91a05d2c64a3185acfbaf36f744e25`, three context tokens plus query, preprocessing/target scales and fit-only array hashes. Signed data-approval baseline SHA recomputes from actual retained predictions as `3eae4eef52d8b2e2065d2105425adeeee1a5c3bbb2ef22f962739c170c6d0e69`. Execution command uses the original `runs/ltc-first-real/scoped-config.json`; no new data gate is substituted.

Focused successful diagnostic output:

```text
PASS case 1 remainder 0.410405 epoch256 estimate 2520.409257 wall scaled 2577.724589
PASS case 2 remainder 0.265479 epoch256 estimate 1310.499168 wall scaled 1350.620412
PASS: exit/cap/progress, counters/matched rows, gradients/updates/frozen hash, memory admission, timing/extrapolation, fit-only proxy, source/data/model provenance and removed scratch artifacts.
PASS: no GPU launched, unchanged suites not repeated; artifact review only.
PASS proposal: final63 rows/32microsteps; train+fourdev 1753.392 seconds; cal+val proxy 320.4194 seconds; components 2249.2065 seconds / 37.4868 minutes.
```

One initial diagnostic exited1 because it incorrectly assumed eligible fit indices were contiguous `arange(13119)`. Retained eligible rows have gaps. This invalid QA assumption was removed; paired actual rows, uniqueness and fit timestamps were checked instead. It was not a producer failure and no data or implementation was changed. A summary display was truncated by verbose inherited manifest metadata; affected acceptance fields were subsequently accessed and asserted directly, without exposing/reprinting inherited headers.

## Proposal arithmetic and limits

Proposal checked as arithmetic only: ceil(13119/256)=52, final13119−51*256=63 examples, ceil(63/2)=32 microsteps. Micro2 epoch estimate plus four full-dev proxies is1753.3920s below the proposed2100s train/dev cap. Adding147.3724s load,27.6209s combined frozen hashes,320.4194s cal+val inference proxy and0.4017s parity proxy yields2249.2065s =37.4868min, consistent with the stated approximately37.5min components and38–42min expected allowance. The3300s cap is55min. Eight fit forward-only inputs omit dev loss aggregation, calibration/reporting CPU costs, longer-run thermal behavior and throughput variance; neither proposed cap is guaranteed sufficient.

No factual correction required. The single short profile supports this measured configuration's gradient/update and throughput feasibility. Actual256 timing, full fit/dev wall cost, CUDA checkpoint-resume parity, continuous memory peaks, longer-run VRAM/thermal behavior, forecast quality and incremental Phi4 value remain unknown. Provider cost is unverified; inconsistent provider usage fields are not reliable savings evidence. Profile weights were discarded; no selected model, longer-fit permission, promotion or live order follows. Future entrypoint and longer-run artifacts require their own applicable review/approval; this PASS does not authorize executing the proposal. Relevant edits invalidate affected approval. Overseer owns shared status and registration.
