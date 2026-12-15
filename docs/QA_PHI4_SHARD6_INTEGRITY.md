# Independent Phi-4 shard6 integrity QA

Outcome: **FAIL — checkpoint readiness blocked.** The repaired canonical shard6 currently matches the pinned official content identity. Current shard1 does not; shard3 full-file reads disagree; and the quarantine no longer reproduces its recorded bad digest. The producer's historical all-eight PASS record cannot establish current readiness. No training, model loading, GPU job, network request, weight mutation, source change or further repair was performed by QA. This report grants no training authorization.

## Scope and reviewer identity

Task `ltc-highres-shard6-integrity-qa`, linked producer `ltc-highres-shard6-integrity`; independent QA role, isolated worktree `/home/linde/Desktop/crypto-predictor/.worktrees/router-qa`. Sole owned output: `docs/QA_PHI4_SHARD6_INTEGRITY.md`. Requested route: genuine GLiDE `standard/qa/single/none`, effective `gpt-6.1-sol/medium`. Actual model/effort were confirmed by the overseer from genuine runtime metadata as `gpt-6.1-sol/medium`; environment independently exposes thread `01a13fe2-44ce-78d2-88d7-cf922687a7a8`. Runtime path supplied by the overseer:

`/home/linde/.codex/sessions/2026/10/15/rollout-2026-10-15T10-05-55-01a13fe2-44ce-78d2-88d7-cf922687a7a8.jsonl`.

Review uses the user's task-scoped STANDARD integrity diagnosis/repair exception, which the overseer reports is bound in the signed exact exception record. The route artifact's historical generic exception wording is not the authority for this scope. Global guards, permissions, budgets and review enforcement remain unchanged. No nested Codex CLI or session-history dump was used.

## Reviewed immutable inputs

All SHA256 values below were independently computed in this worktree. The producer document in main and the review copy are byte-identical to the frozen handoff.

| Input | SHA256 |
| --- | --- |
| `docs/PHI4_SHARD6_INTEGRITY.md` (main and review copy) | `23e8ad0ba7d9329172d29d85dbff2acfd316ebd8ed1c77c2ec9dbce6a10e767e` |
| `runs/ltc-highres/integrity/official-tree.json` | `8786f1bf5fc51ad6eeb8c0e82e3e1545c29194fe26fe14a66bdb09b8e4ff9d09` |
| `runs/ltc-highres/integrity/repair.json` | `635dcc902c98fd878a172b4d83b1fb0d0a92194b82aa1f888fdd4a76298833e0` |
| `runs/ltc-highres/integrity/repair_shard6.py` | `474fb386a84fee59ad134266334bddc5883d93c6444f852e15cc5e8a543cca4e` |
| `runs/ltc-highres/integrity/remaining-budgets.json` | `71ac893d69ab0b43f48959fe1f6f916c44b19c189f27d1c24be9f94408042168` |
| shared `weights/phi4/download-manifest.json` | `2176fe259427e75d11ee89ae3df0c9b2beff4ca211de47632273c8487bef3e09` |
| main `runs/ltc-highres/ltc-highres-shard6-integrity-qa.route.json` | `b64e494b183c401c5e284ccf0d6773744f81e7de6d32925690f82b39b32c02a6` |

Pinned repository/revision: `microsoft/phi-4`, `2db69c1c3e91a05d2c64a3185acfbaf36f744e25`. Saved official tree metadata is consistent with the unchanged trusted manifest. Six safetensors identities use raw-content `lfs.oid` and `lfs.size`; ordinary JSON files use trusted full SHA256/size plus computed Git blob SHA1 against official ordinary `oid`. No pointer identity, ETag or Xet hash was substituted. QA reviewed the supplied pinned response and provenance; no fresh network authentication was attempted.

## Actual current-file checks

Read-only verification ran from **2026-10-15T14:06:41Z through 14:08:38Z**. Commands used Python standard-library `hashlib.file_digest(file, 'sha256')` for full reads, `Path.resolve/is_symlink`, `stat.S_ISREG`, and before/after `stat` tuples `(device,inode,size,mtime_ns,ctime_ns)`. An initial assertion-based loop exited **1** on shard3; it was preserved as a failed integrity check. An explicit diagnostic loop then fully read every remaining file and the quarantine, exiting **0** while reporting actual values rather than asserting PASS. GNU `sha256sum` separately read shards1/3 and quarantine, exiting **0**; that exit means the hash command completed, not that integrity passed.

Every required file is regular, non-symlink, exact manifest size, and resolves to its lexical path beneath the shared non-symlink directory `/home/linde/Desktop/crypto-predictor/weights/phi4`. Every required file's before/after stat tuple was stable during its Python full read. Device is 2050 and link count is 1 for all eight. These metadata observations do not establish stable bytes between reads or explain disagreements.

| File | Bytes | Current Python full SHA256 | Result against trusted/official identity |
| --- | ---: | --- | --- |
| `config.json` | 802 | `07eedad2c48798b6e3728e4a1b75e0e092019a375ba725a40e40c78d13664045` | PASS; ordinary blob `ab17e0b5838762a837102af7269223b5a20d52fd` |
| `model.safetensors.index.json` | 20364 | `51f3004b8d5b478473f26eb8cb5ac7e5aacc39938ad365f0c8933b18dfa9a158` | PASS; ordinary blob `d9c4e28d4f7cc72949fdc86940c8a67583750436` |
| `model-00001-of-00006.safetensors` | 4933656472 | `c3605f7cf2e1e00d9380af80dd7949f140c4d0091f2f1aecbaa5a2807385460d` | **FAIL**; GNU reproduces this mismatch |
| `model-00002-of-00006.safetensors` | 4954690712 | `9f87a5897162ed988cfb0fac13879634b4bab3da5a756b4f9dd2437ef8145e20` | PASS |
| `model-00003-of-00006.safetensors` | 4902241352 | `973e7a155a83289b64384aa58641fe16085ad803e2c959f7658ad2305beaed36` | **FAIL / inconsistent reads**; initial Python assertion fails on shard3; explicit Python reread mismatches; later GNU matches expected |
| `model-00004-of-00006.safetensors` | 4771169120 | `d4f17100a39c19d352f2e8108eef6fb975afb86808e50d78a075e162f1edfc93` | PASS |
| `model-00005-of-00006.safetensors` | 4771169120 | `a72666b6001d76e7a9dc3ebe0d05a2c3316f546a8c6779c87343f296bdf82e50` | PASS |
| `model-00006-of-00006.safetensors` | 4986116216 | `a9bfeeea354e31503d09a864e6cd5bd0f1230664065b6a2988b05e22b3228d77` | PASS; repaired canonical inode 46530563 |

Expected shard1 is `cafbe72210c39b19270cbfce27996afc4383c8a487087bcb91a6290d5ceb8f18`; expected shard3 is `19537df78a263aa0c0b2dc12dbce5908021e30a25e528699b08642c3999eeb05`. GNU returned that expected shard3 digest after the initial Python assertion failed and an explicit Python reread printed the mismatch above. The first assertion loop did not print its failing digest; its exact value is unknown. Do not describe shard3's mismatch as deterministic or silently choose the favorable read.

Metadata for the two affected canonical files, unchanged across Python reads:

| File | inode | mtime_ns | ctime_ns |
| --- | ---: | ---: | ---: |
| shard1 | 46531986 | 1791739220888733653 | 1791739220892733634 |
| shard3 | 46532067 | 1791739430247685447 | 1791739430252685484 |

## Repair and quarantine assessment

Static review of the repair script supports the recorded bounded design: exact official revision/size/hash; one exclusive same-filesystem staging download; streaming hash plus staged reread; unchanged-target identity check; bad-content hardlink before `os.replace`; file/directory fsync; eight-file verification against unchanged manifest. There is no checker bypass or promotion of an observed bad digest. The saved repair record reports a single 299.790618s transfer, then all-eight PASS at `2026-10-15T00:31:55.254994+00:00`. QA did not execute the mutating script. The staging path is currently absent; manifest SHA256 remains unchanged after verification.

The exact quarantine path is shared `weights/phi4/.quarantine/model-00006-of-00006.safetensors.bad-sha256-6ee4215ed9315b9bde3abe207d0b3c3285eeda225332933628e2f65d37f87d80`. It is regular/non-symlink, device2050/inode46662339, 4,986,116,216 bytes, one link, mtime_ns1791739472308985603/ctime_ns1792024262943059843. Both current Python and GNU full reads return **`a9bfeeea354e31503d09a864e6cd5bd0f1230664065b6a2988b05e22b3228d77`**, whereas historical `repair.json` records **`6ee4215ed9315b9bde3abe207d0b3c3285eeda225332933628e2f65d37f87d80`**. Thus QA cannot currently reproduce preserved bad bytes, despite the same recorded old inode. This does not establish when or why the content/read discrepancy arose.

Historical reader scans found zero visible matches but **313 and 315 inaccessible-or-exited PID directories**. These point-in-time partial `/proc` scans are not a global reader/writer lock or proof about inaccessible processes. QA did not repeat process scans, stop processes, or investigate hardware.

## Historical proof, retained constraints and blockers

Prior successful manifests retain expected official shard6 identity and revision, but do not retain its historical device/inode continuity. Reviewed hashes: main `runs/phi4-nf4-feasibility/manifest.json` `a38e12eeffc64097d9248061551e3441dd510ca65a0e5538a8c2b8f6e3fcfac3`; systems `probe-synthetic/manifest.json` `2563216f13fe35a2953c1790ab385a6f961b2bc410ee8beecee1536a83a383b1`; systems `probe-real/manifest.json` `3ed4b33dc41d7a61f6c0343378e8db66aadca83110ee83bfc622e7e4338f286d`. The latter two record “full current SHA256 verification; reviewed load_phi4 checks” and reference the first manifest. They support prior accepted checkpoint bytes, not continuous physical identity or current readiness.

The historical shard6 mismatch is the recorded immediate integrity failure; its causal origin remains unknown. The current shard1 mismatch, inconsistent shard3 reads and quarantine discrepancy are blocking observed facts, not a diagnosis of disk, RAM, filesystem, application writer, cache, or timing. Historical all-eight PASS and current FAIL must both remain in the evidence record.

Existing telemetry/loss/data/representation evidence is reused unchanged; no broad suite was run. Preserve the conservative **11100 MiB** total-minus-actual-free cap and both failed attempts. Budget arithmetic is unchanged: original6300/8400s less ceil277.174526=278s and ceil61.68865=62s leaves **5960s train/development and 8060s overall**. Attempts are not reset. No predictive-performance or profitability claim follows.

No additional repair is authorized by this QA. The overseer must retain FAIL and the exact current discrepancies; any further remedy needs its own bounded authorization and renewed independent review before checkpoint readiness can be promoted.
