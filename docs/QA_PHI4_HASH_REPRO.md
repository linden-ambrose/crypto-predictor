# Independent QA: Phi-4 hash reproducibility diagnostic

Outcome: **PASS for bounded diagnostic correctness; checkpoint NOT READY.** The frozen report accurately distinguishes the currently reproducible shard1 wrong content from unresolved historical shard3/quarantine inconsistencies. No finding establishes storage reliability or permits training. Preserve prior failed integrity QA.

## Scope, authority and identity

Task `ltc-highres-hash-repro-qa`, independent QA of `ltc-highres-hash-repro`; review worktree `/home/linde/Desktop/crypto-predictor/.worktrees/router-qa`; sole owned output `docs/QA_PHI4_HASH_REPRO.md`. Requested genuine GLiDE `standard/qa/single/none`, effective `gpt-6.1-sol/medium`. The overseer confirmed actual `gpt-6.1-sol/medium` from genuine session `01a13ff0-3c3a-79a1-ab35-790978619dbf`, timestamp `2026-10-15T14:21:12.182Z`. This is an overseer-supplied runtime observation, distinct from the requested route. The overseer also confirmed the signed current-user exact read-only diagnostic STANDARD exception; historical generic exception text in the route artifact is not its authority. Global floors and permissions remain unchanged.

The producer report in main and the review copy both hash to `09918beebb3745fe7ada8336a6976528e8f965b268ce20b532eca69294a36d91`. Acceptance is confined to this revision and the evidence below. Relevant subsequent changes require renewed QA. `MAIN` means `/home/linde/Desktop/crypto-predictor`; copied diagnostic evidence is under this worktree's `runs/ltc-highres/hash-repro/`, with original locations in `MAIN/.worktrees/systems/runs/ltc-highres/hash-repro/`.

## Checks actually performed

Reviewed applicable AGENTS instructions, architecture QA role and WORKFLOW. Read the actual `read_pair.py`, `inspect_readonly.py`, `host_context.py`, raw pair results/log, input/artifact manifests, prior exact-command extraction, host output and topology records. Ran Python standard-library assertions from this worktree, reading only reports, source and small metadata/evidence artifacts:

- Independently hashed all nine external inputs listed by `input-hashes.json`; exact sizes and SHA256 all PASS. Independently checked all eleven copied local artifacts against `artifact-hashes.json`; all PASS. Frozen report equals main byte-for-byte. Expectations remain the pinned official raw LFS content identities, not observed bad hashes, pointer hashes, Xet identities or ETags.
- Checked all four records against pinned official sizes/digests; verified both tools' per-read path/fstat equality, regular-file modes, descriptor links, exact counts, GNU initial zero offset, child exit codes and empty stderr. Parsed each full Python child stdout and proved it equals the stored parsed result. Verified the four summary log lines against raw digests. All PASS.
- Asserted sequential ordering across all GNU/Python UTC endpoints, from `2026-10-15T14:14:05.215923Z` through `14:14:33.508396Z`; all PASS. Runtime strings retain Python3.12.3/GCC13.3.0, OpenSSL3.0.13, coreutils9.4 and Linux7.0.0-30/glibc2.39.
- Extracted only the two original acceptance expressions through `ast`, without executing the read script. Twelve in-memory fixture evaluations PASS: valid record, each of four individually changed metadata records, and deficient byte count for each tool. The first review harness exited1 because it omitted Python predicate's local `count` variable; corrected harness supplied that original local variable and exited0. This was a QA harness error, with no diagnostic rerun or shard access. These fixtures validate recorded predicate behavior, not undetectable real-world mutation.
- Checked all twelve retained host/context commands have exit0, retained complete stdout/stderr, scan visibility counts, absent tools, SATA path and PCI topology. Reviewed the 22 warning-level dmesg lines, bounded current/previous kernel records, and truncated-journal warning. No hardware command was rerun.

No additional full-shard read, weight change, source/config change, network request, GPU command, model load or training occurred. No broad test suite was relevant or run. Metadata validation and original-predicate fixtures are the scope-specific verification; neither is predictive-performance evidence.

## Read implementation and results

Static source shows exactly one GNU full read followed by one fresh Python-process full read per fixed file. GNU receives the already-open file on stdin and shares its open-file-description offset; fstat before/after plus zero-to-size offset measures descriptor consumption, not independent syscall tracing. Python opens independently and explicitly updates SHA256 using binary chunks until EOF; actual accumulated bytes and final offset equal expected size. Both record pathname stat and descriptor stat before/after. Acceptance flags reject observed metadata changes and deficient counts. The script itself is a recorder: its process exit0 alone does not gate integrity or require every acceptance flag; QA explicitly validated all eight flags and their raw prerequisites. No unfavorable result was selected away.

| File | Bytes per tool | GNU = fresh Python | Official comparison |
| --- | ---: | --- | --- |
| shard1 | 4933656472 | `c3605f7cf2e1e00d9380af80dd7949f140c4d0091f2f1aecbaa5a2807385460d` | FAIL; expected `cafbe72210c39b19270cbfce27996afc4383c8a487087bcb91a6290d5ceb8f18` |
| shard3 | 4902241352 | `19537df78a263aa0c0b2dc12dbce5908021e30a25e528699b08642c3999eeb05` | Current pair matches |
| canonical6 | 4986116216 | `a9bfeeea354e31503d09a864e6cd5bd0f1230664065b6a2988b05e22b3228d77` | Current pair matches |
| quarantined6 | 4986116216 | `a9bfeeea354e31503d09a864e6cd5bd0f1230664065b6a2988b05e22b3228d77` | Matches official, not historical `6ee4215ed9315b9bde3abe207d0b3c3285eeda225332933628e2f65d37f87d80` |

All lexical absolute paths and recorded realpaths target MAIN weights. Every recorded path component is non-symlink; inodes 46531986/46532067/46530563/46662339 distinguish targets on device2050, one link each. Prior command extraction independently inspected here explicitly binds Python to MAIN at14:06:41Z and14:07:09Z, GNU shard1/shard3 to MAIN at14:08:01Z, and GNU quarantine to MAIN at14:08:21Z. No worktree-relative weight alias explains those commands. Exact failing first Python assertion digest was not printed and remains unknown; later printed shard3 `973e7a…` must not be assigned retrospectively to it. Current metadata does not prove historical identity continuity.

## Host limits and causal classification

At14:15:00.883819Z the approved host scan saw439 other processes, zero affected FD/maps matches and zero known writer-basename matches. It had329 inaccessible/exited FD directories,45 maps and90 FD entries; command-line checks covered439 processes but only recognized fixed basenames. This is partial point-in-time visibility, not writer exclusion. The initial two-process sandbox scan is insufficient for host conclusions. The accidentally overwritten initial sandbox JSON is disclosed; its concise log remains, and a second sandbox capture is separately retained.

Files reside on ext4 `/dev/sda2`, SanDisk SDSSDA-1T00 SATA/ATA. Recorded sysfs path is `00:01.3 → 01:00.1 → ata1`; PCIe corrected timeout/BadTLP/BadDLLP events concern `00:03.1 → bus06 → NVIDIA06:00.0/audio06:00.1`, a separate GPU branch. They do not implicate storage. No relevant ATA I/O/ext4 corruption/uncorrected machine-check/EDAC error is established in inspected logs. This is not proof of healthy hardware: current kernel journal is capped at600 entries, previous warning journal at200, a `.journal~` is truncated/ignored, dmesg history is finite, EDAC has no controller counters, and SMART/RAS tools were absent from PATH and checked standard locations. `--list-boots -n3` produced37 metadata rows plus header rather than three; the report discloses that behavior. SMART health was not obtained.

| Hypothesis | Independent conclusion |
| --- | --- |
| A: path/checker mix-up | No current path mix-up or observed GNU/Python divergence. Historical failing runtime/byte stream is unavailable; universal exclusion is unwarranted. |
| B: mutation | No observed current metadata mutation; partial scans and stable timestamps cannot exclude inaccessible/intervening writers or unobserved change. |
| C: stable corruption | Best bounded description for shard1 is currently reproducible wrong returned content. It does not establish persistent physical-medium corruption or explain all historical changes. |
| D: unstable read/computation | Compatible with historical disagreement, not reproduced by this pair, and no component identified. B versus D remains unresolved. |

No blocking diagnostic-correctness finding remains for the reviewed revision. **Checkpoint NOT READY** remains a separate blocking gate: shard1 fails official identity and the historical inconsistency remains unresolved. Favorable reads and stable stats cannot establish reliability.

Next discriminating action: a separately authorized bounded read-only SMART/health investigation and controlled independent known-good host/storage comparison with writer exclusion, exact provenance and byte comparison. No installation, repair, copy, cache clear, reboot, self-test or new full-read loop follows from this PASS. Preserve both failed training attempts, conservative11100MiB cap, remaining5960s train/development and8060s overall budgets; no reset or third launch. Shared STATUS integration belongs to the overseer.

## Exact reviewed evidence hashes

The report's “MAIN producer report” hash refers to the prior shard6 producer input, not this frozen hash-repro report. Verified external input identities and copied local artifact identities follow.

| Input / artifact | SHA256 |
| --- | --- |
| `MAIN/docs/PHI4_HASH_REPRO.md` | `09918beebb3745fe7ada8336a6976528e8f965b268ce20b532eca69294a36d91` |
| `MAIN/docs/PHI4_SHARD6_INTEGRITY.md` | `23e8ad0ba7d9329172d29d85dbff2acfd316ebd8ed1c77c2ec9dbce6a10e767e` |
| `MAIN/docs/QA_PHI4_SHARD6_INTEGRITY.md` | `3cb360aab8fb6d14bbf434d332c68fb56014039d0aee91c281b28654e07a5afc` |
| `MAIN/runs/ltc-highres/hash-repro/task.json` | `363f76271f18ff271a2c52f4ca8381c42958126404b42cc34915567c8466440a` |
| `MAIN/runs/ltc-highres/hash-repro/prior-qa-hash-commands.json` | `ba823e9f71c6456d73b6bedcd22c191dca3814596ae8e71bb226adec9b07d1b3` |
| `MAIN/runs/ltc-highres/integrity/official-tree.json` | `8786f1bf5fc51ad6eeb8c0e82e3e1545c29194fe26fe14a66bdb09b8e4ff9d09` |
| `MAIN/runs/ltc-highres/integrity/repair.json` | `635dcc902c98fd878a172b4d83b1fb0d0a92194b82aa1f888fdd4a76298833e0` |
| `MAIN/runs/ltc-highres/integrity/repair_shard6.py` | `474fb386a84fee59ad134266334bddc5883d93c6444f852e15cc5e8a543cca4e` |
| `MAIN/runs/ltc-highres/integrity/remaining-budgets.json` | `71ac893d69ab0b43f48959fe1f6f916c44b19c189f27d1c24be9f94408042168` |
| `MAIN/weights/phi4/download-manifest.json` | `2176fe259427e75d11ee89ae3df0c9b2beff4ca211de47632273c8487bef3e09` |
| `host-context.json` | `d00f4e046987932268ef0f31422116bd9ca18f8e547e378712590ec542c3de56` |
| `host_context.py` | `1915753715c38012b15a2b25275f4b8da92475f0d7f4fc6300637e9338d24fc9` |
| `input-hashes.json` | `54e9c567dde5e0a0d4e3e4ebecbad5df891f88caf4afc28b22b6039454d08cfc` |
| `inspect_readonly.py` | `4acb56cdb35caa2a484d548221048d8b3c4801f83a21580bee05c232dd534ad8` |
| `pairs.json` | `90433d8d8bf29b1ba3de04b35949ff849dd9bfc0bb26e16e08b398e9ce953b2e` |
| `pairs.log` | `30b57e8e90e095d5891dcd124f7ecc0ddbc47c6ce6b2998e25434317c4f14675` |
| `read_pair.py` | `9e4f90099d5352ecf831b447221fa14557bf5dfcd8aa2507d0743f76e5e3ded2` |
| `readonly-host.json` | `8c27b632de5e0aa4e98c8fff01695baf3c639339da1fe35323756a8682f4f163` |
| `readonly-sandbox-second.log` | `9df1a963cbe16d2674e496d506bc6f440eda1885e027353b3492670b60603ee8` |
| `readonly-sandbox.json` | `39edcd73dd727f5431978e3f10e6927207b3e6ec3b3ad5fa5bb76e82dc29d26d` |
| `readonly-sandbox.log` | `acef57daa293f2f5388895e8d9b5ca73e923f1b12eeade70e9e4eea93876dccf` |
| `runs/ltc-highres/hash-repro/input-hashes.json` | `54e9c567dde5e0a0d4e3e4ebecbad5df891f88caf4afc28b22b6039454d08cfc` |
| `runs/ltc-highres/hash-repro/artifact-hashes.json` | `fc61839b476a138b318f73dd7f088844539793a03cd06c540b4d147e486d5f4d` |
| `MAIN/runs/ltc-highres/hash-repro/qa.task.json` | `0e8c9a89ca9cbfa9ede717d455344df5dde3b855e408340aca02b8600fa93479` |
| `MAIN/runs/ltc-highres/ltc-highres-hash-repro-qa.route.json` | `29011a32712015c6880a001de21a519142c51cbcf6b172691c69921920ec7ee2` |

Review completed UTC: 2026-10-15T14:23:29.235124+00:00.
