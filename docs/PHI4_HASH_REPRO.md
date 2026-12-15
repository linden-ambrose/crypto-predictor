# Phi-4 bounded read-only hash reproducibility investigation

Outcome: **checkpoint readiness remains blocked**. The fixed GNU/Python pair agrees for each of the four files. Shard1 still returns an incorrect content hash. Shard3 and canonical shard6 return the official hashes; the quarantined old shard6 also returns the official shard6 hash instead of its historical bad hash. This run reproduces the persistent shard1 mismatch and quarantine discrepancy, but does not reproduce an immediate GNU/Python disagreement. It does not resolve the historical shard3 disagreement or establish storage reliability.

Task `ltc-highres-hash-repro`, systems investigator; sole tracked output is this report in `/home/linde/Desktop/crypto-predictor/.worktrees/systems`. Requested genuine GLiDE route: `standard/systems/single/none`, effective `gpt-6.1-sol/medium`. The overseer confirmed actual `gpt-6.1-sol/medium` from genuine session `01a13fe8-d54c-7560-96ec-320034cd2a2f`, turn timestamp `2026-10-15T14:13:07.314Z`, source `/home/linde/.codex/sessions/2026/10/15/rollout-2026-10-15T10-13-06-01a13fe8-d54c-7560-96ec-320034cd2a2f.jsonl`. No nested model calls or agents were used.

## Fixed read procedure and actual results

Command, from the systems worktree:

```text
/usr/bin/python3 runs/ltc-highres/hash-repro/read_pair.py > runs/ltc-highres/hash-repro/pairs.log 2>&1
```

Exit **0**; full-read interval **2026-10-15T14:14:05.215923Z–14:14:33.508396Z**. Exactly two sequential full reads per file: `/usr/bin/sha256sum -` first, then a fresh Python subprocess with a minimal `hashlib.sha256()` binary `read(1048576)` / `update` loop until EOF. No parallel hashes or additional discriminating reread occurred. Python **3.12.3**, GCC13.3.0 build dated2026-07-15; GNU coreutils **9.4**; exact OpenSSL/Python/platform strings and per-read UTC endpoints are in `pairs.json`.

GNU received the already-open regular file as stdin. Its stdin shares the parent's open file description; `/proc/self/fd/N` resolved the descriptor to the exact target. The wrapper recorded `fstat` before/after and the inherited descriptor's offset advancing from zero to the exact expected file size. This is a descriptor-consumption count, not separate syscall tracing. Python independently recorded bytes accumulated from its update loop and final descriptor offset. Both tools recorded pathname stat before/after and descriptor stat before/after. All eight reads had equal path/descriptor identity metadata and exact full byte counts; all child exit codes were0 and stderr empty. No short or observed-mutated read was accepted. Stable metadata cannot exclude unobserved writes or unstable returned bytes.

All paths below are absolute beneath **`/home/linde/Desktop/crypto-predictor/weights/phi4/`**. Every path component, including the directory and quarantine, was checked for symlinks; none is a symlink, and each realpath equals the lexical absolute path. All files are regular, link count1, device **2050** (`8:2`). The systems worktree has no `weights/` directory or weights alias.

| File suffix | Inode | Bytes read by each tool | mtime_ns | ctime_ns |
| --- | ---: | ---: | ---: | ---: |
| `model-00001-of-00006.safetensors` | 46531986 | 4933656472 | 1791739220888733653 | 1791739220892733634 |
| `model-00003-of-00006.safetensors` | 46532067 | 4902241352 | 1791739430247685447 | 1791739430252685484 |
| `model-00006-of-00006.safetensors` | 46530563 | 4986116216 | 1792024253328886964 | 1792024262943059843 |
| `.quarantine/model-00006-of-00006.safetensors.bad-sha256-6ee4215ed9315b9bde3abe207d0b3c3285eeda225332933628e2f65d37f87d80` | 46662339 | 4986116216 | 1791739472308985603 | 1792024262943059843 |

Pinned official identity is saved raw-content `lfs.oid`/`lfs.size` for `microsoft/phi-4`, revision **`2db69c1c3e91a05d2c64a3185acfbaf36f744e25`**. No network fetch was needed; no pointer, Xet or ETag identity was substituted.

| File | Official SHA256 | GNU SHA256 = fresh Python SHA256 | Interpretation |
| --- | --- | --- | --- |
| shard1 | `cafbe72210c39b19270cbfce27996afc4383c8a487087bcb91a6290d5ceb8f18` | `c3605f7cf2e1e00d9380af80dd7949f140c4d0091f2f1aecbaa5a2807385460d` | Reproduces prior QA mismatch |
| shard3 | `19537df78a263aa0c0b2dc12dbce5908021e30a25e528699b08642c3999eeb05` | `19537df78a263aa0c0b2dc12dbce5908021e30a25e528699b08642c3999eeb05` | Current pair agrees; historical Python `973e7a…` disagreement unresolved |
| canonical6 | `a9bfeeea354e31503d09a864e6cd5bd0f1230664065b6a2988b05e22b3228d77` | `a9bfeeea354e31503d09a864e6cd5bd0f1230664065b6a2988b05e22b3228d77` | Matches official for this pair |
| quarantined6 | `a9bfeeea354e31503d09a864e6cd5bd0f1230664065b6a2988b05e22b3228d77` | `a9bfeeea354e31503d09a864e6cd5bd0f1230664065b6a2988b05e22b3228d77` | Historical bad digest `6ee4215ed9315b9bde3abe207d0b3c3285eeda225332933628e2f65d37f87d80` remains unreproducible |

## Prior path and implementation checks

The overseer's bounded extraction `MAIN runs/ltc-highres/hash-repro/prior-qa-hash-commands.json` retains the prior exact toolcall bodies and timestamps from genuine QA session `01a13fe2-44ce-78d2-88d7-cf922687a7a8`. Python at14:06:41Z explicitly set `root=Path('/home/linde/Desktop/crypto-predictor')`, then used `weights=root/'weights/phi4'`; the diagnostic at14:07:09Z explicitly used the same absolute weights directory. GNU at14:08:01Z explicitly named main absolute shard1/shard3; GNU at14:08:21Z explicitly named the absolute quarantine. Thus prior GNU/Python target strings are the same shared main paths, despite commands running in the QA worktree. Prior Python used `hashlib.file_digest`; this investigation deliberately uses an explicit update loop. No checker defect was found by these checks; absence of the original failing read's byte stream/runtime internals prevents excluding every implementation/computation failure.

The retained repair script explicitly binds `ROOT` to main and `WEIGHTS=ROOT/'weights/phi4'`; its recorded canonical/quarantine paths and inode metadata agree with the reports. Its historical command session was not independently re-extracted here. Prior QA's first assertion failure did not print its actual digest; it must not be assigned the later printed `973e7a…` value. Neither prior tool invocation established continuous identity between all historical checks.

## Bounded host evidence and limits

Read-only host commands used the supported escalation mechanism and were approved: `inspect_readonly.py` and `host_context.py`, retained beside the evidence. No privilege bypass was attempted. The approved host process scan at **14:15:00.883819Z** saw439 other processes, zero matching affected-file FDs/maps and zero recognized repair/download command basenames. It could not inspect329 FD directories,45 process maps and90 individual FD entries (denied or exited); all439 command lines were inspected only for fixed known executable/script basenames. No complete command line or credential was recorded. These scans detect neither past writers nor inaccessible writers; known-basename matching misses other writer implementations. The initial sandbox scan saw only2 processes and establishes no host-wide exclusion.

`findmnt`, `lsblk`, `uname`, warning-level `dmesg`, the last600 current-boot kernel journal entries, PCI topology, previous-boot warning-level kernel entries (limit200), and EDAC directory listing completed with exit0; their full stdout/stderr and exact argv are retained. The filesystem is **ext4 on `/dev/sda2`**, normal host mount `/`, with `errors=remount-ro`; backing disk is **SanDisk SDSSDA-1T00**, SATA/ATA,931.5GiB. Kernel is **7.0.0-30-generic**. No NVMe device backs these files. Existing `smartctl`, `nvme`, `ras-mc-ctl`, and `edac-util` were absent from PATH and standard `/usr/sbin`, `/usr/bin`, `/sbin`, `/bin` locations. No packages or health self-tests were run; SMART health was not obtained. EDAC exposed no memory-controller entries or error counters.

Current boot began14:03:44Z. A corrected PCIe Data Link Layer timeout was logged at **14:13:20Z** on bridge **00:03.1**. Previous-boot warnings include corrected BadTLP/BadDLLP/Timeout events on that bridge and NVIDIA06:00.0/audio06:00.1. PCI topology puts this bridge on **bus06**, while `/sys/class/block/sda/device` resolves through **00:01.3 →01:00.1 SATA →ata1**. The observed PCIe errors therefore concern a different branch and are **not evidence attributing the checkpoint discrepancy to its storage device**. No ATA I/O error, ext4 corruption report, uncorrected machine check, or EDAC memory error was found in the bounded inspected logs. This does not establish healthy hardware: journalctl warns that one historical `.journal~` is truncated and ignored; retained history and counters are incomplete. `journalctl --list-boots -n3` returned37 boot metadata rows because that option did not limit this mode; complete output is retained, and no further journal expansion was performed.

## Interpretation and next discriminating action

| Hypothesis | Evidence and status |
| --- | --- |
| A: path or hash/checker implementation mix-up | Absolute prior/current paths, current realpaths, distinct inodes and descriptor-bound reads give no evidence of a worktree alias or current GNU/Python divergence. No checker defect identified. Historical runtime/byte-stream evidence is insufficient for universal exclusion. |
| B: concurrent or intervening mutation | No observed metadata change or visible active writer. Partial process access, point-in-time scans, and unchanged timestamps cannot rule it out, especially between historical reads. |
| C: stable local corruption | **Best-supported explanation for the current shard1 failure:** independent algorithms repeatedly return the same nonofficial digest at the same inode/size. This establishes currently reproducible wrong returned content, not when it arose or that the physical medium is permanently stable. Stable corruption alone cannot explain all historical shard3/quarantine changes. |
| D: unstable read or computation path | Historical cross-read disagreement at unchanged reported metadata is compatible with read/cache/RAM/CPU/storage-path instability. The new pair does not reproduce immediate disagreement. No specific component is identified; corrected GPU-branch PCIe events do not establish this cause. |

For the broader historical inconsistency, B and D remain unresolved; no evidence supports a confident ranking of writer, memory, filesystem, device or hashing-runtime causes. Favorable shard3/shard6 reads do not restore checkpoint readiness. Stop repeated hashing and preserve the failed QA and all historical repair observations.

Next discriminating action requires a separately bounded plan: obtain storage SMART/read-only health evidence using an approved existing/installed utility and, if the user authorizes further diagnosis, perform a controlled comparison on an independent known-good host or storage path with writer exclusion and exact content evidence. A new environment helps distinguish local return/computation instability from reproducible stored corruption; it would still need provenance and byte-level comparison. No copy, repair, cache clear, reboot, filesystem repair, self-test or package installation is authorized by this report.

No weights, manifest, checker, GPU state or training configuration changed. No model loading/training occurred. Preserve **11100MiB** conservative total-minus-actual-free cap, both failed attempts, **5960s** train/development and **8060s** overall remaining budgets; no reset or third attempt follows. This is a file-integrity investigation with no predictive-performance claim. Independent QA and overseer integration remain required; only the overseer updates shared STATUS.

## Evidence provenance and hashes

`MAIN` means `/home/linde/Desktop/crypto-predictor`; `SYSTEMS` means `MAIN/.worktrees/systems`. All new ignored evidence is under **`SYSTEMS/runs/ltc-highres/hash-repro/`**. Commands/source, complete useful raw outputs, path component records, every `fstat`/path-stat/byte count and per-read timestamp are retained. `input-hashes.json` records all exact external input paths/bytes/SHA256; `artifact-hashes.json` records all local evidence/source hashes. The first sandbox JSON was inadvertently replaced by the approved host scan before separation; its concise full scan/command-status output remains in `readonly-sandbox.log`. Host full output is preserved as `readonly-host.json`; a second sandbox capture is separately preserved as `readonly-sandbox.json`/`readonly-sandbox-second.log`. This bookkeeping correction added no weight reads.

| Source/artifact | SHA256 |
| --- | --- |
| MAIN producer report | `23e8ad0ba7d9329172d29d85dbff2acfd316ebd8ed1c77c2ec9dbce6a10e767e` |
| MAIN prior QA report | `3cb360aab8fb6d14bbf434d332c68fb56014039d0aee91c281b28654e07a5afc` |
| MAIN task.json | `363f76271f18ff271a2c52f4ca8381c42958126404b42cc34915567c8466440a` |
| MAIN prior-qa-hash-commands.json | `ba823e9f71c6456d73b6bedcd22c191dca3814596ae8e71bb226adec9b07d1b3` |
| MAIN integrity/official-tree.json | `8786f1bf5fc51ad6eeb8c0e82e3e1545c29194fe26fe14a66bdb09b8e4ff9d09` |
| MAIN integrity/repair.json | `635dcc902c98fd878a172b4d83b1fb0d0a92194b82aa1f888fdd4a76298833e0` |
| MAIN integrity/repair_shard6.py | `474fb386a84fee59ad134266334bddc5883d93c6444f852e15cc5e8a543cca4e` |
| MAIN integrity/remaining-budgets.json | `71ac893d69ab0b43f48959fe1f6f916c44b19c189f27d1c24be9f94408042168` |
| MAIN weights/phi4/download-manifest.json | `2176fe259427e75d11ee89ae3df0c9b2beff4ca211de47632273c8487bef3e09` |
| read_pair.py | `9e4f90099d5352ecf831b447221fa14557bf5dfcd8aa2507d0743f76e5e3ded2` |
| pairs.json (full raw GNU/Python outputs) | `90433d8d8bf29b1ba3de04b35949ff849dd9bfc0bb26e16e08b398e9ce953b2e` |
| pairs.log | `30b57e8e90e095d5891dcd124f7ecc0ddbc47c6ce6b2998e25434317c4f14675` |
| inspect_readonly.py | `4acb56cdb35caa2a484d548221048d8b3c4801f83a21580bee05c232dd534ad8` |
| readonly-host.json | `8c27b632de5e0aa4e98c8fff01695baf3c639339da1fe35323756a8682f4f163` |
| host_context.py | `1915753715c38012b15a2b25275f4b8da92475f0d7f4fc6300637e9338d24fc9` |
| host-context.json | `d00f4e046987932268ef0f31422116bd9ca18f8e547e378712590ec542c3de56` |
| input-hashes.json | `54e9c567dde5e0a0d4e3e4ebecbad5df891f88caf4afc28b22b6039454d08cfc` |

Verification was confined to these read-only diagnostic checks, exact input/evidence hashing and report whitespace review. No broad test suite was relevant or run.
