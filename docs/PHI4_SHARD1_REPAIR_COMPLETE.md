# Phi-4 shard1 repair after supplied storage-health evidence

Outcome: **single-shard repair completed; all eight canonical checkpoint files passed the bounded current full-content checks**. Only canonical shard1 was replaced. Its fully hashed old inode is preserved at a unique quarantine path. Historical read inconsistencies and system reliability remain unresolved; independent QA is required before any readiness promotion. No model loading, GPU workload or training occurred.

Task `ltc-highres-shard1-repair`, systems role, worktree `/home/linde/Desktop/crypto-predictor/.worktrees/systems`; sole tracked output is this new report. The overseer supplied genuine GLiDE `standard/systems/single/none →gpt-6.1-sol/medium` and reported the same actual identity for this continuation. The previous health-gate blocker report and failed QA remain unchanged. Independent review is separately reserved at `docs/QA_PHI4_SHARD1_REPAIR.md`; the overseer owns shared STATUS.

## Storage-health gate

The user supplied **MAIN `runs/ltc-highres/shard1-health/host-smartctl-x.txt`**, 6848bytes, SHA256 **`d104504e8c35ba5bec6f4418b9a154fd22ef3afdb66720e9bc3f614c6da870ba`**. It identifies SanDisk SDSSDA-1T00, firmware411040RL, SATA, with smartctl7.4; local capture time2026-10-15 10:34:29EDT (14:34:29UTC). Previous bounded filesystem/sysfs evidence maps the checkpoint ext4 `/dev/sda2` to this SATA disk `/dev/sda` through00:01.3 →01:00.1 →ata1. This task used the supplied health snapshot rather than repeating installation, sudo-blocker review, self-tests or broad hardware diagnosis. The supplied text does not include the original smartctl process exit code; it is interpreted as captured evidence, not a newly executed health command.

| SMART evidence | Interpretation |
| --- | --- |
| Overall PASSED; reallocated0, program-fail0, erase-fail0, end-to-end0, reported-uncorrected0 | No demonstrated active failure from these observations |
| Available reserved space100, threshold4; endurance-used indicator2%;24°C | No exhausted-reserve or temperature failure reported |
| Command timeouts5, SATA CRC1, unexpected power loss117 | Cumulative historical counts; trend, timing and cause unknown |
| Current PHY ICRC-failed commands0; no errors logged | Does not erase the cumulative historical counts |
| Pending-defects log unsupported; attributes197/198 absent | Pending/offline-uncorrectable counts are **unavailable**, not verified zero |
| No self-tests logged; no surface scan supported | No completed diagnostic self-test evidence; none was started |
| Vendor169 bad-block count828;230 normalized004/raw`1112 512 1112` | Vendor-specific fields, not ordinary pending sectors or proof of4% remaining life |

The upstream [smartmontools drive database](https://raw.githubusercontent.com/smartmontools/smartmontools/main/drivedb/drivedb.h) matches this SDSSDA family and defines230 as a vendor raw16 write/erase field; it separately names201 for remaining life. Do not reinterpret230 as a generic life-left percentage. On this evidence, no demonstrated active-failure finding blocked the already-authorized conditional repair. Favorable SMART is **not** proof of reliable storage, RAM, filesystem or CPU behavior; unavailable pending data and historical inconsistency remain limitations.

## Controlled execution and preservation

The supported tool escalation mechanism specifically approved the scoped host command:

```text
/usr/bin/python3 runs/ltc-highres/shard1-repair/repair_shard1.py > runs/ltc-highres/shard1-repair/repair.log 2>&1
```

It exited **0**. Execution ran **2026-10-15T14:39:08.878829Z–14:45:27.709571Z**. The new script uses the old repair's reviewed shape with fresh shard1-only constants and guards; the old mutating script was not executed. The canonical **MAIN `.gpu.lock`** was acquired nonblocking at14:39:08.879475Z and held through replacement and all-eight verification. Its release receipt14:45:27.713839Z was recorded immediately before descriptor close. This serializes cooperating project jobs only; it cannot exclude unrelated or noncooperating writers. The overseer scheduled no other checkpoint activity.

Two point-in-time visible process scans, at14:39:08.879480Z and14:44:32.970964Z, found **zero matching checkpoint FDs/maps and zero recognized download/repair processes**. They saw423/422 processes;313/309 FD directories,41/40 maps and90/90 individual FD entries were denied or exited. Command-line access reported zero denied entries; only fixed recognized basenames were retained, never complete arguments or credentials. These gaps and basename matching prevent global writer exclusion or proof about past writers.

Fresh preconditions reproduced the exact prior bad shard1 device2050/inode46531986, size4933656472, mtime_ns1791739220888733653, ctime_ns1791739220892733634, one link, regular non-symlink. A descriptor-bound full read **14:39:08.992848Z–14:39:11.860799Z** consumed4933656472bytes and returned **`c3605f7cf2e1e00d9380af80dd7949f140c4d0091f2f1aecbaa5a2807385460d`**. Path and open-FD stats were equal before/after and offset reached exact size. No changed precondition was ignored.

The old inode was preserved with an exclusive unique same-filesystem hardlink:

```text
/home/linde/Desktop/crypto-predictor/weights/phi4/.quarantine/model-00001-of-00006.safetensors.bad-sha256-c3605f7cf2e1e00d9380af80dd7949f140c4d0091f2f1aecbaa5a2807385460d.20261015T143911Z-000eed2d
```

The preservation proof is the complete original descriptor hash immediately before hardlink creation, then verified same device/inode/size, rather than a duplicate quarantine content pass. The hardlink temporarily gave the old inode two names; after replacement it has one link. Quarantine final identity is device2050/inode46531986, size4933656472, unchanged mtime_ns1791739220888733653, ctime_ns1792075473093239590. Its ctime changed through link-count operations; this is expected bookkeeping. The script checked unchanged post-link target and quarantine identity again before replacement. Stable metadata does not prove absence of invisible intervening writes or future integrity; this report does not claim an independently rehashed final quarantine.

Disk free before transfer was **783034720256bytes**, exceeding two shard sizes plus1GiB. A distinct exclusive same-filesystem staging file was created at:

```text
/home/linde/Desktop/crypto-predictor/weights/phi4/.shard1-verified-20261015T143911Z-000eed2d.partial
```

Exactly **one transfer**, no automatic retry, used the official pinned URL:

```text
https://huggingface.co/microsoft/phi-4/resolve/2db69c1c3e91a05d2c64a3185acfbaf36f744e25/model-00001-of-00006.safetensors?download=true
```

The request used a600s loop deadline and30s socket timeout; a blocked read is limited by that socket timeout. Transfer took **318.170481s**,4933656472bytes, HTTP200. Only safe response headers, redirect origin `https://us.aws.cdn.hf.co`, hashed redirect path and `REDACTED` query were retained. No credential, cookie or signed-query value was recorded. Streaming SHA256 and a distinct descriptor-bound staged full read **14:44:30.047921Z–14:44:32.960631Z** both returned the pinned raw-content LFS SHA256 **`cafbe72210c39b19270cbfce27996afc4383c8a487087bcb91a6290d5ceb8f18`**, exact official size. Pointer/Git/Xet/ETag hashes were not substituted.

After fsync, unchanged-target checks, the second writer scan and same-device checks, atomic `os.replace` installed the staged file and fsynced the weights directory. Canonical shard1 changed to **device2050/inode46530565**, size4933656472, mtime_ns1792075469181256902, ctime_ns1792075473093239590, one link. There was no missing-canonical-path window. Staging was consumed by replacement; the old unique quarantine was retained. No other checkpoint file, trusted manifest or checker was changed.

## Actual all-eight verification

Pinned repository/revision is **`microsoft/phi-4` / `2db69c1c3e91a05d2c64a3185acfbaf36f744e25`**. From **14:44:33.099335Z through14:45:27.700500Z**, the script performed exactly one sequential full read per canonical file. Each used an already-open binary FD and explicit SHA256 update loop, counted every byte, recorded final offset, path/realpath/non-symlink state and before/after FD/path stats, and rejected short reads or observed metadata changes. All eight had matching before/after path/FD identities and byte counts equal to exact expected sizes; all were regular, non-symlink, device2050, one link. No parallel hashes, repeated tool pairs or further probes ran.

Each digest/size matched the **unchanged trusted manifest**. All six safetensors matched saved pinned official raw `lfs.oid`/`lfs.size`. Both ordinary JSON files additionally matched official ordinary Git content-blob SHA1 computed from bytes retained during the same read: config`ab17e0b5838762a837102af7269223b5a20d52fd`, index`d9c4e28d4f7cc72949fdc86940c8a67583750436`.

| Canonical file | Bytes read / FD offset | Inode | Full SHA256 |
| --- | ---: | ---: | --- |
| config.json | 802 | 46531696 | `07eedad2c48798b6e3728e4a1b75e0e092019a375ba725a40e40c78d13664045` |
| model.safetensors.index.json | 20364 | 46531988 | `51f3004b8d5b478473f26eb8cb5ac7e5aacc39938ad365f0c8933b18dfa9a158` |
| model-00002-of-00006.safetensors | 4954690712 | 46532066 | `9f87a5897162ed988cfb0fac13879634b4bab3da5a756b4f9dd2437ef8145e20` |
| model-00003-of-00006.safetensors | 4902241352 | 46532067 | `19537df78a263aa0c0b2dc12dbce5908021e30a25e528699b08642c3999eeb05` |
| model-00001-of-00006.safetensors | 4933656472 | 46530565 | `cafbe72210c39b19270cbfce27996afc4383c8a487087bcb91a6290d5ceb8f18` |
| model-00004-of-00006.safetensors | 4771169120 | 46662332 | `d4f17100a39c19d352f2e8108eef6fb975afb86808e50d78a075e162f1edfc93` |
| model-00005-of-00006.safetensors | 4771169120 | 46662340 | `a72666b6001d76e7a9dc3ebe0d05a2c3316f546a8c6779c87343f296bdf82e50` |
| model-00006-of-00006.safetensors | 4986116216 | 46530563 | `a9bfeeea354e31503d09a864e6cd5bd0f1230664065b6a2988b05e22b3228d77` |

Full nanosecond mtime/ctime, exact absolute/real paths, FD links, per-read UTC endpoints, expected/actual counts and all assertions' recorded inputs are in `repair.json`. The manifest remained byte-identical after verification, SHA256 **`2176fe259427e75d11ee89ae3df0c9b2beff4ca211de47632273c8487bef3e09`**. No disagreement appeared in this bounded verification; this says nothing about unobserved future reads.

## Retained uncertainty, constraints and handoff

The current canonical read set passes. The historical shard3 cross-read disagreement, old shard6 quarantine discrepancy, and causes/timing of shard1/shard6 corruption remain unexplained. SMART and successful hashes do not establish system reliability. Prior corrected GPU-branch PCIe findings were not attributed to SATA storage. RAM/offline host testing and a controlled independent-host/content comparison remain warranted under their own bounded authorization; no such test, cache clear, reboot, filesystem repair, package operation, process kill or hardware change occurred here.

The prior producer report, failed QA, hash-repro report, initial sudo-blocker report, both failed training attempts and old run evidence remain intact. Preserve **11100MiB** conservative total-minus-actual-free cap and remaining **5960s training/development /8060s overall** budgets. Integrity repair resets neither attempts nor training budgets and authorizes no new training. No live orders, model loading, GPU work or predictive-performance claim occurred.

Next bounded milestone: independent QA of the actual repair, source/provenance, preserved old inode and current canonical integrity, followed by overseer status/integration decisions. This producer report is not its own approval.

## Evidence paths and hashes

`MAIN` is `/home/linde/Desktop/crypto-predictor`; `SYSTEMS` is `MAIN/.worktrees/systems`. New ignored artifacts are **SYSTEMS `runs/ltc-highres/shard1-repair/`**. The complete execution source and JSON record are retained. The JSON records exact source/input paths and hashes, stable descriptor checks, lock receipts, scans, HTTP whitelist and every verification result. `artifact-hashes.json` inventories local evidence; `preserved-inputs.json` confirms earlier reports and manifest remained unchanged. Python/OpenSSL/platform strings from the same `/usr/bin/python3` executable were captured after completion in `tool-versions.json`; no weight reads accompanied that bookkeeping.

| Input/artifact | SHA256 |
| --- | --- |
| MAIN supplied host-smartctl-x.txt | `d104504e8c35ba5bec6f4418b9a154fd22ef3afdb66720e9bc3f614c6da870ba` |
| MAIN shard1-repair/task.json | `f41d0e70e3e142af46ec13f6c6d6e3a25282bb26e4af8fd2a13c08d0328bd0a7` |
| MAIN integrity/official-tree.json | `8786f1bf5fc51ad6eeb8c0e82e3e1545c29194fe26fe14a66bdb09b8e4ff9d09` |
| MAIN integrity/remaining-budgets.json | `71ac893d69ab0b43f48959fe1f6f916c44b19c189f27d1c24be9f94408042168` |
| repair_shard1.py | `7e98a10e3c3feef20f7159d398fcbec684b3cee02fc96b2c94d6f6457a828c65` |
| repair.json | `855cf4872c6f4e09516e4ee9e077af2dac888cd9bbb850160f01dacc8b24845c` |
| repair.log | `9517dfe612b34ffa07c4f084ddf05e3e4ab71f687cded9adf2a1329af1efa739` |
| preserved-inputs.json | `30c2fb494cae516daba0bf5ee196245f2e825a5c772117ce3851f5302e9d7cfc` |
| tool-versions.json | `91c09816d7d81f74eb8475612795fd24eb7bef4e0283530233301026c7b55663` |

Checks actually run: source compilation passed; authorized repair command exited0; original/staged/full canonical descriptor checks and official comparisons passed; original reports/manifest hashes were preserved; report whitespace review passed. No broad test suite or repeated weight verification ran.
