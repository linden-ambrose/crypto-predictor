# Phi-4 shard1 storage-health gate and authorized repair

Outcome: **BLOCKED before storage-health assessment or repair.** The approved package installation command failed because host sudo requires interactive authentication. SMART health is unknown. No new weight full read, download, quarantine, replacement or all-eight verification occurred; checkpoint readiness remains blocked under the prior integrity findings.

Task `ltc-highres-shard1-health`, systems role, assigned worktree `/home/linde/Desktop/crypto-predictor/.worktrees/systems`; sole tracked output is this report. The overseer supplied genuine GLiDE route `standard/systems/single/none`, effective `gpt-6.1-sol/medium`. This continues the existing systems investigator thread; prior runtime identity was confirmed separately for `ltc-highres-hash-repro`. No new-turn actual model/effort observation was supplied to this report; requested and previously observed identity are not conflated. Independent QA is reserved at `docs/QA_PHI4_SHARD1_HEALTH_REPAIR.md`; that review can assess the safe stop and evidence, not certify unperformed health checks or repair.

## Exact stopping condition

`smartctl` was absent from PATH and `/usr/sbin`, `/usr/bin`, `/sbin`, `/bin`. `/usr/bin/apt-get` exists. The task explicitly authorized installing only smartmontools through the normal package manager and required favorable read-only storage health before any large checkpoint write.

The supported tool escalation mechanism approved this exact command, run from the systems worktree:

```text
sudo -n apt-get install --no-install-recommends --no-upgrade smartmontools
```

Actual exit code **1**, stdout empty, exact stderr:

```text
sudo: a password is required
```

Tool execution approval did not provide OS sudo authentication. The package manager did not run; no package installation or upgrade occurred. There was no sudo retry, password request/collection, alternative privilege method or health-gate bypass. No SMART information, error log or existing self-test log was obtained. The precise command execution UTC timestamp was not captured; `health-gate.json` records the UTC when its exact tool result was transcribed, explicitly distinguishing those meanings.

## Backing-device provenance

Bounded read-only metadata reidentified the checkpoint filesystem using:

```text
findmnt -T /home/linde/Desktop/crypto-predictor/weights/phi4 -o TARGET,SOURCE,FSTYPE,OPTIONS
readlink -f /sys/class/block/sda/device
```

Commands exited0. The sandbox mount source was `/dev/sda2[/home/linde/Desktop/crypto-predictor]`, filesystem **ext4**, options `rw,nosuid,nodev,relatime,errors=remount-ro`. Its underlying whole SATA disk is **`/dev/sda`**, with sysfs device realpath:

```text
/sys/devices/pci0000:00/0000:00:01.3/0000:01:00.1/ata1/host0/target0:0:0/0:0:0:0
```

This is consistent with the previous bounded host evidence identifying the SanDisk SDSSDA-1T00. Device topology alone establishes neither health nor stable content. No broad hardware investigation or fresh kernel-log scan was performed in this task.

## Preserved integrity state and boundaries

The previous report `docs/PHI4_HASH_REPRO.md` remains unchanged. Its last observed fixed GNU/Python pairs found shard1 SHA256 `c3605f7cf2e1e00d9380af80dd7949f140c4d0091f2f1aecbaa5a2807385460d`, while trusted official shard1 is **`cafbe72210c39b19270cbfce27996afc4383c8a487087bcb91a6290d5ceb8f18`**, size **4933656472** bytes. The prior observed shard1 identity was device2050/inode46531986. These are retained prior observations, not newly verified current bytes or a repair precondition established in this task.

Pinned repository/revision remains `microsoft/phi-4` / **`2db69c1c3e91a05d2c64a3185acfbaf36f744e25`**. The trusted manifest and saved official metadata were hashed as small evidence inputs and match their previous recorded identities. No manifest/checker/weight was changed. Prior failed QA, historical shard6 repair and quarantine, historical shard3 disagreement and unexplained cross-read inconsistencies remain preserved. No favorable health conclusion, repair success, storage reliability claim or causal explanation follows from this stop. Separate RAM/offline host testing remains warranted by the unexplained history and would need a bounded authorized plan.

The project lock was not acquired and the repair-phase writer scan was not reached because storage health was a prerequisite. No download, weight full read, staging file, new quarantine or canonical replacement occurred. The canonical project lock would serialize cooperating project activity only; it would not exclude unrelated or noncooperating writers. The earlier partial host process scans remain partial historical evidence and are not reused as current writer clearance.

The conservative **11100MiB** total-minus-actual-free cap, both failed attempts, and remaining budgets **5960s train/development /8060s overall** remain unchanged; no reset or training attempt follows. No GPU workload, model loading, live order or predictive-performance claim occurred. The overseer owns shared STATUS and integration.

## Required next action

An administrator/user must install the already-authorized package in a normal terminal with OS authentication and capture readable, read-only SMART output for this exact device:

```bash
sudo apt-get install --no-install-recommends --no-upgrade smartmontools
sudo smartctl -x /dev/sda | tee /home/linde/Desktop/crypto-predictor/runs/ltc-highres/shard1-health/host-smartctl-x.txt
```

The second command requests information and existing logs; it starts no self-test. `tee` runs as the normal user so the saved artifact remains readable. Preserve the smartctl exit code when returning the output, since pipeline completion alone does not establish device health. Active failure, pending sectors or uncorrectable errors require stopping checkpoint writes and addressing preservation/hardware first. Only after health can be assessed may the overseer continue the bounded single-shard authorization with fresh identity preconditions, lock/writer checks, preserved old bytes, one verified staged download and sequential all-eight verification. No repair should proceed from the unverified historical shard1 identity alone.

## Exact evidence and verification

New ignored evidence lives under **`/home/linde/Desktop/crypto-predictor/.worktrees/systems/runs/ltc-highres/shard1-health/`**. `health-gate.json` preserves command, approved-tool/failed-OS-auth distinction, exact exit/stdout/stderr, recorded UTC, backing-device output, absent tool paths, effective UID and actions not reached. `input-hashes.json` preserves exact input paths, sizes and SHA256. Original exact command output is also retained in the genuine tool transcript; JSON marks its result as a transcription.

| Source/artifact | SHA256 |
| --- | --- |
| MAIN `runs/ltc-highres/shard1-health/task.json` | `796cedf6b12586e315612d293dff98c0f3163f2310b9fc5e383aa6960d5cd29c` |
| MAIN `weights/phi4/download-manifest.json` | `2176fe259427e75d11ee89ae3df0c9b2beff4ca211de47632273c8487bef3e09` |
| MAIN `runs/ltc-highres/integrity/official-tree.json` | `8786f1bf5fc51ad6eeb8c0e82e3e1545c29194fe26fe14a66bdb09b8e4ff9d09` |
| MAIN `runs/ltc-highres/integrity/remaining-budgets.json` | `71ac893d69ab0b43f48959fe1f6f916c44b19c189f27d1c24be9f94408042168` |
| SYSTEMS `docs/PHI4_HASH_REPRO.md` | `09918beebb3745fe7ada8336a6976528e8f965b268ce20b532eca69294a36d91` |
| `health-gate.json` | `21bec76055897105853dbeb577a9735128271599720df86136496338aa293fbf` |
| `input-hashes.json` | `a506a5aff01e214c0e1168cbad54aba57159118a7f087c85ccbd3f0e3ef3fdaa` |

Checks actually run: bounded filesystem metadata and tool-presence checks passed; approved installation failed as recorded; exact small-input hashes matched retained evidence; report whitespace review passed. No repair/integrity tests or broad suite were run.
