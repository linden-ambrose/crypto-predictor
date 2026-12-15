# Read-only preparation for a manual offline RAM test

The machine booted in UEFI mode with **Secure Boot disabled**. No bootable memory tester was found in the accessible package/filesystem evidence. The installed `memtester` is a Linux userspace program, not an offline boot target. DIMM configuration remains unknown because the one privileged DMI query required an interactive sudo password. No test, reboot, installation or boot/firmware change was performed.

Task `ltc-highres-ram-prep`, systems role, assigned isolated worktree `/home/linde/Desktop/crypto-predictor/.worktrees/systems`; sole tracked output is this report. Requested genuine GLiDE route is `standard/systems/single/none →gpt-6.1-sol/medium`; the overseer records runtime identity separately. The user explicitly requested no separate QA assignment merely for these preparation instructions. The existing checkpoint repair QA is reused; no checkpoint bytes were reread here. Training stays stopped until the user reports the manual test outcome and the overseer assesses it.

## Observed hardware and boot state

One bounded supported-approved host read-only batch ran **2026-10-15T15:16:05.580336Z–15:16:05.904061Z**. Its top-level exit was0; individual material failures below were retained rather than treated as successful checks. Every subprocess had a30s timeout.

| Item | Observed result | Source/limit |
| --- | --- | --- |
| CPU | AMD Ryzen7 2700X Eight-Core Processor; one socket,8cores,16threads; x86_64 | `lscpu --json`, exit0 |
| Motherboard | ASUSTeK COMPUTER INC., **TUF B450M-PLUS GAMING**, Rev X.0x | Readable targeted `/sys/class/dmi/id/board_*` fields |
| Firmware | American Megatrends Inc., **2406**, date11/23/2020 | Targeted `bios_vendor`, `bios_version`, `bios_date` |
| OS-visible memory | **32769968KiB**, about31.25GiB | `/proc/meminfo` MemTotal; does not establish installed module layout |
| Installed DIMMs | **Unknown** count, occupied slots, module size/type/speed, manufacturer/part number, configured timings and ECC status | Privileged DMI query did not execute |
| Boot mode | UEFI | `/sys/firmware/efi` exists; GRUB has `x86_64-efi` directory |
| Secure Boot | **Disabled at inspection time** | `mokutil --sb-state` exit0, `SecureBoot disabled`; EFI SecureBoot byte0 agrees; SetupMode byte0 |

No serial number or asset-tag dump was captured. OS memory total must not be used to guess “2×16GB”, “4×8GB”, DDR type, slot population or ECC. CPU/board capabilities likewise do not establish actual DIMMs or enabled ECC.

The only attempted privileged DMI command was:

```text
sudo -n dmidecode --type 16,17
```

It exited **1** with exact stderr **`sudo: a password is required`**. Supported tool approval did not supply host OS authentication. It was not retried or bypassed. To collect the missing read-only configuration locally in a normal terminal, the user can run:

```bash
sudo dmidecode --type 16,17 | sed -E '/^[[:space:]]*(Serial Number|Asset Tag):/d'
```

This displays physical-memory-array and module details while excluding serial/asset-tag lines from output. Preserve occupied locator/bank, size, type, configured speed, manufacturer/part number and total/data width/error-correction fields when sharing. A firmware's incomplete DMI data should still be labeled unknown rather than inferred.

## Existing testers and protected boot paths

`dpkg-query` found **`memtester 4.6.0-1 installed`**, but no `memtest86+` or `memtest86` package. The combined package query exited1 specifically because those two packages were absent; stderr is retained. No `/boot/memtest*` file was found in readable `/boot`; `/usr/lib/memtest86+` and `/etc/grub.d/20_memtest86+` were absent.

The generated **`/boot/grub/grub.cfg` was permission denied**. Both **`/boot/efi` and `/boot/efi/EFI` were permission denied**. Empty EFI glob results therefore cannot establish that no memory-test EFI file exists. An existing GRUB entry or separately copied EFI tester remains **unverified**, rather than proven absent. No permissions were changed and no boot configuration was written.

To inspect protected configuration manually with normal host authentication, these commands are read-only:

```bash
sudo awk 'tolower($0) ~ /memtest/ {print NR ":" $0}' /boot/grub/grub.cfg
sudo find /boot/efi/EFI -maxdepth 3 -iname '*memtest*' -print
```

No installed offline tester's version, UEFI compatibility or boot-menu entry could be established. `memtester` does not fill that evidence gap, and it was not launched. The manual procedure below uses official documentation checked separately by the overseer; it is distinct from this worker's local host evidence.

## Accessible memory-error evidence

Targeted kernel journal queries inspected only the current and immediately preceding boot, up to100 matching entries each, for MCE, EDAC, machine-check, bad-page and memory-corruption/failure patterns. Both exited0 and returned only:

```text
MCE: In-kernel MCE decoding enabled.
EDAC MC: Ver: 3.0.0
```

These are initialization messages, not recorded memory errors. The EDAC directory `/sys/devices/system/edac/mc` had only `power`, `subsystem` and `uevent`, with no `mc*` controller counters. Thus **no actual memory-error event was found in this bounded accessible evidence**, but neither usable ECC coverage/counters nor absence of past errors was established. Both journal queries warned that one historical `.journal~` was truncated and ignored; that missing history limits negative conclusions. No broader log or storage investigation followed.

## Manual-test prerequisites and interpretation

Before the user reboots, save work and prepare official x86_64 UEFI-compatible offline memory-test media, such as Memtest86+ or PassMark's free MemTest86 USB image. No Linux package installation is required for the USB route. No usable installed offline boot target has yet been confirmed. USB image writing requires a spare USB and explicit identification/confirmation of the exact device before anything is overwritten; no image-writing command is supplied or executed here. First collect the missing DMI output above and list disks read-only:

```bash
lsblk -o NAME,PATH,SIZE,MODEL,TRAN,RM,MOUNTPOINTS
```

Any required media preparation is a separate user decision; this task created no USB, downloaded no tester and changed no firmware or GRUB settings. Secure Boot is currently disabled, so there is no reason from this snapshot alone to request a Secure Boot change. The overseer checked the exact [ASUS board manual](https://dlcdnets.asus.com/pub/ASUS/mb/SocketAM4/TUF_B450M-PLUS_GAMING/E14211_TUF_B450M-PLUS_GAMING_UM_WEB.pdf) for Del/F2 firmware entry and Boot Menu, plus the official [ASUS Boot Menu instructions](https://servers.asus.com/support/faq/detail/1013017) for F8.

Once the correct media has been prepared and work saved, the user manually reboots through the GUI, opens the one-time Boot Menu with F8 during POST or enters UEFI with Del/F2 then selects Boot Menu/F8, and chooses the **UEFI USB** entry. Do not change persistent boot order or firmware/RAM settings for this first observation. Run the tester's default full suite at the existing RAM settings through **four complete passes** as a bounded initial screening; duration is unknown in advance. Four passes are this investigation's initial target, not a claim that the official manual requires exactly four. The [Memtest86+ manual](https://memtest.org/readme), checked by the overseer, advises multiple passes for intermittent errors.

At the tester screen, record tester name/version, detected memory capacity/configuration, settings/test selection, completed passes, elapsed time and exact error count; preserve a photo or saved result. If the tester reports errors or hangs/resets, record the failure and stop relying on the machine for training pending diagnosis. Errors can implicate the memory subsystem, including DIMMs, controller, settings or board; they do not by themselves identify a specific module. A passing offline test narrows the investigation but does not prove complete hardware reliability or explain the historical checkpoint inconsistencies. Any DIMM isolation, firmware setting change or further test needs its own bounded plan.

The existing independent checkpoint QA/current integrity PASS is reused; this report creates no new integrity or predictive-performance claim. The unexplained historical read instability remains. No model/GPU/training/live-order activity occurred, and no checkpoint scan/hash/download or SATA investigation was repeated. The **11100MiB** conservative GPU cap and **5960s train/development /8060s overall** budgets remain unchanged; there is no new training authorization.

## Evidence and actual checks

All new ignored artifacts are under **`/home/linde/Desktop/crypto-predictor/.worktrees/systems/runs/ltc-highres/ram-prep/`**. `inspection.json`/`inspection.log` retain exact argv, sanitized DMI policy, useful complete stdout, material stderr, per-file errors/hashes, package results, directory visibility and UTC endpoints. Only selected DMI output fields would have been recorded had sudo succeeded. `input-hashes.json` records MAIN `runs/ltc-highres/ram-prep/task.json`; `artifact-hashes.json` inventories sources and outputs.

| Artifact | SHA256 |
| --- | --- |
| inspect_ram_readonly.py | `44fbcf639fdab9d0afc3031328dc779aae76a4447f287b5eea512c95b796005a` |
| inspection.json | `493d7b4cf64fe237165e43dffd1b61bbfd5d5786aed4c63cd57b8e52b0783138` |
| inspection.log | `493d7b4cf64fe237165e43dffd1b61bbfd5d5786aed4c63cd57b8e52b0783138` |
| input-hashes.json | `138cdf9bcaef443ad4b9e87970da7f40e00c1e56f5362181d3b95e1f28b343f6` |

Checks run: the single read-only host batch, exact small-artifact hashes and report whitespace review. No tests or broad regression suite were run; no separate QA was commissioned for these instructions.
