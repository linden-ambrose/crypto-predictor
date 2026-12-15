# QA: shard-3 cached/direct read discrepancy (2026-10-26)

Task: `shard-read-discrepancy-qa-v1`, independent review of the evidence from the failed
`pair-diagnostic-gpu-v1` launch. Reviewer: a distinct QA actor. The review was read-only. No weight or
data bytes were read or hashed, nothing ran on the GPU, nothing was evicted or repaired, and no run
records were edited.

**Verdict: PASS_WITH_CONDITIONS.** The record supports one specific finding: on 2026-10-26, buffered
reads of shard 3 returned bytes that differed from the bytes on disk. The record does not support any
claim about the cause, about RAM in particular, or about earlier results.

## Evidence located

| ID | Source | Content |
|---|---|---|
| E1 | `runs/pair-diagnostic-v1/gpu-job.log`; `actual-diagnostic/manifest.json` (`created_at` 15:05:38Z, `status` failed, `error`) | The launcher raised `ValueError: Phi4 weights fingerprint mismatch: model-00003-of-00006.safetensors` in `verify_official_weights` (`scripts/highres_probe.py:105-118`). |
| E2 | `cleanup-receipt.json` (15:05:59Z) | The launcher and diagnostic processes were absent and the lock was reacquired. `compute_apps` still listed another GPU process, `717844, 200 MiB`, which is not identified. |
| E3 | Transcript `7fb51195…jsonl` line 2089/2090 (15:06:36Z) | Python `hashlib.file_digest` buffered read of `/home/linde/Desktop/crypto-predictor/weights/phi4/model-00003…` gave `3088b1d57b650187` in **3 s**. Sizes matched; mtime was 2026-10-11 13:23 (minute precision only). |
| E4 | Transcript line 2098/2104 (15:06:54Z) | `dd if=$f bs=4M iflag=direct status=none \| sha256sum` gave `19537df78a263aa0` in **15.3 s**. `ls -l` showed 4902241352 bytes. Device: ext4 on `/dev/sda2`, a SanDisk SATA SSD. |
| E5 | Transcript line 2111/2112 (15:07:19–15:07:35Z) | `sha256sum` buffered read 1 and read 2 both gave `3088b1d57b650187`. Then `dd iflag=nocache count=0`, then a buffered read gave `19537df78a263aa0`. |
| E6 | `weights/phi4/download-manifest.json`, shard-3 entry only | `bytes` 4902241352; `sha256` = `official_lfs_sha256` = `19537df78a263aa0c0b2dc12dbce5908021e30a25e528699b08642c3999eeb05`. |
| E7 | `docs/PHI4_COMPATIBILITY.md:17-31`, `docs/PHI4_SHARD6_INTEGRITY.md:22-27,66`, `docs/PHI4_HASH_REPRO.md:28-34` | The hash was pinned from Hugging Face `lfs.oid` metadata for revision `2db69c1c…` before download. Earlier records show integrity events on shards 1 and 6, and an unresolved historical Python `973e7a…` disagreement on **shard 3**. |
| E8 | Transcript line 2220/2221 (16:17Z) | No EDAC memory controllers were listed (`edac/mc` is empty) and no MCE or hardware-error lines appeared. `memtester` is installed but was not run. |
| E9 | Proposal "Host integrity event" (`docs/ASSET_SET_PAIR_PILOT_PROPOSAL.md:360-370`) | The overseer's summary. |

The current mount is `rw,relatime,errors=remount-ro` (default `data=ordered`). The logical and
physical block size is 512 bytes. These were checked at review time and are not part of the event record.

## Ratings

**(a) Direct read bypassed the page cache: ESTABLISHED (by inference, not instrumented).**
- On ext4 with `data=ordered` and no encryption or verity, the O_DIRECT path is used.
- GNU `dd` does not silently fall back when O_DIRECT is unsupported; it fails with an error, and no
  error appears in E4.
- A 4 MiB aligned request at EOF returns a short read, which is harmless here because the output
  is streamed into `sha256sum`.
- Two observations confirm the bypass. The direct read returned a different digest from the cached
  pages read just before and after it (E3, E5). It also took 15.3 s, which is SSD speed, against 3 s
  for the cached reads.
- The bypass was not measured directly: no `fincore`, `strace` or `iostat` evidence exists.

**(b) Complete read of the same file: ESTABLISHED for content, PARTIAL for identity.**
- The byte count was not recorded (`status=none`).
- A match to the pinned SHA-256 for a 4,902,241,352-byte object nevertheless implies that exactly
  the full, correct byte stream was read.
- The path is the same in E1 (`ROOT/weights/phi4`), E3 (printed absolute path) and E4/E5
  (`cd weights/phi4`).
- The inode was never printed. The first attempt to print it failed (transcript 2082, numpy import
  error) and the retry dropped it.

**(c) Pinned authoritative hash: ESTABLISHED.**
- The local manifest stores `sha256` and `official_lfs_sha256`, and the two are equal (E6).
- Their provenance is the official HF `lfs.oid` metadata recorded before download (E7).
- That metadata was not re-fetched during the event.
- Only 16 hex characters of each observed digest were printed. The full `3088b1d5…` digest is not
  recorded.

**(d) File identity before and after: MISSING.**
- The record has size (all reads), mtime at minute precision (E3), and the `ls -l` date (E4).
- It has no inode, device, ctime, nanosecond mtime or a stat taken after the reads.
- A `stat` taken now (inode 46532067, dev 2050, mtime 2026-10-11 13:23:50.247685447 −0400) comes from
  review time and does not substitute for this.

**(e) Read order: ESTABLISHED. Not confounding for the cache/disk discrepancy.**
- Order of reads:
  1. Launcher buffered read (digest not recorded).
  2. Python buffered read: `3088b1d5`.
  3. O_DIRECT read: `19537df7`.
  4. `sha256sum` buffered read: `3088b1d5`.
  5. `sha256sum` buffered read: `3088b1d5`.
  6. `fadvise(DONTNEED)`.
  7. Buffered read: `19537df7`.
- The wrong digest persisted after the direct read (reads 4 and 5). That fits Linux behaviour: a
  direct read does not invalidate clean cached pages.
- Before an O_DIRECT read, Linux writes back any dirty pages in the range. The direct read still
  returned the correct digest, so the wrong cached pages were clean: never written to disk, and
  dropped by `DONTNEED`.
- Limits:
  - Page residency was not checked before or after `nocache`.
  - The exit status of the eviction was not checked.
  - Only one post-eviction read was made, with no timing, so the order does not prove the final read
    came from disk.
  - When the bad pages entered the cache is unknown.

**(f) Writer exclusion: UNSUPPORTED.**
- No `lsof`/`fuser`, no process list and no file lock were recorded.
- An unidentified GPU process 717844 existed at 15:05:59 (E2).
- Size and mtime were unchanged, and the clean-page inference in (e) makes a disk write unlikely.
  This is still inference, not exclusion.

**(g) Source of the failing hash and independence of the repeats: the launcher's digest is
MISSING; the claim of independent reads is UNSUPPORTED.**
- The launcher's check (E1) raises on a size mismatch or on either digest mismatch. It records
  neither the observed digest nor which condition failed.
- `3088b1d5` comes only from the overseer's separate commands, and it was observed **three** times,
  not two: once from Python (E3) and twice from `sha256sum` (E5).
- Two different hash implementations agreed, which argues against a hashing-software fault.
- All three reads were served from the same cached pages, so they show that one cached copy stayed
  wrong. They are not independent reads of the file.

## What the record supports
- On 2026-10-26, between 15:06:36 and 15:07:35Z, the page-cache copy of shard 3 consistently hashed
  to `3088b1d5…`.
- At 15:06:54 the on-disk bytes, read with O_DIRECT, hashed to the pinned official
  `19537df7…`. After a file-scoped cache drop, a buffered read matched as well.
- The launcher's rejection is consistent with this, assuming its read also came from the cache,
  which is plausible but not recorded.

## What it does NOT support
- **Defective RAM.** The wrong cached copy could equally come from:
  - a transfer error on the fill path (SATA, controller or SSD read returning wrong data at fill time);
  - a kernel or filesystem fault;
  - a CPU or memory fault.

  Non-ECC hosts show no MCE, so the absence of MCE lines proves nothing. The proposal's sentence
  "concrete evidence of in-memory corruption on this host (RAM or kernel)" overstates this. The
  record shows only a cache/disk inconsistency of unknown origin and unknown extent: no `cmp` or
  offset of the differing bytes was taken.
- **On-disk contents are healthy in general.** The direct read covers shard 3 at 15:06:54 only. It
  says nothing about the other shards, the data stores, or other times. E7 shows that earlier
  events on shards 1, 3 and 6 were never resolved with O_DIRECT reads.
- **Earlier results are corrupt, or certified.** Earlier launch-time hash checks certify only the
  bytes read at that check. Later loads read the cache again and are not covered. The time at which
  the bad pages entered the cache is unknown.

## Missing evidence
- Full launcher digest, and which condition failed.
- Full `3088b1d5…` digest.
- `stat` before and after the reads (inode, device, ctime, nanosecond mtime).
- `dd` byte count and exit status.
- Page residency before and after eviction (`fincore`), and the eviction's exit status.
- Location and extent of the differing bytes.
- Open handles and writers; identity of PID 717844.
- Time the cache was filled.
- SMART and kernel I/O error logs.
- Any memory test.
- A repeat of the experiment.

## Conditions
1. Correct the proposal wording, which is owned by the overseer. State "cached copy differed from
   the on-disk bytes; cause unknown (RAM, kernel or I/O fill path)". Do not state "in-memory
   corruption" or "on-disk bytes are intact" beyond shard 3 at 15:06:54Z. Cite three cached
   `3088b1d5` reads from two tools, not two independent reads.
2. Change the weight check so that a failure records the full observed digest, which condition
   failed, and `stat` (inode, device, size, ns mtime). This needs separate code review.
3. Before any re-launch decision, the systems role runs a bounded read-only diagnostic. For every
   weight shard: an O_DIRECT hash plus a buffered hash, `stat` before and after, `fincore`, and
   SMART and kernel-log capture. RAM testing (memtester, or offline memtest) needs separate user
   authorization.
4. Make no claim that earlier results are corrupted or certified based on launch-time hashes.
   Results that depend on weights read from the cache stay unverified with respect to this event.
