# Phi-4 shard6 integrity diagnosis and single-shard repair

Outcome: **demonstrated shard6 content mismatch repaired; all eight trusted checkpoint files verified**. No GPU workload, model loading or training occurred. Distinct independent QA remains required. This repair does not authorize another training attempt.

## Diagnosis and authoritative provenance

Pinned model: `microsoft/phi-4`, revision `2db69c1c3e91a05d2c64a3185acfbaf36f744e25`. Canonical target:

```text
/home/linde/Desktop/crypto-predictor/weights/phi4/model-00006-of-00006.safetensors
```

It was a regular non-symlink with the same lexical and physical path; parent directory also resolved directly without a symlink. Before repair: device 2050 / inode 46662339 / one hardlink, size 4,986,116,216 bytes. Full Python hashlib and independent GNU `sha256sum` both returned the bad digest below; stat device/inode/size/mtime/ctime did not change during the Python read. Size alone was correct.

| Property | Before | After |
| --- | --- | --- |
| Content SHA256 | `6ee4215ed9315b9bde3abe207d0b3c3285eeda225332933628e2f65d37f87d80` | `a9bfeeea354e31503d09a864e6cd5bd0f1230664065b6a2988b05e22b3228d77` |
| Bytes | 4,986,116,216 | 4,986,116,216 |
| Canonical device / inode | 2050 / 46662339 | 2050 / 46530563 |
| Canonical symlink | false | false |

Official pinned metadata was retrieved read-only from Microsoft's Hugging Face repository:

- [Pinned official tree/LFS metadata](https://huggingface.co/api/models/microsoft/phi-4/tree/2db69c1c3e91a05d2c64a3185acfbaf36f744e25?recursive=false&expand=false).
- [Pinned official shard6 download](https://huggingface.co/microsoft/phi-4/resolve/2db69c1c3e91a05d2c64a3185acfbaf36f744e25/model-00006-of-00006.safetensors?download=true).

Its shard6 `lfs.oid` is raw-content SHA256 `a9bfeeea354e31503d09a864e6cd5bd0f1230664065b6a2988b05e22b3228d77`, LFS size 4,986,116,216. That matches the unchanged local trusted manifest and differs from the actual pre-repair bytes. Git-pointer `oid`, Xet hash and HTTP ETag were **not** substituted for the shard content SHA256. The saved official response is `runs/ltc-highres/integrity/official-tree.json` in the systems worktree, SHA256 `8786f1bf5fc51ad6eeb8c0e82e3e1545c29194fe26fe14a66bdb09b8e4ff9d09`. No observed bad hash was promoted into a manifest or integrity checker.

Before metadata retrieval, the web reader could not access the blob page and sandbox curl could not resolve Hugging Face; the supported approved host metadata request succeeded. The metadata request and one shard transfer were public official reads with no model-provider call or supplied token. Stored download evidence includes a whitelisted header subset, redirect origin and hashed redirect path; signed query parameters were redacted, and no cookie/authorization value was retained.

## Bounded authorized remedy

Diagnosis and proposed action were sent to the overseer before changing shared weights. After independent hash confirmation the overseer explicitly continued the user's previously authorized, single-shard remedy. Disk free before repair was 788,919,111,680bytes, exceeding two shard sizes plus 1GiB staging allowance.

Only shard6 was downloaded, once, to same-filesystem staging:

```text
/home/linde/Desktop/crypto-predictor/weights/phi4/.shard6-verified-download.partial
```

The single transfer took **299.790618s**, with a 600s loop deadline and 30s socket timeout, no request retry. Both streaming SHA256 and independent staged-file reread SHA256 matched the authoritative expected digest, and exact size matched before replacement. The transfer and all-eight verification completed from `2026-10-15T00:25:51.497246+00:00` to `2026-10-15T00:31:55.254994+00:00`. Staging was consumed by atomic replacement; no duplicate downloader was used.

Bad bytes remain at:

```text
/home/linde/Desktop/crypto-predictor/weights/phi4/.quarantine/model-00006-of-00006.safetensors.bad-sha256-6ee4215ed9315b9bde3abe207d0b3c3285eeda225332933628e2f65d37f87d80
```

The quarantine was a hardlink to the old inode, verified with the bad digest before atomically replacing the canonical pathname with the staged verified file. This preserved the original bad content without an in-place overwrite or a missing-canonical-path window. Quarantine stat in the repair record was captured before replacement, when the old canonical and quarantine names temporarily gave that old inode two links. The repaired canonical file is a distinct regular inode 46530563 with one link. No other shard, configuration, trusted manifest or integrity checker was changed.

## Reader/writer checks and prior-proof limits

Visible file-descriptor/inode and process-map scans found **zero matching active readers or writers** before download and immediately before replacement. The host scans recorded 313 and 315 inaccessible-or-exited process directories respectively. An earlier sandbox scan exposed a different process population and reported zero inaccessible directories; that does not establish full host visibility. These are point-in-time, visible `/proc` observations, not proof about inaccessible processes or a perpetual global reader lock. No process was killed, paused or preempted.

Prior successful official-checkpoint and high-resolution synthetic/real probe manifests record the same expected official shard6 hash, revision and logical path: main `runs/phi4-nf4-feasibility/manifest.json`, and systems `runs/ltc-highres/probe-synthetic/manifest.json` / `probe-real/manifest.json`. Those successful full checks support previously accepted bytes at that configured path. They do **not** retain a prior device/inode identity for shard6, so identical physical-file continuity cannot be proven. The old observed inode's mtime/ctime predated the later successes, but metadata alone does not establish byte integrity or the cause/time of mutation. No hardware, filesystem, application-writer or cache cause was diagnosed.

## All-eight post-repair verification

Every file below was fully read, its exact size/SHA256 compared with the trusted unchanged manifest, and checked against pinned official content identity. For six safetensors files this is official `lfs.oid` raw SHA256/size. For the two ordinary JSON files, trusted SHA256/size also matched and their computed ordinary Git content-blob identity matched official pinned metadata; no LFS pointer was involved for those JSON files.

| File | Bytes | Full SHA256 |
| --- | --- | --- |
| config.json | 802 | `07eedad2c48798b6e3728e4a1b75e0e092019a375ba725a40e40c78d13664045` |
| model.safetensors.index.json | 20364 | `51f3004b8d5b478473f26eb8cb5ac7e5aacc39938ad365f0c8933b18dfa9a158` |
| model-00002-of-00006.safetensors | 4954690712 | `9f87a5897162ed988cfb0fac13879634b4bab3da5a756b4f9dd2437ef8145e20` |
| model-00003-of-00006.safetensors | 4902241352 | `19537df78a263aa0c0b2dc12dbce5908021e30a25e528699b08642c3999eeb05` |
| model-00001-of-00006.safetensors | 4933656472 | `cafbe72210c39b19270cbfce27996afc4383c8a487087bcb91a6290d5ceb8f18` |
| model-00004-of-00006.safetensors | 4771169120 | `d4f17100a39c19d352f2e8108eef6fb975afb86808e50d78a075e162f1edfc93` |
| model-00005-of-00006.safetensors | 4771169120 | `a72666b6001d76e7a9dc3ebe0d05a2c3316f546a8c6779c87343f296bdf82e50` |
| model-00006-of-00006.safetensors | 4986116216 | `a9bfeeea354e31503d09a864e6cd5bd0f1230664065b6a2988b05e22b3228d77` |

The trusted `download-manifest.json` remained byte-identical before/after, SHA256 `2176fe259427e75d11ee89ae3df0c9b2beff4ca211de47632273c8487bef3e09`. Detailed proof is systems `runs/ltc-highres/integrity/repair.json`, SHA256 `635dcc902c98fd878a172b4d83b1fb0d0a92194b82aa1f888fdd4a76298833e0`. The bounded repair command/script and official response are retained beside that ignored artifact for independent reproduction; weights and repair artifacts remain outside Git.

## Preserved failures, budgets and handoff

Both failed training attempts and their reports/receipts remain unchanged. Attempt1: stale telemetry, 277.174526s, no committed update. Attempt2: shard6 integrity failure, host61.68865s / runner58.776588s, before model loading, no checkpoint. The original actual stale-query latency/root cause remains unknown. The reviewed telemetry contract, 11100 MiB conservative total-minus-actual-free cap, data/representation/loss/model precision and full schedule were not altered by this repair.

The overseer's immutable remaining-budget record charges ceil(277.174526)=278s + ceil(61.68865)=62s conservatively to **both** original caps, leaving **5960s training/development and 8060s overall**. No budget reset or new launch authorization follows. No third fit, capacity change, ingestion, broad test suite or model loading was performed.

Next bounded milestone: distinct integrity QA against this report/official metadata/quarantine/repaired bytes, then overseer status/router handling and any explicit future user decision. There is no remaining file-integrity blocker observed in the eight verified files; mutation cause and prior physical continuity remain unestablished.
