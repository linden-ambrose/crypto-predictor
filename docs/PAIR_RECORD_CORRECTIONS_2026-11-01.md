# Record corrections, 2026-11-01 (pair diagnostic v3 and the 2026-10-28 re-verification)

Written by the implementation owner of router task `pair-c-run-code-r2` (Claude Code subagent; preparation
only). This file corrects statements by **linking** to the original records. No signed record, ledger,
receipt, manifest or failure evidence was edited, and no old authorization is renewed. Where a correction
depends on the artifact review, the source is cited and the fact was not independently re-derived here.

## Corrected statements

| # | Statement as recorded | Where it was originally stated | Correction |
|---|---|---|---|
| 1 | "requested through the host permission prompt for the exact launch command" | `runs/pair-diagnostic-v3/gpu-authorization.json` (sha256 `09c68c7d…3eee42`) fields `host_approval` and `host_approval_note`; `runs/pair-diagnostic-v3/gpu-launch.json` `host_approval` (constant `crypto_predictor/pair_preflight.HOST_APPROVAL`) | The execution policy permitted the v3 launch command automatically. The recorded permission decision is `accept`, `source: config`, `reasonType: classifier` ([QA_PAIR_DIAGNOSTIC_V3_ARTIFACTS.md](QA_PAIR_DIAGNOSTIC_V3_ARTIFACTS.md) §3 item 3 and condition R2). No interactive approval is recorded. This is separate from the user's explicit experiment authorization (2026-10-29 text, quoted in the same file's `user_authorization`). The `host_approval` wording therefore described the mechanism inaccurately. This file does not claim a manual approval and does not certify the permission mechanism. Whether the automatic accept counts as "normal host approval" is still the user's call. |
| 2 | "PASS" for the 2026-10-28 re-verification | `runs/pair-diagnostic-v3/gpu-authorization.json` `btc_eth_reverification.result: "PASS"`, which records the 2026-10-29 binding check (stat identities, manifest bindings), and summaries citing it | That "PASS" is correct for the 2026-10-29 binding check but omits the record's own `all_pass: false`. The original record is `runs/pair-diagnostic-v1/reverify-2026-10-28/reverify.json` (24,834 bytes, sha256 `86a693589520588c193bd068ec888db7b4b20921eff055da3d9ed2d1870bb15f`, as bound by the v3 authorization `btc_eth_reverification.evidence`). Its own `all_pass` is **false**. Results: 36 files (8 Phi-4, 28 BTC/ETH payloads) were read with `dd bs=4M iflag=direct`, with `mismatches: []` and stat identical before and after. The buffered BTC-USD and ETH-USD verifiers passed. The buffered Phi-4 verifier **failed** on `model-00002-of-00006.safetensors`. The single authorized buffered repeat (`repeat.json`, sha256 `8a7662e3…`) failed on shard 5. Characterization is in `followup.md` (sha256 `337aff0e…`). |
| 3 | Authorization authorship implied by its use as "the" v3 authorization | `runs/pair-diagnostic-v3/gpu-authorization.json` `written_by: "systems-role operator (pair-diagnostic-v3-gpu); written once, never altered"` | The systems operator `claude-code:7fb51195-ef91-41d0-9f45-25f60874ebc5/agent-a0532b881245cb69a` wrote it (`runs/pair-diagnostic-v3/gpu-operator.json`, sha256 `09f1ce6b…`). It implements the user's 2026-10-29 instruction, which the overseer relayed. The file is operator-written and carries relayed consent. That consent exists in the conversation, not as an artifact, and cannot be machine-verified (QA M2). |
| 4 | Key wrapper "reads only the FASTINO_API_KEY line of the project .env into the launcher environment" | v2/v3 binding text `scripts/pair_diagnostic.WRAPPER_BEHAVIOUR`, copied into `runs/pair-diagnostic-v3/gpu-authorization.json` `key_wrapper.behaviour` and `gpu-launch.json` `key_wrapper.behaviour` | `runs/pair-trainer-v1/with_key.py` (sha256 `49a419ac24094df2bd10d794845560048ab960e95860d97b14aed29f314c0f95`) behaves as follows. It reads **every** line of the project `.env` in memory and keeps the **last** `FASTINO_API_KEY` match. It sets that value in the environment of the command it execs; that is the GLiDE routing key for the host launcher. The GPU child environment filter (`scripts/pair_trainer.child_environment`) removes names containing KEY/TOKEN/SECRET/PASSWORD/CREDENTIAL. The wrapper prints one boolean line (true means a matching line was found, even with an empty value), chdirs to the project root and calls `os.execv`. The v3 authorization already carried an accurate `key_wrapper_actual_behaviour` next to the inaccurate bound text. The C-run binding carries the accurate text (`scripts/pair_c_run.WRAPPER_BEHAVIOUR`), and the launcher refuses an authorization with the old text. |

## What the 2026-10-28 record does and does not support

- **Reusable**: the 36 direct-read digest matches and the recorded stat identities (dev, ino, size,
  mtime_ns, ctime_ns), together with the index (`6d253175…`) and full-verify (`dba46564…`) bindings. They show
  that the on-disk bytes matched the manifests at that time. Later runs may reuse them only while every
  current stat identity equals the recorded one and the manifests are unchanged. The C-run launcher checks
  both (`scripts/pair_c_run.verify_reverify_identities`): stat comparison, and the 36 recorded expected sha256
  values against the current Phi-4 download manifest and store `metadata.json` payloads (JSON only), with no
  new full hashing.
- **Not reusable**: any claim that buffered reads return those bytes. This covers the page cache, the
  `from_pretrained` load and buffered store opens. On this host, buffered reads of Phi-4 shards 1, 2, 3 and 5
  have each mismatched at some point, cause unknown. The record is not a certification of host reliability and
  does not replace the in-run direct-I/O Phi-4 verification, which stays in place.
- **Summaries to correct**: summaries that cite the record as "PASS" should point to this file. The places
  are STATUS (overseer-owned) and the v3 authorization field, which is signed and stays unedited.

## Also noted (reviewer observations, not new findings)

- `runs/pair-diagnostic-v3/actual-diagnostic/progress.json` stays at phase `loaded` with `completed_steps 0`.
  It is the reused watchdog's loading-phase marker, not a training progress file, so it looks stale (QA M4).
  The C run reuses the same watchdog and will show the same behaviour. Its training progress lives in the
  manifest and the checkpoint pointers.
- The telemetry worker exited with code −15 at shutdown. That is SIGTERM from the sampler's own
  `__exit__`, with `errors []` and no telemetry gap (QA M5).
- Both points come from [QA_PAIR_DIAGNOSTIC_V3_ARTIFACTS.md](QA_PAIR_DIAGNOSTIC_V3_ARTIFACTS.md) §8.
