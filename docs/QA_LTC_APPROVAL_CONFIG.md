# Independent LTC approval-config consumer review

Outcome: **PASS, optional config consumption and CLI/run plumbing only**, 2026-10-13. Reviewer task `ltc-approval-config-review`; producer `ltc-approval-config-consumer`. Relevant edits require renewed review before integration.

Actual reviewer `/root/ltc_existing_evidence_qa`, STANDARD `gpt-6.1-sol`, medium effort, distinct from producer. Requested and runtime identities remain separate; runtime session `01a136e7-a627-7750-bbd2-c6f6b4f0455f` was confirmed in main `runs/ltc-first-real/ltc-existing-evidence-review.identity.json`, with new assignment invocation/exception recorded by overseer. Effective handoff model STANDARD; GLiDE recommendation standard/qa/single/none. User explicitly authorized this narrow task-scoped STANDARD review of registration/config consumption. Inferred critical/advanced logical policy slots are not the actual reviewer model; no global floor or permission changes.

## Frozen two-file scope

| File | SHA256 |
| --- | --- |
| crypto_predictor/ltc_mean_variance.py | 3707072bc58d7db1f5aacefe2c677e67e8f938dee413ec689ac3089a67f3d646 |
| tests/test_ltc_approval_config.py | f2b5e97303eed8637694615f7de53e7fc55b0f3b5dfc3c157b47e92e20c5d00f |

Hashes independently recomputed and match worker summary `runs/ltc-first-real/approval-config-worker-summary.json`. Runner compared directly against original archived loss producer `.worktrees/router-model/crypto_predictor/ltc_mean_variance.py`, SHA256 `9e562400ca8609f36298ee50c80a2bded34af3fec675022ed229a6071a97fa48`.

Direct diff has four hunks: optional trailing `router_config=None` argument to approval helper, validated config loaded by existing `routing_policy.load_config` into existing `Router`; optional trailing run argument passed to gate; CLI `--router-config` option; CLI forwarding. Omitting config passes `None` to Router, retaining its existing default loader. No mutation of global config, policy, router, provider, GPU launcher, loss/head, datasets, predictions, or original archived source. Output and training behavior beyond this approval callsite are unchanged.

## Checks actually run

All commands ran in `/home/linde/Desktop/crypto-predictor/.worktrees/router-qa`, using existing main CPU environment.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /home/linde/Desktop/crypto-predictor/.venv/bin/python -m pytest -q tests/test_ltc_approval_config.py > /home/linde/Desktop/crypto-predictor/runs/ltc-first-real/approval-config-qa-tests.log 2>&1
PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /home/linde/Desktop/crypto-predictor/.venv/bin/python /tmp/ltc_config_qa_adversarial.py > /home/linde/Desktop/crypto-predictor/runs/ltc-first-real/approval-config-qa-adversarial.log 2>&1
```

First exit0: **15 passed in1.43s**. Second exit0: independent adversarial probe PASS. Diagnostic source retained main `runs/ltc-first-real/approval-config-qa-adversarial.py`; log retains two independently computed hashes and PASS. Targeted `diff -u` against archived runner intentionally exited1 because the four expected hunks differ. `git diff` produced no tracked-file diff because this candidate is untracked in isolated QA worktree; direct file comparison supplied actual scope evidence. No failed correctness check.

Tests use actual Router key, transaction HMAC ledger and approval validation in a hermetic temporary root. Fixture seeds an already reviewed producer state inside the signed transaction; it does not claim to rerun full routing/review registration. Matching scoped config passes; omitted config passes an approval signed against default config; omitted/wrong config rejects a scoped approval. Missing approval, reviewed source/report/evidence edits, unsigned ledger edits, baseline edits, manifest dataset mismatch and source mismatch all fail. CLI omitted/present configs and run forwarding are checked without fitting. The extra independent probe accepts a valid signed scope, alters selected config model-map version and confirms rejection, then asserts original gate body, shared-lock callsite and synthetic-probe implementation are byte-identical to the original archived runner.

## Findings and limits

No blocking findings in this narrow scope. `load_config` applies existing JSON/size/duplicate/schema checks. Config selection supplies the config against which existing signed approval is validated; it does not waive config digest/version/model-map comparison. `Router.status` authenticates ledger and current snapshots; helper rechecks `_approved` inside transaction. Report hash/symlink check, exact source snapshot check, reviewed dataset/prediction fingerprint check, baseline manifest dataset check and four source hashes remain byte-for-byte unchanged. Wrong config cannot make the retained scoped approval pass. Data approval is still checked before `prepare_data` and model fit; Phi4 shared-lock requirement remains ahead of cache processing.

Prior50 loss/integration checks and formally registered existing data/GPU review are reused for unchanged scope; no loss suite, broad suite, GPU job, fit, fetch, holdout score or network call occurred. This config-consumer PASS grants no host launch permission, no new routing consent, and no predictive-performance promotion. Missing/unapproved/changed evidence continues to block fitting. Overseer must formally register this report and integrate these exact candidate bytes; later real experiment execution/results require their own independent review, fixed budget and systems-only shared GPU lock.
