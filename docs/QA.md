# Independent milestone QA

Reviewer: independent QA worker, exclusive ownership of `tests/` and this
report, isolated `.worktrees/qa`. Data, model, smoke, and systems code were
authored by other workers or the overseer. All QA compute used CPU with one
PyTorch thread; no GPU workloads launched.

## Passed gates

`python -m unittest discover -s tests -v`: 16 tests passed (1.69 seconds), including future
append/value-change feature and prediction invariance, delayed observations,
exact/missing hourly label endpoints, ordered historical buckets, missingness,
chronological group partitions with strict target-endpoint purging, finite
nonzero encoder gradients through the frozen backbone, unchanged frozen
weights, checkpoint prediction parity, interval ordering, exact interval
score and width penalty, masked NaN loss, horizon scales, asset permutation
equivariance, and gradient access to peer context.

Controlled tiny overfit uses 350 CPU optimizer steps on one sample: Adam
learning rate 0.015 for 150 steps then 0.003. Initial loss 1.49407, final
0.01853, maximum median error 0.00271. Required final loss below 5% of
initial and maximum point error below 0.02. An initial fixed-learning-rate
200-step attempt failed the loss gate (0.08243 versus threshold 0.07470);
the lower learning-rate schedule fixed convergence without changing gates.

Shared lock resolves identically from root and QA worktree. A CPU subprocess
was denied nonblocking access while another process held the lock and admitted
after release. Logger JSON roundtrip and refusal to overwrite existing run
directories passed.

Stored smoke predictions were independently used to reproduce each horizon's
MAE, zero-return MAE, coverage, width, and valid count at relative tolerance
1e-6. Training-label endpoint < training cutoff < forecast timestamp was
verified. Reproduce with:

```sh
.venv/bin/python tests/verify_metrics.py runs/smoke/record
```

## Review finding and boundaries

Original GPU launcher released the parent-held lock if the launcher died
while its child continued. This blocking finding was fixed by the systems
worker with an inherited lock descriptor, close-only parent release, and
process-group termination. Independent CPU subprocess tests passed: killing
the parent with SIGKILL retained admission exclusion while its child lived;
terminating the parent with SIGTERM cleaned the child before releasing the
lock and returned status 143. Attached jobs must retain the inherited lock
descriptor; daemonizing jobs that escape the process group are outside the
supported launcher contract. No GPU availability or measured memory
feasibility claim follows from these CPU tests.

The bounded integration test executes two optimizer steps in a temporary
directory, verifies the checkpoint and stored metrics, requires nonempty
chronological splits, and checks the final holdout remained unevaluated.

No backtest or decision implementation exists in this milestone; execution
and portfolio-accounting gates are deferred. External pretrained backbone
identity, provenance, attention masking and memory probe are deferred until
an exact identifier is provided. No predictive-performance claim or
experiment promotion is made from synthetic correctness tests.
