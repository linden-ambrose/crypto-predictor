# Existing bounded-run artifacts: CPU reproduction

Run from the repository root. This reads existing predictions and recomputes
validation metrics and paired time-block comparisons; it launches no training,
GPU workload or provider request and does not examine holdout data.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python - <<'PY'
import json
from pathlib import Path
from crypto_predictor.ltc_mean_variance import compare_records

paths = [Path('runs/ltc-resume/baselines/baseline-predictions.jsonl'),
         Path('runs/ltc-first-real/small/predictions.jsonl'),
         Path('runs/phi4-bounded/training/predictions.jsonl')]
records = [json.loads(line) for path in paths
           for line in path.read_text().splitlines() if line.strip()]
actual = compare_records(records)
saved = json.loads(Path('runs/phi4-bounded/training/evaluation.json').read_text())
assert actual == saved, 'Saved comparison differs from recomputation'
print(f"Reproduced {len(actual['metrics'])} models, "
      f"{actual['eligible_origins']} origins and {len(actual['paired'])} paired comparisons")
PY
```

The distinct reviewer additionally checked independent metric formulas,
checkpoint/sampler/RNG/scales and pre-H2 labels. That evidence is in
`QA_LTC_PHI4_BOUNDED_RESULTS.md`; the command above reuses the approved comparison
implementation and is not a substitute for independent review.

Raw Q4 calibration predictions were not persisted, so the factor-fitting step
cannot be numerically replayed from these saved artifacts. Factor persistence,
chronological source boundaries and application to validation sigma were checked.
No new inference is authorized by this command or this document.

The original GPU command is preserved as a historical record in
`LTC_PHI4_BOUNDED_RESULTS.md`. Do not relaunch it. The stop request was not
honored; see `LTC_PHI4_BOUNDED_STOP.md`. Artifact consistency passed, execution
compliance failed, and no experiment promotion follows.
