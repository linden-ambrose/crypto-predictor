# Independent Phi4 schedule QA

Outcome: **PASS — exact final progress/resume/selection/profile source and fixed launch bridge only**, 2026-10-13.

qa_task_id: `ltc-phi4-schedule-review`.
producer_task_id: `ltc-phi4-progress-resume`.
Reviewer: distinct `/root/phi4_schedule_qa`, actual STANDARD `gpt-6.1-sol`, medium effort, runtime confirmed by overseer. Requested and observed identities remain separately recorded by the overseer. User's NEW exact progress/checkpoint-resume/dev-selection/five-minute-profile STANDARD developer-admission and review exception applies; references `runs/phi4-schedule/review-exception.json` and signed `registration-exception.json`. No advanced identity claimed; global floors unchanged.

## Reviewed revision

- `crypto_predictor/phi4_schedule.py`: SHA256 `9d103e75c4068bd0aa8c15c16c9e14881203f9407ea36536828b2dcab2b8836e`.
- `tests/test_phi4_schedule.py`: SHA256 `49094e97c8c9a73bcaf54d31defa8434b9a677a7d6a639be69cd5fd626f76a05`.
- Main ignored `runs/phi4-schedule/approved_profile_once.py`: SHA256 `59c9d1b281eb13e86dbde30fbcda0c42bdcab4709a1ee38cc7a7cbee94056a1d`.

Commands ran in `/home/linde/Desktop/crypto-predictor/.worktrees/router-qa`. Source/hash reads used `sha256sum crypto_predictor/phi4_schedule.py tests/test_phi4_schedule.py /home/linde/Desktop/crypto-predictor/runs/phi4-schedule/approved_profile_once.py`, plus targeted `sed`, `rg` and `cat` reads of applicable instructions, final source/tests, unchanged loader/dev evaluator and referenced evidence. Exit0 for hash/source checks. The quick memory registry query found no relevant records and supplied no facts to this review.

Producer evidence reused: main `runs/phi4-schedule/systems-tests.log`, **20 passed in 2.76s**, including continuous/resumed custom state, Adam, RNG and sampler parity across an epoch; partial rollback; pending-dev replay; immutable identity rejection; save/replace failure preservation; unevaluated latest; CPU CUDA exclusion; headroom/deadline/watchdog controls; stopped-resume behavior and mocked profile case restoration. This is producer evidence, not a claim that this reviewer reran those20 tests. Unchanged loss, real-data/chronology and historical probe evidence in `docs/QA_LTC_MEAN_VARIANCE.md`, `docs/QA_LTC_EXISTING_EVIDENCE.md` and `docs/QA_LTC_FIRST_REAL.md` remains reused; those suites were not rerun.

## Final-source findings

No blocking correctness findings in this scope.

`run_updates` captures all custom parameters, Adam state, scheduler=None, Python/NumPy/Torch/CUDA RNG, immutable Plan/provenance, permutation/epoch/offset, committed counters, phase timings and dev-event/best/staleness state. Checkpoints bind source hashes, model revision, fit/dev row/mask/feature/target/time hashes and exact preprocessing/target scales. Resume restores state before the next fit microstep and rejects identity/scheduler changes. Fit-only sampler and valid-target weighting preserve the approved separated float32 objective. Timeout clears uncommitted gradients and restores sampler/RNG to the last completed optimizer update; atomic same-directory temporary save flushes/fsyncs before replace. Prior complete checkpoint survives serialization/replace failure.

Pending development runs before further fit work. Only declared update events score full matured dev; best persists only an improved evaluated state. Latest stays unselected with no own dev score. Fit/dev partition and row-policy restrictions reject calibration/validation/holdout selection. Early-stopped state cannot restart fit under the same immutable Plan. No source path scores calibration, validation or holdout in this new module.

Profile loads the unchanged approved NF4/BF16 frozen Phi4 once, reuses real matured fit data and the original signed data-approval config, verifies13119 full-fit origins, and starts a300s cap after load. Its240s cooperative compute budget leaves60s for final fingerprints/save/cleanup; the CLI watchdog exits124 for blocking work at the total cap. Warmup has separate counters/times and is discarded. Both cases restore identical starting custom weights/RNG, use fresh Adam and matched effective64; at most micro1 and admitted micro2 run. Admission uses0.1s sampled whole-device free memory, conservative twice-transient bound with512MiB minimum and1GiB safety margin; allocator figures alone cannot grant micro2 admission. Sampling errors block admission. Gradient checks require finite present trainable gradients and nonzero encoder/mean/variance families; optimizer states/updates remain finite and measured head-family updates are checked. Frozen before/after hashes, actual row/time IDs, attempted versus committed counters and phase timings are recorded. No clipping, precision/offload/context/optimizer/backbone-output-cache change is introduced.

Forward-only evaluation proxy uses8 fit inputs, without development loss or selection. Epoch extrapolation clearly separates13119-row compute and52 effective256 optimizer/capture/checkpoint costs from actual effective64 counters. Scratch profile weights are removed. Incomplete cap, failed hash or interrupted execution is not model or predictive evidence; missing final hashes/proxy or zero completed updates must remain missing/failed feasibility evidence when actual artifacts are assessed.

Bridge source inspected only, never launched. It supplies the OLD `runs/ltc-first-real/scoped-config.json` to the new CLI data gate, independently approved original data plus new producer task, current scoped routing guards and consent, unchanged source equality, and the common `scripts/gpu_job.py --nonblocking` project lock. New implementation routing config stays distinct from the old data gate. It routes only the fixed five-minute profile; this PASS supplies no GPU permission or authorization for a longer fit.

## Independent focused CPU checks

Exact additional execution command below; exit0, **3 focused independent checks passed**, approximately2.46s. No CUDA access or GPU launch. Output:

```text
PASS: off-cadence final latest persists update5; best tied exactly to dev update2; dev events [2,4].
PASS: timeout inside first accumulation preserves initial custom parameters, empty Adam, zero committed counters, cleared gradients.
PASS: changed development inputs independently invalidate resume identity.
3 focused independent CPU checks passed; GPU not accessed.
```

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /home/linde/Desktop/crypto-predictor/.venv/bin/python - <<'PY'
import copy, runpy, tempfile
from pathlib import Path
import torch
from crypto_predictor import phi4_schedule as s
spec=runpy.run_path('tests/test_phi4_schedule.py')
fixture=spec['inputs'].__wrapped__
with tempfile.TemporaryDirectory(prefix='phi4-schedule-independent-qa-') as tmp:
    root=Path(tmp)
    model,data=fixture(); cfg=spec['plan'](update_budget=5,dev_every_updates=2,checkpoint_every_updates=3)
    seen=[]
    def evaluate(m,d,deadline):
        seen.append(1)
        return dict(point=float(len(seen)), total=float(len(seen)), uncertainty=0.)
    r=s.run_updates(model,data,cfg,spec['record'](data),root/'cadence',evaluator=evaluate)
    latest=torch.load(root/'cadence/latest.pt',weights_only=False)
    best=torch.load(root/'cadence/best.pt',weights_only=False)
    assert [e['update'] for e in r['state']['dev_events']]==[2,4]
    assert latest['state']['updates']==5 and not latest['selected'] and latest['dev_score'] is None
    assert best['state']['updates']==2 and best['state']['best_update']==2 and best['selected']
    assert any(not torch.equal(latest['model'][k],best['model'][k]) for k in latest['model'])
    print('PASS: off-cadence final latest persists update5; best tied exactly to dev update2; dev events [2,4].')
    model,data=fixture(); cfg=spec['plan'](); initial=s.custom_state(model,False)
    class Clock:
        value=0.
        def __call__(self): return self.value
    clock=Clock()
    def micro(m,d,rows,opt,count):
        s._micro(m,d,rows,'cpu',False,cfg,count,{'phase_seconds':{}},clock)
        clock.value=2.
    r=s.run_updates(model,data,cfg,spec['record'](data),root/'zero',clock=clock,deadline=s.Deadline(1.,clock),microstep=micro)
    p=torch.load(root/'zero/latest.pt',weights_only=False)
    assert r['status']=='incomplete_time_cap'
    assert all(p['state'][k]==0 for k in ['offset','updates','microsteps','examples'])
    assert p['optimizer']['state']=={} and all(torch.equal(v,p['model'][k]) for k,v in initial.items())
    assert all(x.grad is None for x in model.parameters())
    print('PASS: timeout inside first accumulation preserves initial custom parameters, empty Adam, zero committed counters, cleared gradients.')
    model,data=fixture(); before=spec['record'](data); data['features'][8,0,0,0]+=1
    after=spec['record'](data)
    assert before['partitions']['fit']==after['partitions']['fit']
    assert before['partitions']['dev']!=after['partitions']['dev']
    s.run_updates(model,data,cfg,before,root/'identity',deadline=s.Deadline(0.))
    try: s.run_updates(model,data,cfg,after,root/'identity',resume=root/'identity/latest.pt')
    except ValueError as e: assert 'Incompatible' in str(e)
    else: raise AssertionError('Changed dev identity resumed')
    print('PASS: changed development inputs independently invalidate resume identity.')
print('3 focused independent CPU checks passed; GPU not accessed.')
PY
```

Limits: CPU synthetic/mocked cases establish implementation behavior, not predictive performance or actual CUDA resume/throughput parity. Actual profile artifacts still require measured-memory/gradient/fingerprint/counter/timing review. No experiment promotion, forecast-skill claim, longer training authorization, live order or extra paid call follows. Relevant edits to reviewed sources/bridge require affected renewed review. Overseer owns integration and shared STATUS update.
