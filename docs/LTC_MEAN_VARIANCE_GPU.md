# Review update — existing probe approved without relaunch

The independent dataset/GPU artifact review passed and was formally registered
in runs/ltc-first-real/data-gpu-formal-approval.json. See
[QA_LTC_EXISTING_EVIDENCE.md](QA_LTC_EXISTING_EVIDENCE.md). The original worker
account-limit/handoff failure remains recorded; its successful GPU execution
was reused. The historical execution summary below is preserved.

---

# Mean/variance frozen-Phi4 GPU diagnostic

Executed once by the existing systems actor through the supported host-approved
fixed bridge and canonical main .gpu.lock. Exit0; one synthetic LTC step, no real
targets, fit/calibration/validation or final holdout evaluation.

This report was assembled by the OVERSEER from immutable execution artifacts
because the systems actor hit its account usage limit after launching the job
and could not complete its owned report/handoff. It is not an independent result
review or a systems-authored report. The signed task records preserve failed
handoff/account error separately from successful GPU execution. No retry,
replacement worker, purchase, driver, environment or permission change occurred.

## Observed evidence

Retained microsoft/phi-4 revision 2db69c1c3e91a05d2c64a3185acfbaf36f744e25; bare Phi3Model;
actual160 Linear4bit modules: NF4, nested double quantization, BF16 compute.
Single LTC batch,3 scale history tokens plus1 query; mean/variance configuration,
fixed SYNTHETIC target scales [0.03, 0.06, 0.15], not real-data fit scales.

- Loading/checkpoint verification: 123.6057s.
- Forward: 0.6626s; backward: 0.4635s;
  optimizer: 0.1024s; synchronized whole step:
  1.2674s.
- Probe entry to checkpoint/parity (including load/fingerprints):
  153.8291s; excludes final JSON write.
- Load peak allocated/reserved: 8799587328/
  9456058368 bytes.
- Step peak allocated/reserved: 8507205120/
  9489612800 bytes.
- Total device use/free after step:9719/2048 MiB; sampled, not continuous peak.
- Peak host RSS:5763764 KiB.
- Point loss:137.8584747314453; uncertainty loss:3.0013587474823;
  total:140.85983276367188. These are synthetic standardized diagnostic losses,
  not forecast accuracy or calibrated uncertainty evidence.
- Encoder, mean-head, variance-head weight gradient norms:
  28.742637634277344, 1363.766357421875,
  0.4570034444332123. All finite/nonzero; each changed.
- Full frozen SHA before/after identical:dce0a6bae79aecec4085dd026f8a2599022e427b6f2fd5ce811f9f60dd04ecde.
- Trainable checkpoint reload mean/sigma parity passed at atol1e-4; exact max
  error was not reported. Checkpoint includes target scales; backbone external.

Live GLiDE recommended standard/systems/single/none and governed execution.
Requested and runtime-confirmed gpt-6.1-sol/medium; actual STANDARD. The task-scoped
loss/head review exception resolved only its admission slot; global floors and
permissions unchanged. Host approval and lock were separately enforced.

Source hashes match the independently approved objective/probe code in main.
Objective implementation approval remains valid; GPU artifact independent review
remains pending after the worker account limit. Real data producer remains
implemented, not independently approved: no real comparison ran and Phi4 value
is unmeasured. No further model/prediction experiments are promoted.

Artifacts: runs/ltc-mean-variance/gpu-probe/{probe.json,checkpoint.pt},
gpu-execution.json, gpu-job.log, gpu.route.json, gpu.identity.json,
gpu-worker-outcome.json. Existing reviewed static bridge:
61e98784387ef08655bc7fe88f43a536046c07833c6bfa46c8f86e94ca69cab2.

Executed command (do not repeat against existing output):

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/linde/Desktop/crypto-predictor/.venv-backbone/bin/python /home/linde/Desktop/crypto-predictor/runs/ltc-mean-variance/approved_gpu_once.py
```
