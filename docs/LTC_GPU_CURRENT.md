# Current LTC one-step GPU diagnostic

On 2026-10-13 the systems worker executed one separately host-approved diagnostic
through `runs/ltc-resume/approved_gpu_once.py`. The bridge retained signed GLiDE
consent, all existing resource/identity guards and `gpu=True`, admitted the
standard systems route (`gpt-6.1-sol`), then invoked the existing main
`scripts/gpu_job.py --nonblocking` launcher. The inherited exclusive lock was
`/home/linde/Desktop/crypto-predictor/.gpu.lock`. The command ran once and exited0;
there was no retry, model remapping or environment/driver change.

**Measured result: the current synthetic LTC GPU path passed one complete step.**
Independent advanced QA remains pending; this result does not promote a model
or authorize forecasting training. Learned training remains paused awaiting the
user's new objective specification. This diagnostic uses the old quantile loss
solely to test input-gradient/GPU compatibility, not the requested smooth loss.

The exact retained official Microsoft Phi-4 revision was
`2db69c1c3e91a05d2c64a3185acfbaf36f744e25`, loaded locally as the bare frozen
Phi3Model (14,145,704,960 logical parameters) using existing torch2.7.1+cu128,
CUDA12.8 and `.venv-backbone`. The observed device was NVIDIA GeForce RTX5070
with BF16 support. All160 actual quantized modules passed NF4, nested double
quantization, CUDA uint8 storage and BF16-compute checks. No peer features,
offload, LoRA, cache, vocabulary output or backbone no-grad/detach was used.

The synthetic batch shape was `[1,1,3,10]`: sole LTC asset, three natural context
scale tokens and one appended query. Exactly one forward/backward/Adam step
completed. Outputs and loss were finite and ordered; every trainable parameter
had finite gradients and finite updated values. Unit horizon scales and existing
.1/.5/.9 quantiles apply to horizons3/24/168. No real candles, chronology split,
holdout data or forecasting metrics were accessed.

| Measurement | Observed value |
|---|---:|
| Load wall time | 90.4168s |
| Load peak allocated / reserved | 8,802,741,248 / 9,279,897,600 bytes |
| Complete first optimizer-step time | 1.3392s |
| Step peak allocated / reserved | 8,509,600,768 / 9,313,452,032 bytes |
| Whole-device use/free after step | 9549 / 2218 MiB, reported total12227 MiB |
| Whole-device use/free final | 9551 / 2216 MiB |
| Peak host RSS | 5,840,916 KiB |
| Existing quantile fixture loss | 0.2261295319 |
| Encoder / head weight gradient norms | 0.8951677680 / 28.8159408569 |
| Encoder / head weight update norms | 0.0226267874 / 0.0214577597 |
| Checkpoint maximum absolute prediction error | 0.0, tolerance1e-4 |

The step duration includes Adam construction/state initialization, backward,
update, checks and synchronization. Whole-device snapshots include desktop and
driver memory; they are sampled values, not a continuously measured peak.
Load/step peaks are PyTorch allocator measurements. The full-backbone fingerprint
before and after the step was exactly
`dce0a6bae79aecec4085dd026f8a2599022e427b6f2fd5ce811f9f60dd04ecde`.
Trainable-only checkpoint reload after intentional perturbation reproduced
predictions exactly. No backbone tensors were copied to the custom checkpoint.

Ignored main-repository artifacts:

- `runs/ltc-resume/gpu.route.json`: guarded resource recommendation/admission.
- `runs/ltc-resume/gpu-execution.json`: exact launcher command, exit0 and finish
  time2026-10-13T17:54:11.747267+00:00.
- `runs/ltc-resume/gpu-job.log`: canonical lock and six-shard load/completion log.
- `runs/ltc-resume/gpu-step/manifest.json`: observed device, versions, source
  hashes, retained metadata checks, all gradients/updates, memory, frozen
  fingerprints and parity. Probe start2026-10-13T17:52:02.216887+00:00.
- `runs/ltc-resume/gpu-step/custom-checkpoint.pt`: custom/optimizer/RNG state and
  exact synthetic fixture; no duplicate backbone.

The exact one-shot host command was:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/linde/Desktop/crypto-predictor/.venv-backbone/bin/python /home/linde/Desktop/crypto-predictor/runs/ltc-resume/approved_gpu_once.py
```

This command is recorded as evidence, not a recommendation to rerun against the
already-existing output. Current evidence supports only this batch1 four-token
hardware-path check. It establishes neither real LTC fitting, smooth-loss
correctness, out-of-sample prediction value nor profitability.
