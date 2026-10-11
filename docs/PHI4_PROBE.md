# Phi-4 frozen numerical training feasibility: passed

The actual Microsoft Phi-4 checkpoint passed complete numerical encoder/head
training steps on the RTX 5070. This establishes memory and input-gradient
compatibility for this configuration; it does not establish forecasting value.

Pinned official revision: `2db69c1c3e91a05d2c64a3185acfbaf36f744e25`.
The six BF16 safetensor shards occupy 29,319,042,992 bytes. Including config
and tensor index, the eight verified files total 29,319,064,158 bytes. One
shared `weights/phi4` directory contains the checkpoint and download manifest;
no second model cache, tokenizer, or duplicate checkpoint was downloaded.
Independent QA separately streamed SHA256 over all eight files.

## What was loaded and tested

The official configuration is Phi3 architecture, hidden size 5120, 40 layers,
40 attention heads, 10 KV heads, intermediate size 17920, and context limit
16384. The bare `Phi3Model` hidden-state transformer omits the untied
100352-by-5120 vocabulary head. The observed backbone parameter count is
14,145,704,960; the full official causal LM is 14,659,507,200 parameters.
No substitute backbone, text prompt, Ollama inference, or LoRA was used.

All 160 quantized linear modules were observed and checked individually:
NF4, nested double quantization, BF16 compute, uint8 storage, CUDA device.
The backbone remained frozen, while autograd propagated through it to the
numerical encoder, identity/query embeddings, and ordered quantile head.
KV cache and vocabulary logits were disabled. No gradient checkpointing or
CPU offload was needed for the tested token budgets.

The synthetic fixture uses batch 1, two named assets, three scales, ten
features, and horizons 3/24/168. Context cycles the six asset/scale cells;
16/32/64 context tokens add repetitions, not new history. Two asset query
tokens follow all context under the original causal attention semantics.
The head predicts ordered .1/.5/.9 quantiles; scales are ones for this
compatibility fixture. No real data or final holdout was fitted or scored.

## Measurements

At 2026-10-11T17:26:36Z, the approved host job ran through the inherited
main `.gpu.lock`. Loading took 83.82 seconds, with peak allocated
8,801,700,864 bytes and reserved 9,284,091,904 bytes. Host peak RSS was
5,915,024 KiB, approximately 5.64 GiB. Loaded whole-device query reported
9293 MiB used, 12227 MiB total, and 2474 MiB free.

| Context + queries | Steps | Free before configuration | Peak allocated | Peak reserved | Step seconds |
|---|---:|---:|---:|---:|---|
| 16 + 2 | 4 | 2.414 GiB | 8.028 GiB | 8.738 GiB | 1.684, .225, .218, .228 |
| 32 + 2 | 4 | 2.304 GiB | 8.142 GiB | 8.762 GiB | .239, .230, .244, .239 |
| 64 + 2 | 4 | 2.281 GiB | 8.367 GiB | 8.762 GiB | .314, .316, .320, .319 |

The twelve measured step durations sum to 4.576 seconds. Complete job wall
time including hashing, provenance checks and serialization was not recorded.

Measured free memory exceeded the required 1.5 GiB before both escalations.
Every step included forward, backward, optimizer update and synchronization;
the first step included Adam state allocation. All twelve encoder/head
gradient norms and weight update norms were finite and positive. Encoder
weight gradient norms ranged .322–.726; head norms ranged 11.356–26.432.
Full frozen parameter fingerprints matched before and after the job.
Custom checkpoint reload, after intentionally perturbing trainable weights,
reproduced outputs with maximum absolute error 0.0 at tolerance 1e-4.

After the 64-token configuration, whole-device usage was 9431 MiB with
2336 MiB free. Device snapshots include desktop/context allocations and
reserved driver accounting; used plus free need not equal nominal total.
These are measured bounds for this fixture, not a promise for larger batches,
longer sequences, adapters, or full training. No OOM occurred or was retried.

Evidence, ignored by Git:

- `runs/phi4-nf4-feasibility/manifest.json`: provenance, actual configuration,
  observed quantization state, all step gradients/updates/memory/timing,
  frozen fingerprints and checkpoint parity.
- `runs/phi4-nf4-feasibility/custom-checkpoint.pt`: custom parameters only,
  optimizer/RNG state, completed steps, token count, exact fixture, shapes,
  asset/horizon/quantile semantics and pinned revision; no duplicate backbone.
- `weights/phi4/download-manifest.json`: eight sizes and SHA256 values,
  including comparison against official LFS hashes for every weight shard.
- `runs/backbone-environment.json` and `.txt`: package versions and shared runtime.
- `runs/phi4-occupancy.json`: before admission, Ollama had no resident models
  and the compute-process query was empty. No unload was needed.

No GPU job or downloader remains running. Ollama files were preserved.

## Reproduction and environment

The separate `.venv-backbone` references the retained, unchanged `.venv-gpu`
runtime through `shared_gpu_runtime.pth`, containing its absolute project
site-packages path. It requires that environment to remain present with
PyTorch 2.7.1+cu128 and Python 3.12. Backbone-specific dependencies live in
`.venv-backbone`: Transformers 4.51.3, Accelerate 1.6.0, bitsandbytes 0.50.2,
safetensors 0.5.3, Hugging Face Hub 0.36.0 and hf_xet 1.2.0. The setup script
pins their additional dependencies and uses `--no-deps` to avoid replacing
shared torch. No global packages, system CUDA, drivers, or modules changed.

From the main repository, use a fresh output directory. Only the systems
role may run the GPU command, in a permitted normal host context:

```bash
bash scripts/backbone_setup.sh
# Existing complete files are verified, never redownloaded:
.venv/bin/python scripts/phi4_download.py --directory weights/phi4
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv-backbone/bin/python scripts/gpu_job.py -- .venv-backbone/bin/python scripts/phi4_probe.py --weights weights/phi4 --output runs/phi4-nf4-new
```

For a fresh download, the first three shards can use three bounded HTTP
streams and resumed `.partial` files; the remaining three can use official
Hub/Xet local-directory downloads:

```bash
.venv/bin/python scripts/phi4_download.py --directory weights/phi4 --shards 1,2,3
.venv-backbone/bin/python scripts/phi4_download.py --directory weights/phi4 --xet --shards 4,5,6
.venv/bin/python scripts/phi4_download.py --directory weights/phi4
```

The two shard selections may run concurrently. Xet uses four range GETs per
shard, disables chunk caching, and creates only local download metadata.
The script rejects Xet on a same-name useful HTTP partial to avoid duplicate
bytes. Initial direct downloading was slow; useful partials were retained
when switching to the disjoint accelerated path. A stalled redundant torch
runtime download was stopped; sharing the existing runtime avoided another
large package copy. Sandbox DNS failures were retried with approved host
network access. The download manifest is consolidated only after both shard
workers finish, then the probe independently rehashes every file before load.

## Official basis and next scope

[Official pinned Phi-4 checkpoint](https://huggingface.co/microsoft/phi-4/tree/2db69c1c3e91a05d2c64a3185acfbaf36f744e25),
[Transformers Phi3](https://huggingface.co/docs/transformers/v4.51.3/en/model_doc/phi3),
[Transformers quantization guidance](https://huggingface.co/docs/transformers/v4.51.3/en/quantization/bitsandbytes),
and [bitsandbytes 0.50.2 support](https://huggingface.co/docs/bitsandbytes/v0.50.2/en/installation)
support the architecture and CUDA 12.8/sm120 NF4 pairing. Individual-matrix
input-gradient backward still needs measured temporary dequantization memory;
the real twelve-step experiment supplies that missing evidence.
[Official local-directory downloading](https://huggingface.co/docs/huggingface_hub/en/guides/download)
explains the metadata-only local cache.

Outcome A: frozen actual Phi-4 numerical encoder/head training is feasible
for these measured configurations. Next would be a separately prespecified,
bounded real-data frozen-backbone experiment with the same causal inputs and
chronological baseline comparison. No predictive or profitability claim and
no permission for broad training follows from this compatibility result.
