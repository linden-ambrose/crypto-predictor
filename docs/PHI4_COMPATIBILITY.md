# Phi-4 checkpoint and autograd compatibility

Inspected read-only on 2026-10-11. The installed Ollama `phi4:14b` is Microsoft
Phi-4 with GGUF family `phi3`, 14,659,507,200 parameters, 40 layers, hidden width
5120, 40 attention heads/10 key-value heads, context 16384, and Q4_K_M
quantization. `ollama ps` and `/api/ps` showed no resident model. No model files
were removed or unloaded by this worker.

Ollama manifest digest:
`ac896e5b8b34a1f4efa7b14d7520725140d5512484457fab45d2a4ea14c69dba`.
GGUF blob:
`/usr/share/ollama/.ollama/models/blobs/sha256-fd7b6731c33c57f61767612f56517460ec2d1e2e5a3f0163e0eb3d8d8cb5df20`.
Its stat size is 9,053,114,464 bytes; Ollama's combined listed size is
9,053,116,391 bytes. Digest values are reported local metadata, not an
independently recomputed multi-gigabyte hash.

## Official checkpoint pinned before download

[Microsoft's checkpoint metadata](https://huggingface.co/api/models/microsoft/phi-4?blobs=true)
resolved to revision `2db69c1c3e91a05d2c64a3185acfbaf36f744e25`.
The pinned [configuration](https://huggingface.co/microsoft/phi-4/blob/2db69c1c3e91a05d2c64a3185acfbaf36f744e25/config.json)
uses `model_type=phi3`, `Phi3ForCausalLM`, BF16, untied vocabulary embeddings,
16384 context, and the same layer/width/head counts. Its stored Transformers
version is 4.47.0; that is checkpoint provenance, not a claim that every newer
version is compatible.

| Required file | Bytes | Official LFS SHA-256 |
|---|---:|---|
| model-00001-of-00006.safetensors | 4,933,656,472 | cafbe72210c39b19270cbfce27996afc4383c8a487087bcb91a6290d5ceb8f18 |
| model-00002-of-00006.safetensors | 4,954,690,712 | 9f87a5897162ed988cfb0fac13879634b4bab3da5a756b4f9dd2437ef8145e20 |
| model-00003-of-00006.safetensors | 4,902,241,352 | 19537df78a263aa0c0b2dc12dbce5908021e30a25e528699b08642c3999eeb05 |
| model-00004-of-00006.safetensors | 4,771,169,120 | d4f17100a39c19d352f2e8108eef6fb975afb86808e50d78a075e162f1edfc93 |
| model-00005-of-00006.safetensors | 4,771,169,120 | a72666b6001d76e7a9dc3ebe0d05a2c3316f546a8c6779c87343f296bdf82e50 |
| model-00006-of-00006.safetensors | 4,986,116,216 | a9bfeeea354e31503d09a864e6cd5bd0f1230664065b6a2988b05e22b3228d77 |
| config.json | 802 | small Git file; downloader records actual hash |
| model.safetensors.index.json | 20,364 | small Git file; downloader records actual hash |

The six shards total **29,319,042,992 bytes (27.31 GiB)**, plus 21,166 bytes
for config/index. The index reports tensor payload 29,319,014,400 bytes.
Download URLs use
`https://huggingface.co/microsoft/phi-4/resolve/2db69c1c3e91a05d2c64a3185acfbaf36f744e25/<filename>`.
Only these required files are requested; no tokenizer is required for numerical
`inputs_embeds`. Systems owns the authorized download into one shared cache,
size/hash verification, separate `.venv-backbone`, and every GPU probe.

Before download, host filesystem free space was 823,507,189,760 bytes; RAM was
33,556,455,424 total, 26,166,710,272 available. The dense whole checkpoint requires
about 29.32 GB BF16 or 58.64 GB FP32 before transient conversion/activation costs.
These calculated bounds exceed available RAM; full dequantization is excluded.
Shard-wise low-memory quantized loading avoids intentionally constructing the
whole dense model, but its actual peaks still require measurement.

## Why the existing GGUF is preserved but not used for this probe

Current [Transformers GGUF documentation](https://huggingface.co/docs/transformers/v5.19.0/quantization/gguf)
describes packed support for Qwen3.5 families; other architectures, including
Phi3, use the legacy loader and dequantize. The Ollama HTTP inference API does
not provide a PyTorch graph back to numerical input embeddings. Thus inference
from the resident GGUF would not establish encoder training feasibility.
No attempted full dequantization is justified by its compressed 9.05 GB size.
This assessment applies to the inspected documented path, not a universal claim
that no future custom GGUF training kernel could exist.

## Gradient-capable route and hardware caveats

[Transformers Phi3Model](https://huggingface.co/docs/transformers/en/model_doc/phi3)
provides bare hidden states with `inputs_embeds` and `use_cache`; use the actual
pinned Phi-4 weights through that class, freeze its parameters, disable cache,
and append asset query tokens after numerical context. This retains causal
attention and avoids allocating vocabulary logits. Freezing parameters must
not introduce `no_grad` or detach the encoder path.

[Transformers bitsandbytes guidance](https://huggingface.co/docs/transformers/en/quantization/bitsandbytes)
supports extra-parameter training with 4-bit weights, recommends NF4 for training,
and describes BF16 compute plus double quantization. Device-map auto-placement
is documented for inference, so the training probe uses explicit placement.

[bitsandbytes 0.50.2 installation](https://huggingface.co/docs/bitsandbytes/v0.50.2/en/installation)
lists CUDA 12.8 Linux x86-64 wheels with `sm120` targets and NF4/FP4 support from
compute capability 6.0. This makes Blackwell a documented candidate, not a
substitute for testing the installed kernels and CUDA stack.
The [primary autograd implementation](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/main/bitsandbytes/autograd/_functions.py)
computes input gradients in `MatMul4Bit.backward`, leaves packed weight gradients
unset, and temporarily dequantizes a weight matrix for the input-gradient
matmul. Such transient matrices mean packed weight size alone cannot predict
backward VRAM. Runtime source/version pins and measured peaks belong to the
systems report.

No feasibility outcome is asserted by this compatibility review. The required
evidence is actual Phi-4 forward/backward/optimizer steps with finite nonzero
encoder/head gradients and updates, unchanged backbone fingerprints, checkpoint
parity, and measured whole-device headroom. Start at batch 1 with 16 numerical
context tokens plus two query tokens; 32/64 tokens are conditional on measured
headroom. Independent QA must audit the actual model and its attention path.

The subsequent actual twelve-step GPU probe passed independent QA (outcome A).
See [PHI4_PROBE.md](PHI4_PROBE.md) for measured memory, gradient, update and
checkpoint evidence; this compatibility research alone did not establish that
result. The original Ollama files and working environments remain unchanged.
