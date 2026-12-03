---
base_model: alesha-pro/Looped-Qwen3.8-Flash-Next
license: mit
tags:
- basalt
- looped-transformer
---

# Qwen 3.8 Flash-Next — whole-adapter QUASAR NVFP4

## [Inference Manager](https://github.com/Ntropic/inference-manager) benchmarks

RTX 5090 (32 GB), AMD Ryzen 9 7950X, 48 GB DDR5. Two loop passes and stock MTP at `spec=8`.

| Benchmark | [Original](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | [Pruned](https://huggingface.co/Ntropic/Qwen3.8-Flash-Next-Basalt-latin-all) |
| --- | ---: | ---: |
| Prefill | **2,503 tok/s** | **2,840 tok/s** |
| Decode, 1 request | **203.2 tok/s** | **203.7 tok/s** |
| QUASAR NVFP4 checkpoint | Mixer matrices | Whole adapter |

These are separate benchmark series on uncached documentation prompts of roughly 6.5k input tokens with 384 generated tokens each. The original figures pool two runs of three prompts. The pruned figures pool one run of three prompts.

[QUASAR NVFP4 adapter files](https://huggingface.co/Ntropic/Looped-Qwen3.8-Flash-Next-QUASAR-NVFP4-Basalt/tree/main)

Converted from [alesha-pro’s Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) for the patched Basalt engine in [inference-manager](https://github.com/Ntropic/inference-manager).

- **Quantization:** QUASAR NVFP4 across all 863 tensors, using zero calibration tokens.
- **Archive:** 37.9 MiB (`all-packed.safetensors`).
- **Runtime:** 130.5 MiB. Mixers stay packed and the remaining kernels use FP32 copies of the quantized values.
- **Basalt arguments:** `--loop-adapter all-runtime.safetensors --loop-passes 2 --spec 8`. Keep `all-runtime.json` beside the checkpoint.

## Credits

- [inference-manager](https://github.com/Ntropic/inference-manager) — Basalt integration, model configuration and benchmarks.
- [Qwen 3.8 Flash-Next Basalt](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) — Basalt base checkpoint.
- [alesha-pro’s Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) — original loop adapter (MIT).
