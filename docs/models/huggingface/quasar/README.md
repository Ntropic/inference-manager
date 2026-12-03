---
base_model: alesha-pro/Looped-Qwen3.8-Flash-Next
license: mit
tags:
- basalt
- looped-transformer
---


# Looped-Qwen3.8-Flash-Next-QUASAR-NVFP4-Basalt · [Inference Manager](https://github.com/Ntropic/inference-manager)

- **QUASAR NVFP4** for 32 mixer matrices.
- **130.5 MiB** Basalt checkpoint with zero calibration tokens.

## [Inference Manager](https://github.com/Ntropic/inference-manager) benchmarks

RTX 5090 (32 GB), Ryzen 9 7950X, 48 GB DDR5. Two loop passes with stock MTP at `spec=8`.

| Metric | [Original](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | [Pruned](https://huggingface.co/Ntropic/Qwen3.8-Flash-Next-Basalt-latin-all) |
| --- | ---: | ---: |
| Prefill | **2,503 tok/s** | **2,840 tok/s** |
| Single-request decode | **203.2 tok/s** | **203.7 tok/s** |
| QUASAR NVFP4 adapter | Mixers | Whole adapter |

Figures are from separate runs with the indicated adapters.

## Files

Use `quasar.safetensors` with `quasar.json` in the same directory and a patched Basalt engine.

Original loop adapter by [alesha-pro](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next), MIT.
