---
base_model: alesha-pro/Looped-Qwen3.8-Flash-Next
license: mit
tags:
- basalt
- looped-transformer
---


# Looped-Qwen3.8-Flash-Next-QUASAR-NVFP4-Basalt · [Inference Manager](https://github.com/Ntropic/inference-manager)

- **QUASAR NVFP4** in mixer-only and whole-adapter editions.
  - Whole adapter covers **863 tensors** with zero calibration tokens.
  - **37.9 MiB** packed archive or **130.5 MiB** Basalt runtime checkpoint.
- **Latin-all vocabulary pruning**
  - Removes tokens for Chinese Han characters and Japanese kanji.
  - Retains Latin text, programming syntax, and byte fallback.
  - **42.1% fewer vocabulary entries** and **356.9 MiB smaller checkpoint**.

## [Inference Manager](https://github.com/Ntropic/inference-manager) benchmarks

RTX 5090 (32 GB), Ryzen 9 7950X, 48 GB DDR5. Two loop passes with stock MTP at `spec=8`.

| Metric | [Original](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | [Pruned](https://huggingface.co/Ntropic/Qwen3.8-Flash-Next-Basalt-latin-all) |
| --- | ---: | ---: |
| Prefill | **2,503 tok/s** | **2,840 tok/s** |
| Single-request decode | **203.2 tok/s** | **203.7 tok/s** |
| QUASAR NVFP4 adapter | Mixers | Whole adapter |

Figures are from separate runs with the indicated adapters.

## Files

- [Mixer-only checkpoint and config](https://huggingface.co/Ntropic/Looped-Qwen3.8-Flash-Next-QUASAR-NVFP4-Basalt/tree/main/mixers)
- [Whole-adapter runtime checkpoint, archive, and configs](https://huggingface.co/Ntropic/Looped-Qwen3.8-Flash-Next-QUASAR-NVFP4-Basalt/tree/main/whole)

Use the patched Basalt engine and keep the JSON beside the matching safetensors file.

Original loop adapter by [alesha-pro](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next), MIT.
