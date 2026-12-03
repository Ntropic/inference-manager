---
base_model: jesdga/Qwen3.8-Flash-Next-Basalt
tags:
- basalt
- vocabulary-pruning
---


# Qwen3.8-Flash-Next-Basalt-latin-all · [Inference Manager](https://github.com/Ntropic/inference-manager)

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

Load `Qwen3.8-FN-UD-IQ4_XS-pruned.basalt` with a Basalt engine that supports compact token IDs for PLE hashing.
