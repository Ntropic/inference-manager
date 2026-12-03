---
base_model: jesdga/Qwen3.8-Flash-Next-Basalt
tags:
- basalt
- vocabulary-pruning
---

# Qwen 3.8 Flash-Next IQ4_XS — Latin-all vocabulary pruning

## [Inference Manager](https://github.com/Ntropic/inference-manager) benchmarks

RTX 5090 (32 GB), AMD Ryzen 9 7950X, 48 GB DDR5. Two loop passes and stock MTP at `spec=8`.

| Benchmark | [Original](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | [Pruned](https://huggingface.co/Ntropic/Qwen3.8-Flash-Next-Basalt-latin-all) |
| --- | ---: | ---: |
| Prefill | **2,503 tok/s** | **2,840 tok/s** |
| Decode, 1 request | **203.2 tok/s** | **203.7 tok/s** |
| QUASAR NVFP4 checkpoint | Mixer matrices | Whole adapter |

These are separate benchmark series on uncached documentation prompts of roughly 6.5k input tokens with 384 generated tokens each. The original figures pool two runs of three prompts. The pruned figures pool one run of three prompts.

[QUASAR NVFP4 adapter files](https://huggingface.co/Ntropic/Looped-Qwen3.8-Flash-Next-QUASAR-NVFP4-Basalt/tree/main)

Pruned [Qwen 3.8 Flash-Next Basalt](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) with [VocabPruner](https://github.com/Ntropic/VocabPruner) for use with the vocabulary-aware Basalt engine in [inference-manager](https://github.com/Ntropic/inference-manager).

- **Vocabulary:** 248,320 → 143,742 tokens (−42.1%).
- **Checkpoint:** 97.65 → 97.27 GB (−356.9 MiB).
- **Token IDs:** compact, with both mapping files and the pruning report included.

## Credits

- [inference-manager](https://github.com/Ntropic/inference-manager) — Basalt integration, model configuration and benchmarks.
- [Qwen 3.8 Flash-Next Basalt](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) — Basalt base checkpoint.
