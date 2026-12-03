---
base_model: alesha-pro/Looped-Qwen3.8-Flash-Next
license: mit
tags:
- basalt
- looped-transformer
---

# Qwen 3.8 Flash-Next — BF16 mixers

Converted from [alesha-pro’s Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) for the patched Basalt engine in [inference-manager](https://github.com/Ntropic/inference-manager).

- **Coverage:** 32 mixer matrices in 16 pairs. Other tensors retain their original precision.
- **Checkpoint:** 188.0 MiB.
- **Basalt arguments:** `--loop-adapter mixers.safetensors --loop-passes 2 --spec 8`. Keep `mixers.json` beside the checkpoint.

## inference-manager - RTX 5090 - 32GB

| Metric | Original base with this adapter |
| --- | ---: |
| Prefill | 1,608 tok/s |
| Output throughput, 1 request at a time | 195.3 tok/s |
| Draft acceptance | 75.3% |

Two runs of three uncached documentation prompts, 384 generated tokens per prompt.

Tested with [inference-manager](https://github.com/Ntropic/inference-manager) on an RTX 5090 (32 GB), AMD Ryzen 9 7950X and 48 GB DDR5. Basalt used the IQ4_XS base, INT8 KV cache, two loop passes and stock MTP at `spec=8`.

## Credits

- [inference-manager](https://github.com/Ntropic/inference-manager) — Basalt integration, model configuration and benchmarks.
- [Qwen 3.8 Flash-Next Basalt](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) — Basalt base checkpoint.
- [alesha-pro’s Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) — original loop adapter (MIT).
