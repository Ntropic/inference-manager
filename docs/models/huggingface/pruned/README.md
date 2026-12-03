---
base_model: jesdga/Qwen3.8-Flash-Next-Basalt
tags:
- basalt
- vocabulary-pruning
---

# Qwen 3.8 Flash-Next IQ4_XS — Latin-all vocabulary pruning

Pruned [Qwen 3.8 Flash-Next Basalt](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) with [VocabPruner](https://github.com/Ntropic/VocabPruner) for use with the vocabulary-aware Basalt engine in [inference-manager](https://github.com/Ntropic/inference-manager).

- **Vocabulary:** 248,320 → 143,742 tokens (−42.1%).
- **Checkpoint:** 97.65 → 97.27 GB (−356.9 MiB).
- **Token IDs:** compact, with both mapping files and the pruning report included.

## inference-manager - RTX 5090 - 32GB

| Metric | Original | Pruned | Change |
| --- | ---: | ---: | ---: |
| Prefill | 1,584 tok/s | 1,535 tok/s | −3.1% |
| Output throughput, 1 request at a time | 192.7 tok/s | 198.1 tok/s | +2.8% |
| Output throughput, 4 concurrent clients on 1 slot, end to end | 69.9 tok/s | 63.6 tok/s | −8.9% |
| Draft acceptance | 69.7% | 72.5% | +2.8 pp |

Both columns used the same whole-adapter NVFP4 checkpoint. Prefill is pooled across six uncached requests per base. An earlier pruned run reached **2,840 tok/s** across three prompts. The four-client measurement includes queueing and prefill. The loop engine supports one serving slot.

Tested with [inference-manager](https://github.com/Ntropic/inference-manager) on an RTX 5090 (32 GB), AMD Ryzen 9 7950X and 48 GB DDR5. Basalt used the IQ4_XS base, INT8 KV cache, two loop passes and stock MTP at `spec=8`.

## Credits

- [inference-manager](https://github.com/Ntropic/inference-manager) — Basalt integration, model configuration and benchmarks.
- [Qwen 3.8 Flash-Next Basalt](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) — Basalt base checkpoint.
