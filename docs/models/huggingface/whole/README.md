---
base_model: alesha-pro/Looped-Qwen3.8-Flash-Next
license: mit
tags:
- basalt
- looped-transformer
---

# Qwen 3.8 Flash-Next — whole-adapter QUASAR NVFP4

Converted from [alesha-pro’s Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) for the patched Basalt engine in [inference-manager](https://github.com/Ntropic/inference-manager).

- **Quantization:** QUASAR NVFP4 across all 863 tensors, using zero calibration tokens.
- **Archive:** 37.9 MiB (`all-packed.safetensors`).
- **Runtime:** 130.5 MiB. Mixers stay packed and the remaining kernels use FP32 copies of the quantized values.
- **Basalt arguments:** `--loop-adapter all-runtime.safetensors --loop-passes 2 --spec 8`. Keep `all-runtime.json` beside the checkpoint.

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
- [alesha-pro’s Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) — original loop adapter (MIT).
