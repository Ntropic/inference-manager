# Flash-Next loop adapter quantizations

These checkpoints quantize the [Looped-Qwen3.8-Flash-Next adapter](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) for use with the IQ4_XS base model. Each checkpoint consists of a safetensors file and its same-stem JSON configuration. Keep both together. The original base uses mixer-only QUASAR by default. The pruned base uses the whole-adapter runtime copy. [Inference Manager setup](../../../../docs/models/flash-next-basalt.md)

| Adapter | Checkpoint MiB | Decode tok/s on the original base |
| --- | ---: | ---: |
| BF16 mixers | 188.0 | 195.3 |
| QUASAR NVFP4 mixers | 130.5 | 203.2 |
| Group-32 INT4 mixers | 130.5 | 196.1 |
| Group-32 INT3 mixers | 125.5 | 191.0 |

These conversions cover 32 mixer matrices in 16 pairs. Other tensors retain their original precision. Rates are pooled over three documentation prompts, two runs per format, 384 generated tokens per prompt, two loop passes and stock MTP at `spec=8` on an RTX 5090. QUASAR used weight reconstruction with uniform saliency and **zero calibration tokens**. On a small teacher-forced check its top prediction matched FP32 at 382 of 384 positions.

**Whole-adapter QUASAR** quantizes all 863 tensors. The archive is **37.9 MiB** (`all-packed.safetensors`). Use **`all-runtime.safetensors` (130.5 MiB)** for inference. Its mixers stay packed on device. Its other tensors contain the reconstructed NVFP4 values in FP32 for the current kernels. Checkpoint sizes describe disk storage. The whole-adapter runs measured speed and draft acceptance only.

To convert the mixer pairs, run one of these from the Inference Manager checkout with PyTorch and safetensors installed. For NVFP4, put the QUASAR checkout at commit `580faaafe7279660fb09f9e848d66f6c9977cc19` on `PYTHONPATH`. Supply the original adapter as `$src` and a new safetensors pathname as `$dest`. The converters copy the matching JSON.

```sh
python tools/basalt_bf16_mixers.py "$src" "$dest"
python tools/basalt_nvfp4_mixers.py quasar "$src" "$dest"
python tools/basalt_integer_mixers.py 4 "$src" "$dest"
python tools/basalt_integer_mixers.py 3 "$src" "$dest"
```
