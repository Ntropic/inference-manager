# Looped Flash-Next on Basalt

The catalog selects the patched Basalt binary through `launch_env.INFERENCE_MANAGER_BASALT_ENGINE_BIN`. Basalt reads the adapter from `args.loop-adapter`. The MTP and CPU vision paths are available together. The mixer-only variant passed a live image-color test and accepted 111 of 112 draft tokens on a counting smoke test. [Catalog](../../.inference-manager/models/basalt/qwen3_8_flash_next.yaml) · [Adapter formats and converter commands](../../.inference-manager/backends/basalt/loop-adapter/README.md)

## Build for the pruned base

The catalog's plain pruned entry uses a separate vocabulary-aware binary. Combining vocabulary pruning with the loop adapter requires both changes in one engine. Start from Basalt commit `ecb51af3855689338516ceeb2944c1bc69c49d16`. Set `patchdir` to the absolute path of this checkout's `.inference-manager/backends/basalt` directory and run the following in a clean Basalt source checkout at that commit.

```sh
for patch in loop-mtp-vision loop-batched-prefill loop-fused-decode loop-nvfp4-mixers; do
    git apply "$patchdir/$patch-ecb51af3.patch" || exit 1
done
git apply "$patchdir/loop-integer-mixers-ecb51af3.patch"
git apply "$patchdir/loop-full-nvfp4-load-ecb51af3.patch"
git apply --exclude=src/models/qwen4exp/load/vision.cpp "$patchdir/pruned-ple-v0.6.2.patch"
sed -i 's/= basalt::kernels::ple_artifact_consts();/= *context.ple_consts;/' src/models/qwen4exp/load/vision.cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build --target basalt basalt-vision -j8
```

The replacement in `vision.cpp` reconciles the overlapping patch hunk. Both PLE initialization paths use the model's vocabulary mapping for the n-gram lookup. Architecture 120 is the RTX 5090 build target. Keep the executable, its sibling vision binary and the matching Basalt data directory in their normal layout.

## Decode measurements

The stock MTP head averaged 199.2 tok/s on the pruned base with whole-adapter NVFP4. Short- and long-context fits of the MTP input normalization averaged 189.2 and 189.9 tok/s. In a separate sweep, `spec=7` reached 200.4 tok/s and `spec=8` reached 198.9 tok/s. Keep `spec=8` as configured. These measurements used single-chat greedy decode on three roughly 6.5k-token documentation prompts with 384 output tokens each and zero prefix reuse.

### What vocabulary pruning changed

On one RTX 5090, pruning improved pooled decode by **2.8%** and reduced the base file by **356.9 MiB** (0.38%). Both bases used the same patched engine, whole-adapter runtime checkpoint, fixed expert profile, stock MTP and `spec=8`. We ran original → pruned → pruned → original, restarting and warming the server each time. Throughput is total generated tokens divided by total decode time.

| Base | Prompt tokens for the same text | Decode run 1 | Decode run 2 | Pooled decode | Draft acceptance |
| --- | --- | ---: | ---: | ---: | ---: |
| Original | 6,447–6,451 | 192.8 tok/s | 192.6 tok/s | 192.7 tok/s | 69.7% |
| Vocabulary-pruned | 6,564–6,568 | 197.9 tok/s | 198.4 tok/s | 198.1 tok/s | 72.5% |

Pruning helped on two of the three prompts. The third averaged 180.2 tok/s on the original and 178.9 tok/s on the pruned base. The compact tokenizer took 117 more input tokens for each prompt, and the bases could generate different completions. This comparison measures decode throughput for a fixed output-token budget. It does not establish a quality or end-to-end latency advantage.

Prefill throughput for those same six uncached prompts per base was 1,584 tok/s original and 1,535 tok/s pruned, pooled by total prompt tokens and prefill time using the logged per-request rates. Individual rates varied from 1,255–2,019 tok/s original and 668–2,749 tok/s pruned. The tested engine rejects multi-request verifier windows with a loop adapter enabled, so there is no four-way batched decode throughput measurement.

Four simultaneous HTTP clients through one serving slot produced 1,536 output tokens in 21.99 s on the original and 24.14 s on the pruned base. These wall-clock rates include queuing and prefill. Both four-slot startups failed when Basalt attempted to capture the batched verifier with the loop adapter enabled.
