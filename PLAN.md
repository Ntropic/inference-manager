# vLLM decode performance plan

## Baseline

Use `qwen3.8:27b-quasar-pruned@mtp3` on vLLM 0.34.0 with NVFP4 KV, async scheduling, MTP3, and the original FlashInfer workspace fence. Keep the driver, sampler, kernel patches, and request settings fixed for the graph comparison.

| First-request metric | Original fence | Skip fence on pure XQA decode |
| --- | ---: | ---: |
| Output tokens/s | 60.04 | 60.07 |
| MTP verification steps/s | 28.22 | 28.26 |
| MTP draft acceptance | 37.59% | 37.54% |

These are means from 22 comparable 10-second windows with `PIECEWISE` graphs. Both requests completed with the XQA fence bypass. The second request sustained 104–106 tok/s in windows with 95–98% draft acceptance.

## Next run

- [x] Restore the original fence and keep the prefill planner buffer patch enabled.
- [x] Run the first archived request with a 1,024-output-token cap under both graph modes. Use seed 0 and a 64-token warmup on each worker.
- [x] Confirm full decode graph capture with MTP3 in the worker logs.
- [x] Compare verification steps/s, output tokens/s, draft acceptance, and time to first token.

| Metric | `PIECEWISE` | `FULL_DECODE_ONLY` |
| --- | ---: | ---: |
| Output tokens/s | 67.36 | 67.69 |
| MTP verification steps/s | 28.45 | 28.58 |
| MTP draft acceptance | 45.60% | 45.60% |
| Time to first token | 0.933 s | 0.960 s |

The 0.5% difference in a single comparison does not justify an uncapped replay for speed. Proceed with draft metadata profiling.

## Profiling priorities

1. **MTP draft metadata.** The worker reported that FlashInfer rebuilds draft attention metadata eagerly. If graph mode barely changes verification throughput, measure CPU time spent rebuilding metadata and any GPU waits around it.
2. **B12x `cp.async`.** Compare the patched and default NVFP4 GEMM paths in isolation with representative decode shapes before changing the live profile.
3. **Top-k/top-p sampling.** The profile sets `VLLM_USE_FLASHINFER_SAMPLER=0`. Measure sampler time with one setting change at a time after the graph comparison.
4. **Qwen GDN/MTP bounds.** Profile the state-update kernels with the bounds checks enabled. The checks protect speculative state indexing.

### First trace

A warmed-up 128-token replay with `PIECEWISE`, NVFP4 KV, async scheduling, and MTP3 produced a Torch CPU/CUDA trace. The GPU durations below are sums across kernel launches, including prefill and decode. Nested CPU spans overlap and must not be added together.

| Candidate | Trace observation |
| --- | --- |
| Draft metadata | 737 ms inclusive in the uniform draft metadata builder. About 699 ms came from the FlashInfer workspace fence inside that builder, leaving about 38 ms outside that wait. About 693 ms of the event-wait timeline overlapped this worker's GPU kernels. Historical GPU accounting returned no process history, so concurrent GPU contention during the trace could not be verified. |
| B12x GEMM | 1,447 ms of 1,867 ms summed GPU kernel time, about 78%. Compare the patched and default kernels on isolated decode shapes before changing the profile. |
| Top-k/top-p | 4.6 ms in the named top-k/top-p kernel. Low priority for this prompt. |
| GDN/MTP | 17.5 ms in the named GDN MTP decode kernel and 5.7 ms in causal convolution updates. These are kernel totals with the guards enabled, so the guard cost is still unmeasured. |

Raw worker trace: `/tmp/im-mtp-four-trace/rank0.1795027539608282674.pt.trace.json.gz`.

A repeat with the profiler off produced 1,024 tokens at 67.42 tok/s (0.942 s to first token), close to the original 67.36 tok/s run. All 32 half-second GPU process snapshots during the measured request showed only the vLLM worker. Prioritize the isolated B12x comparison over further changes to the draft metadata builder.

## CPU KV offload trial

Both runs used MTP3, NVFP4 KV, async scheduling, `PIECEWISE` graphs, and GPU prefix caching. The benchmark capped GPU KV at 5 GiB to force eviction, then ran two distinct prompts of about 110,000 tokens. Each response was capped at 32 tokens.

| Time to first token | GPU cache only | GPU cache + 16 GiB CPU offload |
| --- | ---: | ---: |
| Cold prompt A | 29.73 s | 29.95 s |
| Repeat A in GPU cache | 0.77 s | 0.75 s |
| Distinct prompt B | 29.80 s | 30.03 s |
| Return to A after eviction | 29.87 s | 0.81 s |

On return to A, CPU offload supplied 106,560 cached tokens and transferred 2.09 GiB back to the GPU. The managed CPython 3.12.13 build lacks `os.memfd_create`, so the offload patch uses vLLM's single-segment path on that runtime. The 5 GiB GPU limit was only a benchmark override.

## FlashInfer autotune trial

With the same seeded 1,024-token replay, `PIECEWISE`, MTP3, and both selected TMA patches, the autotuned worker ran at 69.60 and 69.59 tok/s versus the prior 67.42 tok/s baseline. The tuned runs both measured 29.39 verification steps/s and accepted 591 of 1,296 draft tokens. The worker confirmed FP4 GEMM tuning during startup. Autotune was enabled by a temporary load override.

NVIDIA's R620.70.06 release notes still list the Blackwell TMA encode issue and the bit-85 workaround. Retain the selected patches pending evidence that their covered paths no longer need them.

## Isolated B12x load-path comparison

Autotuned synthetic NVFP4 inputs on the RTX 5090, with both TMA workarounds selected. Times are median CUDA graph replay time per GEMM in microseconds. Both paths matched the CUTLASS reference in all six cases.

| Output width × reduction width | Rows | Default | `cp.async` |
| --- | ---: | ---: | ---: |
| 5,120 × 17,408 | 1 | 29.25 | 87.91 |
| 5,120 × 17,408 | 4 | 29.31 | 87.95 |
| 5,120 × 17,408 | 8 | 27.08 | 88.03 |
| 17,408 × 5,120 | 1 | 29.26 | 29.27 |
| 17,408 × 5,120 | 4 | 29.12 | 29.37 |
| 17,408 × 5,120 | 8 | 25.84 | 29.34 |

The default path is roughly three times faster for the down-projection shape in isolation. The impact on model throughput and replay stability requires a whole-model run with the default B12x path.

Two matched whole-model 1,024-token replays with default B12x reached 130.64 and 130.66 tok/s, or 55.17 and 55.18 verification steps/s. The autotuned `cp.async` baseline reached 69.60 and 69.59 tok/s at 29.39 verification steps/s. Both paths accepted 591 of 1,296 draft tokens per run. Async scheduling, NVFP4 KV, PIECEWISE graphs, and both TMA workarounds were enabled.

The uncapped default-B12x replay completed request 1 in 674.36 s. Request 2 failed after 4.94 s with a streamed internal error despite an HTTP 200 and a final `[DONE]` marker. The worker logged a CUDA unspecified launch failure and `nvidia-smi` could no longer enumerate the GPU. The failure establishes that default B12x with autotuning did not pass this replay. The exact failing kernel is unverified. Keep `cp.async` selected for the recovery profile.

The opt-in hybrid test uses default B12x for 1–4 GEMM rows and `cp.async` for larger GEMMs. It reached 130.52 tok/s on the matched 1,024-token replay. In the uncapped replay, request 1 completed in 674.83 s. Request 2 streamed only an error. Its last scheduled step had 32,768 computed prompt tokens, 2,048 more scheduled, zero output tokens, and no speculative decode tokens. The worker reported an unspecified CUDA launch failure and the GPU became unavailable to `nvidia-smi`. That step was prefill even with the hybrid cutoff. The asynchronously reported CUDA error does not identify the original kernel. Replay files are in `~/.inference-manager/replays/mtp3-hybrid-b12x-two-step.inu3qj3j`.

### Next stability test

The full hybrid replay with FlashInfer autotuning disabled completed request 1 in 675.53 s. Request 2 returned a streamed error after 7.21 s. The last scheduled step had 36,864 prompt tokens computed, 2,048 more scheduled, zero output tokens, and no speculative decode tokens. CUDA reported an unspecified launch failure and the GPU was unavailable to `nvidia-smi`. Turning off autotuning did not prevent the crash. Replay files are in `~/.inference-manager/replays/mtp3-hybrid-b12x-no-autotune-two-step.ccgdfp`.

FlashInfer #4253 updated PDL and scale-factor handling in the vendored GEMM. The installed kernel already contains the PDL changes. vLLM #52016 offers a separate dense `b12x` backend through `blockscaled.mm_nvfp4`, a candidate for a separate replay if the hybrid test fails. Triton #11011 covers a driver-version gate on a host descriptor path and remains open.

The native `b12x` replay with autotuning disabled selected `B12xNvFp4LinearKernel` and completed request 1 in 659.36 s. Request 2 streamed an error after 2.58 s. Its last scheduled step had 20,480 prompt tokens computed, 2,048 more scheduled, and zero output tokens. CUDA reported an unspecified launch failure and the GPU became unavailable to `nvidia-smi`. The failure is reproducible across two B12x linear implementations with the same attention settings. Replay files are in `~/.inference-manager/replays/mtp3-native-b12x-no-autotune-two-step.72Jk3l`.

The all-`cp.async`, autotune-off baseline repeat had identical recorded launch arguments to the earlier passing run. Request 1 completed in 1,287.34 s. Request 2 streamed an error after 7.09 s, with 36,864 prompt tokens computed, 2,048 more scheduled, and zero output tokens. CUDA reported an unspecified launch failure and the GPU became unavailable to `nvidia-smi`. Replay files are in `~/.inference-manager/replays/mtp3-all-cpasync-baseline-two-step.KMqAks`.

Two all-`cp.async` replays passed on Nov 18, both using B12x patch version 4. The Nov 19 baseline repeat used version 5 with the hybrid flag unset. Version 5 adds the opt-in small-row dispatch and changes the factory wrapper even when the flag is off. The earlier run also predates the fence wrapper and offload cleanup edits. The driver, runtime path, GPU KV budget, and recorded launch arguments matched. Request 1's streamed deltas also matched across all three runs after normalizing generated tool call IDs. The passing and failing runs were on different boots. After GPU recovery, replay both original requests with the Nov 18 patch files from the retained backups, preserving the same launch arguments. This tests the historical software baseline before changing the workload.

With all three patch files restored byte-for-byte and launch arguments matched, request 1 finished in 1,287.37 s. Request 2 failed after 11.64 s, after computing 53,248 prompt tokens and scheduling another 2,048, with zero output tokens. CUDA reported an unspecified launch failure and the GPU became inaccessible to `nvidia-smi`. The newer patch revisions are unnecessary to reproduce the fault. Replay files are in `~/.inference-manager/replays/mtp3-nov18-exact-patches-two-step.87W3g9`.

The Nov 20 baseline replay with one-second GPU telemetry completed request 1 in 1,286.58 s. Request 2 failed after 8.69 s, with 38,912 prompt tokens computed, 2,048 more scheduled, and zero output tokens. All recorded process samples showed only the vLLM engine. Free VRAM held at 1,822 MiB through the last valid sample. Board power was about 348 W near the end of decode, reached 501 W during request 2 prefill, and was 458 W at the last valid sample. The next sample reported GPU lost. The samples do not identify the cause or capture subsecond activity. Replay files and telemetry are in `~/.inference-manager/replays/mtp3-baseline-gpu-telemetry.N8iPa8`.
