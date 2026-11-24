# FlashInfer PDL-off experiment

Forces `enable_pdl=False` for selected kernels. Set `INFERENCE_MANAGER_PDL_OFF`
in the model's `launch_env` and restart the backend:

| Value | Attention | B12x GEMM |
| --- | --- | --- |
| `all` (default) | PDL off | PDL off |
| `b12x` | Upstream PDL behavior (on for our SM120 configuration) | PDL off |
| `attention` | PDL off | Upstream PDL behavior (on for our SM120 configuration) |

Attention includes paged/ragged prefill and paged decode. Select after
`nvfp4/b12x_cpasync`; retains its rewritten
runner. B12x already includes the PDL flag in its compilation cache key.
No global synchronization, value scans, source overlay or numerical changes.
This is a local isolation experiment, not a verified fix for GPU loss.
It does not disable unrelated kernels' internal pipelines or all PDL globally.
In particular, vLLM's native FP4 activation quantizer retains its PDL protocol.

Remove this directory from the selected patches and reload to revert.

## Isolation sequence

The unchanged saved request pair passed once with `all` and no tensor scans.
The `b12x`-only comparison also passed on October 12: both requests finished
cleanly (1h49m26s and 7m17s), with the GPU online and the same backend idle.
Results remain under `replays/pdl-b12x-off-oct12`. The reciprocal `attention`-off
run completed request 1, then lost the GPU eight seconds into request 2 at
23:37 on October 12 (`replays/pdl-attention-off-oct12`). Next, keep that failing
PDL selection and add the separate `nvfp4/b12x_pdl_waits` boundary experiment.
Use `tools/replay_fence_capture.py --pdl-b12x-off` or `--pdl-attention-off`
after loading the matching mode. The script checks the backend launch environment,
preserves the original body hashes, and refuses to overwrite earlier results.
Neither mode arms diagnostic capture. Keep the planner fence and other settings
unchanged. A single pass is not a stability claim.

After identifying the kernel family, halve the applicable boundary groups below.
These are audit candidates, not additional waits currently enabled by this patch.

| Boundary | Buffer / producer and consumer | Existing protection to verify |
| --- | --- | --- |
| Quantization to B12x | Packed activations and scales | B12x dependency wait before input loads |
| B12x input stage reuse | cp.async producer and MMA readers | Copy completion plus stage acquire/release |
| B12x output stage reuse | Shared epilogue buffer and TMA reader | Store-source completion plus block barriers |
| B12x output to next operation | Global projection output | Kernel completion and consumer dependency ordering |
| KV update to attention | Query and paged KV values | Attention dependency wait before input loads |
| Attention temporary/output reuse | Partial results, merge and later readers | Merge dependency wait and stream ordering |
| Host planner buffer reuse | CPU writes and asynchronous H2D reader | Existing planner event fence |

Test both halves: if both prevent failure, timing changes may mask the defect;
if neither does, several boundaries may be involved. Recheck the minimal working
set before treating it as a fix. Never remove required existing barriers merely
to perform this search.
