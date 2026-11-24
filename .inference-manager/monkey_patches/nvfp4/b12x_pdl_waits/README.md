# B12x PDL boundary waits

Local isolation experiment for FlashInfer 0.7.0.post1 / CuTe DSL 4.7.1 / vLLM
0.31.0. Not an upstream backport or a proven correctness fix.

The exact two-request replay passed with B12x PDL off, including with attention
PDL on. The reciprocal run (B12x on, attention off) lost the GPU eight seconds
into request 2. Preserve that failing configuration and add these waits; do not
change attention, requests, planner fencing, math, precision or other features.

Select after `nvfp4/b12x_cpasync` and set `INFERENCE_MANAGER_B12X_PDL_WAITS`
in the model's `launch_env`. Restart the backend after changing the mode.

| Mode | Added synchronization |
| --- | --- |
| `entry` | `griddepcontrol.wait` before alpha or descriptor reads, with a compiler memory clobber |
| `output` | Full `cp.async.bulk.wait_group 0` after the issuing warp's TMA-store tail, then a converged block barrier before the dependent-launch signal |
| `both` (default) | Both boundary groups, for the first retry |

Only PDL-enabled cp.async NVFP4 B12x kernels change. Original dependency waits,
stage barriers and copy-completion waits remain. The output block barrier also
covers the swapped/direct-store branch; the full TMA wait is only on the
non-swapped output path. It waits for destination writes, whereas the existing
pipeline tail waits for source reads. Other warps cannot signal dependents
before the issuing warp reaches the common block barrier.

These are GPU instructions, not `torch.cuda.synchronize()`, CPU waits, tensor
scans, copies or per-call logging. Their performance cost is not measured.
Kernel math and launch PDL remain unchanged. Apply before any B12x compilation;
late installation or switching modes in an existing process fails closed.

First retry with `both`. If it passes, compare `entry` and `output` independently.
Use `tools/replay_fence_capture.py --b12x-pdl-waits` after GPU recovery and a fresh
backend load; `--b12x-pdl-waits-entry` / `--b12x-pdl-waits-output` require the matching
launch setting. Each uses separate results and verifies the launched process's
mode before sending either original request. No automatic reboot or retry.
A pass identifies a sufficient timing/ordering change, not necessarily the faulty
instruction. The normal PDL consumer wait should already guarantee prior-grid
completion; these stronger boundaries are diagnostic.

Sources: [CUDA PDL semantics](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html),
[PTX bulk-copy completion](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cp-async-bulk-wait-group).
