# CuTe DSL tiled tensor-map bit85 guard (opt-in)

Enable with `INFERENCE_MANAGER_B12X_TMA_BIT85=1` in the test model's
`launch_env`. Merely selecting the parent directory does not enable this
experimental member. It requires CuTe DSL and its CUDA13 runtime at 4.7.1,
the installed CUDA13 toolkit headers, a C compiler, and Blackwell.

NVIDIA documents clearing tensor-map bit85 for the Blackwell small/non-dense
allocation defect. This member reuses `../tma_bit85.h` and its conservative
contiguous-prefix guard, adapted from CUTLASS PR #3551. Inspection of the
installed 4.7.1 runtime shows its native guard still skips drivers newer than
CUDA 13.1; this local guard has no driver cutoff.

The compiled host wrapper forwards the original CuTe runtime encode call,
checks success, and applies the guard using the actual CUDA datatype,
dimensions, and byte strides. A checked LLVM symbol rewrite redirects only
`_cuTensorMapEncodeTiled` calls. CUDA13 enum names cover packed FP4/FP6;
unknown types fail closed. This only covers calls through that runtime symbol;
the current B12x kernel constructs its TMA descriptors inline and bypasses the
hook, including its remaining output stores when loads use cp.async. It does
not modify im2col, device-side descriptor
updates, prebuilt binaries, installed packages, or the system driver.

The helper and JIT cache are content-addressed and isolated from normal
CuTe caches. Startup logs announce activation; the first actual encode and
first corrected descriptor produce one log line each. No tensor dumps or
per-launch output. CPU tests prove forwarding, ABI checks, failure handling,
and bounded descriptor changes; GPU stability still requires testing.

Sources:

- https://docs.nvidia.com/datacenter/tesla/tesla-release-notes-615-71-09/index.html
- https://github.com/NVIDIA/cutlass/pull/3551
- https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TENSOR__MEMORY.html
