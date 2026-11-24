# B12x cp.async load experiment with row-bound fix

Opt-in local diagnostic alternative, not an upstream bug-fix backport.
For dense SM120 NVFP4 B12x only, select FlashInfer's existing `load_path="cpasync"`:
native cp.async data loads and ordinary scale loads. **Output stores still use
the native TMA path.** Original tactic selection and operand swapping are unchanged.
Other architectures,
MXFP4, other GEMM backends, and KV-cache attention are unchanged.

The native `can_implement` predicate validates both autotuner candidates and the
actual selected/default tactic with `load_path="cpasync"`. A separate runner name
and compiled-kernel cache key prevent reuse of TMA tuning/compiled entries;
existing caches are not deleted. Apply before `diagnostics/b12x_checks`.

The cp.async runner requires compact, 32-byte-aligned uint8 operands and complete
128-element K tiles: this kernel predicates rows but not a partial K tile. Its
compile adapter declares packed-K divisibility by 16 so CuTe can prove 128-bit
copy alignment for every row, not just the base pointer. Other compile paths
retain their original symbolic dimensions and verification stays enabled.

Version 3 fixes FlashInfer's native cp.async row predicate: it previously used
a zero-stride row dimension and reused the first copy-row predicate for later
rows. With M=4 this permitted a 16-byte read from row32, beyond the packed
activation allocation. The patch builds an independent predicate for each copy
row, using its full row coordinate, for both A and B. Its fresh `@cute.jit` body
is source-visible to CuTe; the v3 compile-cache key prevents reuse of v2 kernels.
Scale-layout padding and the output-store path are unchanged.

CPU tests validate source compatibility, dispatch, tactic rejection, cache
isolation, composition with a later compile hook, and the original predicate's
row32 error versus the fixed mask. The opt-in GPU regression checks small-M
and partial M/N tiles with exact nonconstant outputs. These checks do not
establish full-model stability or performance.

Opt-in GPU regression (SM120, installed compatible runtime):

```sh
PYTORCH_NO_CUDA_MEMORY_CACHING=1 INFERENCE_MANAGER_TEST_B12X_GPU=1 \
  compute-sanitizer --tool memcheck --error-exitcode 1 python -m unittest \
  tests.test_b12x_cpasync.CpAsyncTests.test_gpu_exact_tail_output
```

Disabling PyTorch's allocation cache matters here: otherwise an invalid read
beyond a tensor can still land inside a larger cached CUDA allocation.
