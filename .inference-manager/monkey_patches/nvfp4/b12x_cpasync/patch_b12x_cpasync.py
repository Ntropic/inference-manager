"""Opt-in SM120 NVFP4 B12x: cp.async loads with complete row predicates.

Select existing FlashInfer kernel paths; do not rewrite its CUDA math.
This is a diagnostic alternative, not a verified fix for GPU bus loss.
"""
from contextvars import ContextVar
from functools import wraps
import inspect
import linecache
import logging
import os
from types import FunctionType

from ..._rewrite import rewrite_function


TARGET_PACKAGES = {"vllm": "0.34.0rc1.dev1205+g8d5e012ab", "flashinfer-python": "0.7.4",
                   "nvidia-cutlass-dsl": "4.8.0"}
PATCH_VERSION = "6"
_MARKER = "_inference_manager_b12x_cpasync"
_USE_SMALL_ROW_TMA = ContextVar("b12x_use_small_row_tma", default=False)


# audit: purpose=patch.transform; effects=unknown; role=internal
def _wrap_linear_mm(original):
    # audit: purpose=patch.transform; effects=unknown; role=internal
    @wraps(original)
    def mm(a, b, block_scale_a, block_scale_b, alpha, out_dtype, backend, **kwargs):
        # Small prompt tails can also qualify. This is a GEMM shape cutoff.
        token = _USE_SMALL_ROW_TMA.set(backend == "b12x" and 1 <= a.shape[0] <= 4)
        try:
            return original(a, b, block_scale_a, block_scale_b, alpha, out_dtype,
                            backend, **kwargs)
        finally:
            _USE_SMALL_ROW_TMA.reset(token)

    return mm


# audit: purpose=patch.transform; effects=filesystem,state; role=internal
def _rewrite_factory(original):
    checked = '''            if (real_k % 128 or a.shape[1] != b.shape[0]
                    or a.dtype != torch.uint8 or b.dtype != torch.uint8
                    or not a.is_contiguous() or not b.T.is_contiguous()
                    or a.data_ptr() % 32 or b.data_ptr() % 32):
                raise ValueError("B12x cpasync requires compact uint8 operands, "
                                 "32-byte base alignment and whole 128-element K tiles")
            if (kernel_type != "sm120" or use_tma_store is not None
                    or not Sm120B12xBlockScaledDenseGemmKernel.can_implement(
                        cutlass.Float4E2M1FN, sf_dtype, sf_vec_size,
                        c_cutlass_dtype, mma_tiler_mn, cluster_shape_mn,
                        n, real_k, batch_size, "k", "k", "n",
                        load_path="cpasync", swap_ab=swap_ab)):
                raise ValueError("unsupported SM120 NVFP4 B12x cpasync tactic")

            kernel_a, kernel_b = a, b.T'''
    rewritten = rewrite_function(original, [
        # AutoTuner's persisted keys include the runner class name. Do not reuse
        # TMA timing choices, and do not delete or reset unrelated caches.
        ("B12xFp4GemmRunner", "B12xCpAsyncFp4GemmRunner", 2),
        ('                    swap_ab=swap_ab,',
         '                    load_path="cpasync",\n                    swap_ab=swap_ab,'),
        ('                swap_ab=swap_ab,\n            )',
         '                swap_ab=swap_ab,\n                load_path="cpasync",\n            )'),
        ('                kernel_type,\n                use_tma_store,\n                enable_pdl,',
         '                "sm120_cpasync_v4",\n                use_tma_store,\n                enable_pdl,'),
        ('            valid_tactics = []',
         '            if real_k % 128:\n                return []\n\n            valid_tactics = []'),
        ('            kernel_a, kernel_b = a, b.T', checked),
    ], name="b12x_cpasync")
    # Keep the live module globals: later diagnostics wrap the common compile
    # helper and must see these launches too. The rewrite helper uses a copy.
    result = FunctionType(rewritten.__code__, original.__globals__, original.__name__,
                          original.__defaults__, original.__closure__)
    result._inference_manager_patch_source = rewritten._inference_manager_patch_source
    return result


# audit: purpose=patch.transform; effects=filesystem,state; role=internal
def _rewrite_compile_factory(original):
    # packed uint8 K is a row stride. Base-pointer alignment alone does not
    # prove each row is 16-byte aligned after partitioning into cp.async lanes.
    # The runner checks real K %128, hence packed K %64 (stronger than needed).
    return rewrite_function(original, [
        ('        sym_k = cute.sym_int()',
         '        sym_k = cute.sym_int(divisibility=16)'),
    ], name="b12x_cpasync_compile")


# audit: purpose=patch.transform; effects=filesystem,state; role=internal
def _rewrite_row_predicate(original):
    rewritten = rewrite_function(original, [
        ('            stride=(cute.size(tCc, mode=[2]), 0, 1),\n', ''),
        ('        for rest_k in cutlass.range_constexpr(tPred.shape[2]):\n'
         '            tPred[rest_v, 0, rest_k] = tCc[(0, rest_v), 0, rest_k][0] < row_limit',
         '        for rest_m in cutlass.range_constexpr(tPred.shape[1]):\n'
         '            for rest_k in cutlass.range_constexpr(tPred.shape[2]):\n'
         '                tPred[rest_v, rest_m, rest_k] = tCc[(0, rest_v), rest_m, rest_k][0] < row_limit'),
    ], name="b12x_cpasync_rows", unwrap=True)
    # CuTe inspects the undecorated Python body when compiling. Keep the new
    # @cute.jit source discoverable, instead of reusing the old helper's AST.
    source = rewritten._inference_manager_patch_source
    filename = __file__ + ":row_predicate_v4"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    namespace = dict(inspect.unwrap(original).__globals__)
    exec(compile(source, filename, "exec"), namespace)
    return namespace[original.__name__]


# audit: purpose=patch.transform; effects=filesystem,state; role=internal
def _install(gemm):
    original = gemm._b12x_gemm_fp4_runner
    if getattr(original, _MARKER, False):
        return
    from flashinfer.gemm import gemm_mm_fp4_cute_dsl as compiler
    from flashinfer.gemm.kernels.dense_blockscaled_gemm_sm120_b12x import (
        Sm120B12xBlockScaledDenseGemmKernel,
    )

    alternate = _rewrite_factory(original)
    original_compile = compiler._make_blockscaled_gemm_compile_fn
    alternate_compile = _rewrite_compile_factory(original_compile)
    row_predicate = _rewrite_row_predicate(
        Sm120B12xBlockScaledDenseGemmKernel._predicate_tiled_copy_rows)

    # audit: purpose=patch.transform; effects=unknown; role=internal
    @wraps(original_compile)
    def compile_factory(kernel, *args, **kwargs):
        selected = (alternate_compile if
                    isinstance(kernel, Sm120B12xBlockScaledDenseGemmKernel)
                    and kernel.load_path == "cpasync" and kernel.sf_vec_size == 16
                    else original_compile)
        return selected(kernel, *args, **kwargs)

    # audit: purpose=patch.transform; effects=unknown; role=internal
    @wraps(original)
    def factory(sm_major, sm_minor, enable_pdl, out_dtype, use_nvfp4):
        selected = original
        if use_nvfp4 and (sm_major, sm_minor) == (12, 0) and not _USE_SMALL_ROW_TMA.get():
            selected = alternate
        return selected(sm_major, sm_minor, enable_pdl, out_dtype, use_nvfp4)

    setattr(factory, _MARKER, True)
    # FlashInfer 0.7 shares this helper with other tiled row copies. All callers
    # need the predicate for each actual row, not a broadcast of row group zero.
    Sm120B12xBlockScaledDenseGemmKernel._predicate_tiled_copy_rows = row_predicate
    compiler._make_blockscaled_gemm_compile_fn = compile_factory
    gemm._b12x_gemm_fp4_runner = factory


# audit: purpose=patch.transform; effects=state; role=entrypoint
def apply():
    import flashinfer.gemm.gemm_base as gemm

    if getattr(gemm._b12x_gemm_fp4_runner, _MARKER, False):
        return
    _install(gemm)
    if os.getenv("INFERENCE_MANAGER_B12X_SMALL_ROW_TMA") == "1":
        from vllm.model_executor.kernels.linear.nvfp4 import flashinfer as linear

        linear.flashinfer_scaled_fp4_mm = _wrap_linear_mm(linear.flashinfer_scaled_fp4_mm)
        logging.getLogger(__name__).warning("B12x default loads enabled for 1–4 GEMM rows")
    logging.getLogger(__name__).warning(
        "B12x SM120 NVFP4 cpasync loads with complete row bounds installed; TMA output stores remain"
    )
