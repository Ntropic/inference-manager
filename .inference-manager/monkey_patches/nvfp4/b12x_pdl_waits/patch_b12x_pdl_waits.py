"""GPU-local B12x PDL boundary experiment, not a verified upstream bugfix."""
import inspect
import linecache
import logging
import os

from ..._rewrite import rewrite_function


TARGET_PACKAGES = {'vllm': '0.32.0', 'flashinfer-python': '0.7.0.post1',
                   'nvidia-cutlass-dsl': '4.8.0'}
PATCH_VERSION = '1'
APPLY_LAST = True
_MARKER = '_inference_manager_b12x_pdl_waits'
_MODES = ('both', 'entry', 'output')
_GUARD = 'self.enable_pdl and self.load_path == "cpasync" and self.sf_vec_size == 16'


# audit: purpose=patch.transform; effects=unknown; role=internal
def _entry_wait(*, loc=None, ip=None):
    from cutlass._mlir.dialects import llvm

    # Make the memory dependency explicit to the compiler as well as the GPU.
    llvm.inline_asm(res=None, operands_=[], asm_string='griddepcontrol.wait;',
                    constraints='~{memory}', has_side_effects=True,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


# audit: purpose=patch.transform; effects=filesystem,state; role=internal
def _rewrite_kernel(original, mode):
    if mode not in _MODES:
        raise RuntimeError('B12x PDL waits mode must be both, entry or output')
    edits = []
    if mode in ('both', 'entry'):
        anchor = '    # Keep alpha in FP32 for precision\n'
        edits.append((anchor, f'    if cutlass.const_expr({_GUARD}):\n'
                      '        _im_b12x_entry_wait()\n\n' + anchor))
    if mode in ('both', 'output'):
        anchor = '                tma_store_pipeline.producer_tail()\n'
        edits.append((anchor, anchor + f'                if cutlass.const_expr({_GUARD}):\n'
                      '                    cute.arch.cp_async_bulk_wait_group(0, read=False)\n'))
        anchor = ('    if cutlass.const_expr(self.enable_pdl):\n'
                  '        griddepcontrol_launch_dependents()\n')
        edits.append((anchor, f'    if cutlass.const_expr({_GUARD}):\n'
                      '        cute.arch.sync_threads()\n\n' + anchor))
    rewritten = rewrite_function(original, edits, name='b12x_pdl_waits', unwrap=True)
    source = rewritten._inference_manager_patch_source
    filename = __file__ + ':' + mode + ':kernel_v1'
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    namespace = dict(inspect.unwrap(original).__globals__)
    from cutlass.cutlass_dsl import dsl_user_op
    namespace['_im_b12x_entry_wait'] = dsl_user_op(_entry_wait)
    exec(compile(source, filename, 'exec'), namespace)
    result = namespace[original.__name__]
    result._inference_manager_patch_source = source
    return result


# audit: purpose=patch.transform; effects=filesystem,state; role=internal
def _install(gemm, kernel_class, mode):
    if mode not in _MODES:
        raise RuntimeError('B12x PDL waits mode must be both, entry or output')
    installed = getattr(kernel_class, _MARKER, None)
    if installed is not None:
        if installed != mode:
            raise RuntimeError('B12x PDL waits mode change requires a fresh backend')
        return
    if not getattr(gemm._b12x_gemm_fp4_runner, '_inference_manager_b12x_cpasync', False):
        raise RuntimeError('B12x PDL waits requires b12x_cpasync first')
    if gemm._B12X_MM_FP4_KERNEL_CACHE:
        raise RuntimeError('B12x PDL waits must load before any B12x kernel compilation')
    replacement = _rewrite_kernel(kernel_class.kernel, mode)
    kernel_class.kernel = replacement
    setattr(kernel_class, _MARKER, mode)


# audit: purpose=patch.transform; effects=state; role=entrypoint
def apply():
    mode = os.environ.get('INFERENCE_MANAGER_B12X_PDL_WAITS', 'both')
    if os.environ.get('INFERENCE_MANAGER_PDL_OFF') in ('all', 'b12x'):
        raise RuntimeError('B12x PDL waits experiment requires B12x PDL enabled')
    from flashinfer.gemm import gemm_base
    from flashinfer.gemm.kernels.dense_blockscaled_gemm_sm120_b12x import (
        Sm120B12xBlockScaledDenseGemmKernel,
    )

    _install(gemm_base, Sm120B12xBlockScaledDenseGemmKernel, mode)
    logging.getLogger(__name__).warning(
        'B12x PDL boundary waits: %s; cpasync NVFP4 only; no host synchronization or tensor capture',
        mode)
