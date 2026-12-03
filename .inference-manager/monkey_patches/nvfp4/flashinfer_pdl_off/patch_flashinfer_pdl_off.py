"""Local PDL-off isolation experiment; not a verified upstream bugfix.

Apply after b12x_cpasync. Preserve its runner and all numerical operations.
"""
from functools import wraps
import inspect
import logging
import os

TARGET_PACKAGES = {'vllm': '0.32.0', 'flashinfer-python': '0.7.0.post1'}
PATCH_VERSION = '2'
APPLY_LAST = True
_MARKER = '_im_pdl_off'


# audit: purpose=patch.transform; effects=unknown; role=internal
def without_pdl(original):
    if getattr(original, _MARKER, False):
        return original
    signature = inspect.signature(original)
    if 'enable_pdl' not in signature.parameters:
        raise RuntimeError('PDL-off: upstream enable_pdl parameter missing')

    # audit: purpose=patch.transform; effects=unknown; role=internal
    @wraps(original)
    def call(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.arguments['enable_pdl'] = False
        return original(*bound.args, **bound.kwargs)

    setattr(call, _MARKER, True)
    return call


# audit: purpose=patch.transform; effects=state; role=entrypoint
def apply():
    mode = os.environ.get('INFERENCE_MANAGER_PDL_OFF', 'all')
    if mode not in ('all', 'attention', 'b12x'):
        raise RuntimeError('INFERENCE_MANAGER_PDL_OFF must be all, attention or b12x')
    import flashinfer.prefill as prefill
    import flashinfer.decode as decode
    import flashinfer.gemm.gemm_base as gemm

    targets = []
    if mode in ('all', 'attention'):
        targets.extend([(prefill.BatchPrefillWithPagedKVCacheWrapper, 'run'),
                        (prefill.BatchPrefillWithRaggedKVCacheWrapper, 'run'),
                        (decode.BatchDecodeWithPagedKVCacheWrapper, 'run')])
    if mode in ('all', 'b12x'):
        targets.append((gemm, '_b12x_gemm_fp4_runner'))
    replacements = [(owner, name, without_pdl(getattr(owner, name)))
                    for owner, name in targets]
    for owner, name, replacement in replacements:
        setattr(owner, name, replacement)
    logging.getLogger(__name__).warning(
        'PDL isolation: disabled for %s; unselected kernels retain upstream PDL behavior', mode)
