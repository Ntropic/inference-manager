"""FlashInfer bundled CUTLASS: backport the layout-based bit85 workaround.

Upstream: NVIDIA/cutlass cdcf8d86daa9, PR #3551. The small shared C helper
adapts its contiguous-prefix predicate; tiled and im2col paths are both covered.
Does not patch precompiled native vLLM CUTLASS kernels.
"""
import re
from .._common import blackwell, flashinfer_overlay, write_overlay

TARGET_PACKAGES = {'vllm': '0.34.0rc1.dev1205+g8d5e012ab', 'flashinfer-python': '0.7.4'}
PATCH_VERSION = '3'


# audit: purpose=patch.transform; effects=pure; role=internal
def transform(source, element_type):
    if 'tma_gmem_prefix_is_contiguous' in source:
        return source
    pattern = (r'  +int driver_version = 0;\n'
               r'.*?if \(driver_version <= 13010\) \{.*?'
               r'reinterpret_cast<uint64_t\*>\(&tma_desc\)\[1\] &= ~\(1llu << 21\);'
               r'\n\s*\}\n\s*\}')
    status = 'result' if element_type == 'TmaInternalType' else 'encode_result'
    replacement = (f'    if ({status} == CUDA_SUCCESS)\n'
                   '      im_tma_fix_bit85(&tma_desc, gmem_prob_shape.size(),\n'
                   '        gmem_prob_shape.data(), gmem_prob_stride.data() + 1,\n'
                   f'        cute::sizeof_bits<{element_type}>::value);')
    result, count = re.subn(pattern, replacement, source, flags=re.S)
    if count != 1:
        raise RuntimeError('TMA bit85 CUTLASS: unsupported descriptor source')
    return '#include <tma_bit85.h>\n' + result


# audit: purpose=patch.transform; effects=filesystem,state; role=entrypoint
def apply():
    if not blackwell():
        return
    from flashinfer.jit import env
    if getattr(env, '_im_tma_bit85_cutlass', False):
        return
    source_root = next(p for p in env.CUTLASS_INCLUDE_DIRS
                       if (p / 'cute/atom/copy_traits_sm90_tma.hpp').exists())
    files = [('copy_traits_sm90_tma.hpp', 'TmaInternalType'),
             ('copy_traits_sm90_im2col.hpp', 'value_type')]
    edits = [(name, transform((source_root / 'cute/atom' / name).read_text(), dtype))
             for name, dtype in files]
    overlay = flashinfer_overlay()
    for name, content in edits:
        write_overlay(overlay / 'cute/atom' / name, content)
    env._im_tma_bit85_cutlass = True
