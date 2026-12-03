"""NVIDIA bit85 workaround for FlashInfer's own XQA descriptor constructors.

Local adaptation of NVIDIA's documented workaround and CUTLASS #3551 layout
check, not a claim of an upstream FlashInfer PR. Does not cover all other
FlashInfer families (MoE, Mamba, SM100 tinygemm or precompiled cubins).
"""
from .._common import blackwell, flashinfer_overlay, write_overlay

TARGET_PACKAGES = {'vllm': '0.34.0rc1.dev1205+g8d5e012ab', 'flashinfer-python': '0.7.4'}
PATCH_VERSION = '4'


# audit: purpose=patch.transform; effects=pure; role=internal
def transform(source):
    if source.count('  return tensorMap;') != 2 or source.count('cuTensorMapEncodeTiled(') != 2:
        raise RuntimeError('TMA bit85 FlashInfer: unexpected XQA descriptor source')
    return '#include <tma_bit85.h>\n' + source.replace(
        '  return tensorMap;',
        '  im_tma_fix_bit85(&tensorMap, 4, globalDims, globalStrides, elemBytes * 8);\n'
        '  return tensorMap;')


# audit: purpose=patch.transform; effects=filesystem,state; role=entrypoint
def apply():
    if not blackwell():
        return
    from flashinfer.jit import core, env
    if getattr(core, '_im_tma_bit85_xqa', False):
        return
    original_source = env.FLASHINFER_CSRC_DIR / 'xqa/tensorMap.cpp'
    source = transform(original_source.read_text())
    overlay = flashinfer_overlay()
    patched = overlay.parent / 'xqa/tensorMap.cpp'
    write_overlay(patched, source)
    original = core.JitSpecNvcc.write_ninja

    # audit: purpose=patch.transform; effects=unknown; role=internal
    def write_ninja(self):
        sources = {original_source, env.FLASHINFER_CSRC_DIR / 'xqa/tensorMap.cpp'}
        if any(p in sources for p in self.sources):
            self.sources = [patched if p in sources else p for p in self.sources]
            self.extra_include_dirs = [*(self.extra_include_dirs or []), original_source.parent]
        return original(self)

    core.JitSpecNvcc.write_ninja = write_ninja
    core._im_tma_bit85_xqa = True
