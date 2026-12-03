"""Triton tiled descriptors: remove the stale driver gate using the layout guard.

Related upstream: triton-lang/triton #9235 and OPEN #11011. Unlike #11011's
13.3 cutoff, this local adaptation uses CUTLASS #3551's layout predicate so
13.4-reporting R615 drivers do not bypass NVIDIA's documented workaround.
"""
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from .._common import blackwell, replace_once

TARGET_PACKAGES = {'vllm': '0.34.0rc1.dev1205+g8d5e012ab', 'triton': '3.8.0'}
PATCH_VERSION = '4'


# audit: purpose=patch.transform; effects=pure; role=internal
def transform(source):
    pattern = (r'  // Follow the CUTLASS change for the driver version check\n'
               r'.*?if \(driver_version <= 13010\) \{.*?'
               r'desc_u64\[1\] &= ~\(1llu << 21\);\n\s*\}\n\s*\}')
    replacement = ('  im_tma_fix_bit85(&desc->tensorMap, rank, shapeInt, stridesLL,\n'
                   '                   elemSize * 8);')
    result, count = re.subn(pattern, replacement, source, flags=re.S)
    if count != 1:
        raise RuntimeError('TMA bit85 Triton: unsupported descriptor source')
    # The im2col path uses the same byte strides and element size, but has no
    # upstream guard at all. Insert after its error branch, never on failure.
    end = ('  return (PyObject *)desc;\n\ncleanup:\n'
           '  Py_XDECREF(blockSizeFast);\n  Py_XDECREF(shapeFast);\n'
           '  Py_XDECREF(stridesFast);\n  Py_XDECREF(pixelBoxLowerFast);')
    result = replace_once(result, end, replacement + '\n\n' + end)
    header = (Path(__file__).parents[1] / 'tma_bit85.h').read_text()
    return header + '\n' + result


# audit: purpose=patch.transform; effects=filesystem,state; role=entrypoint
def apply():
    if not blackwell():
        return
    import triton.backends.nvidia.driver as driver
    if getattr(driver, '_im_tma_bit85', False):
        return
    if hasattr(driver.CudaUtils, 'instance'):
        raise RuntimeError('TMA bit85 must be selected before Triton CUDA initialization')
    original = driver.compile_module_from_file
    source = Path(driver.__file__).with_name('driver.c')
    patched = transform(source.read_text())

    # audit: purpose=patch.transform; effects=filesystem,state; role=internal
    def compile_module_from_file(src_path, name, *args, **kwargs):
        if name != 'cuda_utils' or Path(src_path).resolve() != source.resolve():
            return original(src_path, name, *args, **kwargs)
        with TemporaryDirectory(prefix='triton-bit85-') as directory:
            overlay = Path(directory) / source.name
            overlay.write_text(patched)
            return original(str(overlay), name, *args, **kwargs)

    # Triton's source-content hash selects a fresh compiled helper automatically.
    driver.compile_module_from_file = compile_module_from_file
    driver._im_tma_bit85 = True
