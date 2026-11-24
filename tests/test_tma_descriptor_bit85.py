"""CPU-only checks; no model launch or CUDA initialization."""
import os
from pathlib import Path
import subprocess
import sysconfig
import tempfile
import unittest

from inference_manager.monkey_patches import load_module, patch_groups, patch_metadata

ROOT = Path(__file__).resolve().parents[1] / '.inference-manager/monkey_patches'
GROUP = ROOT / 'tma_descriptor_bit85'


class TmaBit85Tests(unittest.TestCase):
    def test_group_and_constraints(self):
        groups = patch_groups(['tma_descriptor_bit85'], ROOT)
        self.assertEqual(len(groups), 4)
        for group in groups:
            for path in group:
                requirements, _ = patch_metadata(path)
                from packaging.specifiers import SpecifierSet
                self.assertEqual(SpecifierSet(requirements['vllm']), SpecifierSet('==0.34.0rc1.dev1205+g8d5e012ab'))

    def test_descriptor_guard_c_and_cpp(self):
        source = r'''
        #include "tma_bit85.h"
        #include <assert.h>
        int main(void) {
          uint64_t shape[3] = {64, 16, 64}, stride[2] = {128, 2048};
          assert(im_tma_prefix_contiguous(3, shape, stride, 16));
          shape[2] = 1;
          assert(!im_tma_prefix_contiguous(3, shape, stride, 16));
          shape[2] = 64; stride[1] = 4096;
          assert(!im_tma_prefix_contiguous(3, shape, stride, 16));
          uint64_t descriptor[16] = {0};
          descriptor[1] = (UINT64_C(1) << 21) | 7;
          im_tma_fix_bit85(descriptor, 3, shape, stride, 16);
          assert(descriptor[1] == 7);
          stride[1] = 2048; descriptor[1] |= UINT64_C(1) << 21;
          im_tma_fix_bit85(descriptor, 3, shape, stride, 16);
          assert(descriptor[1] == ((UINT64_C(1) << 21) | 7));
          /* Transposed outer modes and packed FP4. */
          shape[0] = 64; shape[1] = 64; shape[2] = 64;
          stride[0] = 2048; stride[1] = 32;
          assert(im_tma_prefix_contiguous(3, shape, stride, 4));
          return 0;
        }
        '''
        with tempfile.TemporaryDirectory() as directory:
            for compiler, language in [('cc', 'c'), ('c++', 'c++')]:
                binary = str(Path(directory) / compiler.replace('+', 'p'))
                subprocess.run([compiler, '-x', language, '-', '-I', str(GROUP),
                                '-Wall', '-Werror', '-o', binary], input=source,
                               text=True, check=True, capture_output=True)
                subprocess.run([binary], check=True)

    def test_installed_source_adapters(self):
        site = os.environ.get('TMA_TEST_SITE_PACKAGES')
        if not site:
            self.skipTest('set TMA_TEST_SITE_PACKAGES for installed-source checks')
        site = Path(site)
        cutlass = load_module(GROUP / 'cutlass/patch_cutlass.py', ROOT)
        for name, dtype in [('tma', 'TmaInternalType'), ('im2col', 'value_type')]:
            path = site / f'flashinfer/data/cutlass/include/cute/atom/copy_traits_sm90_{name}.hpp'
            result = cutlass.transform(path.read_text(), dtype)
            self.assertNotIn('driver_version <= 13010', result)
            self.assertEqual(result.count('im_tma_fix_bit85('), 1)
            status = 'result' if name == 'tma' else 'encode_result'
            self.assertIn(f'if ({status} == CUDA_SUCCESS)\n      im_tma_fix_bit85', result)
        triton = load_module(GROUP / 'triton/patch_triton.py', ROOT)
        result = triton.transform((site / 'triton/backends/nvidia/driver.c').read_text())
        self.assertNotIn('driver_version <= 13010', result)
        self.assertIn('im_tma_fix_bit85(&desc->tensorMap', result)
        self.assertEqual(result.count('im_tma_fix_bit85(&desc->tensorMap'), 2)
        im2col = result[result.index('  CUresult res = cuTensorMapEncodeIm2col('):]
        self.assertLess(im2col.index('goto cleanup;'),
                        im2col.index('im_tma_fix_bit85(&desc->tensorMap'))
        self.assertLess(im2col.index('im_tma_fix_bit85(&desc->tensorMap'),
                        im2col.index('return (PyObject *)desc;'))
        subprocess.run(['cc', '-fsyntax-only',
                        '-x', 'c', '-', '-I', sysconfig.get_path('include'),
                        '-I', str(site / 'triton/backends/nvidia/include')],
                       input=result, text=True, capture_output=True, check=True)
        fi = load_module(GROUP / 'flashinfer/patch_flashinfer_xqa.py', ROOT)
        result = fi.transform((site / 'flashinfer/data/csrc/xqa/tensorMap.cpp').read_text())
        self.assertEqual(result.count('im_tma_fix_bit85('), 2)
        for module in (fi, triton):
            with self.assertRaises(RuntimeError):
                module.transform('unexpected source')
        with self.assertRaises(RuntimeError):
            cutlass.transform('unexpected source', 'value_type')


if __name__ == '__main__':
    unittest.main()
