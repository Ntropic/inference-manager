"""CPU-only coverage inventory and bounded counter checks."""
import importlib.util
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('audit_tma', ROOT / 'tools/audit_tma_coverage.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class CoverageTests(unittest.TestCase):
    def test_inventory_does_not_claim_live_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            site = Path(directory)
            path = site / 'triton/backends/nvidia/driver.c'
            path.parent.mkdir(parents=True)
            path.write_text('cuTensorMapEncodeTiled(); WRAPPER(cuTensorMapEncodeIm2col)();')
            (path.parent / 'cuda.h').write_text('cuTensorMapEncodeTiled();')
            (path.parent / 'opaque.so').write_bytes(b'not-loaded')
            result = audit.inventory(site)
            self.assertEqual(len(result['sources']), 1)
            record = result['sources'][0]
            self.assertEqual(record['runtime_coverage'], 'unknown')
            self.assertEqual(record['matches'], {'host_encode': 2})
            self.assertEqual(record['adapter'], 'triton (tiled + im2col)')
            self.assertEqual(len(result['opaque_binaries']), 1)
            self.assertIn('vllm', result['missing_roots'])
            old = record['sha256']
            path.write_text('cuTensorMapEncodeTiled();')
            self.assertNotEqual(old, audit.inventory(site)['sources'][0]['sha256'])

    def test_optional_counters_are_bounded_and_do_not_change_guard(self):
        source = r'''
        #include "tma_bit85.h"
        #include <assert.h>
        int main(void) {
          uint64_t dims[1] = {16}, descriptor[16] = {0};
          for (int i = 0; i < 1048580; ++i) {
            descriptor[1] = (UINT64_C(1) << 21) | 7;
            im_tma_fix_bit85(descriptor, 1, dims, 0, 8);
            assert(descriptor[1] == 7);
          }
          return 0;
        }
        '''
        with tempfile.TemporaryDirectory() as directory:
            for compiler, language in [('cc', 'c'), ('c++', 'c++')]:
                binary = str(Path(directory) / 'check')
                subprocess.run([compiler, '-O2', '-Wall', '-Werror', '-x', language, '-',
                                '-I', str(ROOT / '.inference-manager/monkey_patches/tma_descriptor_bit85'),
                                '-o', binary], input=source, text=True, check=True, capture_output=True)
                for enabled in ('0', '1'):
                    result = subprocess.run([binary], env={**os.environ,
                        'INFERENCE_MANAGER_TMA_COVERAGE': enabled},
                        text=True, check=True, capture_output=True)
                    lines = result.stderr.splitlines()
                    self.assertEqual(len(lines), 21 if enabled == '1' else 0)
                    if lines:
                        self.assertIn('calls=1048576 corrected=1048576', lines[-1])
