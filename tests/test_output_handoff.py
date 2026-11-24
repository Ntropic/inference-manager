import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch


class OutputHandoffTests(unittest.TestCase):
    def test_overlay_and_fail_closed(self):
        if not os.environ.get('FLASHINFER_TEST_DATA'):
            self.skipTest('set FLASHINFER_TEST_DATA to test installed sources')
        data = Path(os.environ['FLASHINFER_TEST_DATA'])
        source = Path(__file__).resolve().parents[1] / '.inference-manager/monkey_patches/nvfp4/flashinfer_output_handoff/patch_flashinfer_output_handoff.py'
        spec = importlib.util.spec_from_file_location('handoff', source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        original = (data / 'include/flashinfer/mma.cuh').read_bytes()
        with tempfile.TemporaryDirectory() as directory:
            env = SimpleNamespace(FLASHINFER_INCLUDE_DIR=data / 'include',
                                  FLASHINFER_CSRC_DIR=data / 'csrc',
                                  FLASHINFER_JIT_DIR=Path(directory) / 'cached_ops',
                                  FLASHINFER_AOT_PROVIDERS=('old',))
            core = SimpleNamespace()
            with patch.dict('sys.modules', {'flashinfer.jit': SimpleNamespace(core=core, env=env)}):
                module.apply()
                first = env.FLASHINFER_JIT_DIR
                module.apply()
                self.assertEqual(first, env.FLASHINFER_JIT_DIR)
            mma = (env.FLASHINFER_INCLUDE_DIR / 'flashinfer/mma.cuh').read_text()
            self.assertIn('"r"(R[3]) : "memory");', mma)
            prefill = (env.FLASHINFER_INCLUDE_DIR / 'flashinfer/attention/prefill.cuh').read_text()
            self.assertEqual(prefill.count('__syncwarp();  // Publish matrix stores'), 1)
            self.assertEqual(env.FLASHINFER_AOT_PROVIDERS, ())
            self.assertTrue((env.FLASHINFER_CSRC_DIR / 'batch_prefill_paged.cuh').exists())
            with self.assertRaises(RuntimeError):
                module.edited_headers(env.FLASHINFER_INCLUDE_DIR)
        self.assertEqual(original, (data / 'include/flashinfer/mma.cuh').read_bytes())
