"""CPU source/overlay checks against an explicitly supplied FlashInfer install."""
import os
import re
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from inference_manager.monkey_patches import load_module

ROOT = Path(__file__).resolve().parents[1] / '.inference-manager/monkey_patches'


class Pr5176Tests(unittest.TestCase):
    def test_installed_sources_and_overlay(self):
        data = os.environ.get('FLASHINFER_TEST_DATA')
        if not data:
            self.skipTest('set FLASHINFER_TEST_DATA to flashinfer/data')
        data = Path(data)
        module = load_module(ROOT / 'nvfp4/flashinfer_pr_5176/patch_flashinfer_pr_5176.py', ROOT)
        with tempfile.TemporaryDirectory() as directory:
            env = SimpleNamespace(FLASHINFER_CSRC_DIR=data / 'csrc',
                                  FLASHINFER_INCLUDE_DIR=data / 'include',
                                  FLASHINFER_JIT_DIR=Path(directory) / 'cached_ops')
            class Spec:
                def write_ninja(self):
                    return self.sources
            core = SimpleNamespace(JitSpecNvcc=Spec)
            with patch.dict('sys.modules', {'flashinfer.jit': SimpleNamespace(core=core, env=env)}):
                module.apply()
                module.apply()
            header = (env.FLASHINFER_INCLUDE_DIR / 'flashinfer/attention/scheduler.cuh').read_text()
            section = header[header.index('"batch_prefill_merge_indptr"'):]
            self.assertLess(section.index('if (enable_cuda_graph)'), section.index('block_valid_mask_offset'))
            for name, count in [('batch_prefill.cu', 1), ('batch_prefill_paged.cuh', 1),
                                ('pod.cu', 1), ('batch_pod.cu', 2)]:
                result = (env.FLASHINFER_CSRC_DIR / name).read_text()
                self.assertEqual(result.count('params.block_valid_mask =\n'), count)
                # Assignment now follows the outer graph condition, not split_kv.
                self.assertEqual(len(re.findall(
                    r'params.max_total_num_rows = [^;]+;\s*if \([^\n]+enable_cuda_graph\) \{\s*params.block_valid_mask', result)), count)
            self.assertFalse(env.FLASHINFER_AOT_DIR.exists())
            self.assertTrue((env.FLASHINFER_CSRC_DIR / 'batch_prefill_paged.cu').is_file())
            self.assertTrue((env.FLASHINFER_CSRC_DIR / 'batch_prefill_customize_config.jinja').is_file())
        with self.assertRaises(RuntimeError):
            module.consumer('unexpected source', 2)


if __name__ == '__main__':
    unittest.main()
