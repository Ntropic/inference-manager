import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch


class PdlOffTests(unittest.TestCase):
    def setUp(self):
        source = Path(__file__).resolve().parents[1] / '.inference-manager/monkey_patches/nvfp4/flashinfer_pdl_off/patch_flashinfer_pdl_off.py'
        spec = importlib.util.spec_from_file_location('pdl_test', source)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)

    def test_positional_keyword_defaults_and_idempotence(self):
        module = self.module
        def runner(a, enable_pdl=True, *, option=7):
            return a, enable_pdl, option
        wrapped = module.without_pdl(runner)
        self.assertEqual(wrapped(3), (3, False, 7))
        self.assertEqual(wrapped(3, True, option=8), (3, False, 8))
        self.assertEqual(wrapped(a=3, enable_pdl=True), (3, False, 7))
        self.assertIs(module.without_pdl(wrapped), wrapped)
        def attention(self, q, *args, enable_pdl=None, **kwargs):
            return q, args, enable_pdl, kwargs
        self.assertEqual(module.without_pdl(attention)(None, 4, 5, extra=6),
                         (4, (5,), False, {'extra': 6}))
        with self.assertRaises(RuntimeError):
            module.without_pdl(lambda x: x)

    def test_apply_modes(self):
        for mode in (None, 'all', 'attention', 'b12x', 'invalid'):
            with self.subTest(mode=mode):
                def attention(self, q, enable_pdl=None):
                    return q, enable_pdl

                def runner(a, enable_pdl=True):
                    return a, enable_pdl

                prefill = SimpleNamespace(
                    BatchPrefillWithPagedKVCacheWrapper=type('Paged', (), {'run': attention}),
                    BatchPrefillWithRaggedKVCacheWrapper=type('Ragged', (), {'run': attention}),
                )
                decode = SimpleNamespace(
                    BatchDecodeWithPagedKVCacheWrapper=type('Decode', (), {'run': attention}),
                )
                gemm_base = SimpleNamespace(_b12x_gemm_fp4_runner=runner)
                gemm = SimpleNamespace(gemm_base=gemm_base)
                modules = {
                    'flashinfer': SimpleNamespace(prefill=prefill, decode=decode, gemm=gemm),
                    'flashinfer.prefill': prefill,
                    'flashinfer.decode': decode,
                    'flashinfer.gemm': gemm,
                    'flashinfer.gemm.gemm_base': gemm_base,
                }
                targets = [
                    (prefill.BatchPrefillWithPagedKVCacheWrapper, 'run', 'attention'),
                    (prefill.BatchPrefillWithRaggedKVCacheWrapper, 'run', 'attention'),
                    (decode.BatchDecodeWithPagedKVCacheWrapper, 'run', 'attention'),
                    (gemm_base, '_b12x_gemm_fp4_runner', 'b12x'),
                ]
                originals = [getattr(owner, name) for owner, name, _ in targets]
                with patch.dict('sys.modules', modules), patch.dict(os.environ):
                    os.environ.pop('INFERENCE_MANAGER_PDL_OFF', None)
                    if mode is not None:
                        os.environ['INFERENCE_MANAGER_PDL_OFF'] = mode
                    if mode == 'invalid':
                        with self.assertRaises(RuntimeError):
                            self.module.apply()
                    else:
                        self.module.apply()
                        wrapped = [getattr(owner, name) for owner, name, _ in targets]
                        self.module.apply()
                        for (owner, name, _), first in zip(targets, wrapped):
                            self.assertIs(getattr(owner, name), first)

                for (owner, name, group), original in zip(targets, originals):
                    actual = getattr(owner, name)
                    selected = mode in (None, 'all', group)
                    if selected:
                        self.assertIsNot(actual, original)
                    else:
                        self.assertIs(actual, original)
                    args = (None, 3) if group == 'attention' else (3,)
                    self.assertEqual(actual(*args, enable_pdl=True), (3, not selected))
