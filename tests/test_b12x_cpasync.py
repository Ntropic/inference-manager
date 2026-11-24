"""Actual B12x runner checks; GPU numerical regression is explicitly opt-in."""
import os
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

from inference_manager.monkey_patches import load_module

ROOT = Path(__file__).resolve().parents[1] / ".inference-manager/monkey_patches"


class CpAsyncTests(TestCase):
    def setUp(self):
        self.module = load_module(ROOT / "nvfp4/b12x_cpasync/patch_b12x_cpasync.py", ROOT)

    def test_unknown_source_fails_closed(self):
        def unexpected():
            pass
        with self.assertRaises(RuntimeError):
            self.module._rewrite_factory(unexpected)

    def test_small_row_tma_scope(self):
        selected = self.module._USE_SMALL_ROW_TMA

        def original(a, *args, **kwargs):
            return selected.get()

        mm = self.module._wrap_linear_mm(original)
        for rows, backend, expected in ((1, "b12x", True), (4, "b12x", True),
                                        (5, "b12x", False), (2048, "b12x", False),
                                        (4, "cutlass", False)):
            self.assertEqual(mm(SimpleNamespace(shape=(rows,)), *(None,) * 5,
                                backend=backend), expected)
            self.assertFalse(selected.get())

    def test_actual_runner_scoping_tactics_cache_and_later_compile_hook(self):
        try:
            import torch
            import flashinfer.gemm.gemm_base as gemm
        except ImportError:
            self.skipTest("requires installed FlashInfer 0.7.0.post1 / CuTe DSL 4.8.0")
        from importlib.metadata import version
        if version("flashinfer-python") != "0.7.0.post1":
            self.skipTest("requires FlashInfer 0.7.0.post1")
        original = gemm._b12x_gemm_fp4_runner
        self.addCleanup(setattr, gemm, "_b12x_gemm_fp4_runner", original)
        from flashinfer.gemm import gemm_mm_fp4_cute_dsl as compiler
        from flashinfer.gemm.kernels.dense_blockscaled_gemm_sm120_b12x import DenseGemmKernel
        original_compile = compiler._make_blockscaled_gemm_compile_fn
        self.addCleanup(setattr, compiler, "_make_blockscaled_gemm_compile_fn", original_compile)
        self.addCleanup(setattr, DenseGemmKernel, "_predicate_tiled_copy_rows", DenseGemmKernel._predicate_tiled_copy_rows)
        self.module._install(gemm)
        installed = gemm._b12x_gemm_fp4_runner
        self.module._install(gemm)
        self.assertIs(installed, gemm._b12x_gemm_fp4_runner)
        factory = gemm._b12x_gemm_fp4_runner
        runner = factory(12, 0, False, torch.bfloat16, True)
        self.assertEqual(type(runner).__name__, "B12xCpAsyncFp4GemmRunner")
        self.assertEqual(type(factory(12, 0, False, torch.bfloat16, False)).__name__,
                         "B12xFp4GemmRunner")
        self.assertEqual(type(factory(12, 1, False, torch.bfloat16, True)).__name__,
                         "B12xFp4GemmRunner")
        self.assertIs(type(runner).forward.__globals__, gemm.__dict__)
        out = torch.empty((4, 64), dtype=torch.bfloat16)
        inputs = [torch.zeros((4, 128), dtype=torch.uint8),
                  torch.zeros((64, 128), dtype=torch.uint8).T,
                  torch.zeros((128, 16), dtype=torch.float8_e4m3fn),
                  torch.zeros((128, 16), dtype=torch.float8_e4m3fn).T,
                  torch.ones(1), torch.bfloat16, out, 16, True, None]
        keys = []

        def compile_kernel(cache, key, make_kernel, **kwargs):
            self.assertIs(cache, gemm._B12X_MM_FP4_KERNEL_CACHE)
            self.assertEqual(key[5], "sm120_cpasync_v4")
            kernel = make_kernel()
            self.assertEqual(kernel.load_path, "cpasync")
            self.assertFalse(kernel.use_m1_non_tma_c)
            keys.append(key)
            return lambda *args: out.fill_(1), None

        # Installed after the rewritten factory, just like the diagnostic hook.
        with patch.object(gemm, "get_device_sm_count", return_value=128), \
             patch.object(gemm, "_prepare_alpha_for_launch", side_effect=lambda alpha, device: alpha), \
             patch.object(gemm, "_compile_block_scaled_gemm", side_effect=compile_kernel):
            candidates = runner.get_valid_tactics(inputs, None)
            self.assertTrue(candidates)
            for tactic in [None, -1, *candidates]:
                self.assertIs(runner.forward(inputs, tactic=tactic), out)
            self.assertEqual(len(keys), len(candidates) + 2)
            self.assertTrue(torch.all(out == 1))
            with self.assertRaisesRegex(ValueError, "unsupported.*cpasync tactic"):
                runner.forward(inputs, tactic=((7, 64), (1, 1), True, False, "sm120", None))
            for a, b in (
                (torch.zeros((4, 80), dtype=torch.uint8), torch.zeros((64, 80), dtype=torch.uint8).T),
                (torch.zeros((4, 256), dtype=torch.uint8)[:, ::2], inputs[1]),
                (torch.zeros(513, dtype=torch.uint8)[1:].view(4, 128), inputs[1]),
            ):
                invalid = [a, b, *inputs[2:]]
                with self.assertRaisesRegex(ValueError, "compact uint8 operands"):
                    runner.forward(invalid, tactic=((64, 64), (1, 1), False, False, "sm120", None))

            # Compose the real diagnostics with the real rewritten runner. Only
            # the outer layer, device sync and compiled GPU operation are fake.
            checks = load_module(ROOT / "diagnostics/b12x_checks/patch_b12x_checks.py", ROOT)
            events = []

            class Linear:
                def apply_weights(self, layer, x, bias=None):
                    raise AssertionError("outer layer is not part of this CPU test")

            linear = SimpleNamespace(
                FlashInferB12xNvFp4LinearKernel=Linear,
                scaled_fp4_quant=lambda *args, **kwargs: None,
                flashinfer_scaled_fp4_mm=lambda *args, **kwargs: None,
                torch=SimpleNamespace(cuda=SimpleNamespace(
                    synchronize=lambda device: events.append(checks._ACTIVE.get()["stage"]))))
            checks._install(linear, gemm)
            state = {"tensors": {}, "launches": 0}
            token = checks._ACTIVE.set(state)
            try:
                checked_runner = gemm._b12x_gemm_fp4_runner(12, 0, False, torch.bfloat16, True)
                self.assertIs(checked_runner.forward(inputs, tactic=None), out)
                self.assertEqual(state["launches"], 1)
                self.assertEqual(state["dimensions"], {"m": 4, "n": 64, "k": 256})
                self.assertEqual(state["tactic"][5], "sm120_cpasync_v4")
                self.assertEqual(state["stage"], "kernel_output_values")
                self.assertEqual(events, ["kernel_entry_sync", "kernel_sync"])
                self.assertIn("a_scale", state["tensors"])
                before = len(keys)
                inputs[4].fill_(float("nan"))
                with self.assertRaisesRegex(checks.CheckFailure, "invalid values in alpha"):
                    checked_runner.forward(inputs, tactic=None)
                self.assertEqual(len(keys), before)  # Rejected before compilation/launch.
            finally:
                checks._ACTIVE.reset(token)
        self.assertFalse(torch.cuda.is_initialized())

    def test_compile_adapter_declares_only_cpasync_packed_k_divisibility(self):
        try:
            import cutlass
            import cutlass.cute as cute
            import flashinfer.gemm.gemm_base as gemm
            from flashinfer.gemm import gemm_mm_fp4_cute_dsl as compiler
            from flashinfer.gemm.kernels.dense_blockscaled_gemm_sm120_b12x import (
                Sm120B12xBlockScaledDenseGemmKernel as Kernel,
            )
        except ImportError:
            self.skipTest("requires installed FlashInfer / CuTe DSL")
        with patch.object(gemm, "_b12x_gemm_fp4_runner", gemm._b12x_gemm_fp4_runner), \
             patch.object(Kernel, "_predicate_tiled_copy_rows", Kernel._predicate_tiled_copy_rows), \
             patch.object(compiler, "_make_blockscaled_gemm_compile_fn", compiler._make_blockscaled_gemm_compile_fn):
            self.module._install(gemm)
            with patch.object(cute, "compile", side_effect=lambda *args, **kwargs: args) as compile:
                for load_path, expected in (("cpasync", 16), ("tma", 1)):
                    kernel = Kernel(16, (64, 64), (1, 1), load_path=load_path)
                    fn = compiler._make_blockscaled_gemm_compile_fn(
                        kernel, cutlass.Uint8, cutlass.Float8E4M3FN, cutlass.BFloat16,
                        32, False, 1, 1, 4, 1, 128)
                    args = fn()
                    self.assertEqual(args[1].shape[1].divisibility, expected)
                    self.assertEqual(args[2].shape[1].divisibility, expected)
                self.assertEqual(compile.call_count, 2)

    def test_row_predicate_checks_every_copy_row(self):
        import inspect
        try:
            import cutlass
            import cutlass.cute as cute
            from flashinfer.gemm.kernels.dense_blockscaled_gemm_sm120_b12x import DenseGemmKernel
        except ImportError:
            self.skipTest("requires installed FlashInfer / CuTe DSL")

        original = DenseGemmKernel._predicate_tiled_copy_rows
        fixed = self.module._rewrite_row_predicate(original)
        self.assertIn("for rest_m", inspect.getsource(inspect.unwrap(fixed)))

        class Mask:
            def __init__(self, shape, stride=None):
                self.shape = shape
                self.stride = stride or (1, shape[0], shape[0] * shape[1])
                self.values = {}

            def __setitem__(self, index, value):
                self.values[sum(i * s for i, s in zip(index, self.stride))] = value

            def __getitem__(self, index):
                return self.values[sum(i * s for i, s in zip(index, self.stride))]

        class Coordinates:
            def __init__(self, row_base):
                self.row_base = row_base

            def __getitem__(self, index):
                return self.row_base + index[1] * 8, 0

        with patch.object(cute, "size", side_effect=lambda tensor, mode: {(0, 1): 1, (1,): 8, (2,): 1}[tuple(mode)]), \
             patch.object(cute, "make_layout", side_effect=Mask), \
             patch.object(cute, "make_rmem_tensor", side_effect=lambda layout, dtype: layout), \
             patch.object(cutlass, "range_constexpr", side_effect=range):
            # Original mask wrongly broadcasts row0 validity to row32.
            broken = inspect.unwrap(original)(None, Coordinates(0), 4)
            self.assertTrue(broken[0, 4, 0])
            for row_base, row_limit in ((0, 4), (7, 24), (64, 96), (128, 129)):
                mask = inspect.unwrap(fixed)(None, Coordinates(row_base), row_limit)
                self.assertEqual([mask[0, row, 0] for row in range(8)],
                                 [row_base + row * 8 < row_limit for row in range(8)])

    def test_gpu_exact_tail_output(self):
        if os.environ.get("INFERENCE_MANAGER_TEST_B12X_GPU") != "1":
            self.skipTest("set INFERENCE_MANAGER_TEST_B12X_GPU=1 on SM120")
        import torch
        import flashinfer.gemm.gemm_base as gemm
        from flashinfer.gemm import gemm_mm_fp4_cute_dsl as compiler
        from flashinfer.gemm.kernels.dense_blockscaled_gemm_sm120_b12x import DenseGemmKernel

        self.assertEqual(torch.cuda.get_device_capability(), (12, 0))
        with patch.object(gemm, "_b12x_gemm_fp4_runner", gemm._b12x_gemm_fp4_runner), \
             patch.object(gemm, "_B12X_MM_FP4_KERNEL_CACHE", {}), \
             patch.object(DenseGemmKernel, "_predicate_tiled_copy_rows", DenseGemmKernel._predicate_tiled_copy_rows), \
             patch.object(compiler, "_make_blockscaled_gemm_compile_fn", compiler._make_blockscaled_gemm_compile_fn):
            self.module._install(gemm)
            runner = gemm._b12x_gemm_fp4_runner(12, 0, True, torch.bfloat16, True)
            for m, n, k in ((4, 5120, 17408), (24, 16384, 5120), (1, 5120, 17408),
                            (33, 96, 5120), (129, 96, 5120)):
                a = torch.full((m, k // 2), 0x22, dtype=torch.uint8, device="cuda")
                b = torch.full((n, k // 2), 0x22, dtype=torch.uint8, device="cuda")
                a_sf = torch.ones(((m + 127) // 128 * 128, k // 16), device="cuda").to(torch.float8_e4m3fn)
                b_sf = torch.ones(((n + 127) // 128 * 128, k // 16), device="cuda").to(torch.float8_e4m3fn)
                alpha = torch.ones((), device="cuda")
                out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
                inputs = [a, b.T, a_sf, b_sf.T, alpha, torch.bfloat16, out, 16, True, None]
                runner.forward(inputs)
                torch.cuda.synchronize()
                torch.testing.assert_close(out, torch.full_like(out, k), rtol=0, atol=0)
                # Distinct rows/columns catch incorrect transposition/store coordinates.
                a[::2].fill_(0x11)
                b[::2].fill_(0x44)
                out.fill_(float("nan"))
                runner.forward(inputs)
                torch.cuda.synchronize()
                expected = torch.full_like(out, k)
                expected[::2] *= 0.5
                expected[:, ::2] *= 2
                torch.testing.assert_close(out, expected, rtol=0, atol=0)
                del inputs, a, b, a_sf, b_sf, alpha, out, expected
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
