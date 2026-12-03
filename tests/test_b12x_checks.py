"""CPU-only contract checks and fake-launch integration; no CUDA initialization."""
import importlib.util
import io
import json
import os
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch as mock_patch

import pytest

torch = pytest.importorskip("torch")


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / '.inference-manager/monkey_patches/diagnostics/b12x_checks/patch_b12x_checks.py'


def load_patch():
    spec = importlib.util.spec_from_file_location('b12x_checks_test_target', SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def gemm_inputs(rows=1):
    return [torch.ones((rows, 32), dtype=torch.uint8),
            torch.ones((32, 32), dtype=torch.uint8).T,
            torch.zeros((128, 4), dtype=torch.float8_e4m3fn),
            torch.zeros((128, 4), dtype=torch.float8_e4m3fn).T,
            torch.ones(1, dtype=torch.float32), torch.bfloat16,
            torch.full((rows, 32), float('nan'), dtype=torch.bfloat16),
            16, True, None]


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.patch = load_patch()
        guard = mock_patch.object(torch, 'save', side_effect=AssertionError('must not save tensors'))
        guard.start()
        self.addCleanup(guard.stop)

    def test_tensor_metadata_rejects_wrong_shape_dtype_layout_alignment_and_storage(self):
        tensor = torch.zeros((4, 32), dtype=torch.uint8)
        self.patch.check_tensor('a', tensor, device=tensor.device,
                                dtypes=(torch.uint8,), shape=(4, 32),
                                compact=True, alignment=32, required_bytes=128)
        cases = [(tensor, {'shape': (4, 64)}),
                 (tensor, {'dtypes': (torch.float32,)}),
                 (tensor.T, {'compact': True}),
                 (tensor.flatten()[1:], {'alignment': 16}),
                 (tensor.flatten()[64:], {'required_bytes': 65})]
        for candidate, kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(self.patch.CheckFailure):
                self.patch.check_tensor('bad', candidate, **kwargs)

    def test_finite_and_scale_rules_allow_zero_but_reject_nonfinite_and_negative(self):
        self.patch.check_values('scale', torch.tensor([0.0, 1.0]), nonnegative=True)
        self.patch.check_values('activation', torch.tensor([-100000.0, 100000.0]))
        for values, kwargs in (([float('nan')], {}), ([float('inf')], {}),
                               ([-1.0], {'nonnegative': True}),
                               ([0.0], {'positive': True})):
            with self.subTest(values=values), self.assertRaises(self.patch.CheckFailure):
                self.patch.check_values('bad', torch.tensor(values), **kwargs)

    def test_gemm_contract_allows_ragged_m_zero_scales_and_unwritten_output(self):
        for rows in (1, 4):
            self.patch.validate_gemm(gemm_inputs(rows))
        for operand, bad_value in ((2, -1.0), (3, float('nan')), (4, float('inf'))):
            inputs = gemm_inputs()
            inputs[operand].fill_(bad_value)
            with self.subTest(operand=operand), self.assertRaises(self.patch.CheckFailure):
                self.patch.validate_gemm(inputs)
        inputs = gemm_inputs()
        inputs[2] = torch.zeros((127, 4), dtype=torch.float8_e4m3fn)
        with self.assertRaises(self.patch.CheckFailure):
            self.patch.validate_gemm(inputs)
        for operand, replacement in (
            (0, torch.ones((1, 64), dtype=torch.uint8)[:, ::2]),
            (1, torch.ones((32, 32), dtype=torch.uint8)),
            (4, torch.ones(1, dtype=torch.float16)),
            (4, torch.ones(2, dtype=torch.float32)),
        ):
            inputs = gemm_inputs()
            inputs[operand] = replacement
            with self.subTest(operand=operand), self.assertRaises(self.patch.CheckFailure):
                self.patch.validate_gemm(inputs)

    def test_bad_scalar_and_chunk_offsets_have_bounded_correct_examples(self):
        with self.assertRaises(self.patch.CheckFailure) as scalar:
            self.patch.check_values('scalar', torch.tensor(float('nan')))
        self.assertEqual(scalar.exception.details['examples'][0]['index'], [])
        values = torch.zeros(262160)
        values[262144:] = float('inf')
        with self.assertRaises(self.patch.CheckFailure) as chunk:
            self.patch.check_values('chunk', values)
        examples = chunk.exception.details['examples']
        self.assertEqual(len(examples), 8)
        self.assertEqual(examples[0]['index'], [262144])
        self.assertEqual(int(examples[0]['address'], 16), values.data_ptr() + 262144 * 4)

    def test_scale_value_checks_ignore_only_unused_swizzled_padding(self):
        for rows, cols in ((1, 2), (33, 6), (129, 8), (129, 2050)):
            padded_rows, padded_cols = (rows + 127) // 128 * 128, (cols + 3) // 4 * 4
            data = torch.full((padded_rows, padded_cols), float('nan'))
            data[:rows, :cols] = 1.0

            def swizzle():
                return (data.reshape(padded_rows // 128, 4, 32, padded_cols // 4, 4)
                        .permute(0, 3, 2, 1, 4).contiguous().flatten()
                        .to(torch.float8_e4m3fn))

            with self.subTest(rows=rows, cols=cols):
                self.patch.check_values('scale', swizzle(), nonnegative=True,
                                        logical_scale_shape=(rows, cols))
                data[rows - 1, cols - 1] = float('nan')
                with self.assertRaisesRegex(self.patch.CheckFailure, 'invalid values'):
                    self.patch.check_values('scale', swizzle(), nonnegative=True,
                                            logical_scale_shape=(rows, cols))


class HookTests(unittest.TestCase):
    def test_marker_skips_checks_until_second_request(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / 'armed'
            with mock_patch.dict(os.environ, INFERENCE_MANAGER_B12X_CHECKS_MARKER=str(marker)):
                self.setUp()
            self.run_operation()
            self.assertEqual(self.events, [])
            marker.touch()
            self.run_operation()
            self.assertIn('entry_sync', self.events)

    def setUp(self):
        self.patch = load_patch()
        self.calls, self.runners, self.events = [], [], []
        self.failure = None
        self.stdout, self.stderr = io.StringIO(), io.StringIO()
        guard = mock_patch.object(torch, 'save', side_effect=AssertionError('must not save tensors'))
        guard.start()
        self.addCleanup(guard.stop)

        def synchronize(device):
            self.assertEqual(device.type, 'cpu')
            call = self.patch._ACTIVE.get()
            phase = call.get('stage') if call else None
            self.events.append(phase)
            if phase == self.failure:
                raise RuntimeError('simulated sync failure')

        linear = SimpleNamespace(torch=SimpleNamespace(
            cuda=SimpleNamespace(synchronize=synchronize),
            bfloat16=torch.bfloat16, float16=torch.float16, float32=torch.float32))
        gemm = SimpleNamespace(_B12X_MM_FP4_KERNEL_CACHE={},
                               AutoTuner=SimpleNamespace(get=lambda: SimpleNamespace(is_tuning_mode=False)))

        def quant(x, scale, *args, **kwargs):
            self.calls.append(('quant', x, scale, args, kwargs))
            if self.failure == 'quant_exception':
                raise RuntimeError('simulated quant failure')
            packed = x[:, ::2].to(torch.uint8).contiguous()
            sf = torch.ones((128, 4), dtype=torch.float8_e4m3fn)
            if self.failure == 'quant_nan':
                sf.fill_(float('nan'))
            return packed, sf

        def compile_kernel(cache, cache_key, *args, **kwargs):
            def compiled(a, b, out, *rest):
                self.calls.append(('compiled', cache_key))
                if self.failure == 'kernel_exception':
                    raise RuntimeError('simulated kernel failure')
                out.copy_(a.float() @ b.float().T)
                if self.failure == 'output_nan':
                    out.fill_(float('nan'))
                return out
            compiled.kernel_info = {'kernel_dense_blockscaled_gemm_sm120_b12x_test': {}}
            if self.failure == 'wrong_kernel_symbol':
                compiled.kernel_info = {'unrelated_kernel': {}}
            return compiled, 7

        def factory(sm_major, sm_minor, enable_pdl, out_dtype, use_nvfp4):
            class Runner:
                def __hash__(runner):
                    return hash(tuple(runner.__dict__.values()))

                def forward(runner, inputs, tactic=None, do_preparation=False, **kwargs):
                    self.calls.append(('forward', tactic, do_preparation, kwargs))
                    a, b, a_scale, b_scale, alpha, _, out, _, _, _ = inputs
                    resolved = ((64, 128), (1, 1), False, False, 'sm120', None)
                    key = (16, *resolved, enable_pdl, out_dtype)
                    compiled, extra = gemm._compile_block_scaled_gemm(
                        gemm._B12X_MM_FP4_KERNEL_CACHE, key)
                    self.assertEqual(extra, 7)
                    return compiled(a, b.T, out, 1, 1, 1, a_scale.data_ptr(),
                                    b_scale.data_ptr(), alpha)

                def __call__(runner, inputs, **kwargs):
                    return runner.forward(inputs, **kwargs)

            runner = Runner()
            self.runners.append((runner, hash(runner), dict(runner.__dict__)))
            return runner

        def mm(a, b, a_scale, b_scale, alpha, dtype, **kwargs):
            self.calls.append(('mm', a, b, a_scale, b_scale, alpha, dtype, kwargs))
            runner = gemm._b12x_gemm_fp4_runner(12, 0, True, dtype, True)
            out = torch.empty((a.shape[0], b.shape[0]), dtype=dtype)
            return runner(inputs=[a, b.T, a_scale, b_scale.T, alpha, dtype,
                                  out, 16, True, None], tactic=-1)

        class Kernel:
            def apply_weights(kernel, layer, x, bias=None):
                a, a_scale = linear.scaled_fp4_quant(
                    x, layer.input_global_scale_inv,
                    is_sf_swizzled_layout=True, backend='b12x')
                out = linear.flashinfer_scaled_fp4_mm(
                    a, layer.weight, a_scale, layer.weight_scale, layer.alpha,
                    x.dtype, backend='b12x')
                return out if bias is None else out + bias

        linear.FlashInferB12xNvFp4LinearKernel = Kernel
        linear.scaled_fp4_quant = quant
        linear.flashinfer_scaled_fp4_mm = mm
        gemm._b12x_gemm_fp4_runner = factory
        gemm._compile_block_scaled_gemm = compile_kernel
        self.linear, self.gemm = linear, gemm
        self.patch._install(linear, gemm)
        self.kernel = Kernel()
        self.layer = SimpleNamespace(
            prefix='model.layers.5.mlp.down_proj', input_global_scale_inv=torch.ones(1),
            weight=torch.ones((32, 32), dtype=torch.uint8),
            weight_scale=torch.ones((128, 4), dtype=torch.float8_e4m3fn),
            alpha=torch.ones(1))
        self.x = torch.ones((4, 64), dtype=torch.bfloat16)

    def run_operation(self):
        with redirect_stdout(self.stdout), redirect_stderr(self.stderr):
            return self.kernel.apply_weights(self.layer, self.x)

    def test_healthy_path_quiet_preserves_calls_hashes_and_idempotence(self):
        original = self.linear.FlashInferB12xNvFp4LinearKernel.apply_weights
        self.patch._install(self.linear, self.gemm)
        self.assertIs(original, self.linear.FlashInferB12xNvFp4LinearKernel.apply_weights)
        result = self.run_operation()
        torch.testing.assert_close(result, torch.full((4, 32), 32.0, dtype=torch.bfloat16))
        quant = next(call for call in self.calls if call[0] == 'quant')
        self.assertIs(quant[1], self.x)
        self.assertIs(quant[2], self.layer.input_global_scale_inv)
        self.assertEqual(quant[3:], ((), {'is_sf_swizzled_layout': True, 'backend': 'b12x'}))
        self.assertEqual(next(call for call in self.calls if call[0] == 'forward')[1:],
                         (-1, False, {}))
        for runner, previous_hash, previous_dict in self.runners:
            self.assertEqual(hash(runner), previous_hash)
            self.assertEqual(runner.__dict__, previous_dict)
        self.assertEqual(self.stdout.getvalue() + self.stderr.getvalue(), '')
        self.assertIsNone(self.patch._ACTIVE.get())
        self.assertIn('kernel_entry_sync', self.events)

    def test_invalid_raw_quant_scales_alpha_and_output_abort_with_bounded_report(self):
        for failure in ('raw_nan', 'quant_nan', 'alpha_inf', 'output_nan'):
            with self.subTest(failure=failure):
                self.failure = failure
                self.x.fill_(float('nan') if failure == 'raw_nan' else 1)
                self.layer.alpha.fill_(float('inf') if failure == 'alpha_inf' else 1)
                self.calls.clear()
                self.stdout.seek(0)
                self.stdout.truncate()
                self.stderr.seek(0)
                self.stderr.truncate()
                with self.assertRaises(self.patch.CheckFailure):
                    self.run_operation()
                self.assertIsNone(self.patch._ACTIVE.get())
                report = self.stdout.getvalue() + self.stderr.getvalue()
                self.assertIn(self.layer.prefix, report)
                self.assertLess(len(report), 16000)
                record = json.loads(report.split('[b12x-checks] ', 1)[1])
                self.assertLessEqual(len(record['details'].get('examples', [])), 8)
                if failure != 'output_nan':
                    self.assertFalse(any(call[0] == 'compiled' for call in self.calls))

    def test_launch_and_sync_exceptions_report_stage_and_clear_context(self):
        for failure, expected_stage in (('entry_sync', 'entry_sync'),
                                        ('quant_sync', 'quant_sync'),
                                        ('kernel_entry_sync', 'kernel_entry_sync'),
                                        ('kernel_sync', 'kernel_sync'),
                                        ('quant_exception', 'quant_launch'),
                                        ('kernel_exception', 'kernel_launch')):
            with self.subTest(failure=failure):
                self.failure = failure
                self.stdout.seek(0)
                self.stdout.truncate()
                self.stderr.seek(0)
                self.stderr.truncate()
                with self.assertRaisesRegex(RuntimeError, 'simulated'):
                    self.run_operation()
                self.assertIsNone(self.patch._ACTIVE.get())
                report = self.stdout.getvalue() + self.stderr.getvalue()
                record = json.loads(report.split('[b12x-checks] ', 1)[1])
                self.assertEqual(record['stage'], expected_stage)

    def test_unrelated_layer_bypasses_checks(self):
        self.layer.prefix = 'model.layers.5.self_attn.o_proj'
        self.x.fill_(float('nan'))
        self.run_operation()
        self.assertEqual(self.stdout.getvalue() + self.stderr.getvalue(), '')
        self.assertIsNone(self.patch._ACTIVE.get())

    def test_kernel_symbols_are_diagnostic_not_a_sanitizer_requirement(self):
        self.failure = 'wrong_kernel_symbol'
        self.run_operation()
        self.assertTrue(any(call[0] == 'compiled' for call in self.calls))
        self.assertIsNone(self.patch._ACTIVE.get())


if __name__ == '__main__':
    unittest.main()
