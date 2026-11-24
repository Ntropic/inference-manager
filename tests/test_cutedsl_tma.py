"""CPU-only CuTe descriptor checks; never initialize CUDA or launch kernels."""
import ctypes
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from inference_manager.monkey_patches import load_module

ROOT = Path(__file__).resolve().parents[1] / '.inference-manager/monkey_patches'
DIRECTORY = ROOT / 'tma_descriptor_bit85/cutedsl'
MODULE = load_module(DIRECTORY / 'patch_cutedsl.py', ROOT)


class CuTeTmaTests(unittest.TestCase):
    def test_inline_operation_inventory_is_bounded_and_non_mutating(self):
        source = 'atom_make_non_exec_tiled_tma_load nvgpu.tma.create.descriptor'
        self.assertEqual(MODULE._inline_tma_ops(source), 2)
        self.assertEqual(MODULE._inline_tma_ops(''), 0)

    def test_disabled_has_no_side_effects(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(
                MODULE, 'blackwell', side_effect=AssertionError('must not probe GPU')):
            MODULE.apply()

    def test_apply_updates_import_created_singletons_and_rejects_live_cache(self):
        if importlib.util.find_spec('cutlass') is None:
            self.skipTest('run with the managed CUDA13/CuTe runtime')
        source = f'''
import os
import tempfile
from pathlib import Path
from inference_manager.monkey_patches import load_module
from cutlass.base_dsl.dsl import DSLSingletonMeta
from cutlass.base_dsl.env_manager import get_prefix_dsl_libs, get_str_env_var
from cutlass.base_dsl import cache_helpers
from cutlass._mlir import ir
root = Path({str(ROOT)!r})
module = load_module(root / 'tma_descriptor_bit85/cutedsl/patch_cutedsl.py', root)
module.blackwell = lambda: True
instances = list(DSLSingletonMeta._instances.values())
assert instances and all(len(dsl.jit_cache) == 0 for dsl in instances)
# Prime the real cached accessors, as cutlass imports do at worker startup.
for dsl in instances:
    assert 'libim_cutedsl_bit85.so' not in get_prefix_dsl_libs(dsl.name)
    get_str_env_var(dsl.name + '_CACHE_DIR', None)
os.environ['INFERENCE_MANAGER_B12X_TMA_BIT85'] = '1'
instances[0].jit_cache.set('sentinel', object())
try:
    module.apply()
except RuntimeError as error:
    assert 'before any DSL JIT compilation' in str(error)
else:
    raise AssertionError('accepted a nonempty JIT cache')
instances[0].jit_cache.delete('sentinel')
with tempfile.TemporaryDirectory() as directory:
    os.environ['XDG_CACHE_HOME'] = directory
    module.apply()
    module.apply()
    for dsl in instances:
        assert dsl.envar.shared_libs.endswith('libim_cutedsl_bit85.so')
        assert dsl.envar.cache_dir.startswith(directory)
        assert len(dsl.jit_cache) == 0
        assert get_prefix_dsl_libs(dsl.name) == dsl.envar.shared_libs
        assert get_str_env_var(dsl.name + '_CACHE_DIR', None) == dsl.envar.cache_dir
        assert cache_helpers.get_default_generated_ir_path(dsl.name) == dsl.envar.cache_dir
        with ir.Context():
            saved = cache_helpers.save_ir(dsl.name, ir.Module.parse('module {{}}'),
                                          'guard_cache_probe', as_bytecode=True)
            assert saved.parent == Path(dsl.envar.cache_dir)
        assert cache_helpers.load_cache_from_path(dsl.name, 'guard_cache_probe') is not None
'''
        subprocess.run([sys.executable, '-c', source], check=True, capture_output=True,
                       text=True)

    def test_real_mlir_symbol_abi(self):
        if importlib.util.find_spec('cutlass') is None:
            self.skipTest('run with the managed CUDA13/CuTe runtime for MLIR checks')
        from cutlass._mlir import ir
        declaration = ('llvm.func @_cuTensorMapEncodeTiled(!llvm.ptr, i32, i32, '
                       '!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, '
                       'i32, i32, i32, i32) -> i32')
        with ir.Context():
            module = ir.Module.parse('module { ' + declaration + ' }')
            self.assertTrue(MODULE.redirect(module))
            self.assertIn('@im_cutedsl_encode_tiled_bit85', str(module))
            self.assertFalse(MODULE.redirect(module))
            wrong = ir.Module.parse('module { llvm.func @_cuTensorMapEncodeTiled() }')
            with self.assertRaisesRegex(RuntimeError, 'ABI'):
                MODULE.redirect(wrong)

    def test_native_forwarding_and_exact_bit(self):
        site = os.environ.get('TMA_TEST_SITE_PACKAGES')
        if not site:
            self.skipTest('set TMA_TEST_SITE_PACKAGES to the managed runtime')
        source = r'''
        #include "encode.c"
        #include <assert.h>
        #include <string.h>
        static int calls, fail;
        CUresult _cuTensorMapEncodeTiled(
            CUtensorMap *map, CUtensorMapDataType dtype, cuuint32_t rank,
            void *address, const cuuint64_t *dims, const cuuint64_t *strides,
            const cuuint32_t *box, const cuuint32_t *steps,
            CUtensorMapInterleave interleave, CUtensorMapSwizzle swizzle,
            CUtensorMapL2promotion l2, CUtensorMapFloatOOBfill oob) {
          ++calls;
          /* Every ABI argument, including the six stack arguments, survives. */
          assert(address == (void *)0x1000 && dims[0] == 128);
          assert(box[0] == 16 && steps[0] == 1);
          assert(interleave == CU_TENSOR_MAP_INTERLEAVE_NONE);
          assert(swizzle == CU_TENSOR_MAP_SWIZZLE_128B);
          assert(l2 == CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
          assert(oob == CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
          if (fail) return CUDA_ERROR_ILLEGAL_ADDRESS;
          memset(map, 255, sizeof(*map));
          return CUDA_SUCCESS;
        }
        int main(void) {
          CUtensorMap map;
          cuuint64_t dims[3] = {128, 128, 1}, strides[2] = {64, 8192};
          cuuint32_t box[3] = {16, 16, 1}, steps[3] = {1, 1, 1};
          #define ENCODE(type) im_cutedsl_encode_tiled_bit85(&map, type, 3, \
             (void *)0x1000, dims, strides, box, steps, \
             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, \
             CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
          assert(ENCODE(CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B) == CUDA_SUCCESS);
          assert(calls == 1);
          for (unsigned i = 0; i < sizeof(map)/8; ++i)
            assert(((uint64_t *)&map)[i] == (i == 1 ?
                   UINT64_MAX & ~(UINT64_C(1) << 21) : UINT64_MAX));
          /* 128 KiB contiguous BF16 remains unchanged. */
          dims[1] = 512; strides[0] = 256; strides[1] = 131072;
          assert(ENCODE(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16) == CUDA_SUCCESS);
          assert(((uint64_t *)&map)[1] == UINT64_MAX);
          /* A large bounding span with a hole is not a proven dense prefix. */
          strides[0] = 512;
          assert(ENCODE(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16) == CUDA_SUCCESS);
          assert(((uint64_t *)&map)[1] == (UINT64_MAX & ~(UINT64_C(1) << 21)));
          fail = 1;
          memset(&map, 255, sizeof(map));
          assert(ENCODE(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16) == CUDA_ERROR_ILLEGAL_ADDRESS);
          assert(((uint64_t *)&map)[1] == UINT64_MAX);
          assert(ENCODE((CUtensorMapDataType)99) == CUDA_ERROR_INVALID_VALUE);
          assert(calls == 4);
          return 0;
        }
        '''
        headers = Path(site) / 'nvidia/cu13/include'
        with tempfile.TemporaryDirectory() as temporary:
            executable = str(Path(temporary) / 'check')
            subprocess.run(['cc', '-std=c11', '-Wall', '-Werror', '-x', 'c', '-',
                            '-I', str(DIRECTORY), '-I', str(DIRECTORY.parent),
                            '-I', str(headers), '-o', executable],
                           input=source, text=True, capture_output=True, check=True)
            result = subprocess.run([executable], text=True, capture_output=True, check=True)
            self.assertEqual(result.stderr.count('hook executed'), 1)
            self.assertEqual(result.stderr.count('cleared bit85'), 1)

    def test_link_to_installed_runtime_no_cuda_calls(self):
        site = os.environ.get('TMA_TEST_SITE_PACKAGES')
        if not site:
            self.skipTest('set TMA_TEST_SITE_PACKAGES to the managed runtime')
        site = Path(site)
        runtime = site / 'nvidia_cutlass_dsl/cu13/lib/libcute_dsl_runtime.so'
        with tempfile.TemporaryDirectory() as temporary:
            library = MODULE.build_helper(runtime, site / 'nvidia/cu13/include',
                                          Path(temporary))
            loaded = ctypes.CDLL(str(library))
            self.assertTrue(loaded.im_cutedsl_encode_tiled_bit85)

    def test_both_jit_engines_resolve_redirected_call_without_cuda(self):
        site = os.environ.get('TMA_TEST_SITE_PACKAGES')
        if not site or importlib.util.find_spec('cutlass') is None:
            self.skipTest('run with the managed CUDA13/CuTe runtime')
        from cutlass._mlir import ir, execution_engine
        from cutlass._mlir._mlir_libs._cutlass_ir import _aot_support
        from cutlass._mlir._mlir_libs._cutlass_ir._execution_engine import BinaryExecutionEngine
        source = '''module {
          llvm.func @_cuTensorMapEncodeTiled(!llvm.ptr, i32, i32, !llvm.ptr,
            !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i32, i32, i32, i32) -> i32
          llvm.func @check() -> i32 {
            %p = llvm.mlir.zero : !llvm.ptr
            %i = llvm.mlir.constant(99 : i32) : i32
            %r = llvm.call @_cuTensorMapEncodeTiled(%p, %i, %i, %p, %p, %p,
              %p, %p, %i, %i, %i, %i) : (!llvm.ptr, i32, i32, !llvm.ptr,
              !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i32, i32, i32, i32) -> i32
            llvm.return %r : i32
          }
        }'''
        site = Path(site)
        runtime = site / 'nvidia_cutlass_dsl/cu13/lib/libcute_dsl_runtime.so'
        with tempfile.TemporaryDirectory() as temporary, ir.Context():
            library = MODULE.build_helper(runtime, site / 'nvidia/cu13/include',
                                          Path(temporary))
            module = ir.Module.parse(source)
            self.assertTrue(MODULE.redirect(module))
            self.assertNotIn('@_cuTensorMapEncodeTiled', str(module))
            libs = [str(runtime), str(library)]
            engine = execution_engine.ExecutionEngine(module, shared_libs=libs)
            # MLIR's legacy engine returns its packed void** ABI, not native C.
            result = ctypes.c_int()
            packed = (ctypes.c_void_p * 1)(ctypes.addressof(result))
            ctypes.CFUNCTYPE(None, ctypes.c_void_p)(engine.raw_lookup('check'))(packed)
            self.assertEqual(result.value, 1)
            obj = _aot_support.export_module_to_bytes(module, format='o',
                                                     opt_level=3, enable_pic=True)
            binary = BinaryExecutionEngine(obj, libs, True)
            self.assertEqual(ctypes.CFUNCTYPE(ctypes.c_int)(binary.lookup('check'))(), 1)


if __name__ == '__main__':
    unittest.main()
