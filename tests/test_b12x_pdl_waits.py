# ruff: noqa: F821, F841
# The synthetic kernel mirrors CUDA DSL source for the AST rewrite tests.
"""CPU-only checks for the experimental B12x PDL boundary waits."""
import ast
from collections import Counter
from functools import wraps
import inspect
from itertools import product
import linecache
from pathlib import Path
import textwrap
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock, patch

from inference_manager.monkey_patches import load_module

ROOT = Path(__file__).resolve().parents[1] / ".inference-manager/monkey_patches"


def decorated(function):
    @wraps(function)
    def wrapper(*args, **kwargs):
        return function(*args, **kwargs)
    return wrapper


@decorated
def kernel(self, alpha, tma_store_pipeline):
    # Keep alpha in FP32 for precision
    alpha_value = alpha[0]
    if self.enable_pdl:
        cute.arch.sync_threads()
    griddepcontrol_wait()
    if warp_idx < 4:
        if not self.swap_ab:
            if warp_idx == 0:
                tma_store_pipeline.producer_tail()
    else:
        mainloop_pipeline.producer_tail(mainloop_producer_state)
    if cutlass.const_expr(self.enable_pdl):
        griddepcontrol_launch_dependents()


class B12xPdlWaitsTests(TestCase):
    def setUp(self):
        self.module = load_module(ROOT / "nvfp4/b12x_pdl_waits/patch_b12x_pdl_waits.py", ROOT)
        for mode in ("both", "entry", "output"):
            filename = self.module.__file__ + ":" + mode + ":kernel_v1"
            previous = linecache.cache.get(filename)
            if previous is None:
                self.addCleanup(linecache.cache.pop, filename, None)
            else:
                self.addCleanup(linecache.cache.__setitem__, filename, previous)

    def assert_rewritten_boundaries(self, original, rewritten, mode):
        source = rewritten._inference_manager_patch_source
        unwrapped = inspect.unwrap(rewritten)
        self.assertIsNot(unwrapped, rewritten)
        self.assertEqual(inspect.getsource(unwrapped), source)
        self.assertEqual("".join(linecache.getlines(unwrapped.__code__.co_filename)), source)
        function = ast.parse(source).body[0]
        parents = {child: node for node in ast.walk(function) for child in ast.iter_child_nodes(node)}
        calls = [node for node in ast.walk(function) if isinstance(node, ast.Call)]

        def find_call(name):
            found = [node for node in calls if ast.unparse(node.func) == name]
            self.assertEqual(len(found), 1, name)
            return found[0]

        def guard_for(call):
            guard = parents[parents[call]]
            self.assertIsInstance(guard, ast.If)
            self.assertIsInstance(guard.test, ast.Call)
            self.assertEqual(ast.unparse(guard.test.func), "cutlass.const_expr")
            expression = compile(ast.Expression(guard.test.args[0]), "<guard>", "eval")
            for enabled, path, sf_size in product((False, True), ("cpasync", "tma"), (16, 32)):
                selected = eval(expression, {"self": SimpleNamespace(
                    enable_pdl=enabled, load_path=path, sf_vec_size=sf_size)})
                self.assertEqual(selected, enabled and path == "cpasync" and sf_size == 16)
            return guard

        if mode in ("both", "entry"):
            entry = guard_for(find_call("_im_b12x_entry_wait"))
            self.assertIs(function.body[0], entry)
            alpha = function.body[1]
            self.assertIsInstance(alpha, ast.Assign)
            self.assertEqual(ast.unparse(alpha.targets[0]), "alpha_value")
        else:
            self.assertFalse(any(ast.unparse(call.func) == "_im_b12x_entry_wait" for call in calls))

        if mode in ("both", "output"):
            wait = find_call("cute.arch.cp_async_bulk_wait_group")
            self.assertEqual([ast.literal_eval(arg) for arg in wait.args], [0])
            self.assertEqual({kw.arg: ast.literal_eval(kw.value) for kw in wait.keywords}, {"read": False})
            wait_guard = guard_for(wait)
            tail = parents[find_call("tma_store_pipeline.producer_tail")]
            self.assertIs(parents[tail], parents[wait_guard])
            body = parents[tail].body
            self.assertIs(body[body.index(tail) + 1], wait_guard)
            launch_guard = parents[parents[find_call("griddepcontrol_launch_dependents")]]
            self.assertIs(parents[launch_guard], function)
            barrier = function.body[function.body.index(launch_guard) - 1]
            self.assertIsInstance(barrier, ast.If)
            self.assertEqual(len(barrier.body), 1)
            self.assertEqual(ast.unparse(barrier.body[0]), "cute.arch.sync_threads()")
            self.assertIs(guard_for(barrier.body[0].value), barrier)

        def waits(tree):
            return Counter(ast.dump(node) for node in ast.walk(tree)
                           if isinstance(node, ast.Call) and any(part in ast.unparse(node.func)
                           for part in ("wait", "sync_threads", "launch_dependents")))

        before = waits(ast.parse(textwrap.dedent(inspect.getsource(inspect.unwrap(original)))))
        after = waits(function)
        expected = []
        if mode in ("both", "entry"):
            expected.append("_im_b12x_entry_wait()")
        if mode in ("both", "output"):
            expected.extend(("cute.arch.cp_async_bulk_wait_group(0, read=False)", "cute.arch.sync_threads()"))
        for statement in expected:
            before[ast.dump(ast.parse(statement).body[0].value)] += 1
        self.assertEqual(after, before)

    def test_decorated_rewrite_positions_scope_and_preserved_waits(self):
        dsl = SimpleNamespace(dsl_user_op=lambda function: function)
        with patch.dict("sys.modules", {"cutlass.cutlass_dsl": dsl}):
            for mode in ("both", "entry", "output"):
                with self.subTest(mode=mode):
                    rewritten = self.module._rewrite_kernel(kernel, mode)
                    self.assert_rewritten_boundaries(kernel, rewritten, mode)
                    self.assertIs(inspect.unwrap(rewritten).__globals__["_im_b12x_entry_wait"],
                                  self.module._entry_wait)

    def test_invalid_modes_reject_before_rewrite_or_install(self):
        for mode in (None, "", "all", "BOTH", 1):
            with self.subTest(mode=mode), patch.object(self.module, "rewrite_function") as rewrite:
                with self.assertRaisesRegex(RuntimeError, "mode must be"):
                    self.module._rewrite_kernel(kernel, mode)
                with self.assertRaisesRegex(RuntimeError, "mode must be"):
                    self.module._install(None, None, mode)
                rewrite.assert_not_called()

    def test_source_mismatch_fails_closed(self):
        original_source = textwrap.dedent(inspect.getsource(inspect.unwrap(kernel)))
        for mode, anchor in (
            ("entry", "    # Keep alpha in FP32 for precision\n"),
            ("output", "                tma_store_pipeline.producer_tail()\n"),
            ("both", "    if cutlass.const_expr(self.enable_pdl):\n"
                     "        griddepcontrol_launch_dependents()\n"),
        ):
            for replacement in ("", anchor + anchor):
                with self.subTest(mode=mode, replacement=replacement):
                    def original():
                        pass
                    original._inference_manager_patch_source = original_source.replace(anchor, replacement)
                    with self.assertRaisesRegex(RuntimeError, "does not support this.*source"):
                        self.module._rewrite_kernel(original, mode)

    def test_entry_wait_emits_side_effecting_assembly_with_memory_clobber(self):
        llvm = SimpleNamespace(inline_asm=Mock(), AsmDialect=SimpleNamespace(AD_ATT=object()))
        loc, ip = object(), object()
        with patch.dict("sys.modules", {"cutlass._mlir.dialects": SimpleNamespace(llvm=llvm)}):
            self.module._entry_wait(loc=loc, ip=ip)
        llvm.inline_asm.assert_called_once_with(
            res=None, operands_=[], asm_string="griddepcontrol.wait;", constraints="~{memory}",
            has_side_effects=True, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)

    def test_install_is_idempotent_and_rejects_mode_changes(self):
        for mode in ("both", "entry", "output"):
            with self.subTest(mode=mode):
                target = type("Kernel", (), {"kernel": kernel})
                gemm = SimpleNamespace(_b12x_gemm_fp4_runner=SimpleNamespace(
                    _inference_manager_b12x_cpasync=True), _B12X_MM_FP4_KERNEL_CACHE={})
                replacement = Mock()
                with patch.object(self.module, "_rewrite_kernel", return_value=replacement) as rewrite:
                    self.module._install(gemm, target, mode)
                    self.assertIs(target.kernel, replacement)
                    self.assertEqual(getattr(target, self.module._MARKER), mode)
                    gemm._B12X_MM_FP4_KERNEL_CACHE["compiled"] = object()
                    self.module._install(gemm, target, mode)
                    with self.assertRaisesRegex(RuntimeError, "fresh backend"):
                        self.module._install(gemm, target, "entry" if mode != "entry" else "both")
                    rewrite.assert_called_once_with(kernel, mode)
                    self.assertIs(target.kernel, replacement)
                    self.assertEqual(getattr(target, self.module._MARKER), mode)

    def test_missing_cpasync_and_late_cache_reject_before_mutation(self):
        for cpasync, cache, message in ((False, {}, "requires b12x_cpasync"),
                                         (True, {"compiled": object()}, "before any B12x")):
            with self.subTest(cpasync=cpasync):
                target = type("Kernel", (), {"kernel": kernel})
                gemm = SimpleNamespace(_b12x_gemm_fp4_runner=SimpleNamespace(
                    _inference_manager_b12x_cpasync=cpasync), _B12X_MM_FP4_KERNEL_CACHE=cache)
                before = vars(target).copy()
                with patch.object(self.module, "_rewrite_kernel") as rewrite:
                    with self.assertRaisesRegex(RuntimeError, message):
                        self.module._install(gemm, target, "both")
                    rewrite.assert_not_called()
                self.assertEqual(vars(target), before)

    def test_rewrite_failure_does_not_install_partial_patch(self):
        target = type("Kernel", (), {"kernel": kernel})
        gemm = SimpleNamespace(_b12x_gemm_fp4_runner=SimpleNamespace(
            _inference_manager_b12x_cpasync=True), _B12X_MM_FP4_KERNEL_CACHE={})
        before = vars(target).copy()
        with patch.object(self.module, "_rewrite_kernel", side_effect=RuntimeError("source mismatch")):
            with self.assertRaisesRegex(RuntimeError, "source mismatch"):
                self.module._install(gemm, target, "both")
        self.assertEqual(vars(target), before)

    def test_installed_kernel_decorators_and_linecache_without_cuda(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires installed FlashInfer / CuTe DSL / torch")
        initialized = torch.cuda.is_initialized()
        with patch.object(torch.cuda, "_lazy_init", side_effect=AssertionError("CPU-only test")):
            try:
                from flashinfer.gemm.kernels.dense_blockscaled_gemm_sm120_b12x import (
                    Sm120B12xBlockScaledDenseGemmKernel as Kernel,
                )
            except ImportError:
                self.skipTest("requires installed FlashInfer / CuTe DSL")
            original = Kernel.kernel
            for mode in ("both", "entry", "output"):
                with self.subTest(mode=mode):
                    self.assert_rewritten_boundaries(original, self.module._rewrite_kernel(original, mode), mode)
            self.assertIs(Kernel.kernel, original)
        self.assertEqual(torch.cuda.is_initialized(), initialized)


if __name__ == "__main__":
    main()
