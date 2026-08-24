from __future__ import annotations

import ast
import builtins
import inspect
import importlib.util
import runpy
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from .patches import apply_patches, load_patch_module


CONFIG_DIR = Path(__file__).resolve().parent.parent / ".config"
SAFE_COPY_PATCH = load_patch_module("native_kv_offload_safe_copy", CONFIG_DIR)
_validate_copy_descriptors = SAFE_COPY_PATCH._validate_copy_descriptors
ORDERED_COPY_PATCH = load_patch_module("native_kv_offload_ordered_copy", CONFIG_DIR)
TURBOQUANT_PATCH = load_patch_module("turboquant_mtp_spec_verify", CONFIG_DIR)
NVFP4_PATCH = load_patch_module("nvfp4_kv_sm120", CONFIG_DIR)
NATIVE_NVFP4_PATCH = load_patch_module("nvfp4_native_attention_sm120", CONFIG_DIR)
A4Q_PATCH = load_patch_module("nvfp4_a4q_sm120", CONFIG_DIR)
XQA_PATCH = load_patch_module("nvfp4_xqa_decode_sm120", CONFIG_DIR)
XQA_MTP_PATCH = load_patch_module("nvfp4_xqa_mtp_sm120", CONFIG_DIR)
GDN_MTP_BOUNDS_PATCH = load_patch_module("qwen_gdn_mtp_bounds", CONFIG_DIR)
OFFLOAD_LIFECYCLE_PATCH = load_patch_module("native_kv_offload_lifecycle", CONFIG_DIR)
HYBRID_RECOVERY_PATCH = load_patch_module(
    "native_kv_offload_hybrid_recovery", CONFIG_DIR
)
NVFP4_VALIDATOR = runpy.run_path(
    str(CONFIG_DIR / "benchmarks" / "validate_nvfp4_native_attention_sm120.py")
)


def test_configured_patch_files_export_apply() -> None:
    for name in (
        "native_kv_offload_ordered_copy",
        "native_kv_offload_safe_copy",
        "native_kv_offload_lifecycle",
        "native_kv_offload_hybrid_recovery",
        "nvfp4_a4q_sm120",
        "nvfp4_xqa_decode_sm120",
        "nvfp4_xqa_mtp_sm120",
        "nvfp4_kv_sm120",
        "nvfp4_native_attention_sm120",
        "qwen_gdn_mtp_bounds",
        "qwen_gdn_prefill_sm120",
        "qwen_mtp_shared_weights",
        "turboquant_mtp_spec_verify",
    ):
        assert callable(load_patch_module(name, CONFIG_DIR).apply)


def test_nvfp4_a4q_source_overlay_is_exact_and_fails_closed() -> None:
    spec = importlib.util.find_spec("flashinfer")
    assert spec is not None and spec.submodule_search_locations
    data = Path(next(iter(spec.submodule_search_locations))) / "data"
    cases = (
        (
            A4Q_PATCH._patch_header,
            data / "include/flashinfer/attention/prefill.cuh",
            (
                "DEFINE_HAS_MEMBER(maybe_q_sf)",
                "static constexpr bool USE_NVF4_QK = USE_NVF4_QK_;",
                "#include <flashinfer/attention/nvfp4_a4q_qk_sm120.cuh>",
                "load_q_packed_global_smem<KTraits>",
                "compute_qk_nvf4<KTraits>",
            ),
        ),
        (
            A4Q_PATCH._patch_batch_source,
            data / "csrc/batch_prefill.cu",
            (
                "PagedParams, USE_NVF4_QK>(params",
                "launch_nvfp4_a4q_q_quant_bf16",
            ),
        ),
        (
            A4Q_PATCH._patch_config_template,
            data / "csrc/batch_prefill_customize_config.jinja",
            ("constexpr bool USE_NVF4_QK = false;",),
        ),
        (
            A4Q_PATCH._patch_paged_template,
            data / "csrc/batch_prefill_paged_kernel_inst.jinja",
            ("PagedParams, USE_NVF4_QK>(PagedParams params",),
        ),
    )

    for transform, path, markers in cases:
        source = path.read_text()
        patched = transform(source)
        assert all(marker in patched for marker in markers)
        with pytest.raises(RuntimeError, match="found 0"):
            transform("unsupported")
        with pytest.raises(RuntimeError, match="found 2"):
            transform(source + source)

    assert (A4Q_PATCH.ASSETS / "a4q_qk.cuh").is_file()
    assert (A4Q_PATCH.ASSETS / "nvfp4_q_quant.cu").is_file()
    assert (A4Q_PATCH.ASSETS / "nvfp4_q_quant.cuh").is_file()
    header = (A4Q_PATCH.ASSETS / "a4q_qk.cuh").read_text()
    assert "DTypeQKAccum, float" in header
    assert "DTypeQ, __nv_bfloat16" in header
    assert "DTypeO, __nv_bfloat16" in header
    assert A4Q_PATCH.status()["precision"] == {
        "qk_operands": "nvfp4_e2m1",
        "qk_accum": "float32",
        "softmax_state": "float32",
        "pv_operands": "bfloat16",
        "pv_accum": "float32",
        "output": "bfloat16",
    }
    assert '"o_dtype": o_dtype' in inspect.getsource(A4Q_PATCH._install_python_wiring)


def test_nvfp4_a4q_skips_explicit_non_nvfp4_kv_cache() -> None:
    assert A4Q_PATCH._uses_nvfp4_kv_cache(["vllm", "--kv-cache-dtype", "nvfp4"])
    assert A4Q_PATCH._uses_nvfp4_kv_cache(["vllm", "--kv-cache-dtype=nvfp4"])
    assert not A4Q_PATCH._uses_nvfp4_kv_cache(
        ["vllm", "--kv-cache-dtype", "fp8_e4m3"]
    )
    assert not A4Q_PATCH._uses_nvfp4_kv_cache(
        ["vllm", "--kv-cache-dtype=fp8_e4m3"]
    )


def test_nvfp4_sm120_forces_hnd_without_offloader() -> None:
    assert NVFP4_PATCH._required_kv_cache_layout(True, lambda: "NHD") == "HND"
    assert NVFP4_PATCH._required_kv_cache_layout(False, lambda: "NHD") == "NHD"


def test_nvfp4_xqa_decode_tunes_only_measured_shape() -> None:
    q = torch.empty(1, 24, 256, dtype=torch.bfloat16)
    k = torch.empty(1, 4, 32, 128, dtype=torch.uint8)

    assert XQA_PATCH._sm_count(q, k, "HND", 32768, 1, 170) == 128
    assert XQA_PATCH._sm_count(q, k, "HND", 32769, 1, 170) == 170
    assert XQA_PATCH._sm_count(q.expand(4, -1, -1), k, "HND", 16384, 1, 170) == 170
    assert XQA_PATCH._sm_count(q, k, "HND", 16384, 2, 170) == 170
    with pytest.raises(RuntimeError, match="found 0"):
        XQA_PATCH._patch_source("unsupported")


def test_nvfp4_xqa_mtp_backports_upstream_ragged_decode() -> None:
    spec = importlib.util.find_spec("vllm")
    assert spec is not None and spec.submodule_search_locations
    source = (
        Path(next(iter(spec.submodule_search_locations)))
        / "v1/attention/backends/flashinfer.py"
    ).read_text()
    tree = ast.parse(source)

    def method_source(class_name: str, method_name: str) -> str:
        cls = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == class_name
        )
        method = next(
            node
            for node in cls.body
            if isinstance(node, ast.FunctionDef) and node.name == method_name
        )
        lines = source.splitlines()
        return textwrap.dedent(
            "\n".join(lines[method.lineno - 1 : method.end_lineno]) + "\n"
        )

    build = XQA_MTP_PATCH._patch_build_source(
        method_source("FlashInferMetadataBuilder", "build")
    )
    forward = XQA_MTP_PATCH._patch_forward_source(
        method_source("FlashInferImpl", "forward")
    )
    assert "require_uniform=not getattr" in build
    assert "_control_compute_decode_query_lens" in build
    assert "_control_get_decode_mask" in build
    assert "flashinfer_xqa_batch_decode_with_kv_cache" in forward
    assert 'hasattr(attn_metadata.decode, "q_len_per_req")' in forward
    assert "q_cu_seq_lens=attn_metadata.decode.q_cu_seq_lens" in forward
    assert "kv_cache_sf=nvfp4_kv_block_scales" in forward
    with pytest.raises(RuntimeError, match="found 0"):
        XQA_MTP_PATCH._patch_build_source("unsupported")

    device = torch.device("cpu")
    causal = XQA_MTP_PATCH._make_xqa_draft_block_mask(3, True, device)
    full = XQA_MTP_PATCH._make_xqa_draft_block_mask(3, False, device)
    ragged = XQA_MTP_PATCH._make_xqa_ragged_draft_block_mask(
        [2, 3], 3, True, device
    )
    assert causal.tolist() == [[1, 0], [3, 0], [7, 0]]
    assert full.tolist() == [[7, 0]] * 3
    assert ragged.tolist() == [[1, 0], [3, 0], [1, 0], [3, 0], [7, 0]]

    builder = SimpleNamespace(
        device=device,
        max_num_reqs=4,
        _decode_mask_cache={},
    )
    mask = XQA_MTP_PATCH._get_decode_mask(builder, 3, None, 2, True)
    assert mask.shape == (2, 3, 2)
    assert XQA_MTP_PATCH._get_decode_mask(builder, 3, None, 2, True).data_ptr() == (
        mask.data_ptr()
    )

    indptr = torch.tensor([0, 3, 9, 15, 15], dtype=torch.int32)
    q_len, q_cu_seq_lens, q_lens = XQA_MTP_PATCH._compute_decode_query_lens(
        builder, indptr, indptr, 4, 21
    )
    assert q_len == 6
    assert q_cu_seq_lens.tolist() == [0, 3, 9, 15, 15]
    assert q_lens == [3, 6, 6, 0]

    config = SimpleNamespace(
        speculative_config=SimpleNamespace(method="mtp"),
        cache_config=SimpleNamespace(cache_dtype="nvfp4"),
    )
    assert XQA_MTP_PATCH._is_enabled(config)
    config.speculative_config.method = "ngram"
    assert not XQA_MTP_PATCH._is_enabled(config)


def test_qwen_gdn_mtp_bounds_match_installed_vllm() -> None:
    spec = importlib.util.find_spec("vllm")
    assert spec is not None and spec.submodule_search_locations
    root = Path(next(iter(spec.submodule_search_locations)))

    def function_source(path: Path, name: str) -> str:
        source = path.read_text()
        node = next(
            node
            for node in ast.parse(source).body
            if isinstance(node, ast.FunctionDef) and node.name == name
        )
        lines = source.splitlines()
        return textwrap.dedent(
            "\n".join(lines[node.lineno - 1 : node.end_lineno]) + "\n"
        )

    cases = (
        (
            root / "third_party/flash_linear_attention/ops/fused_recurrent.py",
            "fused_recurrent_gated_delta_rule_fwd_kernel",
            GDN_MTP_BOUNDS_PATCH._patch_fla_source,
            "mask=idx_in_row",
        ),
        (
            root / "third_party/flash_linear_attention/ops/fused_sigmoid_gating.py",
            "fused_sigmoid_gating_delta_rule_update_kernel",
            GDN_MTP_BOUNDS_PATCH._patch_fla_source,
            "mask=idx_in_row",
        ),
        (
            root / "model_executor/layers/mamba/ops/causal_conv1d.py",
            "_causal_conv1d_update_kernel",
            GDN_MTP_BOUNDS_PATCH._patch_conv_source,
            "num_accepted > seqlen",
        ),
        (
            root / "v1/worker/mamba_utils.py",
            "_copy_mamba_state_block",
            GDN_MTP_BOUNDS_PATCH._patch_mamba_copy_source,
            "tmp_col_ok",
        ),
    )
    for path, name, transform, marker in cases:
        assert marker in transform(function_source(path, name))
        with pytest.raises(RuntimeError, match="expected"):
            transform("unsupported")


def test_qwen_gdn_rewriter_stops_at_python_function_with_jit_metadata() -> None:
    def kernel():
        return 1

    kernel.fn = object()
    module = SimpleNamespace(kernel=kernel)

    GDN_MTP_BOUNDS_PATCH._rewrite_kernel(module, "kernel", lambda source: source)

    assert module.kernel() == 1


def test_native_offload_keys_never_outrun_gpu_blocks() -> None:
    bounded = OFFLOAD_LIFECYCLE_PATCH._bounded_hashes
    assert list(bounded(range(20), 2, 0, 3, 0)) == []
    assert list(bounded(range(20), 2, 6, 3, 0)) == [1, 3]
    assert list(bounded(range(20), 2, 9, 3, 2)) == [5]


def test_native_offload_limits_keys_only_at_request_finish() -> None:
    patch = OFFLOAD_LIFECYCLE_PATCH._patch_finished_source
    source = "before\nreq_status.update_offload_keys()\nafter\n"
    assert "limit_by_block_ids=True" in patch(source)
    with pytest.raises(RuntimeError, match="does not support"):
        patch("unsupported")


def test_nvfp4_flashinfer_source_patch_is_exact_and_fails_closed() -> None:
    old = NVFP4_PATCH._OLD_KERNEL
    new = NVFP4_PATCH._NEW_KERNEL
    patched = NVFP4_PATCH._patch_kernel(f"before\n{old}\nafter")

    assert old not in patched
    assert patched.count(new) == 1
    assert "swz_entry = a4 + dcol / SF_GROUPS" in new
    assert "swz_sd = (dcol % SF_GROUPS) * 4 + e" in new
    with pytest.raises(RuntimeError, match="expected one kernel pattern, found 0"):
        NVFP4_PATCH._patch_kernel("unsupported")
    with pytest.raises(RuntimeError, match="expected one kernel pattern, found 2"):
        NVFP4_PATCH._patch_kernel(old + old)


def test_nvfp4_native_specialization_identity_is_strict() -> None:
    identity = NVFP4_VALIDATOR["specialization_identity"]((12, 0))
    assert identity == (
        "nvfp4_native_attention_sm120:sm120:bf16-u8-e4m3:i32:"
        "hnd:d256:h24/4:p32:causal"
    )
    with pytest.raises(NVFP4_VALIDATOR["ValidationError"], match="requires SM120"):
        NVFP4_VALIDATOR["specialization_identity"]((12, 1))

    invalid = {
        "q_dtype": "float16",
        "layout": "NHD",
        "head_dim": 128,
        "num_q_heads": 16,
        "num_kv_heads": 8,
        "page_size": 16,
        "causal": False,
    }
    for field, value in invalid.items():
        with pytest.raises(NVFP4_VALIDATOR["ValidationError"], match="unsupported specialization"):
            NVFP4_VALIDATOR["specialization_identity"]((12, 0), **{field: value})
    with pytest.raises(NVFP4_VALIDATOR["ValidationError"], match="requires SM120"):
        NVFP4_VALIDATOR["specialization_identity"]((10, 0))
    with pytest.raises(NVFP4_VALIDATOR["ValidationError"], match="unknown specialization fields"):
        NVFP4_VALIDATOR["specialization_identity"]((12, 0), fallback=True)


def test_nvfp4_native_jit_specialization_comes_from_model_metadata() -> None:
    module = SimpleNamespace(
        current_platform=SimpleNamespace(
            get_device_capability=lambda: SimpleNamespace(major=12, minor=0)
        ),
        torch=torch,
        get_kv_cache_layout=lambda: "HND",
    )
    builder = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        head_dim=256,
        num_qo_heads=24,
        num_kv_heads=4,
        page_size=32,
    )

    specialization = NATIVE_NVFP4_PATCH._specialization(module, builder)
    assert specialization["cuda"] == torch.version.cuda
    assert specialization["flashinfer"]
    assert specialization["phase"] == "prefill+decode"

    builder.head_dim = 128
    with pytest.raises(RuntimeError, match="unsupported native NVFP4 specialization"):
        NATIVE_NVFP4_PATCH._specialization(module, builder)


def test_nvfp4_native_requires_hnd_before_cache_allocation() -> None:
    module = SimpleNamespace(
        current_platform=SimpleNamespace(is_device_capability=lambda value: value == 120)
    )
    assert NATIVE_NVFP4_PATCH._required_kv_cache_layout(module, lambda: None) == "HND"

    module.current_platform.is_device_capability = lambda _value: False
    assert NATIVE_NVFP4_PATCH._required_kv_cache_layout(module, lambda: "NHD") == "NHD"


def test_nvfp4_native_launch_counters_forbid_fallback() -> None:
    require = NVFP4_VALIDATOR["require_native_launch"]
    error = NVFP4_VALIDATOR["ValidationError"]

    require([0, 0], [1, 0], "prefill")
    require([3, 5], [3, 7], "decode", expected_calls=2)
    for before, after, operation in (
        ([0, 0], [0, 0], "prefill"),
        ([0, 0], [0, 1], "prefill"),
        ([0, 0], [2, 0], "prefill"),
        ([0, 0], [1, 1], "prefill"),
    ):
        with pytest.raises(error, match="fallback is forbidden"):
            require(before, after, operation)


def test_nvfp4_native_calls_run_on_the_current_torch_stream(monkeypatch) -> None:
    entered = []

    class StreamContext:
        def __enter__(self):
            entered.append("enter")

        def __exit__(self, *_args):
            entered.append("exit")

    monkeypatch.setattr("tvm_ffi.use_torch_stream", StreamContext)

    class Ops:
        def reset_launch_counters(self):
            pass

        def get_launch_counters(self):
            return (0, 0)

        def prefill(self, value):
            entered.append(value)

        def decode(self, value):
            entered.append(value)

    native = NATIVE_NVFP4_PATCH._NativeOps(Ops())
    native.call("prefill", "call")
    assert entered == ["enter", "call", "exit"]


def test_nvfp4_native_decode_scratch_is_fixed_and_reused() -> None:
    assert NATIVE_NVFP4_PATCH.DECODE_ABI[8:11] == (
        "split_counts",
        "partial_out",
        "partial_lse",
    )
    manager = NATIVE_NVFP4_PATCH._NativeManager()
    manager._partial_out = torch.empty((4, 24, 64, 256), dtype=torch.float32)
    manager._partial_lse = torch.empty((4, 24, 64), dtype=torch.float32)

    first = manager.decode_scratch(3)
    second = manager.decode_scratch(3)

    assert tuple(first[0].shape) == (3, 24, 64, 256)
    assert tuple(first[1].shape) == (3, 24, 64)
    assert tuple(tensor.data_ptr() for tensor in first) == tuple(
        tensor.data_ptr() for tensor in second
    )
    with pytest.raises(RuntimeError, match="exceeds scratch capacity"):
        manager.decode_scratch(5)


def test_nvfp4_native_decode_split_plan_targets_two_blocks_per_sm() -> None:
    plan = NATIVE_NVFP4_PATCH._decode_split_plan

    assert plan([16], [32], 340) == [2]
    assert plan([16] * 4, [32] * 4, 340) == [2] * 4
    assert plan([512] * 4, [32] * 4, 340) == [22] * 4
    assert plan([512, 0, 0, 0], [32, 0, 0, 0], 340) == [64, 1, 1, 1]
    for pages, tails in (([-1], [0]), ([0], [1]), ([1], [0]), ([1], [33])):
        with pytest.raises(RuntimeError, match="page metadata"):
            plan(pages, tails, 340)


def test_nvfp4_v_scale_mapping_stays_bijective_across_page_boundaries() -> None:
    coords = NVFP4_VALIDATOR["v_scale_storage_coords"]
    offset = NVFP4_VALIDATOR["scale_flat_offset"]
    page_size = NVFP4_VALIDATOR["PAGE_SIZE"]
    sf_cols = NVFP4_VALIDATOR["SF_COLS"]
    heads = NVFP4_VALIDATOR["NUM_KV_HEADS"]
    page_elements = heads * page_size * sf_cols

    assert coords(0, 0) == (0, 0)
    assert coords(3, sf_cols - 1) == (3, sf_cols - 1)
    assert coords(4, 0) == (4, 0)
    for page in range(3):
        physical = {
            offset(page, head, token, col, value=True)
            for head in range(heads)
            for token in range(page_size)
            for col in range(sf_cols)
        }
        assert physical == set(range(page * page_elements, (page + 1) * page_elements))

    assert NVFP4_VALIDATOR["cpu_self_check"]()["status"] == "ok"


def test_nvfp4_page_metadata_rejects_unsafe_boundaries() -> None:
    validate = NVFP4_VALIDATOR["validate_page_metadata"]
    error = NVFP4_VALIDATOR["ValidationError"]
    validate([0, 31, 64], [0, 1, 3], [2, 0, 5], [31, 1])

    for args, message in (
        (([1, 2], [0, 1], [0], [1]), "start at zero"),
        (([0, 0], [0, 1], [0], [1]), "query token"),
        (([0, 1], [0, 0], [], [1]), "KV page"),
        (([0, 1], [0, 1], [], [1]), "does not cover"),
        (([0, 1], [0, 1], [0], [0]), "last-page lengths"),
        (([0, 1], [0, 1], [-1], [1]), "non-negative"),
    ):
        with pytest.raises(error, match=message):
            validate(*args)


def test_nvfp4_gpu_stages_are_supervised_and_timeout_without_retry() -> None:
    environment = NVFP4_VALIDATOR["child_environment"]({"KEEP": "yes"})
    assert environment == {
        "KEEP": "yes",
        "CUDA_LAUNCH_BLOCKING": "1",
        "PYTORCH_NO_CUDA_MEMORY_CACHING": "1",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "_NVFP4_VALIDATION_CHILD": "1",
    }

    run = NVFP4_VALIDATOR["run_process_group"]
    assert run([sys.executable, "-c", "print('ok')"], 5, environment) == "ok"
    command = NVFP4_VALIDATOR["supervised_command"](
        Path("validate.py"), "memcheck", Path("module.so"), 1, 1
    )
    assert command[:7] == [
        "/opt/cuda/bin/compute-sanitizer",
        "--tool",
        "memcheck",
        "--error-exitcode",
        "99",
        "--destroy-on-device-error",
        "context",
    ]
    assert "--stage" in command and command[command.index("--stage") + 1] == "smoke"
    compile_command = NVFP4_VALIDATOR["child_command"](
        Path("validate.py"), "compile", None, 1, 1
    )
    assert "--library" not in compile_command
    with pytest.raises(
        NVFP4_VALIDATOR["ValidationError"],
        match="process group killed; no retry",
    ):
        run([sys.executable, "-c", "import time; time.sleep(10)"], 0.05, environment)


def test_turboquant_patch_marks_all_decode_mtp_batch_as_decode() -> None:
    @dataclass
    class Metadata:
        is_prefill: bool
        num_decode_tokens: int
        num_actual_tokens: int

    metadata = Metadata(
        is_prefill=True,
        num_decode_tokens=6,
        num_actual_tokens=6,
    )
    assert not TURBOQUANT_PATCH._normalize_pure_decode(metadata).is_prefill

    metadata.num_actual_tokens = 100
    assert TURBOQUANT_PATCH._normalize_pure_decode(metadata) is metadata


def test_turboquant_patch_expands_mixed_mtp_decode_rows() -> None:
    @dataclass
    class Metadata:
        seq_lens: torch.Tensor
        block_table: torch.Tensor
        query_start_loc: torch.Tensor
        num_decodes: int = 2
        num_decode_tokens: int = 6

    metadata = Metadata(
        seq_lens=torch.tensor([100, 200, 300], dtype=torch.int32),
        block_table=torch.tensor([[10], [20], [30]], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1, 4, 6], dtype=torch.int32),
    )
    expanded = TURBOQUANT_PATCH._expand_mtp_decode_metadata(
        SimpleNamespace(torch=torch), metadata, 6
    )

    assert expanded.seq_lens.tolist() == [100, 198, 199, 200, 299, 300]
    assert expanded.block_table[:, 0].tolist() == [10, 20, 20, 20, 30, 30]
    assert expanded.num_decodes == expanded.num_decode_tokens == 6


def test_copy_descriptors_must_stay_inside_storage() -> None:
    _validate_copy_descriptors(
        [100, 200], [1000, 1100], [50, 100], [(100, 150), (200, 300)], [(1000, 1200)]
    )

    for src, dst, sizes, message in [
        ([100], [1000, 1100], [50], "lengths differ"),
        ([100], [1000], [0], "invalid size"),
        ([149], [1000], [2], "source is out of bounds"),
        ([100], [1151], [50], "destination is out of bounds"),
    ]:
        with pytest.raises(RuntimeError, match=message):
            _validate_copy_descriptors(
                src, dst, sizes, [(100, 150), (200, 300)], [(1000, 1200)]
            )


def test_ordered_copy_replaces_only_gpu_to_cpu_batch_copy() -> None:
    calls = []

    class Batch(list):
        def tolist(self):
            return self

    def memcpy_async(dst, src, count, kind, stream):
        calls.append((dst, src, count, kind, stream))
        return (0,)

    runtime = SimpleNamespace(
        cudaMemcpyAsync=memcpy_async,
        cudaMemcpyKind=SimpleNamespace(cudaMemcpyDefault=4),
        cudaError_t=SimpleNamespace(cudaSuccess=0),
    )

    original_copy = object()
    module = SimpleNamespace(
        _select_swap_blocks_fn=lambda _refs, _gpu_to_cpu: original_copy,
        current_platform=SimpleNamespace(
            current_stream=lambda: SimpleNamespace(cuda_stream=77)
        ),
    )
    ORDERED_COPY_PATCH._install(module, runtime)

    copy = module._select_swap_blocks_fn([], True)
    copy(Batch([100, 200]), Batch([1000, 2000]), Batch([16, 32]))

    assert calls == [(1000, 100, 16, 4, 77), (2000, 200, 32, 4, 77)]
    assert module._select_swap_blocks_fn([], False) is original_copy

    with pytest.raises(RuntimeError, match="invalid ordered"):
        copy(Batch([100]), Batch([]), Batch([16]))
    assert len(calls) == 2


@pytest.mark.parametrize("copy_style", ["instance", "module"])
def test_safe_copy_replaces_both_supported_vllm_call_styles(copy_style) -> None:
    calls = []
    module = ModuleType(f"fake_gpu_worker_{copy_style}")
    module.logger = SimpleNamespace(warning=lambda *_args: None)
    module.pin_mmap_region = lambda _region: None
    module.ops = SimpleNamespace(
        swap_blocks_batch=lambda *_args, **_kwargs: calls.append("unsafe")
    )
    module.COPY_STYLE = copy_style
    exec(
        """
class Tensor:
    shape = (1, 50)
    def __init__(self, pointer): self.pointer = pointer
    def data_ptr(self): return self.pointer
    def element_size(self): return 1
    def stride(self, _dimension): return 50

class Batch:
    def __init__(self, values): self.values = values
    def tolist(self): return self.values

class Handler:
    def __init__(self):
        self.src_tensors = [Tensor(100)]
        self.dst_tensors = [Tensor(1000)]
        if COPY_STYLE == "instance":
            self._swap_blocks_batch = ops.swap_blocks_batch

    def transfer_async(self):
        if COPY_STYLE == "instance":
            return self._swap_blocks_batch(Batch([100]), Batch([1000]), Batch([50]))
        return ops.swap_blocks_batch(Batch([100]), Batch([1000]), Batch([50]))
""",
        module.__dict__,
    )
    module.SingleDirectionOffloadingHandler = module.Handler

    class FakeCudaRT:
        def cudaDeviceSynchronize(self):
            calls.append("sync")

        def cudaMemcpy(self, dst, src, count):
            calls.append((dst, src, count))

    SAFE_COPY_PATCH._install(module, FakeCudaRT)
    module.Handler().transfer_async()

    assert calls == ["sync", (1000, 100, 50), "sync"]


def test_safe_copy_fails_closed_for_unknown_vllm_call_style() -> None:
    class Handler:
        def transfer_async(self):
            return True

    module = SimpleNamespace(SingleDirectionOffloadingHandler=Handler)

    with pytest.raises(RuntimeError, match="does not support this vLLM version"):
        SAFE_COPY_PATCH._install(module, object)


def test_native_offload_hybrid_recovery_validates_and_truncates_all_groups() -> None:
    class Batch(list):
        def tolist(self):
            return self

    layout = (HYBRID_RECOVERY_PATCH._Rows(100, 4, 16, 16),)
    HYBRID_RECOVERY_PATCH._validate_descriptors(
        Batch([100]), Batch([148]), Batch([16]), layout, layout
    )
    with pytest.raises(RuntimeError, match="destination descriptor 0 is out of bounds"):
        HYBRID_RECOVERY_PATCH._validate_descriptors(
            Batch([100]), Batch([164]), Batch([16]), layout, layout
        )

    request = SimpleNamespace(request_id="req", num_computed_tokens=12)
    managers = [
        SimpleNamespace(block_size=4, get_num_skipped_tokens=lambda _tokens: 0),
        SimpleNamespace(block_size=8, get_num_skipped_tokens=lambda _tokens: 0),
    ]
    manager = SimpleNamespace(
        coordinator=SimpleNamespace(
            scheduler_block_size=4, single_type_managers=managers
        ),
        get_block_ids=lambda _req_id: ([1, 2, 3], [10, 11]),
    )
    scheduler = SimpleNamespace(kv_cache_manager=manager)
    scheduler._find_longest_valid_kv_prefix = (
        lambda *args: HYBRID_RECOVERY_PATCH._find_longest_valid_kv_prefix(
            scheduler, *args
        )
    )

    affected, tokens, evicted = (
        HYBRID_RECOVERY_PATCH._update_requests_with_invalid_blocks(
            scheduler, [request], {11}, {}, True
        )
    )

    assert (affected, tokens, evicted) == ({"req"}, 4, {3, 11})
    assert request.num_computed_tokens == 8


def test_configured_patch_files_run_in_order(tmp_path, monkeypatch) -> None:
    patch_dir = tmp_path / "monkey-patches"
    patch_dir.mkdir()
    for name in ("first", "second"):
        (patch_dir / f"{name}.py").write_text(
            f"import builtins\ndef apply():\n    builtins._patch_order.append('{name}')\n",
            encoding="utf-8",
        )
    monkeypatch.setattr(builtins, "_patch_order", [], raising=False)

    apply_patches(["first", "second"], tmp_path)

    assert builtins._patch_order == ["first", "second"]


def test_all_patch_files_are_validated_before_any_patch_runs(tmp_path, monkeypatch) -> None:
    patch_dir = tmp_path / "monkey-patches"
    patch_dir.mkdir()
    (patch_dir / "first.py").write_text(
        "import builtins\ndef apply():\n    builtins._patch_order.append('first')\n",
        encoding="utf-8",
    )
    (patch_dir / "broken.py").write_text("value = 1\n", encoding="utf-8")
    monkeypatch.setattr(builtins, "_patch_order", [], raising=False)

    with pytest.raises(RuntimeError, match="must define apply"):
        apply_patches(["first", "broken"], tmp_path)

    assert builtins._patch_order == []
