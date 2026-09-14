from __future__ import annotations

import ast
from enum import StrEnum
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from inference_manager.backends.vllm import patches
from inference_manager.monkey_patches import load_module

ROOT = Path(__file__).resolve().parent.parent
PATCH_ROOT = patches.PATCH_ROOT
SITE = ROOT / ".venv/lib/python3.12/site-packages"
GDN = SITE / "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py"


def _function(module, path, name, cls=None):
    if not path.is_file():
        pytest.skip("pinned vLLM source is unavailable")
    nodes = ast.parse(path.read_text()).body
    if cls is not None:
        nodes = next(node for node in nodes if getattr(node, "name", None) == cls).body
    node = next(node for node in nodes if getattr(node, "name", None) == name)
    node.decorator_list = []
    exec(
        compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"),
        module.__dict__,
    )
    return getattr(module, name)


def test_nvfp4_scale_validation_preserves_fp8_and_rejects_vector_scales(monkeypatch):
    class Strategy(StrEnum):
        TENSOR = "tensor"
        ATTN_HEAD = "attn_head"
        TENSOR_GROUP = "tensor_group"

    module = ModuleType("compressed_tensors_review")
    module.QuantizationStrategy = Strategy
    module.Any = object
    path = (
        SITE
        / "vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors.py"
    )
    original = _function(
        module, path, "validate_kv_cache_scheme", "CompressedTensorsKVCacheMethod"
    )
    cls = type("KVMethod", (), {"validate_kv_cache_scheme": staticmethod(original)})
    package = ModuleType("vllm.model_executor.layers.quantization.compressed_tensors")
    package.compressed_tensors = SimpleNamespace(CompressedTensorsKVCacheMethod=cls)
    monkeypatch.setitem(sys.modules, package.__name__, package)
    patch = load_module(PATCH_ROOT / "sm120/nvfp4_kv_sm120/patch_nvfp4_kv_sm120.py", PATCH_ROOT)
    patch._patch_compressed_tensors()
    validate = cls.validate_kv_cache_scheme
    patch._patch_compressed_tensors()
    assert cls.validate_kv_cache_scheme is validate

    base = {"type": "float", "num_bits": 4, "strategy": "tensor", "symmetric": True}
    assert validate(base) is None
    assert base["num_bits"] == 4
    for strategy in ("attn_head", "tensor_group", None):
        with pytest.raises(NotImplementedError, match="scalar"):
            validate(base | {"strategy": strategy})
    for scheme in (
        None,
        base | {"num_bits": 8},
        base | {"num_bits": 8, "strategy": "attn_head"},
    ):
        assert validate(scheme) == original(scheme)
    for changes in ({"type": "int"}, {"symmetric": False}, {"num_bits": 3}):
        with pytest.raises(NotImplementedError):
            validate(base | changes)


def _patched_gdn(monkeypatch):
    module = ModuleType("gdn_review")
    module.torch = torch
    module.l2norm_fwd = lambda tensor: torch.nn.functional.normalize(tensor, dim=-1)
    module.fi_chunk_gated_delta_rule = _function(
        module, GDN, "fi_chunk_gated_delta_rule"
    )
    module.ChunkGatedDeltaRule = SimpleNamespace(
        forward_cuda=_function(module, GDN, "forward_cuda", "ChunkGatedDeltaRule")
    )
    module.QwenGatedDeltaNetAttention = SimpleNamespace(
        _forward_core=_function(
            module, GDN, "_forward_core", "QwenGatedDeltaNetAttention"
        )
    )
    reference_forward = module.ChunkGatedDeltaRule.forward_cuda
    reference_core = module.QwenGatedDeltaNetAttention._forward_core
    calls = []

    def kernel(*, q, k, v, initial_state, output_final_state, output=None, **kwargs):
        heads = max(q.shape[1], v.shape[1])
        expected = (
            q.repeat_interleave(heads // q.shape[1], dim=1)
            + k.repeat_interleave(heads // k.shape[1], dim=1)
            + 2 * v.repeat_interleave(heads // v.shape[1], dim=1)
        )
        calls.append(output)
        if output is None:
            output = expected.clone()
        else:
            output.copy_(expected)
        return (output, initial_state + 1) if output_final_state else output

    flashinfer = ModuleType("flashinfer.gdn_prefill")
    flashinfer.chunk_gated_delta_rule = kernel
    monkeypatch.setitem(sys.modules, flashinfer.__name__, flashinfer)
    patch = load_module(PATCH_ROOT / "sm120/nvfp4_kv_sm120/patch_nvfp4_kv_sm120.py", PATCH_ROOT)
    patch._patch_gdn_prefill_output(module)
    return module, calls, reference_forward, reference_core


@pytest.mark.parametrize("q_heads,v_heads", [(2, 2), (1, 2), (2, 1)])
@pytest.mark.parametrize("final_state", [False, True])
def test_gdn_prefill_reuses_output_with_grouped_heads(
    monkeypatch, q_heads, v_heads, final_state
):
    module, calls, reference, _ = _patched_gdn(monkeypatch)
    q = torch.arange(1, 1 + 3 * q_heads * 4, dtype=torch.float32).view(1, 3, q_heads, 4)
    v = torch.ones(1, 3, v_heads, 4)
    args = dict(
        q=q,
        k=q + 1,
        v=v,
        g=torch.zeros(1, 3, 2),
        beta=torch.ones(1, 3, 2),
        initial_state=torch.zeros(1),
        output_final_state=final_state,
    )
    expected, expected_state = reference(None, **args)
    destination = torch.full((5, max(q_heads, v_heads), 4), -19.0)
    result, state = module.ChunkGatedDeltaRule.forward_cuda(
        None, **args, core_attn_out=destination
    )
    assert calls[-1].data_ptr() == destination.data_ptr() == result.data_ptr()
    assert calls[-1].shape == result.shape[1:]
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(destination[:3], expected.squeeze(0))
    assert torch.all(destination[3:] == -19)
    if final_state:
        torch.testing.assert_close(state, expected_state)
    else:
        assert state is None


def test_gdn_output_fallbacks_preserve_original_behavior(monkeypatch):
    module, calls, reference, _ = _patched_gdn(monkeypatch)
    q = torch.ones(1, 3, 2, 4)
    args = dict(
        q=q,
        k=q + 1,
        v=q + 2,
        g=torch.zeros(1, 3, 2),
        beta=torch.ones(1, 3, 2),
        initial_state=torch.zeros(1),
        output_final_state=True,
    )
    for destination in (
        None,
        torch.zeros(3, 2, 4, dtype=torch.float64),
        torch.zeros(3, 4, 2).transpose(1, 2),
        torch.empty(3, 2, 4, device="meta"),
    ):
        expected, _ = reference(None, **args)
        result, _ = module.ChunkGatedDeltaRule.forward_cuda(
            None, **args, core_attn_out=destination
        )
        assert calls[-1] is None
        torch.testing.assert_close(result, expected)
    for forward in (reference, module.ChunkGatedDeltaRule.forward_cuda):
        with pytest.raises(RuntimeError):
            forward(None, **args, core_attn_out=torch.zeros(1))
        assert calls[-1] is None


@pytest.mark.parametrize("batch", ["prefill", "mixed", "speculative"])
def test_gdn_core_routes_only_pure_prefill_into_destination(monkeypatch, batch):
    module, calls, _, reference = _patched_gdn(monkeypatch)

    class Metadata(SimpleNamespace):
        pass

    spec = batch == "speculative"
    mixed = batch == "mixed"
    meta = Metadata(
        num_prefills=1,
        num_decodes=int(mixed),
        num_decode_tokens=int(mixed),
        num_actual_tokens=3,
        num_spec_decodes=int(spec),
        spec_sequence_masks=torch.tensor([True]) if spec else None,
        has_initial_state=None,
        spec_query_start_loc=torch.tensor([0, 1]),
        non_spec_query_start_loc=torch.tensor([0, 3]),
        spec_token_indx=torch.tensor([1]),
        non_spec_token_indx=torch.tensor([0, 2]),
        spec_state_indices_tensor=torch.tensor([[0]]),
        non_spec_state_indices_tensor=torch.tensor([0]),
        num_accepted_tokens=None,
        prefill_state_indices=torch.tensor([0]),
        prefill_has_initial_state=torch.tensor([False]),
        prefill_query_start_loc=torch.tensor([0, 2 if mixed or spec else 3]),
        chunk_indices=None,
        chunk_offsets=None,
    )
    module.GDNAttentionMetadata = Metadata
    module.get_forward_context = lambda: SimpleNamespace(attn_metadata={"layer": meta})
    module.is_conv_state_dim_first = lambda: True
    module.causal_conv1d_fn = lambda tensor, *args, **kwargs: tensor
    module.causal_conv1d_update = lambda tensor, *args, **kwargs: tensor

    def rearrange(tensor):
        if tensor is None:
            return None, None, None
        q = tensor[:, :1].reshape(1, -1, 1, 1).expand(-1, -1, 2, 4)
        return q, q + 1, q + 2

    def prepare(*, conv_output, **kwargs):
        q, k, v = rearrange(conv_output)
        return q[0], k[0], v[0], torch.zeros(q.shape[1:3]), torch.ones(q.shape[1:3])

    module.fused_post_conv_prep = prepare
    module.fused_sigmoid_gating_delta_rule_update = lambda **kwargs: (
        kwargs["v"] * 3,
        kwargs["initial_state"],
    )
    layer = SimpleNamespace(
        prefix="layer",
        enable_packed_recurrent_decode=False,
        gdn_prefill_backend="flashinfer",
        kv_cache=(torch.zeros(1), torch.zeros(1)),
        activation="silu",
        tp_size=1,
        conv1d=SimpleNamespace(weight=torch.ones(1, 1, 1), bias=None),
        A_log=None,
        dt_bias=None,
        num_k_heads=2,
        head_k_dim=4,
        head_v_dim=4,
        rearrange_mixed_qkv=rearrange,
        chunk_gated_delta_rule=lambda **kwargs: module.ChunkGatedDeltaRule.forward_cuda(
            None, **kwargs
        ),
    )
    inputs = dict(
        mixed_qkv=torch.arange(3, dtype=torch.float32).view(-1, 1),
        b=torch.ones(3, 2),
        a=torch.ones(3, 2),
    )
    module.QwenGatedDeltaNetAttention._forward_core.__globals__.update(module.__dict__)
    expected = torch.full((5, 2, 4), -19.0)
    reference(layer, **inputs, core_attn_out=expected)
    actual = torch.full_like(expected, -19)
    module.QwenGatedDeltaNetAttention._forward_core(
        layer, **inputs, core_attn_out=actual
    )
    torch.testing.assert_close(actual, expected)
    if batch == "prefill":
        assert calls[-1].data_ptr() == actual.data_ptr()
    else:
        assert calls[-1] is None
