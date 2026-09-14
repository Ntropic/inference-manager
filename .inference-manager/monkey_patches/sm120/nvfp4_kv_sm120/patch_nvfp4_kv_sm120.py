"""SM120 NVFP4 KV through FlashInfer FA2, without a rebuilt vLLM library.

Python-side port of vLLM PRs #46329 and #50288. The cache writer is ours:
it calls FlashInfer's shipped registered writer instead of replacing vLLM's
``_C_stable_libtorch`` binary.
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from functools import partial, wraps

from ..._rewrite import rewrite_function
from importlib.util import find_spec
from pathlib import Path

NAME = "nvfp4_kv_sm120"
_rewrite = partial(rewrite_function, name=NAME, unwrap=True)
PATCH_VERSION = "1"
TARGET_PACKAGES = {"vllm": "0.28.0", "flashinfer-python": "0.6.16.post3"}

_FLASHINFER_PREFILL_BEFORE_SHA256 = (
    "2e5927bdc0d36ddb393cb4fab68c2e958d65d5b4b0085c969f7cfa777ecdfb5b"
)
_FLASHINFER_PREFILL_AFTER_SHA256 = (
    "f57b25d292c146a809d0faa3c19cb075a9ab003639b3896493e35c9ecd8f06de"
)
_FLASHINFER_BACKPORT_SHA256 = (
    "7cfb3a77ce2d58a856556b84c8cd3ef9bc5a9be822c8a9cd37a8761c507b2463"
)
_FLASHINFER_PREFILL = Path("include/flashinfer/attention/prefill.cuh")
_MARKER = "_inference_manager_fa2_nvfp4"


# audit: purpose=identity.hash; effects=filesystem; role=internal
def _digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


# audit: purpose=patch.apply; effects=filesystem,process; role=internal
def _install_flashinfer_backport(header: Path | None = None) -> None:
    patch = Path(__file__).with_name("flashinfer_sm120_prefill.patch")
    if _digest(patch) != _FLASHINFER_BACKPORT_SHA256:
        raise RuntimeError(f"unexpected FlashInfer backport: {patch}")
    if header is None:
        package = find_spec("flashinfer")
        if package is None or package.submodule_search_locations is None:
            raise ModuleNotFoundError("flashinfer")
        header = (
            Path(next(iter(package.submodule_search_locations)))
            / "data"
            / _FLASHINFER_PREFILL
        )

    # API and worker processes can arrive here together.
    with header.with_name(f".{header.name}.inference-manager.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        found = _digest(header)
        if found == _FLASHINFER_PREFILL_AFTER_SHA256:
            return
        if found != _FLASHINFER_PREFILL_BEFORE_SHA256:
            raise RuntimeError(
                "SM120 NVFP4 prefill backport requires FlashInfer header "
                f"{_FLASHINFER_PREFILL_BEFORE_SHA256}, found {found}"
            )
        with tempfile.TemporaryDirectory(dir=header.parent) as directory:
            staged = Path(directory) / _FLASHINFER_PREFILL
            staged.parent.mkdir(parents=True)
            shutil.copy2(header, staged)
            subprocess.run(
                [
                    "patch",
                    "--batch",
                    "--forward",
                    "--strip=1",
                    f"--directory={directory}",
                    f"--input={patch}",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            found = _digest(staged)
            if found != _FLASHINFER_PREFILL_AFTER_SHA256:
                raise RuntimeError(
                    f"SM120 NVFP4 prefill backport produced unexpected header {found}"
                )
            os.replace(staged, header)


# audit: purpose=gpu.discover; effects=gpu; role=internal
def _is_sm120(module) -> bool:
    return module.current_platform.is_device_capability_family(120)


# audit: purpose=config.resolve; effects=gpu; role=internal
def _configured(module) -> bool:
    config = module.get_current_vllm_config_or_none()
    return bool(
        _is_sm120(module)
        and config is not None
        and config.cache_config is not None
        and config.cache_config.cache_dtype == "nvfp4"
    )


# audit: purpose=patch.transform; effects=state; role=internal
@contextmanager
def _native_fa2_initialization(module, enabled: bool):
    original_supports = module.supports_trtllm_attention
    original_can_use = module.can_use_trtllm_attention
    if enabled:
        # The NVFP4 constructor requires TRTLLM availability, but selecting it
        # here also raises the MTP decode threshold. Keep validation enabled
        # while forcing the runtime route to native FlashInfer.
        module.supports_trtllm_attention = lambda is_prefill=False: True
        module.can_use_trtllm_attention = lambda *_args, **_kwargs: False
    try:
        yield
    finally:
        module.supports_trtllm_attention = original_supports
        module.can_use_trtllm_attention = original_can_use


# audit: purpose=patch.apply; effects=state; role=internal
def _patch_compressed_tensors() -> None:
    from vllm.model_executor.layers.quantization.compressed_tensors import (
        compressed_tensors as module,
    )

    cls = module.CompressedTensorsKVCacheMethod
    original = cls.validate_kv_cache_scheme
    if getattr(original, _MARKER, False):
        return

    # audit: purpose=config.validate; effects=unknown; role=callback
    @wraps(original)
    def validate(scheme):
        if scheme and scheme.get("type") == "float" and scheme.get("num_bits") == 4:
            if scheme.get("strategy") != "tensor":
                raise NotImplementedError(
                    "SM120 NVFP4 KV cache requires tensor (scalar) scaling"
                )
            scheme = {**scheme, "num_bits": 8}
        return original(scheme)

    setattr(validate, _MARKER, True)
    cls.validate_kv_cache_scheme = staticmethod(validate)


# audit: purpose=data.transform; effects=pure; role=callback
def _gdn_prefill_output(q, v, output):
    tokens, heads, dim = q.shape[1], max(q.shape[2], v.shape[2]), q.shape[3]
    size = tokens * heads * dim
    if (
        output is not None
        and v.shape[3] == dim
        and output.dtype == q.dtype
        and output.device == q.device
        and output.is_contiguous()
        and output.numel() >= size
    ):
        return output.view(-1)[:size].view(tokens, heads, dim)
    return None


# audit: purpose=patch.apply; effects=filesystem,state,unknown; role=internal
def _patch_gdn_prefill_output(module) -> None:
    module._inference_manager_gdn_prefill_output = _gdn_prefill_output
    module.fi_chunk_gated_delta_rule = _rewrite(
        module.fi_chunk_gated_delta_rule,
        [
            (
                "    use_qk_l2norm_in_kernel: bool = True,\n",
                "    use_qk_l2norm_in_kernel: bool = True,\n"
                "    output: torch.Tensor | None = None,\n",
                1,
            ),
            (
                "        cu_seqlens=cu_seqlens,\n",
                "        cu_seqlens=cu_seqlens,\n        output=output,\n",
                1,
            ),
        ],
    )
    chunk = module.ChunkGatedDeltaRule
    chunk.forward_cuda = _rewrite(
        chunk.forward_cuda,
        [
            (
                "    o, final_state = fi_chunk_gated_delta_rule(\n",
                "    output = _inference_manager_gdn_prefill_output(q, v, core_attn_out)\n"
                "    o, final_state = fi_chunk_gated_delta_rule(\n",
                1,
            ),
            (
                "        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,\n",
                "        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,\n"
                "        output=output,\n",
                1,
            ),
            (
                "    if core_attn_out is not None:\n",
                "    if core_attn_out is not None and output is None:\n",
                1,
            ),
        ],
    )
    attention = module.QwenGatedDeltaNetAttention
    attention._forward_core = _rewrite(
        attention._forward_core,
        [
            (
                "        initial_state = ssm_state[prefill_state_indices]\n",
                # Mixed/speculative batches need the existing merge order.
                "        prefill_out = (\n"
                "            _inference_manager_gdn_prefill_output(\n"
                "                query_non_spec, value_non_spec, core_attn_out[:num_actual_tokens]\n"
                "            )\n"
                "            if self.gdn_prefill_backend == 'flashinfer'\n"
                "            and spec_sequence_masks is None and not split_non_spec\n"
                "            else None\n"
                "        )\n"
                "        initial_state = ssm_state[prefill_state_indices]\n",
                1,
            ),
            (
                "            use_qk_l2norm_in_kernel=False,\n",
                "            use_qk_l2norm_in_kernel=False,\n"
                "            core_attn_out=prefill_out,\n",
                1,
            ),
            (
                "    else:\n        core_attn_out[:num_actual_tokens] = core_attn_out_non_spec.squeeze(0)\n",
                "    elif not (attn_metadata.num_prefills > 0 and prefill_out is not None):\n"
                "        core_attn_out[:num_actual_tokens] = core_attn_out_non_spec.squeeze(0)\n",
                1,
            ),
        ],
    )


# audit: purpose=patch.apply; effects=filesystem,state,unknown; role=internal
def _patch_gdn_prefill() -> None:
    import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as module

    original = module._resolve_gdn_prefill_backend
    if getattr(original, _MARKER, False):
        return

    # audit: purpose=config.resolve; effects=gpu,unknown; role=callback
    @wraps(original)
    def resolve(vllm_config):
        requested, active = original(vllm_config)
        head_k_dim = getattr(
            vllm_config.model_config.hf_text_config, "linear_key_head_dim", None
        )
        if (
            active == "triton"
            and requested in ("flashinfer", "auto")
            and module.current_platform.is_cuda()
            and module.current_platform.is_device_capability_family(120)
            and head_k_dim is not None
            and head_k_dim <= 128
        ):
            return requested, "flashinfer"
        return requested, active

    _patch_gdn_prefill_output(module)
    setattr(resolve, _MARKER, True)
    module._resolve_gdn_prefill_backend = resolve


# audit: purpose=patch.apply; effects=filesystem,state,unknown; role=internal
def _patch_attention(module) -> None:
    backend = module.FlashInferBackend
    builder = module.FlashInferMetadataBuilder
    impl = module.FlashInferImpl
    if getattr(impl, _MARKER, False):
        return

    original_dtype = backend.supports_kv_cache_dtype
    original_layout = backend.get_required_kv_cache_layout

    # audit: purpose=config.validate; effects=gpu,unknown; role=callback
    @classmethod
    def supports_kv_cache_dtype(cls, dtype):
        if dtype == "nvfp4" and _is_sm120(module):
            return True
        return original_dtype(dtype)

    # audit: purpose=config.resolve; effects=gpu,unknown; role=callback
    @classmethod
    def get_required_kv_cache_layout(cls):
        return "HND" if _configured(module) else original_layout()

    backend.supports_kv_cache_dtype = supports_kv_cache_dtype
    backend.get_required_kv_cache_layout = get_required_kv_cache_layout

    original_builder_init = builder.__init__

    # audit: purpose=patch.transform; effects=state,gpu,unknown; role=callback
    @wraps(original_builder_init)
    def builder_init(self, kv_cache_spec, layer_names, vllm_config, device):
        fa2_nvfp4 = (
            _is_sm120(module)
            and vllm_config.cache_config is not None
            and vllm_config.cache_config.cache_dtype == "nvfp4"
            and kv_cache_spec.kv_quant_mode != module.KVQuantMode.NONE
        )
        with _native_fa2_initialization(module, fa2_nvfp4):
            original_builder_init(self, kv_cache_spec, layer_names, vllm_config, device)
        self.use_fa2_nvfp4_kv = fa2_nvfp4
        if fa2_nvfp4:
            if (
                self.use_trtllm_decode_attention
                or self.flashinfer_trtllm_api_decode_kernel is not None
                or self.use_dedicated_xqa
                or self.reorder_batch_threshold != 1
            ):
                raise RuntimeError("SM120 NVFP4 initialized non-native decode state")
            if module.get_kv_cache_layout() != "HND":
                raise RuntimeError("SM120 NVFP4 KV cache requires HND layout")
            self.kv_cache_dtype = module.torch.uint8
            self.q_data_type_prefill = self.model_config.dtype
            self.q_data_type_decode = self.model_config.dtype
            self.use_trtllm_decode_attention = False
            self.flashinfer_trtllm_api_decode_kernel = None
            self.use_dedicated_xqa = False

    builder.__init__ = builder_init

    original_q_dtype = builder.get_q_data_type

    # audit: purpose=config.resolve; effects=gpu,unknown; role=callback
    @wraps(original_q_dtype)
    def get_q_data_type(self, is_prefill: bool):
        if _is_sm120(module) and self.cache_dtype == "nvfp4":
            return self.model_config.dtype
        return original_q_dtype(self, is_prefill)

    builder.get_q_data_type = get_q_data_type

    original_cg = builder.get_cudagraph_support

    # audit: purpose=config.resolve; effects=gpu,unknown; role=callback
    def get_cudagraph_support(cls, vllm_config, kv_cache_spec):
        cache = getattr(vllm_config, "cache_config", None)
        dtype = getattr(cache, "cache_dtype", None)
        dtype = getattr(dtype, "value", dtype)
        if _is_sm120(module) and dtype == "nvfp4":
            return module.AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
        return original_cg(vllm_config, kv_cache_spec)

    get_cudagraph_support._inference_manager_original = original_cg
    builder.get_cudagraph_support = classmethod(get_cudagraph_support)

    native_backend = (
        '"fa2" if getattr(self, "use_fa2_nvfp4_kv", False) else '
        '"trtllm-gen" if self.is_kvcache_nvfp4 else "auto"'
    )
    builder._get_prefill_wrapper = _rewrite(
        builder._get_prefill_wrapper,
        [('"trtllm-gen" if self.is_kvcache_nvfp4 else "auto"', native_backend, 1)],
    )
    builder._get_decode_wrapper = _rewrite(
        builder._get_decode_wrapper,
        [('"trtllm-gen" if self.is_kvcache_nvfp4 else "auto"', native_backend, 1)],
    )
    builder.build = _rewrite(
        builder.build,
        [
            (
                "FP8_DTYPE if self.is_kvcache_nvfp4 else self.model_config.dtype",
                "FP8_DTYPE if self.is_kvcache_nvfp4 and not "
                'getattr(self, "use_fa2_nvfp4_kv", False) '
                "else self.model_config.dtype",
                2,
            )
        ],
    )

    impl.__init__ = _rewrite(
        impl.__init__,
        [
            (
                'self.is_kvcache_nvfp4 = kv_cache_dtype.startswith("nvfp4")',
                'self.is_kvcache_nvfp4 = kv_cache_dtype.startswith("nvfp4")\n'
                '    self.use_fa2_nvfp4_kv = (kv_cache_dtype == "nvfp4" '
                "and current_platform.is_device_capability_family(120))",
                1,
            ),
            (
                "if self.is_kvcache_nvfp4 and vllm_config is not None:",
                "if (self.is_kvcache_nvfp4 and not self.use_fa2_nvfp4_kv "
                "and vllm_config is not None):",
                1,
            ),
        ],
    )
    module.nvfp4_split_data_scale = module.torch._dynamo.disable(
        module.nvfp4_split_data_scale
    )
    impl.forward = _rewrite(
        impl.forward,
        [
            (
                "self.is_kvcache_nvfp4 and output.dtype != FP8_DTYPE",
                "self.is_kvcache_nvfp4 and not self.use_fa2_nvfp4_kv "
                "and output.dtype != FP8_DTYPE",
                4,
            ),
            (
                "q_scale=layer._q_scale_float",
                "q_scale=(None if self.use_fa2_nvfp4_kv " "else layer._q_scale_float)",
                3,
            ),
        ],
    )

    original_update = impl.do_kv_cache_update

    # audit: purpose=patch.transform; effects=state,gpu,unknown; role=callback
    @wraps(original_update)
    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        if not self.use_fa2_nvfp4_kv:
            return original_update(self, layer, key, value, kv_cache, slot_mapping)
        if self.kv_sharing_target_layer_name is not None:
            return None
        from flashinfer.page import (
            _nvfp4_quantize_append_paged_kv_cache_with_slot_mapping_kernel,
        )
        from flashinfer.utils import TensorLayout

        # Keep the original HND cache. Each side owns one contiguous
        # [packed-data | fp8-scales] region per page.
        k_full, v_full = kv_cache.split(self.num_kv_heads, dim=1)
        k_data, k_scale = module.nvfp4_split_data_scale(k_full)
        v_data, v_scale = module.nvfp4_split_data_scale(v_full)
        _nvfp4_quantize_append_paged_kv_cache_with_slot_mapping_kernel(
            key,
            value,
            slot_mapping,
            k_data,
            v_data,
            k_scale,
            v_scale,
            layer._k_scale,
            layer._v_scale,
            TensorLayout.HND.value,
        )

    impl.do_kv_cache_update = do_kv_cache_update
    setattr(impl, _MARKER, True)


# audit: purpose=patch.apply; effects=filesystem,process,state,unknown; role=callback
def apply() -> None:
    _install_flashinfer_backport()
    import vllm.v1.attention.backends.flashinfer as flashinfer

    _patch_attention(flashinfer)
    _patch_compressed_tensors()
    _patch_gdn_prefill()
