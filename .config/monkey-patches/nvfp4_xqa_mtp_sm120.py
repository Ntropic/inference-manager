# PRs: https://github.com/vllm-project/vllm/pull/49718, https://github.com/flashinfer-ai/flashinfer/pull/4137, https://github.com/flashinfer-ai/flashinfer/pull/4199, and https://github.com/vllm-project/vllm/pull/49818; deviation: extends ragged XQA to NVFP4, keeps non-MTP decode on vLLM's native path, and forces PIECEWISE graphs per https://github.com/vllm-project/vllm/issues/49010.
"""Backport vLLM's SM12x XQA speculative decode to NVFP4.

The mask/ragged-query implementation comes from merged
https://github.com/vllm-project/vllm/pull/49718 and its FlashInfer dependency
https://github.com/flashinfer-ai/flashinfer/pull/4137 plus follow-up
https://github.com/flashinfer-ai/flashinfer/pull/4199. That change intentionally
excluded NVFP4; this patch combines it with the SM120 NVFP4 routing from
https://github.com/vllm-project/vllm/pull/49818. Multi-token verification stays
PIECEWISE because https://github.com/vllm-project/vllm/issues/49010 documents
corruption under FULL CUDA graphs.

Installed vLLM and FlashInfer files are never modified.
"""

from __future__ import annotations

import inspect
import textwrap
from functools import wraps


NAME = "nvfp4_xqa_mtp_sm120"

_REQUIRE_UNIFORM = "                require_uniform=True,\n"
_ALLOW_RAGGED = (
    "                require_uniform=not getattr(\n"
    "                    self, \"_control_xqa_spec_decode\", False\n"
    "                ),\n"
)
_UNIFORM_ASSERT = '''            assert num_decode_tokens % num_decodes == 0, (
                "XQA/trtllm-gen decode requires uniform query lengths per request. "
                f"Got {num_decode_tokens=} and {num_decodes=}."
            )
'''
_CONDITIONAL_ASSERT = '''            if not getattr(self, "_control_xqa_spec_decode", False):
                assert num_decode_tokens % num_decodes == 0, (
                    "XQA/trtllm-gen decode requires uniform query lengths per request. "
                    f"Got {num_decode_tokens=} and {num_decodes=}."
                )
'''
_DECODE_METADATA = '''            attn_metadata.decode = FlashInferTrtllmAPIDecode(
                kernel=self.flashinfer_trtllm_api_decode_kernel,
                block_tables=block_table_tensor[:num_decodes],
                seq_lens=seq_lens_decode,
                max_seq_len=max_seq_len,
            )
'''
_DECODE_METADATA_WITH_SPEC = '''            decode_metadata = FlashInferTrtllmAPIDecode(
                kernel=self.flashinfer_trtllm_api_decode_kernel,
                block_tables=block_table_tensor[:num_decodes],
                seq_lens=seq_lens_decode,
                max_seq_len=max_seq_len,
            )
            if getattr(self, "_control_xqa_spec_decode", False):
                q_len_per_req, q_cu_seq_lens, ragged_q_lens = (
                    self._control_compute_decode_query_lens(
                        qo_indptr,
                        qo_indptr_cpu,
                        num_decodes,
                        num_decode_tokens,
                    )
                )
                decode_metadata.q_len_per_req = q_len_per_req
                decode_metadata.q_cu_seq_lens = q_cu_seq_lens
                decode_metadata.mask = self._control_get_decode_mask(
                    q_len_per_req,
                    ragged_q_lens,
                    num_decodes,
                    bool(causal),
                )
            attn_metadata.decode = decode_metadata
'''

_DCP_ANCHOR = "    use_dcp = self.dcp_world_size > 1\n"
_DCP_WITH_DEDICATED_XQA = _DCP_ANCHOR + '''    decode_with_dedicated_xqa = (
        decode_with_xqa
        and self.is_kvcache_nvfp4
        and current_platform.is_device_capability_family(120)
        and hasattr(attn_metadata.decode, "q_len_per_req")
    )
    if decode_with_dedicated_xqa:
        assert not use_dcp
        assert self.o_sf_scale is None
        assert output.dtype != FP4_DTYPE
'''
_DECODE_INSERT_ANCHOR = '''                decode_query = canonicalize_singleton_dim_strides(decode_query)

            if output.dtype == FP4_DTYPE:
'''
_DECODE_INSERT = '''                decode_query = canonicalize_singleton_dim_strides(decode_query)

            if decode_with_dedicated_xqa:
                flashinfer_xqa_batch_decode_with_kv_cache(
                    query=decode_query,
                    kv_cache=nvfp4_kv_data,
                    workspace_buffer=workspace_buffer,
                    block_tables=block_tables_decode,
                    seq_lens=seq_lens_decode,
                    max_seq_len=attn_metadata.decode.max_seq_len,
                    bmm1_scale=self.get_xqa_bmm1_scale(
                        layer, attn_metadata.q_data_type_decode
                    ),
                    bmm2_scale=self.bmm2_scale,
                    window_left=self.window_left,
                    out=output[:num_decode_tokens],
                    sinks=self.sinks,
                    kv_layout=get_kv_cache_layout(),
                    q_len_per_req=attn_metadata.decode.q_len_per_req,
                    mask=attn_metadata.decode.mask,
                    kv_cache_sf=nvfp4_kv_block_scales,
                    q_cu_seq_lens=attn_metadata.decode.q_cu_seq_lens,
                )
                return output_padded

            if output.dtype == FP4_DTYPE:
'''


def _replace(source: str, old: str, new: str, *, count: int = 1) -> str:
    found = source.count(old)
    if found != count:
        raise RuntimeError(
            f"{NAME} does not support this source: expected {count}, found {found}: "
            f"{old[:100]!r}"
        )
    return source.replace(old, new)


def _patch_build_source(source: str) -> str:
    source = _replace(source, _REQUIRE_UNIFORM, _ALLOW_RAGGED)
    source = _replace(source, _UNIFORM_ASSERT, _CONDITIONAL_ASSERT)
    return _replace(source, _DECODE_METADATA, _DECODE_METADATA_WITH_SPEC)


def _patch_forward_source(source: str) -> str:
    source = _replace(source, _DCP_ANCHOR, _DCP_WITH_DEDICATED_XQA)
    return _replace(source, _DECODE_INSERT_ANCHOR, _DECODE_INSERT)


def _rewrite(function, transform, **extra_globals):
    source = getattr(function, "_control_patch_source", None)
    if source is None:
        source = textwrap.dedent(inspect.getsource(function))
    source = transform(source)
    namespace = dict(function.__globals__)
    namespace.update(extra_globals)
    exec(source, namespace)
    replacement = namespace[function.__name__]
    replacement.__module__ = function.__module__
    replacement.__qualname__ = function.__qualname__
    replacement._control_patch_source = source
    return replacement


def _pack_draft_block_bool_mask(bool_mask, num_packed: int):
    import torch

    rows = bool_mask.shape[0]
    bits = 1 << torch.arange(32, device=bool_mask.device, dtype=torch.int64)
    packed = (
        (bool_mask.view(rows, num_packed, 32).to(torch.int64) * bits)
        .sum(dim=-1)
        .to(torch.uint32)
    )
    return packed.view(torch.uint16).reshape(rows, num_packed * 2)


def _make_xqa_draft_block_mask(q_len: int, causal: bool, device):
    import torch

    num_packed = (q_len + 31) // 32
    padded = num_packed * 32
    q_idx = torch.arange(q_len, device=device).unsqueeze(1)
    kv_idx = torch.arange(padded, device=device).unsqueeze(0)
    bool_mask = kv_idx <= q_idx if causal else (kv_idx < q_len).expand(q_len, padded)
    return _pack_draft_block_bool_mask(bool_mask, num_packed)


def _make_xqa_ragged_draft_block_mask(
    q_lens: list[int], max_q_len: int, causal: bool, device
):
    import torch

    num_packed = (max_q_len + 31) // 32
    padded = num_packed * 32
    q_lens_t = torch.tensor(q_lens, device=device)
    row_lens = torch.repeat_interleave(q_lens_t, q_lens_t)
    starts = torch.cumsum(q_lens_t, dim=0) - q_lens_t
    row_starts = torch.repeat_interleave(starts, q_lens_t)
    q_idx = torch.arange(sum(q_lens), device=device) - row_starts
    kv_idx = torch.arange(padded, device=device).unsqueeze(0)
    bool_mask = kv_idx < row_lens.unsqueeze(1)
    if causal:
        bool_mask &= kv_idx <= q_idx.unsqueeze(1)
    return _pack_draft_block_bool_mask(bool_mask, num_packed)


def _compute_decode_query_lens(
    self, qo_indptr, qo_indptr_cpu, num_decodes: int, num_decode_tokens: int
):
    if num_decodes == 0 or num_decode_tokens == 0:
        return 1, None, None
    q_lens = qo_indptr_cpu[1 : num_decodes + 1] - qo_indptr_cpu[:num_decodes]
    nonzero = q_lens[q_lens > 0]
    max_q_len = int(nonzero.max().item()) if nonzero.numel() else 1
    uniform = nonzero.numel() <= 1 or bool((nonzero == nonzero[0]).all().item())
    if uniform and num_decode_tokens == num_decodes * max_q_len:
        return max_q_len, None, None
    if max_q_len <= 1:
        return 1, None, None
    return max_q_len, qo_indptr[: num_decodes + 1], q_lens.tolist()


def _get_decode_mask(
    self,
    q_len_per_req: int,
    ragged_q_lens: list[int] | None,
    num_decodes: int,
    causal: bool,
):
    if q_len_per_req <= 1:
        return None
    if ragged_q_lens is not None:
        return _make_xqa_ragged_draft_block_mask(
            ragged_q_lens, q_len_per_req, causal, self.device
        )
    key = (q_len_per_req, causal)
    mask = self._decode_mask_cache.get(key)
    if mask is None:
        per_request = _make_xqa_draft_block_mask(q_len_per_req, causal, self.device)
        mask = (
            per_request.unsqueeze(0)
            .expand(self.max_num_reqs, -1, -1)
            .contiguous()
        )
        self._decode_mask_cache[key] = mask
    return mask[:num_decodes]


def _is_enabled(vllm_config) -> bool:
    speculative = getattr(vllm_config, "speculative_config", None)
    cache_config = getattr(vllm_config, "cache_config", None)
    cache_dtype = getattr(cache_config, "cache_dtype", None)
    cache_dtype = getattr(cache_dtype, "value", cache_dtype)
    return (
        speculative is not None
        and getattr(speculative, "method", None) == "mtp"
        and cache_dtype == "nvfp4"
    )


def apply() -> None:
    import flashinfer.decode as decode
    import vllm.v1.attention.backends.flashinfer as module

    impl = module.FlashInferImpl
    builder = module.FlashInferMetadataBuilder
    if getattr(impl, "_control_nvfp4_xqa_mtp_sm120", False):
        return

    required = {"mask", "q_cu_seq_lens", "kv_cache_sf"}
    available = inspect.signature(decode.xqa_batch_decode_with_kv_cache).parameters
    if missing := required.difference(available):
        raise RuntimeError(f"{NAME} requires FlashInfer XQA arguments: {sorted(missing)}")

    builder._control_compute_decode_query_lens = _compute_decode_query_lens
    builder._control_get_decode_mask = _get_decode_mask
    builder.build = _rewrite(builder.build, _patch_build_source)
    impl.forward = _rewrite(
        impl.forward,
        _patch_forward_source,
        flashinfer_xqa_batch_decode_with_kv_cache=(
            decode.xqa_batch_decode_with_kv_cache
        ),
    )

    original_init = builder.__init__

    @wraps(original_init)
    def builder_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        enabled = (
            _is_enabled(self.vllm_config)
            and self.is_kvcache_nvfp4
            and self.flashinfer_trtllm_api_decode_kernel
            == module.FlashInferDecodeKernel.XQA
            and module.current_platform.is_device_capability_family(120)
        )
        self._control_xqa_spec_decode = enabled
        if enabled:
            self.max_num_reqs = self.vllm_config.scheduler_config.max_num_seqs
            self._decode_mask_cache = {}
            self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)

    builder.__init__ = builder_init

    original_cg_support = builder.get_cudagraph_support

    @classmethod
    def get_cudagraph_support(cls, vllm_config, kv_cache_spec):
        if _is_enabled(vllm_config) and module.current_platform.is_device_capability_family(
            120
        ):
            return module.AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
        return original_cg_support(vllm_config, kv_cache_spec)

    builder.get_cudagraph_support = get_cudagraph_support
    impl._control_nvfp4_xqa_mtp_sm120 = True
    module.logger.info_once(
        "SM120 NVFP4 XQA speculative decode enabled with upstream masks/ragged Q"
    )


if __name__ == "__main__":
    assert _ALLOW_RAGGED in _patch_build_source(
        _REQUIRE_UNIFORM + _UNIFORM_ASSERT + _DECODE_METADATA
    )
    assert "flashinfer_xqa_batch_decode_with_kv_cache" in _patch_forward_source(
        _DCP_ANCHOR + _DECODE_INSERT_ANCHOR
    )
