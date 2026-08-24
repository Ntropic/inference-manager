# PRs: https://github.com/vllm-project/vllm/pull/40914, https://github.com/Sandermage/vllm/pull/1, https://github.com/vllm-project/vllm/pull/43747, https://github.com/vllm-project/vllm/pull/44053, and https://github.com/vllm-project/vllm/pull/46461; deviation: v0.27.1 adaptation uses spec-as-decode, extends routing to variable-length mixed MTP/prefill rows, and reserves K+1 workspace.
"""TurboQuant safety fixes for MTP, chunked prefill, and CUDA graphs.

Adapted from these upstream changes (kept here until they land in our vLLM):
- Pure K+1 verification routing: https://github.com/vllm-project/vllm/pull/40914
- Blackwell padding/clamp refinement: https://github.com/Sandermage/vllm/pull/1
- Conservative CUDA-graph support: https://github.com/vllm-project/vllm/pull/43747
- Workspace reservation: https://github.com/vllm-project/vllm/pull/44053
- Continuation fast-path guard: https://github.com/vllm-project/vllm/pull/46461

The mixed-batch decode normalization extends #40914 to the v0.27.1 path where
MTP verification tokens can coexist with a chunked continuation prefill. It
also enables vLLM's existing spec-as-decode routing so that path is reachable.
"""

from __future__ import annotations

from dataclasses import replace
from functools import wraps


def _expand_mtp_decode_metadata(module, metadata, num_tokens: int):
    """Give each MTP verification token its own decode row.

    vLLM's mixed-batch path passes K+1 query rows per request to the TurboQuant
    decode kernel but only one seq_lens/block_table row per request. Normalizing
    that mismatch here prevents the kernel from indexing those tables out of
    bounds when MTP decode and chunked prefill share a scheduler step.
    """
    num_requests = metadata.seq_lens.shape[0]
    # CUDA-graph metadata may have harmless padded rows. Only the opposite
    # mismatch (more query tokens than request rows) needs expansion.
    if num_tokens <= num_requests:
        return metadata
    if num_requests <= 0:
        raise RuntimeError("TurboQuant decode has tokens but no request metadata")

    if metadata.query_start_loc.shape[0] < num_requests + 1:
        raise RuntimeError(
            "TurboQuant decode metadata has fewer query offsets than requests"
        )

    query_start_loc = metadata.query_start_loc[: num_requests + 1]
    query_lens = query_start_loc[1:] - query_start_loc[:-1]
    row_starts = module.torch.repeat_interleave(
        query_start_loc[:-1], query_lens, output_size=num_tokens
    )
    offsets = module.torch.arange(
        num_tokens,
        device=metadata.seq_lens.device,
        dtype=metadata.seq_lens.dtype,
    ) - row_starts
    seq_lens = module.torch.repeat_interleave(
        metadata.seq_lens - query_lens + 1,
        query_lens,
        output_size=num_tokens,
    ).add_(offsets).clamp_min_(1)
    return replace(
        metadata,
        seq_lens=seq_lens,
        block_table=metadata.block_table.repeat_interleave(
            query_lens, dim=0, output_size=num_tokens
        ),
        num_decodes=num_tokens,
        num_decode_tokens=num_tokens,
    )


def _normalize_pure_decode(metadata):
    if (
        metadata.is_prefill
        and metadata.num_decode_tokens == metadata.num_actual_tokens
    ):
        return replace(metadata, is_prefill=False)
    return metadata


def _has_continuation(metadata) -> bool:
    qsl = metadata.query_start_loc_cpu
    seq_lens = metadata.seq_lens_cpu
    if qsl is None or seq_lens is None:
        return False
    count = min(seq_lens.numel(), max(0, qsl.numel() - 1))
    return bool(
        count
        and (
            qsl[1 : count + 1] - qsl[:count] != seq_lens[:count]
        ).any().item()
    )


def _install(module) -> None:
    cls = module.TurboQuantAttentionImpl
    builder = module.TurboQuantMetadataBuilder
    if getattr(cls, "_control_mtp_spec_verify", False):
        return
    if not {"_decode_attention", "_ensure_on_device", "_prefill_attention"} <= set(
        cls.forward.__code__.co_names
    ):
        raise RuntimeError(
            "TurboQuant MTP spec-verify patch does not support this vLLM version"
        )

    original_builder_init = builder.__init__
    original_build = builder.build
    original_decode_attention = cls._decode_attention
    original_prefill_attention = cls._prefill_attention
    original_reserve_workspace = builder._reserve_workspace
    original_build_for_cudagraph_capture = builder.build_for_cudagraph_capture

    @wraps(original_builder_init)
    def builder_init(self, *args, **kwargs):
        original_builder_init(self, *args, **kwargs)
        self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)

    @wraps(original_build)
    def build(self, *args, **kwargs):
        return _normalize_pure_decode(original_build(self, *args, **kwargs))

    @wraps(original_reserve_workspace)
    def reserve_workspace(self):
        # Keep vLLM #44053's native reservation, then add room for K+1 verify
        # rows because the upstream reservation counts requests, not tokens.
        original_reserve_workspace(self)
        speculative_config = self.vllm_config.speculative_config
        speculative_tokens = int(
            getattr(speculative_config, "num_speculative_tokens", 0) or 0
        )
        if speculative_tokens <= 0 or not module.is_workspace_manager_initialized():
            return
        scheduler = self.vllm_config.scheduler_config
        model = self.vllm_config.model_config
        parallel = self.vllm_config.parallel_config
        verify_tokens = scheduler.max_num_seqs * (speculative_tokens + 1)
        module.current_workspace_manager().get_simultaneous(
            (
                (
                    verify_tokens,
                    model.get_num_attention_heads(parallel),
                    self.vllm_config.attention_config.tq_max_kv_splits_for_cuda_graph,
                    self.kv_cache_spec.head_size + 1,
                ),
                module.torch.float32,
            ),
            (
                (
                    verify_tokens,
                    model.get_num_attention_heads(parallel),
                    self.kv_cache_spec.head_size,
                ),
                model.dtype,
            ),
            (
                (verify_tokens, model.get_num_attention_heads(parallel)),
                module.torch.float32,
            ),
        )

    @wraps(original_build_for_cudagraph_capture)
    def build_for_cudagraph_capture(self, common_attn_metadata):
        # vLLM #43747: never let the continuation path fall back to a GPU
        # .tolist() while CUDA graph capture is active.
        metadata = original_build_for_cudagraph_capture(self, common_attn_metadata)
        if metadata.seq_lens_cpu is None:
            metadata.seq_lens_cpu = module.torch.ones(
                metadata.seq_lens.shape[0],
                dtype=metadata.seq_lens.dtype,
                device="cpu",
            )
        if metadata.query_start_loc_cpu is None:
            metadata.query_start_loc_cpu = metadata.query_start_loc.to("cpu")
        return metadata

    @wraps(original_prefill_attention)
    def prefill_attention(
        self,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        Pi,
        centroids,
        PiT=None,
        layer=None,
    ):
        # vLLM #46461: max_query_len == max_seq_len is not sufficient when
        # first-chunk and continuation requests coexist. Force the correct
        # continuation path without mutating shared metadata.
        if (
            module._HAS_FLASH_ATTN
            and attn_metadata.max_query_len == attn_metadata.max_seq_len
            and _has_continuation(attn_metadata)
        ):
            attn_metadata = replace(
                attn_metadata, max_seq_len=attn_metadata.max_seq_len + 1
            )

        # vLLM #43747 defense-in-depth. Capture output is used only to build
        # the graph; real continuation attention must execute outside capture.
        if (
            attn_metadata.max_query_len != attn_metadata.max_seq_len
            and module.torch.cuda.is_current_stream_capturing()
        ):
            return module.torch.zeros_like(query)

        return original_prefill_attention(
            self,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            Pi,
            centroids,
            PiT,
            layer,
        )

    @wraps(original_decode_attention)
    def decode_attention(
        self,
        query,
        kv_cache,
        attn_metadata,
        Pi,
        centroids,
        PiT=None,
        layer=None,
    ):
        attn_metadata = _expand_mtp_decode_metadata(
            module, attn_metadata, query.shape[0]
        )
        return original_decode_attention(
            self,
            query,
            kv_cache,
            attn_metadata,
            Pi,
            centroids,
            PiT,
            layer,
        )

    # vLLM #43747: only single-token uniform decode is safe for FULL graphs;
    # MTP verification and mixed/prefill batches stay PIECEWISE.
    builder._cudagraph_support = (
        module.AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
    )
    builder.__init__ = builder_init
    builder.build = build
    builder._reserve_workspace = reserve_workspace
    builder.build_for_cudagraph_capture = build_for_cudagraph_capture
    cls._prefill_attention = prefill_attention
    cls._decode_attention = decode_attention
    cls._control_mtp_spec_verify = True


def apply() -> None:
    import vllm.v1.attention.backends.turboquant_attn as module

    _install(module)
