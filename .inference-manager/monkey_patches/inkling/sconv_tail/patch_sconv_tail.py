"""Backport vLLM #69181, b8596d0: tail-only Inkling2 sconv state on SM12x TP1."""
from __future__ import annotations

import inspect
import tempfile
import textwrap
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, ClassVar

from vllm.utils.math_utils import cdiv
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager, SlidingWindowManager

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.kv_cache_interface import KVCacheGroup, ManagerConfig
    from vllm.v1.request import Request

TARGET_PACKAGES = {"vllm": "0.34.0rc1.dev1205+g8d5e012ab"}
PATCH_VERSION = "1"

class InklingSconvTailManager(DFlashSlidingWindowManager):
    """Conv-state cache backing each step's trailing window and the blocks a
    prefix hit can resume from.

    The sconv kernels read earlier steps' taps only for the `W - 1` positions
    before a step's first token; taps inside the step come from `x`. Like the
    DFlash drafter KV, allocations back blocks from `num_tokens - W` on and
    leave lower ones null (the kernels skip null-block stores), so a prefill
    chunk holds one tail instead of `W - 1 + max_in_flight_tokens` positions.

    Prefix hits stay plain sliding window: a hit at `h` reads `[h - W + 1, h)`.
    Under sparse retention the other sliding-window groups only keep the tails
    ending on the replay boundaries and the shared-prefix junction, floored to
    the hit alignment (`SlidingWindowManager.reachable_block_mask`); those
    blocks are backed here too. The prompt length arrives via
    `remove_skipped_blocks` before each allocation and the junction via
    `cache_blocks`, so a junction inside a request's first chunk is not backed.
    """

    # Resend and full-prompt replay boundaries plus one shared-prefix junction.
    NUM_BOUNDARIES: ClassVar[int] = 3

    # Plain sliding-window hits and retention, not DFlash's end-of-request ones.
    # audit: purpose=patch.transform; effects=unknown; role=internal
    @classmethod
    def find_longest_cache_hit(cls, *args, **kwargs):
        return super(DFlashSlidingWindowManager, cls).find_longest_cache_hit(
            *args, **kwargs
        )

    # audit: purpose=patch.transform; effects=unknown; role=internal
    @classmethod
    def reachable_block_mask(cls, *args, **kwargs):
        return super(DFlashSlidingWindowManager, cls).reachable_block_mask(
            *args, **kwargs
        )

    # audit: purpose=patch.transform; effects=unknown; role=internal
    @classmethod
    def max_admission_blocks(
        cls,
        config: ManagerConfig,
        block_size: int,
        max_in_flight_tokens: int,
        max_model_len: int,
    ) -> int | None:
        params = config.params
        assert isinstance(params, DFlashSlidingWindowManager.Params)
        tails = super().max_admission_blocks(
            config, block_size, max_in_flight_tokens, max_model_len
        )
        window_blocks = SlidingWindowManager.max_admission_blocks(
            config,
            block_size,
            max_in_flight_tokens + params.num_lookahead_tokens,
            max_model_len,
        )
        assert tails is not None and window_blocks is not None
        need = cdiv(params.sliding_window - 1, block_size)
        return min(window_blocks, tails + cls.NUM_BOUNDARIES * need)

    # audit: purpose=patch.transform; effects=pure; role=internal
    def __init__(self, kv_cache_group: KVCacheGroup, **kwargs) -> None:
        super().__init__(kv_cache_group, **kwargs)
        assert not self.enable_caching or self.retention_interval == 0
        params = self.manager_config.params
        assert isinstance(params, SlidingWindowManager.Params)
        self._boundary_need = cdiv(params.sliding_window - 1, self.block_size)
        # req_id -> indices of blocks below the tail that a prefix hit reads.
        self._boundary_blocks: dict[str, set[int]] = {}

    # audit: purpose=patch.transform; effects=unknown; role=internal
    def _note_boundaries(self, request_id: str, positions: Iterable[int]) -> None:
        align = self.cache_hit_alignment_tokens
        blocks = self._boundary_blocks.setdefault(request_id, set())
        for position in positions:
            end = position // align * align // self.block_size
            blocks.update(range(max(end - self._boundary_need, 0), end))

    # audit: purpose=patch.transform; effects=unknown; role=internal
    def remove_skipped_blocks(
        self,
        request_id: str,
        processed_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        if num_prompt_tokens is not None and self.enable_caching:
            from vllm.v1.core.kv_cache_coordinator import replay_boundaries

            self._note_boundaries(
                request_id,
                replay_boundaries(
                    num_prompt_tokens, self.block_pool.num_hash_lookahead_tokens
                ),
            )
        super().remove_skipped_blocks(
            request_id, processed_computed_tokens, num_prompt_tokens
        )

    # audit: purpose=patch.transform; effects=unknown; role=internal
    def cache_blocks(self, request: Request, *args, **kwargs) -> None:
        if request.shared_prefix_boundary:
            self._note_boundaries(request.request_id, (request.shared_prefix_boundary,))
        super().cache_blocks(request, *args, **kwargs)

    # audit: purpose=patch.transform; effects=unknown; role=internal
    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: Sequence[KVCacheBlock],
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
        prefill_end: int = 0,
    ) -> int:
        num_blocks = super().get_num_blocks_to_allocate(
            request_id,
            num_tokens,
            new_computed_blocks,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            apply_admission_cap=apply_admission_cap,
            prefill_end=prefill_end,
        )
        boundary = self._boundary_blocks.get(request_id)
        if not boundary:
            return num_blocks
        # The base counts the tail only; add boundary blocks below it.
        start = len(self.req_to_blocks.get(request_id, ()))
        if request_id not in self.num_cached_block:
            start += len(new_computed_blocks)
        tail_start = self._num_unbacked_leading_blocks(num_tokens_main_model)
        end = min(tail_start, cdiv(num_tokens, self.block_size))
        num_blocks += sum(start <= j < end for j in boundary)
        if apply_admission_cap and self.max_admission_blocks_per_request is not None:
            num_blocks = min(num_blocks, self.max_admission_blocks_per_request)
        return num_blocks

    # audit: purpose=patch.transform; effects=unknown; role=internal
    def allocate_new_blocks(
        self, request_id: str, num_tokens: int, num_tokens_main_model: int
    ) -> list[KVCacheBlock]:
        assert request_id not in self._partial_hit_reqs
        req_blocks = self.req_to_blocks[request_id]
        start, end = len(req_blocks), cdiv(num_tokens, self.block_size)
        if end <= start:
            return []
        tail_start = self._num_unbacked_leading_blocks(num_tokens_main_model)
        boundary = self._boundary_blocks.get(request_id, ())
        backed = [j >= tail_start or j in boundary for j in range(start, end)]
        fresh = iter(self.block_pool.get_new_blocks(sum(backed)))
        new_blocks = [next(fresh) if b else self._null_block for b in backed]
        req_blocks.extend(new_blocks)
        if self._record_new_block_ids:
            self.new_block_ids.extend(b.block_id for b in new_blocks if not b.is_null)
        return new_blocks

    # audit: purpose=patch.transform; effects=unknown; role=internal
    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        self._boundary_blocks.pop(request_id, None)
        return super().pop_blocks_for_free(request_id)


# audit: purpose=patch.transform; effects=state; role=entrypoint
def apply():
    from vllm.distributed import get_tensor_model_parallel_world_size
    from vllm.platforms import current_platform
    import vllm.models.inkling2.nvidia.model as model
    import vllm.models.inkling2.nvidia.ops.sconv as sconv

    if getattr(model, '_im_sconv_tail', False):
        return
    original_kernel = sconv._conv
    source = textwrap.dedent(inspect.getsource(original_kernel.fn))
    old = 'tl.store(dst, cur, mask=tc_mask & valid[:, None])'
    new = 'tl.store(dst, cur, mask=tc_mask & (valid & (slot >= N))[:, None])'
    if source.count(old) != 1:
        raise RuntimeError('inkling sconv tail: unsupported Triton kernel')
    generated = tempfile.NamedTemporaryFile(mode='w', prefix='inkling-sconv-tail-', suffix='.py', delete=False)
    generated.write(source.replace(old, new))
    generated.close()
    namespace = dict(original_kernel.fn.__globals__)
    exec(compile(source.replace(old, new), generated.name, 'exec'), namespace)
    kernel = namespace['_conv']
    original_state = model.InklingConvState

    class TailConvState(original_state):
        # audit: purpose=patch.transform; effects=unknown; role=internal
        def get_kv_cache_config(self, vllm_config):
            original = super().get_kv_cache_config(vllm_config)
            cache = vllm_config.cache_config
            if (current_platform.is_device_capability_family(120)
                    and get_tensor_model_parallel_world_size() == 1
                    and (not cache.enable_prefix_caching
                         or cache.prefix_cache_retention_interval == 0)):
                return InklingSconvTailManager.layer_config(
                    original.spec, sliding_window=self.sliding_window,
                    num_speculative_tokens=vllm_config.num_speculative_tokens,
                    max_in_flight_steps=vllm_config.max_concurrent_batches,
                    num_lookahead_tokens=vllm_config.num_lookahead_tokens,
                )
            return original

    sconv._conv = kernel
    model.InklingConvState = TailConvState
    model._im_sconv_tail = True
