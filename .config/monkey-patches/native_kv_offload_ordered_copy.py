# Fork PR: https://github.com/jasl/vllm/pull/32; no vLLM upstream PR for https://github.com/vllm-project/vllm/issues/49276; local no-rebuild port forces ordered cudaMemcpyAsync for every GPU-to-CPU offload, not only compact copies.
"""Avoid cuMemcpyBatchAsync for native GPU-to-CPU KV offload."""

from __future__ import annotations

from functools import wraps


def _install(module, runtime) -> None:
    if getattr(module, "_control_ordered_gpu_to_cpu_copy", False):
        return

    original_select = module._select_swap_blocks_fn

    def copy_ordered(
        src_ptrs,
        dst_ptrs,
        sizes,
        is_src_access_order_any=False,
    ) -> None:
        if is_src_access_order_any:
            raise RuntimeError("ordered GPU-to-CPU copy requires stream ordering")

        src, dst, counts = src_ptrs.tolist(), dst_ptrs.tolist(), sizes.tolist()
        if not (len(src) == len(dst) == len(counts)) or any(
            int(count) <= 0 for count in counts
        ):
            raise RuntimeError("invalid ordered native KV copy descriptors")

        stream = module.current_platform.current_stream().cuda_stream
        # ponytail: Python submission overhead; use an upstream native
        # per-copy switch when vLLM exposes one.
        for index, (src_ptr, dst_ptr, count) in enumerate(zip(src, dst, counts)):
            (error,) = runtime.cudaMemcpyAsync(
                int(dst_ptr),
                int(src_ptr),
                int(count),
                runtime.cudaMemcpyKind.cudaMemcpyDefault,
                stream,
            )
            if error != runtime.cudaError_t.cudaSuccess:
                raise RuntimeError(
                    f"cudaMemcpyAsync failed at index {index}: "
                    f"{error.name} ({error.value})"
                )

    @wraps(original_select)
    def select_swap_blocks_fn(kv_cache_groups_data_refs, gpu_to_cpu):
        if not gpu_to_cpu:
            return original_select(kv_cache_groups_data_refs, gpu_to_cpu)
        return copy_ordered

    module._select_swap_blocks_fn = select_swap_blocks_fn
    module._control_ordered_gpu_to_cpu_copy = True


def apply() -> None:
    import vllm.v1.kv_offload.cpu.gpu_worker as module

    if not module.current_platform.is_cuda():
        return

    from cuda.bindings import runtime

    _install(module, runtime)
    module.logger.info(
        "Native GPU-to-CPU KV offload uses ordered cudaMemcpyAsync; "
        "async stream/event lifecycle retained"
    )
