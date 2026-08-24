# No upstream PR; local diagnostic fallback validates descriptors, disables mmap pinning, and replaces async DMA with device-synchronized per-copy cudaMemcpy.
from __future__ import annotations

from collections.abc import Sequence
from functools import wraps
from threading import local


def _validate_copy_descriptors(
    src_ptrs: Sequence[int],
    dst_ptrs: Sequence[int],
    sizes: Sequence[int],
    src_ranges: Sequence[tuple[int, int]],
    dst_ranges: Sequence[tuple[int, int]],
) -> None:
    if not (len(src_ptrs) == len(dst_ptrs) == len(sizes)):
        raise RuntimeError("unsafe native KV offload: descriptor lengths differ")
    for index, (src, dst, size) in enumerate(zip(src_ptrs, dst_ptrs, sizes)):
        src, dst, size = int(src), int(dst), int(size)
        if size <= 0:
            raise RuntimeError(
                f"unsafe native KV offload descriptor {index}: invalid size {size}"
            )
        if not any(start <= src and src + size <= end for start, end in src_ranges):
            raise RuntimeError(
                f"unsafe native KV offload descriptor {index}: source is out of bounds"
            )
        if not any(start <= dst and dst + size <= end for start, end in dst_ranges):
            raise RuntimeError(
                f"unsafe native KV offload descriptor {index}: destination is out of bounds"
            )


def _install(module, cuda_rt_library) -> None:
    cls = module.SingleDirectionOffloadingHandler
    if getattr(cls, "_control_safe_copy", False):
        return
    transfer_names = set(cls.transfer_async.__code__.co_names)
    uses_instance_copy = "_swap_blocks_batch" in transfer_names
    uses_module_copy = {"ops", "swap_blocks_batch"} <= transfer_names
    if not uses_instance_copy and not uses_module_copy:
        raise RuntimeError("safe KV offload patch does not support this vLLM version")

    original_init = cls.__init__
    original_transfer_async = cls.transfer_async
    active_handler = local()

    def logical_row_ranges(tensors):
        ranges = []
        for tensor in tensors:
            start = tensor.data_ptr()
            element_size = tensor.element_size()
            row_bytes = tensor.shape[1] * element_size
            row_stride = tensor.stride(0) * element_size
            ranges.extend(
                (start + row * row_stride, start + row * row_stride + row_bytes)
                for row in range(tensor.shape[0])
            )
        return ranges

    @wraps(original_init)
    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        src_ranges = logical_row_ranges(self.src_tensors)
        dst_ranges = logical_row_ranges(self.dst_tensors)
        cudart = cuda_rt_library()

        def safe_copy(src_ptrs, dst_ptrs, sizes, **_kwargs):
            src, dst, counts = src_ptrs.tolist(), dst_ptrs.tolist(), sizes.tolist()
            _validate_copy_descriptors(src, dst, counts, src_ranges, dst_ranges)
            cudart.cudaDeviceSynchronize()
            for src_ptr, dst_ptr, count in zip(src, dst, counts):
                cudart.cudaMemcpy(dst_ptr, src_ptr, count)
            cudart.cudaDeviceSynchronize()

        self._control_safe_copy_fn = safe_copy
        if uses_instance_copy:
            self._swap_blocks_batch = safe_copy

    if uses_module_copy:
        original_ops = module.ops

        class SafeOps:
            def __getattr__(self, name):
                return getattr(original_ops, name)

            def swap_blocks_batch(self, *args, **kwargs):
                handler = getattr(active_handler, "value", None)
                if handler is None:
                    raise RuntimeError("safe KV copy called outside an offload transfer")
                return handler._control_safe_copy_fn(*args, **kwargs)

        @wraps(original_transfer_async)
        def transfer_async(self, *args, **kwargs):
            active_handler.value = self
            try:
                return original_transfer_async(self, *args, **kwargs)
            finally:
                del active_handler.value

        module.ops = SafeOps()
        cls.transfer_async = transfer_async

    def skip_mmap_pin(region):
        module.logger.warning(
            "Safe KV offload patch: leaving %.2f GB mmap unpinned",
            region.total_size_bytes / 1e9,
        )

    module.pin_mmap_region = skip_mmap_pin
    cls.__init__ = init
    cls._control_safe_copy = True


def apply() -> None:
    import vllm.v1.kv_offload.cpu.gpu_worker as module
    from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

    _install(module, CudaRTLibrary)
