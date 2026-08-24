# PRs: https://github.com/vllm-project/vllm/pull/51731 and https://github.com/vllm-project/vllm/pull/49252; partial v0.27.1 port adds local rejection/descriptor plumbing, omits async rollback, and its legacy-runner rewind hook is inactive in this install.
"""Recover native CPU KV load rejection without corrupting hybrid state.

Hybrid rewind follows https://github.com/vllm-project/vllm/pull/51731.
The V2 backward-counter fix follows https://github.com/vllm-project/vllm/issues/49250.
CUDA faults are deliberately not caught: only failures detected before DMA launch
or explicitly returned as ``TransferResult(success=False)`` are recoverable.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import wraps


NAME = "native_kv_offload_hybrid_recovery"


class RecoverableKVLoadError(RuntimeError):
    pass


@dataclass(frozen=True)
class _Rows:
    base: int
    count: int
    stride: int
    size: int

    def contains(self, ptr: int, size: int) -> bool:
        offset = ptr - self.base
        if offset < 0 or size <= 0 or self.stride <= 0:
            return False
        row, within = divmod(offset, self.stride)
        return row < self.count and within + size <= self.size


def _rows(tensor) -> _Rows:
    element_size = tensor.element_size()
    return _Rows(
        tensor.data_ptr(),
        tensor.shape[0],
        tensor.stride(0) * element_size,
        tensor.shape[1] * element_size,
    )


def _validate_descriptors(src_ptrs, dst_ptrs, sizes, src_rows, dst_rows) -> None:
    src, dst, counts = src_ptrs.tolist(), dst_ptrs.tolist(), sizes.tolist()
    if not (len(src) == len(dst) == len(counts)):
        raise RecoverableKVLoadError("descriptor lengths differ")
    for index, (src_ptr, dst_ptr, size) in enumerate(zip(src, dst, counts)):
        src_ptr, dst_ptr, size = int(src_ptr), int(dst_ptr), int(size)
        if not any(rows.contains(src_ptr, size) for rows in src_rows):
            raise RecoverableKVLoadError(f"source descriptor {index} is out of bounds")
        if not any(rows.contains(dst_ptr, size) for rows in dst_rows):
            raise RecoverableKVLoadError(
                f"destination descriptor {index} is out of bounds"
            )


def _find_longest_valid_kv_prefix(
    self, block_ids_by_group, invalid_block_ids, max_num_computed_tokens
):
    coordinator = self.kv_cache_manager.coordinator
    managers = coordinator.single_type_managers
    if len(block_ids_by_group) != len(managers):
        raise RuntimeError("hybrid KV block groups do not match cache managers")

    alignment = coordinator.scheduler_block_size
    candidate = max_num_computed_tokens // alignment * alignment
    missing_prefixes = []
    for block_ids in block_ids_by_group:
        missing_prefix = [0]
        for block_id in block_ids:
            missing_prefix.append(
                missing_prefix[-1]
                + (block_id <= 0 or block_id in invalid_block_ids)
            )
        missing_prefixes.append(missing_prefix)

    while candidate > 0:
        for manager, block_ids, missing_prefix in zip(
            managers, block_ids_by_group, missing_prefixes, strict=True
        ):
            block_size = manager.block_size
            first = max(0, manager.get_num_skipped_tokens(candidate) // block_size)
            end = (candidate + block_size - 1) // block_size
            if end > len(block_ids) or missing_prefix[end] != missing_prefix[first]:
                candidate -= alignment
                break
        else:
            return candidate
    return 0


def _update_requests_with_invalid_blocks(
    self, requests, invalid_block_ids, num_scheduled_tokens, evict_blocks=True
):
    affected_req_ids = set()
    total_affected_tokens = 0
    blocks_to_evict = set()
    marked_invalid_block_ids = set()
    managers = self.kv_cache_manager.coordinator.single_type_managers

    for request in requests:
        req_id = request.request_id
        block_ids_by_group = self.kv_cache_manager.get_block_ids(req_id)
        req_num_computed_tokens = request.num_computed_tokens - num_scheduled_tokens.get(
            req_id, 0
        )
        request_invalid = set()
        for manager, block_ids in zip(managers, block_ids_by_group, strict=True):
            count = (req_num_computed_tokens + manager.block_size - 1) // manager.block_size
            request_invalid.update(
                block_id
                for block_id in block_ids[:count]
                if block_id in invalid_block_ids
            )
        if not request_invalid:
            continue

        owned_invalid = request_invalid - marked_invalid_block_ids
        marked_invalid_block_ids.update(request_invalid)
        if not owned_invalid:
            total_affected_tokens += request.num_computed_tokens - req_num_computed_tokens
            request.num_computed_tokens = req_num_computed_tokens
        else:
            rewind = self._find_longest_valid_kv_prefix(
                block_ids_by_group, owned_invalid, req_num_computed_tokens
            )
            request.num_computed_tokens = rewind
            total_affected_tokens += req_num_computed_tokens - rewind
            if evict_blocks:
                blocks_to_evict.update(request_invalid)
                for manager, block_ids in zip(
                    managers, block_ids_by_group, strict=True
                ):
                    first = rewind // manager.block_size
                    blocks_to_evict.update(
                        block_id for block_id in block_ids[first:] if block_id > 0
                    )
        affected_req_ids.add(req_id)

    return affected_req_ids, total_affected_tokens, blocks_to_evict


def apply() -> None:
    import vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker as worker
    import vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector as connector
    import vllm.v1.core.sched.scheduler as scheduler
    import vllm.v1.kv_offload.cpu.gpu_worker as gpu_worker
    import vllm.v1.worker.gpu.model_runner as model_runner
    from vllm.v1.kv_offload.base import GPULoadStoreSpec

    handler_cls = gpu_worker.SingleDirectionOffloadingHandler
    if getattr(handler_cls, "_control_hybrid_recovery", False):
        return

    original_handler_init = handler_cls.__init__

    @wraps(original_handler_init)
    def handler_init(self, *args, **kwargs):
        original_handler_init(self, *args, **kwargs)
        original_copy = self._swap_blocks_batch
        src_rows = tuple(_rows(tensor) for tensor in self.src_tensors)
        dst_rows = tuple(_rows(tensor) for tensor in self.dst_tensors)

        def checked_copy(src_ptrs, dst_ptrs, sizes, **copy_kwargs):
            _validate_descriptors(src_ptrs, dst_ptrs, sizes, src_rows, dst_rows)
            return original_copy(src_ptrs, dst_ptrs, sizes, **copy_kwargs)

        self._swap_blocks_batch = checked_copy

    connector_worker_cls = worker.OffloadingConnectorWorker
    original_worker_init = connector_worker_cls.__init__

    @wraps(original_worker_init)
    def worker_init(self, *args, **kwargs):
        original_worker_init(self, *args, **kwargs)
        self._control_failed_load_jobs = set()
        self._control_load_block_ids = {}
        self._control_invalid_block_ids = set()

    def start_kv_transfers(self, metadata):
        assert self.worker is not None
        for job_id, src_spec, dst_spec in self._unsubmitted_store_jobs:
            assert isinstance(src_spec, GPULoadStoreSpec)
            try:
                success = self.worker.submit_store(job_id, src_spec, dst_spec)
            except RecoverableKVLoadError as error:
                raise RuntimeError(
                    f"native KV store rejected before DMA: {error}"
                ) from error
            if not success:
                raise RuntimeError("native KV store was rejected before DMA")
        self._unsubmitted_store_jobs.clear()

        for job_id, entry in metadata.load_jobs.items():
            self._load_jobs[job_id] = entry.req_id
            assert isinstance(entry.dst_spec, GPULoadStoreSpec)
            block_ids = {
                int(block_id) for block_id in entry.dst_spec.block_ids if block_id > 0
            }
            if not block_ids:
                raise RuntimeError("native KV load has no recoverable destination blocks")
            self._control_load_block_ids[job_id] = block_ids
            try:
                success = self.worker.submit_load(job_id, entry.src_spec, entry.dst_spec)
            except RecoverableKVLoadError as error:
                gpu_worker.logger.warning(
                    "Native KV load %d rejected before DMA; recomputing request %s: %s",
                    job_id,
                    entry.req_id,
                    error,
                )
                success = False
            if not success:
                self._control_failed_load_jobs.add(job_id)

    def get_finished(self, finished_req_ids):
        assert self.worker is not None
        finished_recving = set()
        results = self.worker.get_finished()
        rejected = self._control_failed_load_jobs
        self._control_failed_load_jobs = set()

        def finish(job_id, success, transfer_size=None, transfer_time=None):
            is_load = job_id in self._load_jobs
            if not success:
                if not is_load:
                    raise RuntimeError("native KV store DMA failed")
                self._control_invalid_block_ids.update(
                    self._control_load_block_ids[job_id]
                )
            elif transfer_time is not None and transfer_size is not None:
                stats = self._connector_worker_meta.transfer_stats
                (stats.load if is_load else stats.store).record(
                    transfer_size, transfer_time
                )
            self._connector_worker_meta.mark_completed(job_id)
            req_id = self._load_jobs.pop(job_id, None)
            self._control_load_block_ids.pop(job_id, None)
            if req_id is not None:
                finished_recving.add(req_id)

        for result in results:
            finish(
                result.job_id,
                result.success,
                result.transfer_size,
                result.transfer_time,
            )
        for job_id in rejected:
            finish(job_id, False)
        return set(), finished_recving

    def get_load_errors(self):
        errors = self._control_invalid_block_ids
        self._control_invalid_block_ids = set()
        return errors

    def connector_load_errors(self):
        assert self.connector_worker is not None
        return self.connector_worker.get_block_ids_with_load_errors()

    runner_cls = model_runner.GPUModelRunner
    original_update_requests = runner_cls.update_requests

    @wraps(original_update_requests)
    def update_requests(self, scheduler_output):
        reqs = scheduler_output.scheduled_cached_reqs
        values = self.req_states.num_computed_tokens_np
        rewound = False
        for req_id, num_computed_tokens in zip(
            reqs.req_ids, reqs.num_computed_tokens
        ):
            req_index = self.req_states.req_id_to_index[req_id]
            if num_computed_tokens < values[req_index]:
                self.req_states.num_computed_tokens.stage_write_elem(
                    req_index, num_computed_tokens
                )
                rewound = True
        if rewound:
            self.req_states.num_computed_tokens.apply_write()
        return original_update_requests(self, scheduler_output)

    handler_cls.__init__ = handler_init
    handler_cls._control_hybrid_recovery = True
    connector_worker_cls.__init__ = worker_init
    connector_worker_cls.start_kv_transfers = start_kv_transfers
    connector_worker_cls.get_finished = get_finished
    connector_worker_cls.get_block_ids_with_load_errors = get_load_errors
    connector.OffloadingConnector.get_block_ids_with_load_errors = (
        connector_load_errors
    )
    scheduler.Scheduler._find_longest_valid_kv_prefix = (
        _find_longest_valid_kv_prefix
    )
    scheduler.Scheduler._update_requests_with_invalid_blocks = (
        _update_requests_with_invalid_blocks
    )
    runner_cls.update_requests = update_requests
    gpu_worker.logger.info(
        "Native hybrid KV recovery enabled: async DMA retained; "
        "pre-launch rejection recomputes only the affected request"
    )


if __name__ == "__main__":
    rows = _Rows(100, 2, 32, 24)
    assert rows.contains(100, 24)
    assert rows.contains(132, 24)
    assert not rows.contains(124, 16)
    assert not rows.contains(164, 1)
