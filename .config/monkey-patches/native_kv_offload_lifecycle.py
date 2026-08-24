# PR: https://github.com/vllm-project/vllm/pull/49891; v0.27.1 runtime port extends only missing final block IDs, adds compatibility checks, and preserves installed async copies.
"""Keep native KV-offload keys and final GPU block IDs in lockstep.

Ports https://github.com/vllm-project/vllm/commit/64a8e89b1f45005cf7564155cb96ea34070aad67
without replacing asynchronous copies.
The installed scheduler already submits final stores before manager finalization.
"""

from __future__ import annotations

import inspect
import textwrap
from functools import wraps
from itertools import islice


NAME = "native_kv_offload_lifecycle"


def _bounded_hashes(hashes, hashes_per_chunk, block_count, blocks_per_chunk, done):
    max_chunks = block_count // blocks_per_chunk
    start = hashes_per_chunk * done + hashes_per_chunk - 1
    end = max_chunks * hashes_per_chunk
    return islice(hashes, start, end, hashes_per_chunk)


def _patch_finished_source(source: str) -> str:
    old = "req_status.update_offload_keys()"
    if source.count(old) != 1:
        raise RuntimeError(f"{NAME} does not support this request_finished source")
    return source.replace(old, "req_status.update_offload_keys(limit_by_block_ids=True)")


def apply() -> None:
    import vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler as scheduler
    import vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector as connector

    state_cls = scheduler.RequestOffloadState
    connector_cls = connector.OffloadingConnector
    if getattr(state_cls, "_control_bounded_offload_keys", False):
        return

    build_source = inspect.getsource(scheduler.OffloadingConnectorScheduler.build_connector_meta)
    if build_source.find("_build_store_jobs") > build_source.find(
        "manager.on_request_finished"
    ):
        raise RuntimeError(f"{NAME} requires final stores before manager finalization")

    def update_offload_keys(self, limit_by_block_ids=False) -> None:
        for group_config, group_state in zip(
            self.config.kv_group_configs, self.group_states
        ):
            start = (
                group_config.hashes_per_chunk * len(group_state.offload_keys)
                + group_config.hashes_per_chunk
                - 1
            )
            hashes = islice(
                self.req.block_hashes,
                start,
                None,
                group_config.hashes_per_chunk,
            )
            if limit_by_block_ids:
                blocks_per_chunk = (
                    group_config.tokens_per_chunk // group_config.tokens_per_block
                )
                hashes = _bounded_hashes(
                    self.req.block_hashes,
                    group_config.hashes_per_chunk,
                    len(group_state.block_ids),
                    blocks_per_chunk,
                    len(group_state.offload_keys),
                )
            for block_hash in hashes:
                group_state.offload_keys.append(
                    scheduler.make_offload_key(block_hash, group_config.group_idx)
                )

    original_finished = scheduler.OffloadingConnectorScheduler.request_finished
    source = _patch_finished_source(textwrap.dedent(inspect.getsource(original_finished)))
    namespace = dict(original_finished.__globals__)
    exec(source, namespace)
    bounded_finished = namespace[original_finished.__name__]

    @wraps(bounded_finished)
    def request_finished(self, request, final_block_ids=None):
        req_status = self._req_status.get(request.request_id)
        if req_status is not None and final_block_ids is not None:
            if len(final_block_ids) != len(req_status.group_states):
                raise RuntimeError("KV-offload final block groups do not match")
            for group_state, block_ids in zip(
                req_status.group_states, final_block_ids
            ):
                if len(group_state.block_ids) < len(block_ids):
                    group_state.block_ids.extend(
                        block_ids[len(group_state.block_ids) :]
                    )
        return bounded_finished(self, request)

    def connector_finished(self, request, block_ids):
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished(request, (block_ids,))

    def connector_finished_all(self, request, block_ids):
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished(request, block_ids)

    state_cls.update_offload_keys = update_offload_keys
    state_cls._control_bounded_offload_keys = True
    scheduler.OffloadingConnectorScheduler.request_finished = request_finished
    connector_cls.request_finished = connector_finished
    connector_cls.request_finished_all_groups = connector_finished_all


if __name__ == "__main__":
    assert list(_bounded_hashes(range(12), 2, 6, 3, 0)) == [1, 3]
