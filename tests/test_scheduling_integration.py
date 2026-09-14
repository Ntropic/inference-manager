"""Real admission/executor/resource/scheduler wiring with fake native processes."""

from __future__ import annotations

import asyncio
import threading
from contextlib import suppress
from types import ModuleType, SimpleNamespace

import pytest
from test_admission import service_harness

from inference_manager import backend as backend_module
from inference_manager.contracts import OffloadMode, Resources


def harness(tmp_path, monkeypatch, *, residual=1.0, host=64.0, concurrency=1):
    admission = service_harness(tmp_path, monkeypatch)
    manager = admission.backend
    manager.calibration.close()  # Explicit fixture budgets; no profiling/driver calls.
    children, actions = [], []
    launch, stop = backend_module.launch_child, backend_module.stop_child

    def tracked_launch(config, plugin):
        child = launch(config, plugin)
        children.append(child)
        actions.append(("load", plugin.NAME, child.pid))
        return child

    def tracked_stop(child):
        actions.append(("stop", "", child.pid))
        stop(child)

    monkeypatch.setattr(backend_module, "launch_child", tracked_launch)
    monkeypatch.setattr(backend_module, "stop_child", tracked_stop)
    monkeypatch.setattr("inference_manager.backend.host_available_gib", lambda: host)
    text = manager.backends["vllm"]
    text.offload_modes = lambda *_args: (
        OffloadMode(
            "sleep-1",
            Resources((("GPU-A", 1.0),), 4.0),
            Resources((("GPU-A", 16.0),), 0.0),
        ),
    )

    def native(action, url):
        entry = next(entry for entry in manager.residents.values() if entry.url == url)
        actions.append((action, entry.record["name"], entry.child.pid))

    text.offload = lambda url, *_args: native("offload", url)
    text.resume_offload = lambda url, *_args: native("resume", url)
    images = ModuleType("fake_comfyui")
    vars(images).update(vars(text))
    images.NAME, images.MODEL_REQUIRED, images.OPENAI_API = "comfyui", False, False
    images.REQUIRE_EXPLICIT_BUDGET = True
    images.offload_modes = lambda *_args: ()
    manager.backends["comfyui"] = images

    def record(name):
        image = name == "images"
        estimates = {
            state: {"GPU-A": 18.0 if image else 12.0 if state == "idle" else 16.0}
            for state in ("startup", "idle", "active")
        }
        if not image:
            estimates.update(
                {"offloaded:sleep-1": {"GPU-A": 1.0}, "resume:sleep-1": {"GPU-A": 16.0}}
            )
        return {
            "name": name,
            "selector": name,
            "backend": "comfyui" if image else "vllm",
            "load_target": "" if image else "org/text",
            "gpu_ids": ["GPU-A"],
            "args": {},
            "offload_modes": [] if image else ["sleep-1"],
            "memory": {
                "concurrency": concurrency,
                "sharing_margin_gib": 2.0,
                "exclusivity": "none",
                "estimates": estimates,
                "require_explicit_budget": image,
                "service_budget_gib": {"GPU-A": 18.0} if image else {},
            },
        }

    admission.service.request_record = record

    def allocated(entry):
        if entry.child is None or entry.child.poll() is not None:
            return 0.0
        if entry.record["backend"] == "comfyui":
            return 18.0
        if entry.state == "offloaded":
            return residual
        return 12.0 if entry.state in {"idle", "offloading"} else 16.0

    def measure(pid, gpu_ids):
        with manager._child_lock:
            entry = next(
                (
                    entry
                    for entry in manager.residents.values()
                    if entry.child and entry.child.pid == pid
                ),
                None,
            )
            return {gpu: allocated(entry) if entry else None for gpu in gpu_ids}

    def inventory():
        with manager._child_lock:
            return {
                "devices": [
                    {
                        "uuid": "GPU-A",
                        "total_gib": 24.0,
                        "used_gib": sum(
                            allocated(entry) for entry in manager.residents.values()
                        ),
                    }
                ]
            }

    admission.reader.inventory, admission.reader.measure = inventory, measure
    admission.reader.host = lambda: host
    return SimpleNamespace(
        admission=admission, manager=manager, children=children, actions=actions
    )


async def close(fixture):
    for binding in tuple(fixture.admission.owned.values()):
        fixture.admission.complete(binding)
    await asyncio.wait_for(fixture.admission.close(), 1)
    fixture.manager.close()


def run(coroutine):
    async def bounded():
        await asyncio.wait_for(coroutine, 5)

    asyncio.run(bounded())


def test_offload_images_stop_then_resume_reuses_text_process(tmp_path, monkeypatch):
    fixture = harness(tmp_path, monkeypatch)

    async def exercise():
        admission, manager = fixture.admission, fixture.manager
        try:
            first = await admission.acquire("text")
            text = manager.residents[first.instance_id].child
            admission.complete(first)
            image = await admission.acquire("images", kind="job")
            image_child = manager.residents[image.instance_id].child
            assert manager.residents[first.instance_id].state == "offloaded"
            assert text.poll() is None and image_child.poll() is None
            assert len(fixture.children) == 2
            admission.complete(image)
            resumed = await admission.acquire("text")
            assert resumed.instance_id == first.instance_id
            assert manager.residents[resumed.instance_id].child is text
            assert (
                image_child.poll() == 0 and image.instance_id not in manager.residents
            )
            assert fixture.actions == [
                ("load", "vllm", text.pid),
                ("offload", "text", text.pid),
                ("load", "comfyui", image_child.pid),
                ("stop", "", image_child.pid),
                ("resume", "text", text.pid),
            ]
            admission.complete(resumed)
        finally:
            await close(fixture)

    run(exercise())


@pytest.mark.parametrize("residual,host,offloads", [(6.0, 64.0, 1), (1.0, 2.0, 0)])
def test_insufficient_release_or_host_capacity_stops_idle_text_before_images(
    tmp_path, monkeypatch, residual, host, offloads
):
    fixture = harness(tmp_path, monkeypatch, residual=residual, host=host)

    async def exercise():
        try:
            text = await fixture.admission.acquire("text")
            child = fixture.manager.residents[text.instance_id].child
            fixture.admission.complete(text)
            image = await fixture.admission.acquire("images", kind="job")
            assert (
                child.poll() == 0 and text.instance_id not in fixture.manager.residents
            )
            assert (
                sum(action == "offload" for action, *_ in fixture.actions) == offloads
            )
            stop_index = fixture.actions.index(("stop", "", child.pid))
            image_index = next(
                index
                for index, action in enumerate(fixture.actions)
                if action[:2] == ("load", "comfyui")
            )
            assert stop_index < image_index
            fixture.admission.complete(image)
        finally:
            await close(fixture)

    run(exercise())


def test_active_request_protects_process_and_cancelled_queue_never_launches(
    tmp_path, monkeypatch
):
    fixture = harness(tmp_path, monkeypatch)

    async def exercise():
        pending = None
        try:
            text = await fixture.admission.acquire("text")
            pending = asyncio.create_task(
                fixture.admission.acquire("images", kind="job")
            )
            while not any(
                item["reason"] != "awaiting resources"
                for item in fixture.admission.waiting.values()
            ):
                await asyncio.sleep(0.001)
            assert not pending.done()
            assert fixture.manager.residents[text.instance_id].state == "executing"
            assert len(fixture.children) == 1
            assert not any(
                action in {"offload", "stop"} for action, *_ in fixture.actions
            )
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
            assert not fixture.admission.waiting
            assert text.request_id in fixture.admission.owned
            fixture.admission.complete(text)
        finally:
            if pending and not pending.done():
                pending.cancel()
                with suppress(asyncio.CancelledError):
                    await pending
            await close(fixture)

    run(exercise())


def test_concurrent_admission_deduplicates_process_and_preserves_both_bindings(
    tmp_path, monkeypatch
):
    fixture = harness(tmp_path, monkeypatch, concurrency=2)

    async def exercise():
        try:
            first, second = await asyncio.gather(
                fixture.admission.acquire("text"), fixture.admission.acquire("text")
            )
            assert first.instance_id == second.instance_id
            assert first.request_id != second.request_id
            assert len(fixture.children) == 1
            entry = fixture.manager.residents[first.instance_id]
            assert set(entry.requests) == {first.request_id, second.request_id}
            fixture.admission.complete(first)
            assert (
                entry.state == "executing"
                and second.request_id in fixture.admission.owned
            )
            fixture.admission.complete(second)
            assert entry.state == "idle" and not fixture.admission.owned
        finally:
            await close(fixture)

    run(exercise())


def test_native_stop_during_snapshot_rebuilds_without_losing_other_waiters(
    tmp_path, monkeypatch
):
    fixture = harness(tmp_path, monkeypatch)

    async def exercise():
        admission, manager = fixture.admission, fixture.manager
        captured, release = threading.Event(), threading.Event()
        snapshots, pending = [], []
        event_thread = threading.get_ident()
        try:
            original = await admission.acquire("text")
            old_child = manager.residents[original.instance_id].child
            admission.complete(original)
            read = admission.reader.snapshot

            def pause_first_snapshot(*args, **kwargs):
                snapshot = read(*args, **kwargs)
                snapshots.append(snapshot)
                if len(snapshots) == 1:
                    assert threading.get_ident() != event_thread
                    captured.set()
                    assert release.wait(2), "test did not release resource snapshot"
                return snapshot

            monkeypatch.setattr(admission.reader, "snapshot", pause_first_snapshot)
            text = asyncio.create_task(admission.acquire("text"))
            pending.append(text)
            assert await asyncio.to_thread(captured.wait, 1)
            assert any(
                entry.instance_id == original.instance_id and entry.state == "idle"
                for entry in snapshots[0].residents
            )
            images = asyncio.create_task(admission.acquire("images", kind="job"))
            pending.append(images)
            while len(admission.waiting) < 2:
                await asyncio.sleep(0.001)

            # A native lifecycle event invalidates the already sampled idle PID.
            await asyncio.to_thread(manager.stop_instance, original.instance_id)
            assert old_child.poll() == 0
            release.set()
            replacement = await text
            assert replacement.instance_id != original.instance_id
            assert replacement.request_id in admission.owned
            assert any(
                all(entry.instance_id != original.instance_id for entry in snapshot.residents)
                for snapshot in snapshots[1:]
            )
            assert not images.done() and len(admission.waiting) == 1
            admission.complete(replacement)
            image = await images
            assert image.request_id in admission.owned
            admission.complete(image)
        finally:
            release.set()
            for task in pending:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            await close(fixture)

    run(exercise())
