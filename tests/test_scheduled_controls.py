"""Real HTTP controls, ControlService, admission and fake native processes."""

import asyncio
import json
import threading

import aiohttp
import pytest
import yaml
from test_backend import pool_harness
from test_transport import listening

from inference_manager.app import ControlService
from inference_manager.proxy import create_app


@pytest.fixture
def anyio_backend():
    return "asyncio"


async def until(predicate):
    async with asyncio.timeout(3):
        while not predicate():
            await asyncio.sleep(0.01)


@pytest.fixture
async def scheduled_service(tmp_path, monkeypatch):
    manager, launched, stopped, parked, resumed, children = pool_harness(tmp_path, monkeypatch, threaded=True)
    plugin = manager.backends["vllm"]
    plugin.MODEL_REQUIRED = False
    plugin.OFFLOAD_MODES = ("sleep-1", "sleep-2")
    plugin.MODEL_KEYS = frozenset()
    config = tmp_path / "config"
    config.mkdir()
    (config / ".env").write_text("INFERENCE_MANAGER_BACKEND_API_KEY=test-secret\n")
    models = {}
    for name, gpu in (("one", "GPU-A"), ("two", "GPU-B")):
        models[name] = {
            "backend": "vllm", "gpu_ids": [gpu], "offload_modes": ["sleep-1"],
            "memory": {"calibration_operations": 0, "estimates": {
                state: {gpu: 4.0} for state in (
                    "startup", "idle", "active", "offloaded:sleep-1", "resume:sleep-1"
                )
            }},
        }
    (config / "models.yaml").write_text(yaml.safe_dump({
        "autoload": False, "api_model_switching": False, "models": models,
    }))
    monkeypatch.setattr("inference_manager.app.find_config_dir", lambda: config)
    monkeypatch.setattr("inference_manager.app.load_backends", lambda: {"vllm": plugin})
    monkeypatch.setattr("inference_manager.app.BackendManager", lambda *args, **kwargs: manager)
    monkeypatch.setenv("INFERENCE_MANAGER_VLLM_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setenv("INFERENCE_MANAGER_VLLM_SOURCE_DIR", str(tmp_path / "source"))
    service = ControlService()
    service.admission.reader.inventory = lambda: {"devices": [
        {"uuid": gpu, "total_gib": 24.0, "used_gib": 0.0} for gpu in ("GPU-A", "GPU-B")
    ]}
    service.admission.reader.measure = lambda _pid, ids: {gpu: 0.0 for gpu in ids}
    service.admission.reader.host = lambda: 100.0
    gate = threading.Event()
    gate.set()
    plugin.model_names = lambda _url, _headers, record: [record["name"]] if gate.is_set() else []
    async with listening(create_app(service)) as url:
        assert service.admission.running
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as client:
            try:
                yield service, client, url, (launched, stopped, parked, resumed, children), gate
            finally:
                gate.set()
                for binding in tuple(service.admission.owned.values()):
                    service.admission.complete(binding)
                await asyncio.wait_for(service.admission.close(), 5)
                await asyncio.to_thread(manager.close)


async def post(client, url, path, payload):
    async with client.post(url + path, json=payload) as response:
        body = await response.json()
        assert response.status == 200, body
        return body


@pytest.mark.anyio
async def test_http_explicit_load_offload_resume_and_unload(scheduled_service, monkeypatch):
    service, client, url, native, _gate = scheduled_service
    launched, stopped, parked, resumed, children = native
    loaded = await post(client, url, "/control/models/load", {"name": "one"})
    instance = loaded["instance_id"]
    original_pid = children[0].pid
    assert service.api_model_switching is False
    offloaded = await post(client, url, "/control/models/offload", {"name": "one"})
    assert offloaded["state"] == "offloaded"
    assert service.registry.current()[0] == "one"
    restored = await post(client, url, "/control/models/load", {"name": "one"})
    assert restored["instance_id"] == instance
    assert service.backend.residents[instance].child.pid == original_pid
    assert len(launched) == len(parked) == len(resumed) == 1
    assert not stopped
    calibration = service.backend.calibration.status(instance)
    with monkeypatch.context() as cached_status:
        cached_status.setattr(service.backend, "configuration_identity", lambda *_: pytest.fail("status recomputed identity"))
        async with client.get(url + "/control/status") as response:
            status = await response.json()
            assert response.status == 200
    assert status["selected_model"] == "one"
    assert status["residents"][0]["instance_id"] == instance
    assert status["residents"][0]["calibration"] == json.loads(json.dumps(calibration))
    assert status["residents"][0]["current"]["gpu_gib"] == [list(item) for item in service.backend.residents[instance].current.gpu_gib]
    assert status["waiting"] == []
    unloaded = await post(client, url, "/control/models/unload", {"name": "one"})
    assert unloaded["active_model"] is None
    assert stopped == [original_pid]


@pytest.mark.anyio
async def test_duplicate_http_loads_share_one_native_start(scheduled_service):
    service, client, url, native, gate = scheduled_service
    gate.clear()
    requests = [asyncio.create_task(post(client, url, "/control/models/load", {"name": "one"})) for _ in range(2)]
    try:
        await until(lambda: len(service.admission.waiting) == 2)
        await until(lambda: len(native[0]) == 1)
        gate.set()
        first, second = await asyncio.gather(*requests)
        assert first["instance_id"] == second["instance_id"]
        assert len(native[0]) == 1
    finally:
        gate.set()
        await asyncio.gather(*requests, return_exceptions=True)


@pytest.mark.anyio
async def test_failed_shared_start_preserves_diagnostics_and_previous_selection(scheduled_service):
    service, client, url, native, gate = scheduled_service
    previous = await post(client, url, "/control/models/load", {"name": "two"})
    gate.clear()

    async def load():
        async with client.post(url + "/control/models/load", json={"name": "one"}) as response:
            return response.status, await response.json()

    loads = [asyncio.create_task(load()) for _ in range(2)]
    try:
        await until(lambda: len(service.admission.waiting) == 2 and len(native[0]) == 2)
        with service.backend._child_lock:
            entry = next(entry for entry in service.backend.residents.values()
                         if entry.configuration["name"] == "one")
            entry.status["error_excerpt"] = "native allocation traceback"
            service.backend._transition(entry, "failed", "load", "failed", error="allocation failed")
        responses = await asyncio.gather(*loads)
        assert all(status == 502 and "allocation failed" in body["error"]
                   and "native allocation traceback" in body["error"]
                   for status, body in responses), responses
        assert len(native[0]) == 2  # Both waiting calls observe the same failed start.
        assert service.registry.current()[0] == "two"
        assert service.backend.selected_instance_id == previous["instance_id"]
        gate.set()
        retried = await post(client, url, "/control/models/load", {"name": "one"})
        assert retried["instance_id"] != entry.instance_id
        assert len(native[0]) == 3
    finally:
        gate.set()
        await asyncio.gather(*loads, return_exceptions=True)


@pytest.mark.anyio
async def test_background_load_timeout_stops_only_failed_instance(scheduled_service, monkeypatch):
    service, client, url, native, gate = scheduled_service
    previous = await post(client, url, "/control/models/load", {"name": "two"})
    gate.clear()
    clock = iter((0.0, 3601.0))
    monkeypatch.setattr("inference_manager.admission.monotonic", lambda: next(clock))
    async with client.post(url + "/control/models/load-async", json={"name": "one"}) as response:
        job = await response.json()
        assert response.status == 202
    await until(lambda: service.jobs[job["id"]]["status"] == "failed")
    result = service.jobs[job["id"]]
    assert "readiness timed out" in result["message"]
    assert result["backend_launch_status"]["load_target"] == ""
    assert set(service.backend.residents) == {previous["instance_id"]}
    assert len(native[1]) == 1
    assert service.registry.current()[0] == "two"
    await until(lambda: not service.inflight_jobs)


@pytest.mark.anyio
async def test_http_load_job_and_busy_controls_use_same_admission(scheduled_service):
    service, client, url, _native, _gate = scheduled_service
    async with client.post(url + "/control/models/load-async", json={"name": "one", "extra_args": {"batch-size": 7}}) as response:
        assert response.status == 202
        job = await response.json()
    await until(lambda: service.jobs[job["id"]]["status"] in {"complete", "failed"})
    async with client.get(url + "/control/jobs/" + job["id"]) as response:
        completed = await response.json()
    assert completed["status"] == "complete", completed
    instance = completed["instance_id"]
    assert service.backend.residents[instance].record["args"]["batch-size"] == 7
    assert completed["record"]["args"]["batch-size"] == 7
    assert completed["backend_launch_status"]["pid"] == service.backend.residents[instance].child.pid
    await until(lambda: not service.inflight_jobs)
    binding = await service.admission.acquire("one")
    try:
        for path in ("offload", "unload"):
            async with client.post(url + f"/control/models/{path}", json={"name": "one"}) as response:
                assert response.status == 409, await response.text()
        async with client.post(url + "/control/memory/recalibrate", json={"name": "one"}) as response:
            assert response.status == 409, await response.text()
        assert binding.request_id in service.admission.owned
        assert service.backend.residents[instance].state == "executing"
        assert service.registry.current()[0] == "one"
    finally:
        service.admission.complete(binding)


@pytest.mark.anyio
async def test_load_waits_for_reserved_offload_before_native_state_changes(
    scheduled_service, monkeypatch
):
    service, client, url, native, _gate = scheduled_service
    loaded = await post(client, url, "/control/models/load", {"name": "one"})
    pending, release = asyncio.Event(), asyncio.Event()
    offload = service.backend.offload

    async def delayed(instance_id, mode):
        pending.set()
        await release.wait()
        await offload(instance_id, mode)

    monkeypatch.setattr(service.backend, "offload", delayed)
    offloading = asyncio.create_task(post(client, url, "/control/models/offload", {"name": "one"}))
    loading = None
    try:
        await asyncio.wait_for(pending.wait(), 3)
        assert service.backend.residents[loaded["instance_id"]].state == "idle"
        async with client.post(url + "/control/memory/recalibrate", json={"name": "one"}) as response:
            assert response.status == 409, await response.text()
        loading = asyncio.create_task(post(client, url, "/control/models/load", {"name": "one"}))
        await until(lambda: loading.done() or bool(service.admission.waiting))
        assert not loading.done(), "load bypassed the already reserved offload"
        release.set()
        _offloaded, restored = await asyncio.gather(offloading, loading)
        assert restored["instance_id"] == loaded["instance_id"]
        assert len(native[0]) == len(native[2]) == len(native[3]) == 1
    finally:
        release.set()
        await asyncio.gather(offloading, *([loading] if loading else []), return_exceptions=True)


@pytest.mark.anyio
async def test_explicit_native_control_failure_reaches_http_client(scheduled_service, monkeypatch):
    service, client, url, _native, _gate = scheduled_service
    loaded = await post(client, url, "/control/models/load", {"name": "one"})

    def failed(*_args):
        raise RuntimeError("native offload failed")

    monkeypatch.setattr(service.backends["vllm"], "offload", failed)
    async with client.post(url + "/control/models/offload", json={"name": "one"}) as response:
        assert response.status == 502
        assert "native offload failed" in (await response.json())["error"]
    assert service.backend.residents[loaded["instance_id"]].state == "failed"


@pytest.mark.anyio
async def test_disconnected_synchronous_http_load_cancels_its_waiter(scheduled_service):
    service, client, url, native, _gate = scheduled_service
    service.admission.reader.inventory = lambda: {"devices": [
        {"uuid": "GPU-A", "total_gib": 24.0, "used_gib": 23.0}
    ]}
    loading = asyncio.create_task(client.post(url + "/control/models/load", json={"name": "one"}))
    try:
        await until(lambda: bool(service.admission.waiting))
        assert not native[0]
        async with client.get(url + "/control/status") as response:
            queued = (await response.json())["waiting"][0]
        assert queued["name"] == "one" and queued["reason"]
        loading.cancel()
        with pytest.raises(asyncio.CancelledError):
            await loading
        await until(lambda: not service.admission.waiting)
        assert not service.admission.owned
        assert not service.backend.residents
        assert service.registry.current()[0] is None
    finally:
        loading.cancel()
        await asyncio.gather(loading, return_exceptions=True)


@pytest.mark.anyio
async def test_load_completion_survives_another_waiting_configuration(scheduled_service, monkeypatch):
    service, client, url, _native, _gate = scheduled_service
    data = yaml.safe_load(service.registry.path.read_text())
    data["models"]["two"]["gpu_ids"] = ["GPU-A"]
    for values in data["models"]["two"]["memory"]["estimates"].values():
        values["GPU-A"] = values.pop("GPU-B")
    service.registry.path.write_text(yaml.safe_dump(data))
    service.admission.reader.inventory = lambda: {"devices": [
        {"uuid": "GPU-A", "total_gib": 6.0, "used_gib": 0.0}
    ]}
    paused, release, prepared = asyncio.Event(), asyncio.Event(), asyncio.Event()
    to_thread = asyncio.to_thread

    async def delay_selection(function, *args, **kwargs):
        if function.__name__ == "select" and not paused.is_set():
            paused.set()
            await release.wait()
        result = await to_thread(function, *args, **kwargs)
        if function.__name__ == "configuration_identity" and args[0]["name"] == "two":
            prepared.set()
        return result

    monkeypatch.setattr(asyncio, "to_thread", delay_selection)
    first = asyncio.create_task(post(client, url, "/control/models/load", {"name": "one"}))
    second = None
    try:
        await asyncio.wait_for(paused.wait(), 3)
        assert service.admission._schedule_lock.locked()
        second = asyncio.create_task(post(client, url, "/control/models/load", {"name": "two"}))
        await asyncio.wait_for(prepared.wait(), 3)
        assert not second.done()
        assert len(service.backend.residents) == 1
        release.set()
        first_result, second_result = await asyncio.gather(first, second)
        assert first_result["instance_id"] != second_result["instance_id"]
        assert first_result["backend_launch_status"]["state"] == "idle"
        assert second_result["instance_id"] in service.backend.residents
    finally:
        release.set()
        await asyncio.gather(first, *([second] if second else []), return_exceptions=True)


@pytest.mark.anyio
async def test_http_controls_resolve_targets_and_preserve_other_residents(scheduled_service):
    service, client, url, _native, _gate = scheduled_service
    for payload in ({'name': 'missing'}, {'instance_id': 'missing'}):
        async with client.post(url + '/control/models/unload', json=payload) as response:
            assert response.status == 404
    first = await post(client, url, '/control/models/load', {'name': 'one'})
    second = await post(client, url, '/control/models/load', {'name': 'one', 'extra_args': {'batch-size': 7}})
    assert first['instance_id'] != second['instance_id']
    async with client.post(url + '/control/models/offload', json={'name': 'one'}) as response:
        assert response.status == 409
        assert 'provide instance_id' in (await response.json())['error']
    unloaded = await post(client, url, '/control/models/unload', {'instance_id': first['instance_id']})
    assert unloaded['active_model'] == 'one'
    assert set(service.backend.residents) == {second['instance_id']}
    unloaded = await post(client, url, '/control/models/unload', {})
    assert unloaded['active_model'] is None
    assert not service.backend.residents
