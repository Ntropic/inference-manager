import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from test_backend import pool_harness, pool_record

from inference_manager.admission import RequestAdmission
from inference_manager.app import ControlService
from inference_manager.backend import BackendError


@pytest.mark.parametrize('state', ['idle', 'executing', 'offloaded'])
def test_observe_uses_live_selector_without_resolving_changed_configuration(state):
    admission = RequestAdmission.__new__(RequestAdmission)
    entry = SimpleNamespace(instance_id='live', configuration={'name': 'text'},
                            launching=False, state=state)
    other = SimpleNamespace(instance_id='older', configuration={'name': 'text'},
                            launching=False, state='idle')
    admission.backend = SimpleNamespace(_child_lock=threading.RLock(),
        residents={'older': other, 'live': entry}, selected_instance_id='live')
    admission.service = SimpleNamespace(model_not_loaded=ControlService.model_not_loaded)
    admission.resolve = AsyncMock(side_effect=AssertionError('must not resolve'))
    admission.ensure = AsyncMock(side_effect=AssertionError('must not load'))
    assert admission.observe('text') == 'live'
    admission.backend.selected_instance_id = None
    assert admission.observe('text') == 'older'
    for unavailable in ('starting', 'failed', 'stopping'):
        entry.state = other.state = unavailable
        with pytest.raises(Exception, match='not loaded'):
            admission.observe('text')
    with pytest.raises(Exception, match='not loaded'):
        admission.observe('unloaded-model')
    admission.resolve.assert_not_awaited()
    admission.ensure.assert_not_awaited()


@pytest.mark.parametrize("timeout", [None, "0", "-1", "nan", "inf", "bad"])
def test_startup_deadline_can_be_disabled_without_ignoring_failure(monkeypatch, timeout):
    admission = RequestAdmission.__new__(RequestAdmission)
    admission.backend = SimpleNamespace(
        start=AsyncMock(return_value="instance"),
        ready=AsyncMock(side_effect=[False, True]),
        residents={"instance": SimpleNamespace(state="starting")},
    )
    admission._transition_failures = {}
    admission._transitions = {}
    admission._resource_epoch = 0
    admission._notify = lambda: None
    clock = iter([0, 7200])
    monkeypatch.setattr("inference_manager.admission.monotonic", lambda: next(clock))
    transition = {
        "instance_id": "", "action": "load", "mode": None, "control": True,
        "configuration": {"environment": {} if timeout is None else {
            "INFERENCE_MANAGER_STARTUP_TIMEOUT": timeout}},
    }
    if timeout == "0":
        asyncio.run(admission._transition("test", transition))
        assert admission.backend.ready.await_count == 2
        admission.backend.ready = AsyncMock(return_value=False)
        admission.backend.residents["instance"].state = "failed"
        with pytest.raises(BackendError, match="failed during startup"):
            asyncio.run(admission._transition("test", transition))
    elif timeout is None:
        with pytest.raises(BackendError, match="readiness timed out"):
            asyncio.run(admission._transition("test", transition))
    else:
        with pytest.raises(ValueError):
            asyncio.run(admission._transition("test", transition))
        admission.backend.start.assert_not_awaited()


def service_harness(tmp_path, monkeypatch):
    manager, *_ = pool_harness(tmp_path, monkeypatch, threaded=True)
    selected = [None]

    def record(name):
        gpu = "GPU-A" if name == "text" else "GPU-B"
        return {
            **pool_record(name),
            "gpu_ids": [gpu],
            "memory": {
                "concurrency": 1,
                "estimates": {
                    state: {gpu: 4.0} for state in ("startup", "idle", "active")
                },
            },
        }

    service = SimpleNamespace(
        backend=manager,
        backends=manager.backends,
        api_model_switching=True,
        request_record=record,
        _ensure_cached=lambda record: None,
        registry=SimpleNamespace(
            current=lambda: (selected[0], None),
            set_active=lambda name: selected.__setitem__(0, name),
            resolve_configuration=lambda configuration: configuration,
        ),
    )
    admission = RequestAdmission(service)
    admission.reader.inventory = lambda: {
        "devices": [
            {"uuid": gpu, "total_gib": 24.0, "used_gib": 0.0}
            for gpu in ("GPU-A", "GPU-B")
        ]
    }
    admission.reader.measure = lambda pid, ids: {gpu: 0.0 for gpu in ids}
    return admission


def test_instance_queue_cancellation_and_independent_residents(tmp_path, monkeypatch):
    admission = service_harness(tmp_path, monkeypatch)

    async def exercise():
        first = await admission.acquire("text")
        waiting = asyncio.create_task(admission.acquire("text"))
        while not admission.waiting:
            await asyncio.sleep(0)
        independent = await admission.acquire("images")
        assert first.instance_id != independent.instance_id
        waiting.cancel()
        try:
            await waiting
        except asyncio.CancelledError:
            pass
        assert not admission.waiting
        admission.cancel_requested(first)
        assert first.request_id in admission.owned
        admission.complete(first)
        admission.complete(independent)
        await admission.close()
        admission.backend.close()

    async def bounded():
        await asyncio.wait_for(exercise(), 3)

    asyncio.run(bounded())


def test_job_ack_and_browser_disconnect_keep_native_work_owned(tmp_path, monkeypatch):
    admission = service_harness(tmp_path, monkeypatch)
    state = ["running"]
    plugin = admission.service.backends["vllm"]
    plugin.job_status = lambda *args: state[0]

    async def exercise():
        binding = await admission.acquire("images", kind="job")
        admission.submitted(binding, "native-job")
        tracker = admission.track_job(binding, "native-job")
        admission.cancel_requested(binding)
        await asyncio.sleep(0.01)
        assert binding.request_id in admission.owned
        assert admission.backend.residents[binding.instance_id].state == "executing"
        state[0] = "succeeded"
        await tracker
        assert binding.request_id not in admission.owned
        assert admission.backend.residents[binding.instance_id].state == "idle"
        await admission.close()
        admission.backend.close()

    async def bounded():
        await asyncio.wait_for(exercise(), 3)

    asyncio.run(bounded())


def test_model_less_service_reuses_resolved_configuration_and_keeps_environment_private(
    tmp_path, monkeypatch
):
    helper = service_harness(tmp_path, monkeypatch)
    manager = helper.backend
    plugin = manager.backends["vllm"]
    plugin.MODEL_REQUIRED = False
    config = tmp_path / "configuration"
    config.mkdir()
    (config / "models.yaml").write_text(
        "api_model_switching: true\nmodels:\n  images:\n    backend: vllm\n    launch_env: {CUSTOM_OPTION: entry-value}\n"
    )
    (config / ".env").write_text("INFERENCE_MANAGER_BACKEND_API_KEY=private-test-value\n")
    monkeypatch.setattr("inference_manager.app.load_backends", lambda: {"vllm": plugin})
    monkeypatch.setattr("inference_manager.app.find_config_dir", lambda: config)
    monkeypatch.setattr(
        "inference_manager.app.BackendManager", lambda *args, **kwargs: manager
    )
    service = ControlService()

    async def exercise():
        first = await service.admission.ensure("images")
        second = await service.admission.ensure("images")
        assert first == second
        assert service.admission.record(first)["_model_less"] is True
        assert "private-test-value" not in str(service.admission.record(first))
        assert manager.selected_instance_id is None
        assert Path(
            service.admission.configuration(first)["paths"]["runtime"]
        ).is_absolute()
        await service.admission.close()
        await helper.close()
        manager.close()

    async def bounded():
        await asyncio.wait_for(exercise(), 3)

    asyncio.run(bounded())


def test_inference_reselects_selected_model_after_its_resident_is_replaced(tmp_path, monkeypatch):
    admission = service_harness(tmp_path, monkeypatch)
    admission.service.registry.set_active('text')

    async def exercise():
        other = await admission.acquire('images')
        assert admission.backend.selected_instance_id is None
        admission.complete(other)
        binding = await admission.acquire('text')
        assert admission.backend.selected_instance_id == binding.instance_id
        admission.complete(binding)
        await admission.close()
        admission.backend.close()

    asyncio.run(asyncio.wait_for(exercise(), 3))
