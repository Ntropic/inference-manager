import asyncio
import importlib.util
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp import web

from inference_manager.backends import comfyui


def test_native_worker_confirms_release_after_cleanup_and_keeps_cancelled_ownership(monkeypatch):
    async def exercise():
        flags = {}
        work = []
        queue = SimpleNamespace(
            mutex=threading.RLock(), get=lambda: None,
            get_current_queue=lambda: (list(work), []),
            set_flag=lambda key, value: flags.update({key: value}),
        )

        def get_flags(reset=True):
            values = dict(flags)
            if reset:
                flags.clear()
            return values

        queue.get_flags = get_flags
        server = SimpleNamespace(prompt_queue=queue, loop=asyncio.get_running_loop(), routes=web.RouteTableDef())
        monkeypatch.setitem(sys.modules, "server", SimpleNamespace(PromptServer=SimpleNamespace(instance=server)))
        path = Path(comfyui.__file__).parent / "native_nodes" / "inference_manager_bridge.py"
        spec = importlib.util.spec_from_file_location("native_bridge_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        release = next(iter(server.routes)).handler

        async def payload():
            return {"mode": "free-memory"}

        request = SimpleNamespace(json=payload)
        work.append("unfinished-job")
        with pytest.raises(web.HTTPConflict):
            await release(request)
        work.clear()
        task = asyncio.create_task(release(request))
        await asyncio.sleep(0)
        assert not task.done()
        assert queue.get_flags() == {"unload_models": True, "free_memory": True}
        assert not task.done()  # Flag consumption precedes unload/reset/collection.
        queue.get()  # Next worker iteration follows successful native cleanup.
        response = await task
        assert json.loads(response.text) == {"completed": True, "mode": "free-memory"}

        task = asyncio.create_task(release(request))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        with pytest.raises(web.HTTPConflict):
            await release(request)
        queue.get_flags()
        queue.get()
        await asyncio.sleep(0)

    asyncio.run(exercise())


def test_comfy_offload_requires_confirmed_native_response(monkeypatch):
    calls = []
    response = SimpleNamespace(raise_for_status=lambda: None, json=dict)
    monkeypatch.setattr(comfyui.requests, "request", lambda *args, **kwargs: (calls.append((args, kwargs)) or response))
    with pytest.raises(ValueError, match="not confirmed"):
        comfyui.offload("http://native", {}, {}, "unload-models")
    response.json = lambda: {"completed": True, "mode": "unload-models"}
    comfyui.offload("http://native", {}, {}, "unload-models")
    assert calls[0][0] == ("POST", "http://native/inference-manager/offload")
    def failed_status():
        raise comfyui.requests.HTTPError("native server rejected release")
    response.raise_for_status = failed_status
    with pytest.raises(comfyui.requests.HTTPError, match="rejected release"):
        comfyui.offload("http://native", {}, {}, "unload-models")
    with pytest.raises(ValueError, match="unsupported"):
        comfyui.offload("http://native", {}, {}, "anything")


def test_comfy_native_bridge_and_conservative_host_requirements(tmp_path):
    command = comfyui.wrap_command(
        ["python", "main.py", "--disable-all-custom-nodes", "--whitelist-custom-nodes", "user-node"],
        {"INFERENCE_MANAGER_CONFIG_DIR": str(tmp_path / "with spaces")},
    )
    path = Path(command[-1])
    assert Path(json.loads(path.read_text())["inference_manager"]["custom_nodes"]).is_dir()
    assert command[command.index("--whitelist-custom-nodes") + 1:][:2] == ["inference_manager_bridge.py", "user-node"]
    assert comfyui.offload_modes({}, {})[0].retained.host_gib is None
    status = {"gpu_memory": {"devices": [{"uuid": "GPU-A", "total_gib": 16}, {"uuid": "GPU-B", "total_gib": 24}]}}
    assert comfyui.offload_modes({}, status)[0].retained.host_gib is None
    assert comfyui.offload_modes({"gpu_ids": ["GPU-A", "GPU-B"]}, status)[0].retained.host_gib == 40
    status["gpu_memory"]["selected_uuids"] = ["GPU-B"]
    assert comfyui.offload_modes({}, status)[0].retained.host_gib == 24
    status["gpu_memory"]["selected_uuids"] = ["GPU-B", "GPU-missing"]
    assert comfyui.offload_modes({}, status)[0].retained.host_gib is None
    assert comfyui.offload_modes({"args": {"cpu": True}}, {})[0].retained.host_gib == 0
