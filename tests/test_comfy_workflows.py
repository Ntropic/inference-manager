from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import shutil
import subprocess
import sys
import threading
import tomllib
from copy import deepcopy
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import requests
from aiohttp import web

from inference_manager.backends import comfyui

PLUGIN = Path(comfyui.__file__).parent
API_GRAPH = {"1": {"class_type": "TestNode", "inputs": {"seed": 17}}}


def request(payload=None, user="default"):
    async def body():
        return payload

    return SimpleNamespace(json=body, headers={"Comfy-User": user})


def native_bridge(monkeypatch, directory, converter=None):
    calls = []
    queue = SimpleNamespace(
        mutex=threading.RLock(),
        get=lambda: None,
        get_flags=lambda _reset=True: {},
    )

    def user_path(req, name, *, create_dir):
        assert create_dir is False
        user = req.headers["Comfy-User"]
        if user not in {"default", "alice"}:
            raise KeyError(user)
        return str(directory / user / name)

    server = SimpleNamespace(
        prompt_queue=queue,
        loop=asyncio.get_running_loop(),
        routes=web.RouteTableDef(),
        user_manager=SimpleNamespace(get_request_user_filepath=user_path),
    )

    @server.routes.get("/object_info")
    async def schemas(_request):
        calls.append("schemas")
        return web.json_response(
            {"TestNode": {"input": {"required": {"seed": ["INT"]}}}}
        )

    @server.routes.post("/prompt")
    async def submit(_request):
        pytest.fail("workflow conversion submitted execution")

    if converter is not None:
        package = ModuleType("comfy_cli")
        package.__path__ = []
        module = ModuleType("comfy_cli.workflow_to_api")
        module.convert_ui_to_api = converter
        monkeypatch.setitem(sys.modules, "comfy_cli", package)
        monkeypatch.setitem(sys.modules, "comfy_cli.workflow_to_api", module)
    monkeypatch.setitem(
        sys.modules,
        "server",
        SimpleNamespace(PromptServer=SimpleNamespace(instance=server)),
    )
    spec = importlib.util.spec_from_file_location(
        "comfy_workflow_bridge_test", PLUGIN / "native_nodes/inference_manager_bridge.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return {route.path: route.handler for route in server.routes}, calls


def save(directory, name, graph):
    path = directory / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(graph), encoding="utf-8")
    return path


def test_native_workflows_use_selected_user_and_normal_saves(tmp_path, monkeypatch):
    async def exercise():
        routes, calls = native_bridge(monkeypatch, tmp_path)
        save(tmp_path / "alice/workflows", "nested/portrait.json", API_GRAPH)
        save(tmp_path / "alice/workflows", ".index.json", {"favorites": []})
        save(tmp_path / "default/workflows", "different.json", API_GRAPH)
        result = await routes["/inference-manager/workflows"](request(user="alice"))
        files = json.loads(result.body)["workflows"]
        assert [item["name"] for item in files] == ["nested/portrait.json"]
        assert files[0]["size"] > 0
        result = await routes["/inference-manager/workflows/prepare"](
            request({"workflow": "nested/portrait"}, "alice")
        )
        assert json.loads(result.body) == {
            "name": "nested/portrait.json",
            "workflow": API_GRAPH,
            "prompt": API_GRAPH,
        }
        assert calls == []  # An API graph needs neither schemas nor conversion.
        with pytest.raises(web.HTTPForbidden) as error:
            await routes["/inference-manager/workflows"](request(user="unknown"))
        assert error.value.text == "unknown ComfyUI user"

    asyncio.run(exercise())


def test_saved_editor_graph_is_converted_once_and_snapshot_survives_later_save(
    tmp_path, monkeypatch
):
    async def exercise():
        converted = []

        def convert(graph, schemas):
            converted.append(deepcopy(graph))
            assert "TestNode" in schemas
            return {
                "1": {
                    "class_type": "TestNode",
                    "inputs": {"seed": graph["nodes"][0]["widgets_values"][0]},
                }
            }

        routes, calls = native_bridge(monkeypatch, tmp_path, convert)
        graph = {
            "nodes": [{"id": 1, "type": "TestNode", "widgets_values": [17]}],
            "links": [],
        }
        path = save(tmp_path / "default/workflows", "portrait.json", graph)
        prepare = routes["/inference-manager/workflows/prepare"]
        first = json.loads((await prepare(request({"workflow": "portrait"}))).body)
        graph["nodes"][0]["widgets_values"] = [33]
        path.write_text(json.dumps(graph), encoding="utf-8")
        second = json.loads((await prepare(request({"workflow": "portrait"}))).body)
        assert first["prompt"]["1"]["inputs"]["seed"] == 17
        assert first["workflow"]["nodes"][0]["widgets_values"] == [17]
        assert second["prompt"]["1"]["inputs"]["seed"] == 33
        assert len(converted) == 2
        assert calls == ["schemas", "schemas"]

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "name",
    [
        "../secret",
        "/secret",
        "nested/../../secret",
        "C:/secret",
        "..\\secret",
        "bad\0name",
    ],
)
def test_workflow_names_cannot_escape_store(name, tmp_path, monkeypatch):
    async def exercise():
        routes, _ = native_bridge(monkeypatch, tmp_path)
        with pytest.raises(web.HTTPBadRequest):
            await routes["/inference-manager/workflows/prepare"](request({"workflow": name}))

    asyncio.run(exercise())


def test_workflow_symlink_escape_is_not_listed_or_read(tmp_path, monkeypatch):
    async def exercise():
        routes, _ = native_bridge(monkeypatch, tmp_path)
        outside = save(tmp_path, "outside.json", API_GRAPH)
        directory = tmp_path / "default/workflows"
        directory.mkdir(parents=True)
        try:
            (directory / "escape.json").symlink_to(outside)
        except OSError:
            pytest.skip("symlinks unavailable on this host")
        listing = await routes["/inference-manager/workflows"](request())
        assert json.loads(listing.body) == {"workflows": []}
        with pytest.raises(web.HTTPForbidden) as error:
            await routes["/inference-manager/workflows/prepare"](
                request({"workflow": "escape"})
            )
        assert "leaves the selected" in error.value.text

    asyncio.run(exercise())


@pytest.mark.parametrize("diagnostic", ["warning", "exception"])
def test_lossy_conversion_is_rejected_without_submission(
    diagnostic, tmp_path, monkeypatch
):
    async def exercise():
        def convert(_graph, _schemas):
            if diagnostic == "warning":
                logging.getLogger("comfy_cli.workflow_to_api").warning(
                    "unsupported group node"
                )
            else:
                raise ValueError("malformed node")
            return API_GRAPH

        routes, _ = native_bridge(monkeypatch, tmp_path, convert)
        save(
            tmp_path / "default/workflows",
            "bad.json",
            {"nodes": [{"id": 1, "type": "TestNode"}], "links": []},
        )
        with pytest.raises(web.HTTPBadRequest) as error:
            await routes["/inference-manager/workflows/prepare"](request({"workflow": "bad"}))
        assert "conversion" in error.value.text

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "graph",
    [
        {
            "nodes": [{"id": 1, "type": "TestNode"}, {"id": "1", "type": "TestNode"}],
            "links": [],
        },
        {"nodes": [{"id": 1, "type": "TestNode"}], "links": [[12]]},
        {
            "nodes": [{"id": 1, "type": "TestNode"}],
            "links": [[12, 1, 0, 1, 0, "INT"]] * 2,
        },
        {"nodes": [{"id": 1, "type": ""}], "links": []},
    ],
)
def test_invalid_editor_structure_is_rejected_before_converter(
    graph, tmp_path, monkeypatch
):
    async def exercise():
        def convert(*_args):
            pytest.fail("lossy input reached converter")

        routes, _ = native_bridge(monkeypatch, tmp_path, convert)
        save(tmp_path / "default/workflows", "invalid.json", graph)
        with pytest.raises(web.HTTPBadRequest):
            await routes["/inference-manager/workflows/prepare"](
                request({"workflow": "invalid"})
            )

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"prompt": API_GRAPH, "workflow": "saved"},
        {"prompt": None},
        {"prompt": {}},
        {"workflow": 12},
    ],
)
def test_preparation_rejects_invalid_source_before_native_calls(payload, monkeypatch):
    monkeypatch.setattr(
        requests,
        "request",
        lambda *_args, **_kwargs: pytest.fail("invalid request reached native server"),
    )
    with pytest.raises(ValueError):
        comfyui.prepare_native_request(
            "POST", "/api/prompt", payload, "http://native", {}, {}
        )


def test_plugin_preserves_native_options_and_user_when_snapshotting(monkeypatch):
    calls = []
    graph = {"nodes": [{"id": 1, "type": "TestNode"}], "links": []}

    def request(method, url, **kwargs):
        assert method == "POST"
        calls.append((url, kwargs))
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {
                "name": "portrait.json",
                "workflow": deepcopy(graph),
                "prompt": deepcopy(API_GRAPH),
            },
        )

    monkeypatch.setattr(requests, "request", request)
    body = {
        "workflow": "portrait",
        "client_id": "browser",
        "front": True,
        "partial_execution_targets": ["1"],
        "extra_data": {
            "api_key_comfy_org": "native-key",
            "extra_pnginfo": {"note": "keep"},
        },
    }
    original = deepcopy(body)
    headers = {"Comfy-User": "alice", "Authorization": "Bearer native-token"}
    prepared = comfyui.prepare_native_request(
        "POST", "/api/prompt?x=1", body, "http://native/", headers, {}
    )
    assert body == original
    assert "workflow" not in prepared
    assert prepared["prompt"] == API_GRAPH
    assert prepared["extra_data"]["extra_pnginfo"]["workflow"] == graph
    for key in ("client_id", "front", "partial_execution_targets"):
        assert prepared[key] == original[key]
    assert prepared["extra_data"]["api_key_comfy_org"] == "native-key"
    assert prepared["extra_data"]["extra_pnginfo"]["note"] == "keep"
    assert calls == [
        (
            "http://native/inference-manager/workflows/prepare",
            {
                "headers": headers,
                "json": {"workflow": "portrait"},
                "timeout": 60,
            },
        )
    ]
    inline = {"prompt": deepcopy(API_GRAPH), "client_id": "browser"}
    assert (
        comfyui.prepare_native_request(
            "POST", "/prompt", inline, "http://native", headers, {}
        )
        == inline
    )
    assert len(calls) == 1


def test_workflow_listing_and_bridge_routes_stay_plugin_owned(monkeypatch):
    calls = []
    expected = {"workflows": [{"name": "portrait.json", "size": 200, "modified": 1}]}
    monkeypatch.setattr(
        requests,
        "request",
        lambda method, url, **kwargs: (
            calls.append((url, kwargs))
            or SimpleNamespace(raise_for_status=lambda: None, json=lambda: expected)
        ),
    )
    assert (
        comfyui.list_workflows("http://native", {"Comfy-User": "alice"}, {}) == expected
    )
    assert calls[0][1]["headers"] == {"Comfy-User": "alice"}
    assert {
        "/inference-manager/workflows",
        "/inference-manager/workflows/prepare",
        "/api/inference-manager/workflows/prepare",
    } <= comfyui.INTERNAL_ROUTES
    manifest = tomllib.loads((PLUGIN / "pyproject.toml").read_text())
    assert "comfy-cli==1.20.0" in manifest["project"]["dependencies"]
    lock = tomllib.loads((PLUGIN / "uv.lock").read_text())
    package = next(
        package for package in lock["package"] if package["name"] == "comfy-cli"
    )
    assert package["version"] == "1.20.0"
    assert package["wheels"][0]["hash"].startswith("sha256:")


@pytest.mark.skipif(
    shutil.which("node") is None, reason="Node needed for frontend bridge check"
)
def test_frontend_bridge_preserves_native_prompt_and_gateway_observations():
    script = r"""
const fs = require('fs'), vm = require('vm'), assert = require('assert');
const source = fs.readFileSync(process.argv[1], 'utf8').replace(/^import .*;$/gm, '');
(async () => {
  for (const base of ['', '/backends/images', '/backends/images/api']) {
    const calls = [], native = [];
    const api = {api_base:base, user:'alice', fetchApi:async (...args) => native.push(args)};
    const app = {registerExtension: extension => extension.setup()};
    const fetch = async (url, options) => {
      calls.push({url:String(url), options});
      return {ok:true, json:async () => ({api_origin:'http://localhost:9000', selector:'images:fast'})};
    };
    vm.runInNewContext(source, {api, app, fetch, Headers, URL});
    const body = JSON.stringify({prompt:{'1':{class_type:'TestNode',inputs:{}}},client_id:'browser'});
    await api.fetchApi('/queue');
    await api.fetchApi('/api/prompt?trace=1', {method:'POST', body, headers:{'Content-Type':'application/json'}});
    assert.equal(native.length, 1);
    assert.equal(calls[0].url, base.replace(/\/api$/, '') + '/control/connection');
    assert.equal(calls[1].url, 'http://localhost:9000/backends/images%3Afast/prompt?trace=1');
    assert.equal(calls[1].options.body, body);
    assert.equal(calls[1].options.headers.get('Comfy-User'), 'alice');
    assert.equal(calls[1].options.credentials, 'include');
    await api.fetchApi('/prompt', {method:'POST', body, headers:{'Comfy-User':'bob'}});
    assert.equal(calls.length, 3); // Connection metadata reused; prompt submitted once each.
    assert.equal(calls[2].options.headers.get('Comfy-User'), 'bob');
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
    subprocess.run(
        [
            shutil.which("node"),
            "-e",
            script,
            str(PLUGIN / "native_nodes/web/bridge.js"),
        ],
        check=True,
    )
