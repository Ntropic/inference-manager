"""Actual HTTP/WebSocket relays against a tiny CPU-only upstream."""

from __future__ import annotations

import asyncio
import gzip
import json
import threading
from contextlib import asynccontextmanager
from types import SimpleNamespace

import aiohttp
import pytest
from aiohttp import web
from yarl import URL

from inference_manager.contracts import ConfigurationIdentity, RequestBinding
from inference_manager.proxy import SESSION_COOKIE, canonical_path, create_app


@pytest.fixture
def anyio_backend():
    return "asyncio"


@asynccontextmanager
async def listening(app):
    runner = web.AppRunner(app, handler_cancellation=True)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        await runner.cleanup()


class Admission:
    def __init__(self, service, state):
        self.service, self.state = service, state
        self.owned = {}
        self.events = []
        self.tasks = set()
        self.acquiring = asyncio.Event()
        self.allow_acquire = asyncio.Event()
        self.allow_acquire.set()
        self.sequence = 0

    async def ensure(self, selector):
        self.events.append(("ensure", selector))
        return selector

    def observe(self, selector):
        self.events.append(("observe", selector))
        return selector

    def configuration(self, instance):
        return {
            "name": instance,
            "backend": "native" if instance == "images" else "text",
            "args": {},
            "environment": {},
            "paths": {},
            "gpu_ids": (),
            "offload_modes": (),
            "memory": {},
            "served_names": (instance,),
        }

    def record(self, instance):
        return self.service.registry.get_model(instance)

    async def acquire(self, selector, *, kind="inference", configuration=None):
        self.acquiring.set()
        await self.allow_acquire.wait()
        self.sequence += 1
        binding = RequestBinding(
            str(self.sequence),
            selector,
            configuration or self.configuration(selector),
            ConfigurationIdentity("config", (), "install", (), "patch"),
            kind,
        )
        self.owned[binding.request_id] = binding
        self.events.append(("admitted", selector))
        return binding

    def submitted(self, binding, job_id=None):
        self.events.append(("submitted", binding.instance_id))

    def complete(self, binding, success=True):
        self.owned.pop(binding.request_id)
        self.events.append(("completed" if success else "failed", binding.instance_id))

    def cancel_requested(self, binding):
        self.events.append(("cancel_requested", binding.instance_id))

    def track_job(self, binding, job_id):
        self.events.append(("track", job_id))

        async def finish():
            await self.state.finished.wait()
            self.complete(binding)

        self.upstream_task(finish())

    def upstream_task(self, coro):
        task = asyncio.create_task(coro)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    async def close(self):
        while self.tasks:
            await asyncio.gather(*tuple(self.tasks), return_exceptions=True)


@pytest.fixture
async def transport():
    state = SimpleNamespace(
        requests=[],
        finished=asyncio.Event(),
        streaming=asyncio.Event(),
        workflow={"1": {"class_type": "Old"}},
        prepared=[],
        sockets=0,
        submitting=asyncio.Event(),
        acknowledge=asyncio.Event(),
    )
    state.acknowledge.set()

    async def upstream(request):
        if request.path == "/ws":
            socket = web.WebSocketResponse()
            await socket.prepare(request)
            state.sockets += 1
            try:
                async for message in socket:
                    if message.type == aiohttp.WSMsgType.TEXT:
                        await socket.send_str(message.data)
                    elif message.type == aiohttp.WSMsgType.BINARY:
                        await socket.send_bytes(message.data)
            finally:
                state.sockets -= 1
            return socket
        body = await request.read()
        if request.path == '/v1/chat/completions' and hasattr(state, 'capture_response'):
            return web.Response(body=state.capture_response, content_type='text/event-stream')
        state.requests.append(
            (request.method, request.rel_url.raw_path_qs, dict(request.headers), body)
        )
        if request.path == "/stream":
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(b"data: first\n\n")
            state.streaming.set()
            await state.finished.wait()
            await response.write(b"data: last\n\n")
            return response
        if request.path in {"/prompt", "/api/prompt"}:
            state.submitting.set()
            await state.acknowledge.wait()
            return web.json_response(
                {"prompt_id": "native-job", "number": 1, "node_errors": {}}
            )
        if request.path == "/truncated":
            response = web.StreamResponse(headers={"Content-Length": "100"})
            await response.prepare(request)
            await response.write(b"partial")
            request.transport.abort()
            return response
        if request.path == "/compressed":
            return web.Response(
                body=gzip.compress(b"compressed bytes"),
                headers={"Content-Encoding": "gzip"},
            )
        return web.Response(
            body=body or b"native response",
            headers={"X-Native": "preserved", "Content-Type": request.content_type},
        )

    native_app = web.Application()
    native_app.router.add_route("*", "/{path:.*}", upstream)
    async with listening(native_app) as native_url:
        records = {
            "text": {"name": "text", "backend": "text"},
            "images": {"name": "images", "backend": "native"},
        }

        def prepare(method, path, payload, url, headers, configuration):
            assert url == native_url
            assert configuration["name"] == "images"
            assert headers["Authorization"] == "Bearer native-secret"
            state.prepared.append((method, path, dict(headers)))
            if ("prompt" in payload) == ("workflow" in payload):
                raise ValueError("exactly one graph source is required")
            return {
                **{key: value for key, value in payload.items() if key != "workflow"},
                "prompt": payload.get("prompt", json.loads(json.dumps(state.workflow))),
            }

        native_plugin = SimpleNamespace(
            NAME="native",
            OPENAI_API=False,
            INTERNAL_ROUTES={"/private", "/api/private"},
            classify_request=lambda method, path: (
                "job"
                if method == "POST" and path in {"/prompt", "/api/prompt"}
                else "observation"
                if method in {"GET", "HEAD"}
                else "control"
            ),
            submitted_job=lambda payload: payload.get("prompt_id"),
            prepare_native_request=prepare,
            list_workflows=lambda *_: {
                "workflows": [{"name": "saved.json", "size": 12, "modified": 1}]
            },
        )
        service = SimpleNamespace(
            public_api_key="",
            env={},
            backends={
                "native": native_plugin,
                "text": SimpleNamespace(NAME="text", OPENAI_API=True),
            },
            registry=SimpleNamespace(
                get_model=records.__getitem__,
                current=lambda: ("text", records["text"]),
                default=lambda: ("images", records["images"]),
                load=lambda: {"models": records},
                selector_for_request=lambda name: name.split(":", 1)[0],
                resolve_request_profile=lambda name: (
                    ("text", {"request_overrides": {"temperature": 0.3}})
                    if name == "text:precise"
                    else None
                ),
                request_profile=lambda _: {"parameters": {"top_p": 0.9}},
            ),
            backend=SimpleNamespace(
                backend_url=lambda _: native_url,
                auth_headers=lambda: {"Authorization": "Bearer native-secret"},
            ),
            request_models=lambda: {"object": "list", "data": [{"id": "text"}]},
            memory_report=lambda value: {"requested": value},
            memory_recalibrate=lambda value: {"recalibrating": value},
            control_status=lambda: {"residents": [], "waiting": []},
            unload_model=lambda value: {"unloaded": value},
            offload_model=lambda value: {"offloaded": value},
            list_models=lambda: {"models": []},
        )
        service.admission = Admission(service, state)
        acquire_gate = service.admission.allow_acquire
        async with (
            listening(create_app(service)) as manager_url,
            listening(create_app(service, gateway_backend="native")) as gateway_url,
        ):
            service.env = {
                "INFERENCE_MANAGER_PORT": str(URL(manager_url).port),
                "INFERENCE_MANAGER_NATIVE_PORT": str(URL(gateway_url).port),
            }
            async with aiohttp.ClientSession(
                cookie_jar=aiohttp.CookieJar(unsafe=True)
            ) as client:
                try:
                    yield service, state, client, manager_url, gateway_url
                finally:
                    state.finished.set()
                    state.acknowledge.set()
                    acquire_gate.set()
                    await service.admission.close()


@pytest.mark.anyio
@pytest.mark.parametrize('path', ['/metrics', '/health', '/ping', '/version', '/v1/models'])
async def test_monitoring_routes_observe_without_loading(transport, monkeypatch, path):
    service, state, client, manager, _ = transport
    from unittest.mock import AsyncMock
    from inference_manager.app import ControlService
    ensure = AsyncMock(side_effect=AssertionError('monitoring must not load'))
    monkeypatch.setattr(service.admission, 'ensure', ensure)
    async with client.get(manager + '/backends/text' + path) as response:
        assert response.status == 200
        await response.read()
    assert ('observe', 'text') in service.admission.events
    def missing(selector):
        raise ControlService.model_not_loaded(selector)
    monkeypatch.setattr(service.admission, 'observe', missing)
    async with client.get(manager + '/backends/text' + path) as response:
        assert response.status == 409
    ensure.assert_not_awaited()
    assert not service.admission.owned


@pytest.mark.anyio
async def test_monitoring_routes_resolve_default_variant(transport, monkeypatch):
    service, _state, client, manager, _ = transport
    original = service.registry.get_model
    monkeypatch.setattr(service.registry, 'get_model', lambda name: {
        **original(name), 'selector': 'text@standard'
    })
    async with client.get(manager + '/backends/text/metrics') as response:
        assert response.status == 200
    assert ('observe', 'text@standard') in service.admission.events


@pytest.mark.anyio
async def test_catalog_controls_and_profile_defaults(transport):
    service, _state, client, manager, _ = transport
    async with client.get(manager + "/v1/models") as response:
        assert (await response.json())["data"] == [{"id": "text"}]
    async with client.get(manager + "/control/status") as response:
        assert await response.json() == {"residents": [], "waiting": []}
    async with client.post(
        manager + "/control/models/unload", json={"name": "images"}
    ) as response:
        assert await response.json() == {"unloaded": {"name": "images"}}
    async with client.post(manager + "/control/models/unload") as response:
        assert await response.json() == {"unloaded": {}}
    async with client.post(
        manager + "/control/models/offload",
        json={"instance_id": "one", "mode": "release"},
    ) as response:
        assert await response.json() == {
            "offloaded": {"instance_id": "one", "mode": "release"}
        }
    async with client.post(
        manager + "/control/memory", json={"selectors": ["images"]}
    ) as response:
        assert await response.json() == {"requested": {"selectors": ["images"]}}
    async with client.post(
        manager + "/control/memory/recalibrate", json={"name": "images"}
    ) as response:
        assert await response.json() == {"recalibrating": {"name": "images"}}
    async with client.post(manager + "/control/models", json={}) as response:
        assert response.status == 404
    async with client.post(
        manager + "/v1/chat/completions", json={"model": "text:precise", "top_p": 0.7}
    ) as response:
        assert response.status == 200
        assert await response.json() == {
            "model": "text",
            "temperature": 0.3,
            "top_p": 0.7,
        }
    assert service.admission.events[-1] == ("completed", "text")
    assert not service.admission.owned


@pytest.mark.anyio
@pytest.mark.parametrize('stream, frozen', [
    (b'data: {"choices":[],"usage":{"prompt_tokens":42}}\n\ndata: [DONE]\n\n', False),
    (b'data: {"error":{"message":"engine died"}}\n\ndata: [DONE]\n\n', True),
    (b'data: {"choices":[]}\n\n', True),
])
async def test_request_history_records_forwarded_bytes_and_freezes(transport, tmp_path, stream, frozen):
    from inference_manager.request_history import RequestHistory
    service, state, client, manager, _ = transport
    h = service.request_history = RequestHistory(tmp_path)
    state.capture_response = stream
    async with client.post(manager + '/v1/chat/completions', json={'model': 'text:precise'}) as response:
        assert await response.read() == stream
    await service.admission.close()
    row = h.db.execute('SELECT request,metadata,status FROM requests').fetchone()
    assert json.loads(row[0]) == {'model': 'text', 'temperature': 0.3, 'top_p': 0.9}
    assert 'native-secret' not in row[1]
    assert row[2] == 200
    assert b''.join(r[0] for r in h.db.execute('SELECT data FROM chunks ORDER BY id')) == stream
    assert bool(h.db.execute('SELECT * FROM state').fetchone()) is frozen


@pytest.mark.anyio
async def test_auth_cookie_origins_and_connection_metadata(transport):
    service, _, client, manager, gateway = transport
    service.public_api_key = "manager-secret"
    async with client.get(manager + "/v1/models") as response:
        assert response.status == 401
    async with client.get(
        gateway + "/", headers={"Accept": "text/html"}, allow_redirects=False
    ) as response:
        assert response.status == 303
        assert response.headers["Location"] == "/control/login"
    async with client.get(gateway + "/control/login") as response:
        assert 'type="password"' in await response.text()
    async with client.post(
        gateway + "/control/login",
        data={"key": "manager-secret"},
        allow_redirects=False,
    ) as response:
        cookie = response.headers["Set-Cookie"]
        assert "HttpOnly" in cookie and "SameSite=Strict" in cookie
        assert "Domain=" not in cookie and "manager-secret" not in cookie
    async with client.get(gateway + "/api/control/connection") as response:
        assert await response.json() == {"api_origin": manager, "selector": "images"}
    async with client.get(
        manager + "/v1/models", headers={"Origin": gateway}
    ) as response:
        assert response.status == 200
        assert response.headers["Access-Control-Allow-Origin"] == gateway
        assert response.headers["Access-Control-Allow-Credentials"] == "true"
    async with client.get(
        manager + "/v1/models", headers={"Origin": "https://evil.example"}
    ) as response:
        assert response.status == 403
    async with client.options(
        manager + "/backends/images/prompt",
        headers={
            "Origin": gateway,
            "Access-Control-Request-Headers": "Content-Type, Comfy-User",
        },
    ) as response:
        assert response.status == 204
        assert "Comfy-User" in response.headers["Access-Control-Allow-Headers"]
    async with client.ws_connect(
        gateway + "/ws", headers={"Origin": gateway}
    ) as socket:
        await socket.send_str("authenticated cookie")
        assert (await socket.receive()).data == "authenticated cookie"
        assert not service.admission.owned


@pytest.mark.anyio
async def test_unicode_login_keys_reject_mismatches_and_authenticate_matching_sessions(
    transport,
):
    service, _, client, manager, gateway = transport
    service.public_api_key = "clé-秘密"
    async with client.post(
        gateway + "/control/login", data={"key": "mauvaise-clé"}, allow_redirects=False
    ) as response:
        assert response.status == 401
        assert "Set-Cookie" not in response.headers
    async with client.get(manager + "/v1/models") as response:
        assert response.status == 401
    async with client.post(
        gateway + "/control/login",
        data={"key": service.public_api_key},
        allow_redirects=False,
    ) as response:
        assert response.status == 303
        assert SESSION_COOKIE in response.cookies
    async with client.get(manager + "/v1/models") as response:
        assert response.status == 200


@pytest.mark.anyio
async def test_authenticated_websocket_relays_text_binary_without_ownership(transport):
    service, state, client, _manager, gateway = transport
    service.public_api_key = "manager-secret"
    with pytest.raises(aiohttp.WSServerHandshakeError) as error:
        await client.ws_connect(gateway + "/ws")
    assert error.value.status == 401
    async with client.ws_connect(
        gateway + "/ws?clientId=browser",
        headers={"Authorization": "Bearer manager-secret", "Origin": gateway},
    ) as socket:
        await socket.send_str("progress")
        assert (await socket.receive()).data == "progress"
        await socket.send_bytes(b"preview")
        assert (await socket.receive()).data == b"preview"
        assert state.sockets == 1
        assert not service.admission.owned
    assert not service.admission.owned


@pytest.mark.anyio
async def test_inline_jobs_hold_ownership_after_ack_and_browser_close(transport):
    service, state, client, manager, gateway = transport
    async with client.ws_connect(gateway + "/ws"):
        async with client.post(
            manager + "/backends/images/prompt",
            json={
                "prompt": {"1": {"class_type": "Example"}},
                "client_id": "browser",
                "number": 5,
            },
            headers={"Comfy-User": "person"},
        ) as response:
            assert await response.json() == {
                "prompt_id": "native-job",
                "number": 1,
                "node_errors": {},
            }
        assert len(service.admission.owned) == 1
    assert len(service.admission.owned) == 1
    assert state.prepared[0][2]["Comfy-User"] == "person"
    sent = json.loads(state.requests[-1][3])
    assert sent["client_id"] == "browser" and sent["number"] == 5
    state.finished.set()
    await service.admission.close()
    assert not service.admission.owned


@pytest.mark.anyio
async def test_saved_graph_snapshot_is_taken_before_queue_wait(transport):
    service, state, client, manager, _ = transport
    service.admission.allow_acquire.clear()
    pending = asyncio.create_task(
        client.post(
            manager + "/backends/images/prompt",
            json={"workflow": "saved.json", "extra_data": {"native": True}},
        )
    )
    await asyncio.wait_for(service.admission.acquiring.wait(), 2)
    assert state.prepared
    state.workflow = {"2": {"class_type": "New"}}
    service.admission.allow_acquire.set()
    response = await pending
    await response.read()
    response.release()
    assert json.loads(state.requests[-1][3])["prompt"] == {"1": {"class_type": "Old"}}
    assert len(service.admission.owned) == 1


@pytest.mark.anyio
async def test_gateway_native_upload_result_query_and_listing(transport):
    service, state, client, manager, gateway = transport
    multipart = b"--native\r\nimage bytes\r\n--native--"
    async with client.post(
        gateway + "/upload/image",
        data=multipart,
        headers={"Content-Type": "multipart/form-data; boundary=native"},
    ) as response:
        assert await response.read() == multipart
    assert state.requests[-1][3] == multipart
    async with client.get(
        manager + "/backends/images/view?filename=output%20image.png&type=output"
    ) as response:
        assert response.headers["X-Native"] == "preserved"
    assert state.requests[-1][1] == "/view?filename=output%20image.png&type=output"
    async with client.get(manager + "/backends/images/workflows") as response:
        assert (await response.json())["workflows"][0]["name"] == "saved.json"
    async with client.get(gateway + "/api/workflows") as response:
        assert (await response.json())["workflows"][0]["name"] == "saved.json"
    assert not service.admission.owned


@pytest.mark.anyio
async def test_client_disconnect_drains_stream_before_completion(transport):
    service, state, client, manager, _ = transport
    response = await client.post(manager + "/backends/text/stream", data=b"request")
    assert await response.content.readexactly(13) == b"data: first\n\n"
    await state.streaming.wait()
    response.close()
    await asyncio.sleep(0.03)
    assert len(service.admission.owned) == 1
    state.finished.set()
    await service.admission.close()
    assert not service.admission.owned
    assert service.admission.events[-1] == ("completed", "text")


@pytest.mark.anyio
async def test_compressed_response_preserves_body_encoding(transport):
    _, _, client, manager, _ = transport
    async with client.get(manager + "/backends/images/compressed") as response:
        assert response.headers["Content-Encoding"] == "gzip"
        assert await response.read() == b"compressed bytes"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "path",
    [
        "/backends/images/private",
        "/backends/images/%70rivate",
        "/backends/images/v1/../private",
        "/backends/images/%2570rivate",
        "/backends/images/api/%2e%2e/private",
    ],
)
async def test_internal_routes_cannot_be_reached_encoded_or_traversed(transport, path):
    service, state, client, manager, _ = transport
    async with client.post(URL(manager + path, encoded=True)) as response:
        assert response.status == 404
    assert not state.requests and not service.admission.owned


@pytest.mark.anyio
async def test_native_backend_rejects_openai_and_invalid_graph_sources(transport):
    service, state, client, manager, _ = transport
    async with client.post(
        manager + "/v1/chat/completions", json={"model": "images"}
    ) as response:
        assert response.status == 400
    for payload in ({}, {"workflow": "saved.json", "prompt": {}}):
        async with client.post(
            manager + "/backends/images/prompt", json=payload
        ) as response:
            assert response.status == 400
    assert not service.admission.owned
    assert not state.requests


def test_canonical_path_is_stable_after_nested_encoding():
    assert canonical_path("/v1/%2e%2e/%2570rivate") == "/private"


async def until(predicate):
    async with asyncio.timeout(2):
        while not predicate():
            await asyncio.sleep(0.005)


@pytest.mark.anyio
async def test_manager_credentials_are_not_sent_to_native_backend(transport):
    service, state, client, manager, gateway = transport
    service.public_api_key = "manager-secret"
    async with client.get(manager + "/v1/models?api_key=manager-secret") as response:
        assert response.status == 401
    async with client.post(
        gateway + "/control/login",
        data={"key": "manager-secret"},
        allow_redirects=False,
    ) as response:
        assert response.status == 303
    client.cookie_jar.update_cookies({"native_cookie": "kept"}, URL(gateway))
    async with client.get(
        gateway + "/view",
        headers={
            "Authorization": "Bearer manager-secret",
            "Comfy-User": "person",
            "Origin": gateway,
        },
    ) as response:
        assert response.status == 200
    headers = state.requests[-1][2]
    assert headers["Authorization"] == "Bearer native-secret"
    assert headers["Comfy-User"] == "person"
    assert headers["Cookie"] == "native_cookie=kept"
    assert SESSION_COOKIE not in str(headers)
    assert "manager-secret" not in str(headers)


@pytest.mark.anyio
async def test_disconnected_native_submitter_still_binds_unread_ack(transport):
    service, state, client, manager, _ = transport
    state.acknowledge.clear()
    pending = asyncio.create_task(
        client.post(manager + "/backends/images/prompt", json={"prompt": {}})
    )
    await asyncio.wait_for(state.submitting.wait(), 2)
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    state.acknowledge.set()
    await until(lambda: ("track", "native-job") in service.admission.events)
    assert len(service.admission.owned) == 1
    assert ("completed", "images") not in service.admission.events
    state.finished.set()
    await service.admission.close()
    assert not service.admission.owned


@pytest.mark.anyio
async def test_truncated_upstream_does_not_claim_execution_finished(transport):
    service, _, client, manager, _ = transport
    async with client.post(
        manager + "/backends/text/truncated", data=b"request"
    ) as response:
        with pytest.raises(aiohttp.ClientPayloadError):
            await response.read()
    await until(lambda: not service.admission.tasks)
    assert len(service.admission.owned) == 1
    assert ("cancel_requested", "text") in service.admission.events
    assert ("completed", "text") not in service.admission.events


@pytest.mark.anyio
async def test_cancelled_preprocessing_before_send_releases_binding(transport):
    service, state, client, manager, _ = transport
    started, release = threading.Event(), threading.Event()

    def prepare(payload, record):
        started.set()
        release.wait(2)
        return payload

    service.prepare_request = prepare
    pending = asyncio.create_task(
        client.post(manager + "/v1/chat/completions", json={"model": "text"})
    )
    try:
        await until(started.is_set)
        assert len(service.admission.owned) == 1
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        await until(lambda: not service.admission.owned)
        assert not state.requests
        assert service.admission.events[-1] == ("failed", "text")
    finally:
        release.set()


@pytest.mark.anyio
async def test_both_listeners_use_real_admission_and_resident_executor(
    transport, tmp_path, monkeypatch
):
    from inference_manager.admission import RequestAdmission
    from inference_manager.backend import BackendBusyError, BackendManager

    service, state, client, manager_url, gateway = transport
    native_url = service.backend.backend_url("images")
    plugin = service.backends["native"]
    plugin._SOURCE_DIGEST = "fake-native"
    plugin.model_names = lambda _url, _headers, record: [record["name"]]
    plugin.job_status = lambda *_: "succeeded" if state.finished.is_set() else "running"
    manager = BackendManager(
        tmp_path,
        native_url,
        backend_api_key="native-secret",
        backends=service.backends,
        runtime_env={},
    )
    child = SimpleNamespace(pid=99999, returncode=None)
    child.poll = lambda: child.returncode
    launched = []
    monkeypatch.setattr(
        "inference_manager.backend.launch_child", lambda *args: launched.append(args) or child
    )
    monkeypatch.setattr(
        "inference_manager.backend.stop_child", lambda owned: setattr(owned, "returncode", 0)
    )
    monkeypatch.setattr(
        "inference_manager.backend.stream_child_logs", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr("inference_manager.backend.gpu_memory_snapshot", dict)
    monkeypatch.setattr(manager, "_next_port_locked", lambda: URL(native_url).port)
    monkeypatch.setattr(
        "inference_manager.memory.MemoryCalibration._event", lambda *_args: None
    )
    monkeypatch.setattr(manager, "_watch_entry", lambda *_: None)
    service.backend = manager
    service.api_model_switching = True
    service.request_record = service.registry.get_model
    service._ensure_cached = lambda _: None
    configuration = service.admission.configuration("images")
    service.registry.resolve_configuration = lambda _: configuration
    service.registry.set_active = lambda _: None
    service.admission = RequestAdmission(service)
    try:
        async with client.ws_connect(gateway + "/ws"):
            for url in (gateway + "/prompt", manager_url + "/backends/images/prompt"):
                async with client.post(url, json={"prompt": {}}) as response:
                    assert response.status == 200
                    await response.read()
            (instance,) = manager.residents
            assert len(launched) == 1
            assert manager.residents[instance].state == "executing"
            assert len(manager.residents[instance].requests) == 2
            with pytest.raises(BackendBusyError):
                manager.stop_instance(instance)
        assert len(manager.residents[instance].requests) == 2
        state.finished.set()
        await until(lambda: not service.admission.owned)
        assert manager.residents[instance].state == "idle"
        await service.admission.close()
        manager.stop_instance(instance)
        assert not manager.residents
    finally:
        state.finished.set()
        await service.admission.close()
