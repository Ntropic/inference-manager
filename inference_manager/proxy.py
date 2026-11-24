from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import posixpath
import secrets
import signal
import time
from contextlib import suppress
from http.cookies import SimpleCookie
from urllib.parse import unquote

import aiohttp
from aiohttp import web
from multidict import CIMultiDict
from yarl import URL

from .backend import BackendError
from .config import gateway_ports
from .registry import RegistryError
from .schemas import merge_args
from .request_history import RequestHistory

HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
}

FIM_TOKENS = ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>")


# audit: purpose=data.transform; effects=pure; role=internal
def dotted_value(payload: dict, path: str) -> object:
    value: object = payload
    for key in path.split("."):
        if not isinstance(value, dict) or key not in value:
            return object()
        value = value[key]
    return value


# audit: purpose=request.prepare; effects=pure; role=shared-helper
def apply_request_defaults(payload: dict, profile: dict) -> dict:
    parameters = profile.get("parameters") or {}
    matches = [
        subprofile
        for subprofile in profile.get("subprofiles") or []
        if all(
            dotted_value(payload, path) == expected
            for path, expected in subprofile["conditions"].items()
        )
    ]
    if matches:
        selected = max(
            enumerate(matches), key=lambda item: (len(item[1]["conditions"]), -item[0])
        )[1]
        parameters = merge_args(parameters, selected.get("parameters") or {})
    return merge_args(parameters, payload)


# audit: purpose=request.prepare; effects=pure; role=shared-helper
def apply_request_profile(
    path: str, payload: dict, base_model: str, profile: dict
) -> dict:
    endpoint = profile.get("endpoint")
    if endpoint and path != f"/v1/{endpoint}":
        raise ValueError(f"request profile requires /v1/{endpoint}")

    if profile.get("fim"):
        prompt = payload.get("prompt")
        prompts = prompt if isinstance(prompt, list) else [prompt]
        if not prompts or any(
            not isinstance(item, str)
            or not all(token in item for token in FIM_TOKENS)
            or not (
                item.index(FIM_TOKENS[0])
                < item.index(FIM_TOKENS[1])
                < item.index(FIM_TOKENS[2])
            )
            for item in prompts
        ):
            raise ValueError(
                "FIM request requires ordered <|fim_prefix|>, <|fim_suffix|>, and <|fim_middle|> tokens"
            )

    payload = dict(payload)
    payload["model"] = base_model
    for key, value in (profile.get("request_overrides") or {}).items():
        if isinstance(value, dict) and isinstance(payload.get(key), dict):
            payload[key] = {**payload[key], **value}
        else:
            payload[key] = value
    if profile.get("append_stop"):
        stops = payload.get("stop") or []
        stops = [stops] if isinstance(stops, str) else list(stops)
        payload["stop"] = list(dict.fromkeys([*stops, *profile["append_stop"]]))
    return payload


SESSION_COOKIE = "inference_manager_session"
SESSION_SECONDS = 8 * 60 * 60
SERVICE = web.AppKey("service", object)
GATEWAY = web.AppKey("gateway", object)
CLIENT = web.AppKey("client", aiohttp.ClientSession)
SOCKETS = web.AppKey("sockets", set)


# audit: purpose=http.route; effects=pure; role=shared-helper
def canonical_path(path: str) -> str:
    while (decoded := unquote(path, errors="strict")) != path:
        path = decoded
    if "\x00" in path:
        raise ValueError("invalid request path")
    return posixpath.normpath("/" + path.replace("\\", "/").lstrip("/"))


# audit: purpose=config.validate; effects=pure; role=internal
def _ports(service):
    return gateway_ports(getattr(service, "env", {}), service.backends)


# audit: purpose=auth.check; effects=pure; role=internal
def _origin_allowed(request, origin):
    try:
        url = URL(origin)
        return url == url.origin() and origin in {
            str(request.url.origin().with_port(port))
            for port in {*_ports(request.app[SERVICE]).values(), request.url.port}
        }
    except (ValueError, TypeError):
        return False


# audit: purpose=auth.check; effects=pure; role=internal
def _session_valid(token: str, key: str) -> bool:
    try:
        expires, nonce, signature = token.split(".")
        message = f"{expires}.{nonce}"
        expected = hmac.new(key.encode(), message.encode(), hashlib.sha256).hexdigest()
        return 0 < int(
            expires
        ) - time.time() <= SESSION_SECONDS and hmac.compare_digest(signature, expected)
    except (ValueError, TypeError):
        return False


# audit: purpose=auth.check; effects=pure; role=internal
def _authorized(request) -> bool:
    key = request.app[SERVICE].public_api_key
    if not key:
        return True
    scheme, _, token = request.headers.get("Authorization", "").partition(" ")
    return (
        scheme.lower() == "bearer" and hmac.compare_digest(token.encode(), key.encode())
    ) or _session_valid(request.cookies.get(SESSION_COOKIE, ""), key)


# audit: purpose=auth.check,errors.handle; effects=network,state,unknown; role=callback
@web.middleware
async def _security(request, handler):
    origin = request.headers.get("Origin")
    if origin and not _origin_allowed(request, origin):
        return web.json_response({"error": "origin is not allowed"}, status=403)
    if request.method == "OPTIONS" and origin:
        return web.Response(
            status=204,
            headers={
                "Access-Control-Allow-Origin": origin,
                "Access-Control-Allow-Credentials": "true",
                "Access-Control-Allow-Methods": "GET, HEAD, POST, PUT, PATCH, DELETE, OPTIONS",
                "Access-Control-Allow-Headers": request.headers.get(
                    "Access-Control-Request-Headers",
                    "Authorization, Content-Type, Comfy-User",
                ),
                "Vary": "Origin",
            },
        )
    try:
        login = canonical_path(request.path) == "/control/login"
        if not login and not _authorized(request):
            if (
                request.method == "GET"
                and "text/html" in request.headers.get("Accept", "")
                and request.headers.get("Upgrade", "").lower() != "websocket"
            ):
                return web.Response(status=303, headers={"Location": "/control/login"})
            return web.json_response({"error": "unauthorized"}, status=401)
        response = await handler(request)
    except web.HTTPException as exc:
        response = web.Response(status=exc.status, headers=exc.headers, text=exc.text)
    except (ValueError, RegistryError) as exc:
        response = web.json_response({"error": str(exc)}, status=400)
    except Exception as exc:  # noqa: BLE001 - the HTTP boundary reports plugin failures.
        response = web.json_response(
            {"error": str(exc)}, status=int(getattr(exc, "status_code", 502))
        )
    if origin and not response.prepared:
        response.headers.update(
            {
                "Access-Control-Allow-Origin": origin,
                "Access-Control-Allow-Credentials": "true",
                "Vary": "Origin",
            }
        )
    return response


# audit: purpose=auth.check; effects=state; role=callback
async def _cors_prepare(request, response):
    origin = request.headers.get("Origin")
    if origin and _origin_allowed(request, origin):
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Access-Control-Allow-Credentials"] = "true"
        response.headers["Vary"] = "Origin"


# audit: purpose=auth.check,http.route; effects=network,state; role=entrypoint
async def _login(request):
    if request.method == "GET":
        return web.Response(
            text="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Inference Manager sign in</title><main><h1>Sign in</h1><form method="post" action="/control/login"><label>API key <input name="key" type="password" autocomplete="current-password" required></label><button type="submit">Sign in</button></form></main></html>""",
            content_type="text/html",
            headers={
                "Cache-Control": "no-store",
                "Content-Security-Policy": "default-src 'none'; form-action 'self'; frame-ancestors 'none'; base-uri 'none'",
            },
        )
    if request.method != "POST":
        raise web.HTTPMethodNotAllowed(request.method, ("GET", "POST"))
    form = await request.post()
    key = request.app[SERVICE].public_api_key
    if not isinstance(form.get("key"), str) or not hmac.compare_digest(
        form["key"].encode(), key.encode()
    ):
        return web.json_response({"error": "unauthorized"}, status=401)
    message = f"{int(time.time()) + SESSION_SECONDS}.{secrets.token_hex(16)}"
    signature = hmac.new(key.encode(), message.encode(), hashlib.sha256).hexdigest()
    response = web.Response(status=303, headers={"Location": "/"})
    response.set_cookie(
        SESSION_COOKIE,
        f"{message}.{signature}",
        max_age=SESSION_SECONDS,
        httponly=True,
        samesite="Strict",
        secure=request.secure,
        path="/",
    )
    response.headers["Cache-Control"] = "no-store"
    return response


# audit: purpose=model.resolve; effects=filesystem,state,unknown; role=internal
def _default_selector(service, family=None):
    for method in ("current", "default"):
        selector, record = getattr(service.registry, method)()
        if selector and record and (family is None or record["backend"] == family):
            return selector
    if family:
        for selector, record in sorted(service.registry.load()["models"].items()):
            if record.get("backend") == family:
                return selector
    raise ValueError("no selected backend service; use /backends/{selector}/")


# audit: purpose=http.route; effects=pure; role=internal
def _route(request):
    raw = request.rel_url.raw_path
    selector = None
    if raw.startswith("/backends/"):
        parts = raw.split("/", 3)
        selector = unquote(parts[2], errors="strict")
        if not selector or any(character in selector for character in "/\\\x00"):
            raise ValueError("invalid backend selector")
        raw = "/" + (parts[3] if len(parts) == 4 else "")
    return selector, raw, canonical_path(raw)


# audit: purpose=request.prepare; effects=network; role=internal
async def _json_body(request):
    payload = await request.json()
    if not isinstance(payload, dict):
        raise ValueError("request body must be a JSON object")  # noqa: TRY004 - invalid HTTP payload.
    return payload


# audit: purpose=http.route; effects=filesystem,network,process,state,unknown; role=internal
async def _control(request, path):
    service = request.app[SERVICE]
    routes = {
        ("GET", "/control/models"): ("list_models", 200),
        ("GET", "/control/models/current"): ("current_model", 200),
        ("GET", "/control/status"): ("control_status", 200),
        ("GET", "/control/overhead"): ("overhead", 200),
        ("POST", "/control/models/load"): ("load_model", 200),
        ("POST", "/control/models/load-async"): ("start_load_model", 202),
        ("POST", "/control/models/unload"): ("unload_model", 200),
        ("POST", "/control/models/offload"): ("offload_model", 200),
        ("POST", "/control/models/pull"): ("start_pull_model", 202),
        ("POST", "/control/memory/recalibrate"): ("memory_recalibrate", 200),
    }
    if path == "/control/memory" and request.method in {"GET", "POST"}:
        payload = await _json_body(request) if request.method == "POST" else {}
        return web.json_response(
            await asyncio.to_thread(service.memory_report, payload)
        )
    if request.method == "GET" and path.startswith("/control/jobs/"):
        return web.json_response(
            await asyncio.to_thread(service.job_status, path.rsplit("/", 1)[-1])
        )
    route = routes.get((request.method, path))
    if route is None:
        raise web.HTTPNotFound(text="unknown control route")
    method, status = route
    args = (
        [await _json_body(request) if request.can_read_body else {}]
        if request.method == "POST"
        else []
    )
    if method == "load_model" and (load := getattr(service, "load_model_async", None)):
        return web.json_response(await load(*args), status=status)
    return web.json_response(
        await asyncio.to_thread(getattr(service, method), *args), status=status
    )


# audit: purpose=http.proxy,auth.check; effects=pure; role=internal
def _headers(request):
    excluded = (
        HOP_BY_HOP_HEADERS
        | {
            item.strip().lower()
            for item in request.headers.get("Connection", "").split(",")
        }
        | {
            "host",
            "authorization",
            "content-length",
            "cookie",
            "origin",
            "content-encoding",
        }
    )
    headers = CIMultiDict(
        (key, value)
        for key, value in request.headers.items()
        if key.lower() not in excluded
    )
    cookies = SimpleCookie()
    cookies.load(request.headers.get("Cookie", ""))
    cookies.pop(SESSION_COOKIE, None)
    if cookies:
        headers["Cookie"] = "; ".join(
            morsel.OutputString() for morsel in cookies.values()
        )
    headers.update(request.app[SERVICE].backend.auth_headers())
    return headers


# audit: purpose=http.proxy,auth.check; effects=pure; role=internal
def _response_headers(response):
    excluded = HOP_BY_HOP_HEADERS | {
        item.strip().lower()
        for item in response.headers.get("Connection", "").split(",")
    }
    return CIMultiDict(
        (key, value)
        for key, value in response.headers.items()
        if key.lower() not in excluded
        and not (key.lower() == "set-cookie" and value.startswith(SESSION_COOKIE + "="))
    )


# audit: purpose=request.prepare,model.resolve; effects=filesystem,state,unknown; role=internal
async def _openai_payload(service, path, payload, route_selector=None):
    # audit: purpose=request.prepare,model.resolve; effects=filesystem,state,unknown; role=callback
    def resolve():
        requested = payload.get("model")
        if requested is not None and not isinstance(requested, str):
            raise ValueError("model must be a selector string")
        selector = route_selector or (
            service.registry.selector_for_request(requested)
            if requested
            else _default_selector(service)
        )
        record = (
            service.request_record(selector)
            if hasattr(service, "request_record")
            else service.registry.get_model(selector)
        )
        plugin = service.backends[record["backend"]]
        if not getattr(plugin, "OPENAI_API", True):
            raise ValueError(
                "backend has no OpenAI API; use /backends/{selector}/ for its native API"
            )
        profile = (
            service.registry.resolve_request_profile(requested) if requested else None
        )
        prepared = (
            apply_request_profile(path, payload, *profile)
            if profile
            else {**payload, "model": record["name"]}
        )
        return selector, apply_request_defaults(
            prepared, service.registry.request_profile(prepared["model"])
        )

    return await asyncio.to_thread(resolve)


# audit: purpose=http.proxy; effects=network,state; role=internal
async def _websocket(request, instance, target, headers):
    service = request.app[SERVICE]
    protocols = tuple(
        item.strip()
        for item in request.headers.get("Sec-WebSocket-Protocol", "").split(",")
        if item.strip()
    )
    headers = CIMultiDict(
        (key, value)
        for key, value in headers.items()
        if not key.lower().startswith("sec-websocket-")
    )
    async with request.app[CLIENT].ws_connect(
        service.backend.backend_url(instance) + target,
        headers=headers,
        protocols=protocols,
        autoping=False,
    ) as upstream:
        client = web.WebSocketResponse(
            protocols=(upstream.protocol,) if upstream.protocol else (), autoping=False
        )
        await client.prepare(request)
        request.app[SOCKETS].add(client)

        # audit: purpose=http.proxy; effects=network,state; role=callback
        async def relay(source, destination):
            async for message in source:
                if message.type == aiohttp.WSMsgType.TEXT:
                    await destination.send_str(message.data)
                elif message.type == aiohttp.WSMsgType.BINARY:
                    await destination.send_bytes(message.data)
                elif message.type == aiohttp.WSMsgType.PING:
                    await destination.ping(message.data)
                elif message.type == aiohttp.WSMsgType.PONG:
                    await destination.pong(message.data)
                elif message.type == aiohttp.WSMsgType.ERROR:
                    break
            await destination.close(code=source.close_code or 1000)

        outgoing = asyncio.create_task(relay(upstream, client))
        try:
            await relay(client, upstream)
        finally:
            outgoing.cancel()
            with suppress(asyncio.CancelledError, ConnectionError):
                await outgoing
            request.app[SOCKETS].discard(client)
        return client


# audit: purpose=http.proxy,request.complete; effects=filesystem,network,process,state,unknown; role=internal
async def _relay(request, instance, target, headers, body, binding, plugin):
    service = request.app[SERVICE]
    admission = service.admission
    downstream = None
    disconnected = False
    history = getattr(service, "request_history", None)
    capture = None
    status = None
    capture_error = None
    stream_tail = b""
    stream_done = False
    capture_buffer = bytearray()
    if history and isinstance(body, bytes) and target.split("?", 1)[0] in {
        "/v1/chat/completions", "/v1/completions", "/v1/responses"
    }:
        record = service.admission.record(instance)
        capture = await asyncio.to_thread(history.call, "begin", body, {
            "path": target, "instance_id": instance,
            "model": record.get("name"), "backend": record.get("backend"),
            "args": {k: v for k, v in record.get("args", {}).items()
                     if not any(s in k.lower() for s in ("key", "token", "password", "secret"))},
        })
    try:
        async with request.app[CLIENT].request(
            request.method,
            URL(service.backend.backend_url(instance) + target, encoded=True),
            headers=headers,
            data=body,
            allow_redirects=False,
        ) as upstream:
            status = upstream.status
            is_sse = "text/event-stream" in upstream.headers.get("Content-Type", "")
            if binding:
                admission.submitted(binding)
            downstream = web.StreamResponse(
                status=upstream.status,
                reason=upstream.reason,
                headers=_response_headers(upstream),
            )
            try:
                await downstream.prepare(request)
            except (ConnectionError, RuntimeError):
                disconnected = True
            ack = bytearray() if binding and binding.kind == "job" else None
            async for chunk in upstream.content.iter_chunked(65536):
                if capture is not None:
                    capture_buffer.extend(chunk)
                    if len(capture_buffer) >= 65536:
                        await asyncio.to_thread(history.call, "chunk", capture, bytes(capture_buffer))
                        capture_buffer.clear()
                    stream_tail = (stream_tail + chunk)[-131072:]
                    lines = stream_tail.split(b'\n')
                    stream_tail = lines.pop()
                    for line in lines:
                        if not line.startswith(b'data:'):
                            continue
                        data = line[5:].strip()
                        if data == b'[DONE]':
                            stream_done = True
                            continue
                        try:
                            event = json.loads(data)
                        except (ValueError, UnicodeError):
                            continue
                        if isinstance(event, dict):
                            if event.get('error') or event.get('type') in {'error', 'response.failed'}:
                                capture_error = "upstream error event; inspect saved response"
                            if event.get('type') == 'response.completed':
                                stream_done = True
                if ack is not None:
                    if len(ack) + len(chunk) > 1024 * 1024:
                        raise BackendError("native submission response exceeds 1 MiB")
                    ack.extend(chunk)
                if not disconnected:
                    try:
                        await downstream.write(chunk)
                    except (ConnectionError, RuntimeError):
                        disconnected = True
                        if binding:
                            admission.cancel_requested(binding)
            if binding:
                if binding.kind == "job" and upstream.status < 400:
                    job_id = plugin.submitted_job(json.loads(ack))
                    if job_id:
                        admission.track_job(binding, job_id)
                    else:
                        # An ambiguous acknowledgement is not proof native work stopped.
                        admission.cancel_requested(binding)
                else:
                    admission.complete(binding, success=upstream.status < 400)
            if capture is not None and is_sse and not stream_done:
                capture_error = capture_error or "upstream stream ended without completion marker"
            if not disconnected:
                with suppress(ConnectionError, RuntimeError):
                    await downstream.write_eof()
            return downstream
    except aiohttp.ClientConnectorError:
        capture_error = "backend connection failed"
        if binding:
            admission.complete(binding, success=False)
        raise
    except asyncio.CancelledError:
        capture_error = "manager relay cancelled; response incomplete"
        raise
    except Exception as exc:
        capture_error = type(exc).__name__
        if binding:
            admission.cancel_requested(binding)
        if downstream is not None and downstream.prepared:
            downstream.force_close()
            return downstream
        raise
    finally:
        if capture is not None:
            if capture_buffer:
                await asyncio.to_thread(history.call, "chunk", capture, bytes(capture_buffer))
            await asyncio.to_thread(history.call, "finish", capture, status, capture_error)


# audit: purpose=http.route,http.proxy,request.admit; effects=filesystem,network,process,state,unknown; role=entrypoint
async def _handle(request):
    service = request.app[SERVICE]
    selector, raw_target, path = _route(request)
    gateway = request.app[GATEWAY]
    if path == "/control/login" and selector is None:
        return await _login(request)
    if (
        path in {"/control/connection", "/api/control/connection"}
        and request.method == "GET"
    ):
        selector = selector or await asyncio.to_thread(
            _default_selector, service, gateway
        )
        return web.json_response(
            {
                "api_origin": str(
                    request.url.origin().with_port(_ports(service)["manager"])
                ),
                "selector": selector,
            }
        )
    if selector is None and path.startswith("/control/"):
        return await _control(request, path)
    internal = set(getattr(service, "internal_backend_paths", ()))
    internal.update(
        route
        for plugin in service.backends.values()
        for route in getattr(plugin, "INTERNAL_ROUTES", ())
    )
    if path in internal:
        raise web.HTTPNotFound(text="unknown route")
    if (
        selector is None
        and gateway is None
        and request.method == "GET"
        and path == "/v1/models"
    ):
        return web.json_response(await asyncio.to_thread(service.request_models))
    body = request.content if request.can_read_body else None
    payload = None
    openai = (
        path.startswith("/v1/")
        and request.method == "POST"
        and (request.content_type == "application/json" or not request.content_type)
    )
    if openai:
        selector, payload = await _openai_payload(
            service, path, await _json_body(request), selector
        )
    if selector is None:
        selector = await asyncio.to_thread(_default_selector, service, gateway)
    record = await asyncio.to_thread(service.registry.get_model, selector)
    if gateway and record["backend"] != gateway:
        raise ValueError("selector belongs to another backend gateway")
    plugin = service.backends[record["backend"]]
    classify = getattr(plugin, "classify_request", None)
    kind = (
        classify(request.method, path)
        if classify
        else ("inference" if request.method == "POST" else "observation")
    )
    headers = _headers(request)
    configuration = None
    instance = None
    workflows = path in {"/workflows", "/api/workflows"} and request.method == "GET"
    if kind == "job" or workflows:
        instance = await service.admission.ensure(selector)
        configuration = service.admission.configuration(instance)
        if workflows and hasattr(plugin, "list_workflows"):
            return web.json_response(
                await asyncio.to_thread(
                    plugin.list_workflows,
                    service.backend.backend_url(instance),
                    headers,
                    configuration,
                )
            )
        if prepare := getattr(plugin, "prepare_native_request", None):
            payload = await asyncio.to_thread(
                prepare,
                request.method,
                path,
                await _json_body(request),
                service.backend.backend_url(instance),
                headers,
                configuration,
            )
    if request.headers.get("Upgrade", "").lower() == "websocket":
        instance = instance or await service.admission.ensure(selector)
        target = raw_target + (
            "?" + request.rel_url.raw_query_string
            if request.rel_url.raw_query_string
            else ""
        )
        return await _websocket(request, instance, target, headers)
    binding = None
    if kind in {"inference", "job"}:
        binding = await service.admission.acquire(
            selector, kind=kind, configuration=configuration
        )
        instance = binding.instance_id
    elif kind == "observation" and path in {"/metrics", "/health", "/ping", "/version", "/v1/models"}:
        instance = service.admission.observe(record.get("selector") or selector)
    else:
        instance = instance or await service.admission.ensure(selector)
    try:
        if payload is not None:
            if openai and hasattr(service, "prepare_request"):
                payload = await asyncio.to_thread(
                    service.prepare_request, payload, service.admission.record(instance)
                )
            body = json.dumps(payload).encode()
            headers["Content-Type"] = "application/json"
    except (Exception, asyncio.CancelledError):
        if binding:
            service.admission.complete(binding, success=False)
        raise
    target = raw_target + (
        "?" + request.rel_url.raw_query_string
        if request.rel_url.raw_query_string
        else ""
    )
    task = service.admission.upstream_task(
        _relay(request, instance, target, headers, body, binding, plugin)
    )
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        if binding:
            service.admission.cancel_requested(binding)
        raise


# audit: purpose=http.request; effects=network,state; role=callback
async def _client_context(app):
    if attach := getattr(app[SERVICE].admission, "attach_loop", None):
        attach()
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=None, sock_connect=30),
        auto_decompress=False,
        cookie_jar=aiohttp.DummyCookieJar(),
    ) as session:
        app[CLIENT] = session
        yield


# audit: purpose=http.proxy; effects=network,state; role=callback
async def _close_sockets(app):
    for socket in tuple(app[SOCKETS]):
        await socket.close(code=1001, message=b"server shutdown")


# audit: purpose=http.route; effects=state; role=shared-helper
def create_app(service, *, gateway_backend=None) -> web.Application:
    app = web.Application(middlewares=[_security], client_max_size=64 * 1024 * 1024)
    app[SERVICE] = service
    app[GATEWAY] = gateway_backend
    app[SOCKETS] = set()
    app.cleanup_ctx.append(_client_context)
    app.on_shutdown.append(_close_sockets)
    app.on_response_prepare.append(_cors_prepare)
    app.router.add_route("*", "/{path:.*}", _handle)
    return app


# audit: purpose=http.route,lifecycle.manage; effects=filesystem,network,process,state,terminal,unknown; role=entrypoint
async def serve(service):
    host = service.env.get("INFERENCE_MANAGER_HOST", "127.0.0.1")
    if directory := service.env.get("INFERENCE_MANAGER_REQUEST_HISTORY_DIR"):
        try:
            service.request_history = RequestHistory(directory)
        except Exception:
            logging.exception("Could not initialize request history; inference continues without recording")
    runners = []
    stopped = asyncio.Event()
    loop = asyncio.get_running_loop()
    with suppress(NotImplementedError):
        loop.add_signal_handler(signal.SIGTERM, stopped.set)
    try:
        for family, port in _ports(service).items():
            runner = web.AppRunner(
                create_app(
                    service, gateway_backend=None if family == "manager" else family
                ),
                handler_cancellation=True,
            )
            await runner.setup()
            runners.append(runner)
            await web.TCPSite(runner, host, port, backlog=128).start()
        await asyncio.to_thread(service.start)
        await stopped.wait()
    finally:
        with suppress(NotImplementedError):
            loop.remove_signal_handler(signal.SIGTERM)
        for runner in runners:
            for site in tuple(runner.sites):
                await site.stop()
            await runner.shutdown()
        await service.admission.close()
        for runner in reversed(runners):
            await runner.cleanup()
        await asyncio.to_thread(service.close)
