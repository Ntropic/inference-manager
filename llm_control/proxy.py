from __future__ import annotations

import json
import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from urllib.parse import urlsplit

import requests

from .registry import RegistryError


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


def deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        merged[key] = deep_merge(merged[key], value) if isinstance(merged.get(key), dict) and isinstance(value, dict) else value
    return merged


def dotted_value(payload: dict, path: str) -> object:
    value: object = payload
    for key in path.split("."):
        if not isinstance(value, dict) or key not in value:
            return object()
        value = value[key]
    return value


def apply_request_defaults(payload: dict, profile: dict) -> dict:
    parameters = profile.get("parameters") or {}
    matches = [
        subprofile
        for subprofile in profile.get("subprofiles") or []
        if all(dotted_value(payload, path) == expected for path, expected in subprofile["conditions"].items())
    ]
    if matches:
        selected = max(enumerate(matches), key=lambda item: (len(item[1]["conditions"]), -item[0]))[1]
        parameters = deep_merge(parameters, selected.get("parameters") or {})
    return deep_merge(parameters, payload)


def apply_request_profile(path: str, payload: dict, base_model: str, profile: dict) -> dict:
    endpoint = profile.get("endpoint")
    if endpoint and path != f"/v1/{endpoint}":
        raise ValueError(f"request profile requires /v1/{endpoint}")

    if profile.get("fim"):
        prompt = payload.get("prompt")
        prompts = prompt if isinstance(prompt, list) else [prompt]
        if not prompts or any(
            not isinstance(item, str)
            or not all(token in item for token in FIM_TOKENS)
            or not (item.index(FIM_TOKENS[0]) < item.index(FIM_TOKENS[1]) < item.index(FIM_TOKENS[2]))
            for item in prompts
        ):
            raise ValueError("FIM request requires ordered <|fim_prefix|>, <|fim_suffix|>, and <|fim_middle|> tokens")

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


def apply_cpu_vision(payload: dict, record: dict, encoder=None) -> dict:
    if record.get("vision_device") != "cpu":
        return payload
    if encoder is None:
        from .vision_cpu import encode_image as encoder

    payload = dict(payload)
    messages = []
    for message in payload.get("messages", []):
        message = dict(message)
        content = message.get("content")
        if isinstance(content, list):
            rewritten = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_embeds":
                    raise ValueError("client-supplied image_embeds are not allowed with CPU vision")
                if not isinstance(part, dict) or part.get("type") != "image_url":
                    rewritten.append(part)
                    continue
                image_url = part.get("image_url")
                url = image_url.get("url") if isinstance(image_url, dict) else image_url
                if not isinstance(url, str):
                    raise ValueError("image_url must contain a URL")
                encoded = {"type": "image_embeds", "image_embeds": encoder(record["load_target"], url)}
                if "uuid" in part:
                    encoded["uuid"] = part["uuid"]
                rewritten.append(encoded)
            message["content"] = rewritten
        messages.append(message)
    if "messages" in payload:
        payload["messages"] = messages
    return payload


class ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    @property
    def service(self):
        return self.server.service  # type: ignore[attr-defined]

    def do_GET(self) -> None:
        self.handle_request()

    def do_POST(self) -> None:
        self.handle_request()

    def do_DELETE(self) -> None:
        self.handle_request()

    def handle_request(self) -> None:
        path = urlsplit(self.path).path
        if (
            (path.startswith("/control/") or path.startswith("/v1/"))
            and self.service.public_api_key
            and not self.authorized(self.service.public_api_key)
        ):
            self.respond_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
            return
        if path.startswith("/control/") or path == "/control/models":
            self.handle_control(path)
            return
        if self.command == "GET" and path == "/v1/models":
            self.respond_json(HTTPStatus.OK, self.service.request_models())
            return
        self.forward_request()

    def handle_control(self, path: str) -> None:
        try:
            if self.command == "GET" and path == "/control/models":
                self.respond_json(HTTPStatus.OK, self.service.list_models())
                return
            if self.command == "GET" and path == "/control/models/current":
                self.respond_json(HTTPStatus.OK, self.service.current_model())
                return
            if self.command == "GET" and path == "/control/overhead":
                self.respond_json(HTTPStatus.OK, self.service.overhead())
                return
            if self.command == "POST" and path == "/control/models/load":
                self.respond_json(HTTPStatus.OK, self.service.load_model(self.read_json_body()))
                return
            if self.command == "POST" and path == "/control/models/load-async":
                self.respond_json(HTTPStatus.ACCEPTED, self.service.start_load_model(self.read_json_body()))
                return
            if self.command == "POST" and path == "/control/models/unload":
                self.respond_json(HTTPStatus.OK, self.service.unload_model())
                return
            if self.command == "POST" and path == "/control/models/pull":
                self.respond_json(HTTPStatus.ACCEPTED, self.service.start_pull_model(self.read_json_body()))
                return
            if self.command == "GET" and path.startswith("/control/jobs/"):
                self.respond_json(HTTPStatus.OK, self.service.job_status(path.rsplit("/", 1)[-1]))
                return
            self.respond_json(HTTPStatus.NOT_FOUND, {"error": "unknown control route"})
        except Exception as exc:  # noqa: BLE001
            status = getattr(exc, "status_code", HTTPStatus.BAD_REQUEST)
            self.respond_json(status, {"error": str(exc)})

    def forward_request(self) -> None:
        path = urlsplit(self.path).path
        url = self.service.backend_url() + self.path
        headers = {
            key: value
            for key, value in self.headers.items()
            if key.lower() not in HOP_BY_HOP_HEADERS
            and key.lower() not in {"host", "authorization"}
        }
        headers.update(self.service.backend_headers())
        body = self.read_body()
        if self.command == "POST" and body:
            try:
                payload = json.loads(body.decode("utf-8"))
                requested_model = payload.get("model", "")
                selector = self.service.registry.selector_for_request(requested_model)
                resolved = self.service.registry.resolve_request_profile(requested_model)
                try:
                    record = self.service.registry.get_model(selector)
                except RegistryError:
                    record = {}
                if not record:
                    raise ValueError(f"unknown model selector '{requested_model}'")
                if self.service.api_model_switching:
                    self.service.ensure_request_model(selector)
                else:
                    active, _active_record = self.service.registry.current()
                    if active != selector:
                        raise self.service.model_not_loaded(selector)
                if resolved:
                    payload = apply_request_profile(path, payload, *resolved)
                else:
                    payload = dict(payload)
                    payload["model"] = record["name"]
                payload = apply_request_defaults(payload, self.service.registry.request_profile(payload.get("model", "")))
                payload = apply_cpu_vision(payload, record)
                body = json.dumps(payload).encode("utf-8")
                headers["Content-Length"] = str(len(body))
            except (UnicodeDecodeError, json.JSONDecodeError):
                pass
            except Exception as exc:  # noqa: BLE001
                status = getattr(exc, "status_code", HTTPStatus.BAD_REQUEST)
                self.respond_json(status, {"error": str(exc)})
                return
        try:
            response = requests.request(
                self.command,
                url,
                headers=headers,
                data=body if body else None,
                stream=True,
                timeout=300,
            )
        except requests.RequestException as exc:
            self.respond_json(HTTPStatus.BAD_GATEWAY, {"error": f"backend request failed: {exc}"})
            return
        self.send_response(response.status_code)
        for key, value in response.headers.items():
            if key.lower() in HOP_BY_HOP_HEADERS or key.lower() == "content-length":
                continue
            self.send_header(key, value)
        self.send_header("Connection", "close")
        self.end_headers()
        for chunk in response.iter_content(chunk_size=65536):
            if chunk:
                self.wfile.write(chunk)
        self.wfile.flush()

    def read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length", "0") or "0")
        return self.rfile.read(length) if length > 0 else b""

    def authorized(self, expected_key: str) -> bool:
        scheme, separator, token = self.headers.get("Authorization", "").partition(" ")
        return (
            bool(separator)
            and scheme.lower() == "bearer"
            and hmac.compare_digest(token, expected_key)
        )

    def read_json_body(self) -> dict:
        body = self.read_body()
        return json.loads(body.decode("utf-8")) if body else {}

    def respond_json(self, status: int | HTTPStatus, payload: dict) -> None:
        encoded = json.dumps(payload).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)
