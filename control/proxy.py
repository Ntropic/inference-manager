from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from urllib.parse import urlsplit

import requests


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
        if path.startswith("/control/") or path == "/control/models":
            self.handle_control(path)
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
            if self.command == "POST" and path == "/control/models":
                self.respond_json(HTTPStatus.CREATED, self.service.add_model(self.read_json_body()))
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
            if self.command == "DELETE" and path.startswith("/control/models/"):
                self.respond_json(HTTPStatus.OK, self.service.remove_model(path.rsplit("/", 1)[-1]))
                return
            self.respond_json(HTTPStatus.NOT_FOUND, {"error": "unknown control route"})
        except Exception as exc:  # noqa: BLE001
            status = getattr(exc, "status_code", HTTPStatus.BAD_REQUEST)
            self.respond_json(status, {"error": str(exc)})

    def forward_request(self) -> None:
        url = self.service.backend_url() + self.path
        headers = {key: value for key, value in self.headers.items() if key.lower() not in HOP_BY_HOP_HEADERS and key.lower() != "host"}
        body = self.read_body()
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

    def log_message(self, format: str, *args) -> None:
        return
