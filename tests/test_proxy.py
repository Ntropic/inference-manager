import json
import io
import types

import pytest

from llm_control.app import HttpError
from llm_control.proxy import ProxyHandler, apply_cpu_vision, apply_request_defaults, apply_request_profile


PROFILE = {
    "endpoint": "completions",
    "fim": True,
    "append_stop": ["<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"],
}


def make_handler(service, method: str, path: str, payload: dict | None = None):
    body = json.dumps(payload).encode() if payload is not None else b""
    handler = ProxyHandler.__new__(ProxyHandler)
    handler.path = path
    handler.command = method
    handler.headers = {"Content-Length": str(len(body))}
    handler.server = types.SimpleNamespace(service=service)
    handler.rfile = io.BytesIO(body)
    handler.wfile = io.BytesIO()
    handler.send_response = lambda _status: None
    handler.send_header = lambda *_args: None
    handler.end_headers = lambda: None
    responses = []
    handler.respond_json = lambda status, value: responses.append((status, value))
    return handler, responses


def empty_backend_response():
    return types.SimpleNamespace(
        status_code=200,
        headers={},
        iter_content=lambda **_kwargs: [],
    )


def test_fim_profile_maps_model_and_appends_stops() -> None:
    payload = apply_request_profile(
        "/v1/completions",
        {
            "model": "qwen:fim",
            "prompt": "<|fim_prefix|>left<|fim_suffix|>right<|fim_middle|>",
            "temperature": 0.8,
            "stop": ["client-stop", "<|fim_prefix|>"],
        },
        "qwen",
        PROFILE,
    )

    assert payload["model"] == "qwen"
    assert payload["temperature"] == 0.8
    assert payload["stop"] == [
        "client-stop",
        "<|fim_prefix|>",
        "<|fim_suffix|>",
        "<|fim_middle|>",
    ]


def test_fim_profile_rejects_chat_and_missing_markers() -> None:
    with pytest.raises(ValueError, match="requires /v1/completions"):
        apply_request_profile("/v1/chat/completions", {"model": "qwen:fim"}, "qwen", PROFILE)

    with pytest.raises(ValueError, match="FIM request requires"):
        apply_request_profile(
            "/v1/completions",
            {"model": "qwen:fim", "prompt": "plain prefix"},
            "qwen",
            PROFILE,
        )


def test_request_defaults_select_most_specific_first_tie_and_merge_caller() -> None:
    profile = {
        "parameters": {"temperature": 1.0, "nested": {"base": 1, "caller": 0}},
        "subprofiles": [
            {"conditions": {"mode": "instruct"}, "parameters": {"temperature": 0.7}},
            {
                "conditions": {"mode": "instruct", "chat.enable_thinking": False},
                "parameters": {"temperature": 0.6, "top_p": 0.8},
            },
            {
                "conditions": {"mode": "instruct", "chat.enable_thinking": False},
                "parameters": {"temperature": 0.5},
            },
        ],
    }

    result = apply_request_defaults(
        {"mode": "instruct", "chat": {"enable_thinking": False}, "nested": {"caller": 2}},
        profile,
    )

    assert result["temperature"] == 0.6
    assert result["top_p"] == 0.8
    assert result["nested"] == {"base": 1, "caller": 2}


def test_request_defaults_fall_back_and_models_without_profiles_are_unchanged() -> None:
    payload = {"model": "other", "temperature": 0.2}
    assert apply_request_defaults(payload, {}) == payload
    assert apply_request_defaults(payload, {"parameters": {"temperature": 1.0, "top_p": 0.9}}) == {
        "model": "other",
        "temperature": 0.2,
        "top_p": 0.9,
    }


def test_cpu_vision_rewrites_image_url() -> None:
    payload = {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "describe"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
    ]}]}
    result = apply_cpu_vision(
        payload,
        {"vision_device": "cpu", "load_target": "/models/qwen"},
        lambda model, url: {"image_embeds": model, "image_grid_thw": url},
    )

    assert result["messages"][0]["content"][1] == {
        "type": "image_embeds",
        "image_embeds": {
            "image_embeds": "/models/qwen",
            "image_grid_thw": "data:image/png;base64,AA==",
        },
    }


def test_cpu_vision_rejects_client_embeds() -> None:
    with pytest.raises(ValueError, match="client-supplied image_embeds"):
        apply_cpu_vision(
            {"messages": [{"content": [{"type": "image_embeds", "image_embeds": "unsafe"}]}]},
            {"vision_device": "cpu", "load_target": "/models/qwen"},
        )


def test_public_api_key_rejects_missing_bearer_token() -> None:
    handler = ProxyHandler.__new__(ProxyHandler)
    handler.path = "/control/models"
    handler.headers = {}
    handler.server = types.SimpleNamespace(
        service=types.SimpleNamespace(public_api_key="public-secret")
    )
    responses = []
    handler.respond_json = lambda status, payload: responses.append((status, payload))

    handler.handle_request()

    assert int(responses[0][0]) == 401
    assert responses[0][1] == {"error": "unauthorized"}


@pytest.mark.parametrize(
    ("method", "path"),
    [("POST", "/control/models"), ("DELETE", "/control/models/example")],
)
def test_model_mutation_routes_are_not_exposed(method, path) -> None:
    handler = ProxyHandler.__new__(ProxyHandler)
    handler.command = method
    handler.server = types.SimpleNamespace(service=types.SimpleNamespace())
    responses = []
    handler.respond_json = lambda status, payload: responses.append((status, payload))

    handler.handle_control(path)

    assert int(responses[0][0]) == 404


@pytest.mark.parametrize("enabled", [False, True])
def test_v1_models_catalog_follows_switching_setting(enabled: bool) -> None:
    catalog = {"object": "list", "data": [{"id": "example"}]}
    service = types.SimpleNamespace(
        public_api_key="",
        api_model_switching=enabled,
        request_models=lambda: catalog,
    )
    handler, responses = make_handler(service, "GET", "/v1/models")
    forwarded = []
    handler.forward_request = lambda: forwarded.append(True)

    handler.handle_request()

    assert [(int(status), payload) for status, payload in responses] == [(200, catalog)]
    assert forwarded == []


@pytest.mark.parametrize("enabled", [False, True])
def test_proxy_switches_virtual_model_then_forwards_base(
    enabled: bool, monkeypatch
) -> None:
    switched = []
    forwarded = {}
    registry = types.SimpleNamespace(
        selector_for_request=lambda _name: "qwen",
        resolve_request_profile=lambda name: ("qwen", PROFILE)
        if name == "qwen:fim"
        else None,
        request_profile=lambda _name: {},
        get_model=lambda _name: {"name": "qwen"},
        current=lambda: ("qwen", {}),
    )
    service = types.SimpleNamespace(
        api_model_switching=enabled,
        registry=registry,
        ensure_request_model=lambda name: switched.append(name),
        model_not_loaded=lambda name: HttpError(409, f"{name} is not loaded"),
        backend_url=lambda: "http://127.0.0.1:8001",
        backend_headers=lambda: {},
    )
    handler, responses = make_handler(
        service,
        "POST",
        "/v1/completions",
        {
            "model": "qwen:fim",
            "prompt": "<|fim_prefix|>left<|fim_suffix|>right<|fim_middle|>",
        },
    )

    def request(*_args, **kwargs):
        forwarded.update(json.loads(kwargs["data"]))
        return empty_backend_response()

    monkeypatch.setattr("llm_control.proxy.requests.request", request)

    handler.forward_request()

    assert responses == []
    assert switched == (["qwen"] if enabled else [])
    assert forwarded["model"] == "qwen"
    assert forwarded["stop"] == list(PROFILE["append_stop"])


def test_proxy_preserves_model_switch_error_status(monkeypatch) -> None:
    registry = types.SimpleNamespace(
        selector_for_request=lambda name: name,
        resolve_request_profile=lambda _name: None,
        get_model=lambda _name: {"name": "missing"},
    )

    def fail_switch(_name):
        raise HttpError(409, "model is missing cache content")

    service = types.SimpleNamespace(
        api_model_switching=True,
        registry=registry,
        ensure_request_model=fail_switch,
        backend_url=lambda: "http://127.0.0.1:8001",
        backend_headers=lambda: {},
    )
    handler, responses = make_handler(
        service, "POST", "/v1/chat/completions", {"model": "missing"}
    )
    monkeypatch.setattr(
        "llm_control.proxy.requests.request",
        lambda *_args, **_kwargs: pytest.fail("failed switch was forwarded"),
    )

    handler.forward_request()

    assert [(int(status), payload) for status, payload in responses] == [
        (409, {"error": "model is missing cache content"})
    ]


def test_proxy_replaces_client_authorization_with_backend_key(monkeypatch) -> None:
    handler = ProxyHandler.__new__(ProxyHandler)
    handler.path = "/v1/models"
    handler.command = "GET"
    handler.headers = {"Authorization": "Bearer client-secret"}
    handler.server = types.SimpleNamespace(service=types.SimpleNamespace(
        backend_url=lambda: "http://127.0.0.1:8001",
        backend_headers=lambda: {"Authorization": "Bearer backend-secret"},
    ))
    handler.rfile = io.BytesIO()
    handler.wfile = io.BytesIO()
    handler.send_response = lambda _status: None
    handler.send_header = lambda *_args: None
    handler.end_headers = lambda: None
    seen = {}

    class Response:
        status_code = 200
        headers = {}

        def iter_content(self, **_kwargs):
            return []

    def request(*_args, **kwargs):
        seen.update(kwargs["headers"])
        return Response()

    monkeypatch.setattr("llm_control.proxy.requests.request", request)

    handler.forward_request()

    assert seen["Authorization"] == "Bearer backend-secret"
