from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest
import requests

from inference_manager.backends import vllm


@pytest.fixture
def native_http(monkeypatch):
    calls = []
    responses = []

    def request(method, url, **kwargs):
        calls.append((method, url.rsplit("/", 1)[-1], kwargs))
        result = responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: result)

    monkeypatch.setattr(requests, "request", request)
    monkeypatch.setattr(vllm.time, "sleep", lambda _seconds: None)
    return calls, responses


def test_canonical_offload_modes_enable_native_sleep_without_legacy_pool():
    record = {"args": {}, "launch_env": {}, "offload_modes": ["sleep-1"]}
    original = deepcopy(record)
    prepared = vllm.prepare_launch(record, parking_enabled=False)
    assert prepared["args"]["enable-sleep-mode"] is True
    assert prepared["launch_env"]["VLLM_SERVER_DEV_MODE"] == "1"
    assert record == original

    disabled = vllm.prepare_launch(
        {**record, "sleep_level": 1, "offload_modes": []}, parking_enabled=True
    )
    assert "enable-sleep-mode" not in disabled["args"]
    incompatible = vllm.prepare_launch(
        {**record, "args": {"kv-offloading-size": 8}}, parking_enabled=False
    )
    assert "enable-sleep-mode" not in incompatible["args"]


def test_sleep_waits_for_native_completion_and_preserves_authorization(native_http):
    calls, responses = native_http
    responses.extend([{}, {"is_sleeping": False}, {"is_sleeping": True}])
    headers = {"Authorization": "Bearer backend-token"}
    vllm.offload("http://native/", headers, {}, "sleep-1")
    assert [(method, route) for method, route, _ in calls] == [
        ("POST", "sleep"),
        ("GET", "is_sleeping"),
        ("GET", "is_sleeping"),
    ]
    assert calls[0][2]["params"] == {"level": 1, "mode": "wait"}
    assert all(kwargs["headers"] == headers for _, _, kwargs in calls)
    assert all(0 < kwargs["timeout"] <= 300 for _, _, kwargs in calls)


@pytest.mark.parametrize("mode", ["sleep-1", "sleep-2"])
def test_resume_restores_weights_before_native_execution_can_resume(mode, native_http):
    calls, responses = native_http
    responses.extend([{}] * (3 if mode == "sleep-2" else 1))
    responses.extend([{"is_sleeping": True}, {"is_sleeping": False}])
    vllm.resume_offload("http://native", {}, {}, mode)
    if mode == "sleep-2":
        assert [(method, route) for method, route, _ in calls[:3]] == [
            ("POST", "wake_up"),
            ("POST", "collective_rpc"),
            ("POST", "wake_up"),
        ]
        assert calls[0][2]["params"] == {"tags": ["weights"]}
        rpc = calls[1][2]
        assert rpc["json"] == {
            "method": "reload_weights",
            "args": [],
            "kwargs": {},
            "timeout": rpc["timeout"],
        }
        assert calls[2][2]["params"] == {"tags": ["kv_cache"]}
    else:
        assert calls[0][:2] == ("POST", "wake_up")
        assert "params" not in calls[0][2]
    assert [(method, route) for method, route, _ in calls[-2:]] == [
        ("GET", "is_sleeping"),
        ("GET", "is_sleeping"),
    ]


def test_failed_weight_reload_never_wakes_kv_cache(native_http):
    calls, responses = native_http
    responses.extend([{}, requests.HTTPError("reload failed")])
    with pytest.raises(requests.HTTPError, match="reload failed"):
        vllm.resume_offload("http://native", {}, {}, "sleep-2")
    assert [route for _, route, _ in calls] == ["wake_up", "collective_rpc"]


@pytest.mark.parametrize("hook", [vllm.offload, vllm.resume_offload])
@pytest.mark.parametrize(
    ("record", "mode", "reason"),
    [
        ({}, "unsupported", "unsupported vLLM offload mode"),
        ({"args": {"kv-offloading-size": 8}}, "sleep-1", "native KV offloading"),
        (
            {"args": {"speculative-config": {"method": "mtp"}}},
            "sleep-2",
            "speculative level 2",
        ),
        ({"args": {"load-format": "tensorizer"}}, "sleep-2", "reloadable checkpoint"),
    ],
)
def test_incompatible_offload_is_rejected_before_native_mutation(
    hook, record, mode, reason, native_http
):
    calls, _ = native_http
    original = deepcopy(record)
    with pytest.raises(ValueError, match=reason):
        hook("http://native", {}, record, mode)
    assert calls == []
    assert record == original


@pytest.mark.parametrize("payload", [{"is_sleeping": 1}, {"is_sleeping": None}, []])
def test_invalid_native_state_cannot_confirm_sleep(payload, native_http):
    _, responses = native_http
    responses.extend([{}, payload])
    with pytest.raises(RuntimeError, match="sleep state response is invalid"):
        vllm.offload("http://native", {}, {}, "sleep-1")


def test_resume_deadline_covers_entire_weight_restore(monkeypatch):
    now = 0
    calls = []

    def request(method, url, **_kwargs):
        nonlocal now
        calls.append((method, url))
        now = 10
        return SimpleNamespace(raise_for_status=lambda: None)

    monkeypatch.setattr(vllm.time, "monotonic", lambda: now)
    monkeypatch.setattr(requests, "request", request)
    with pytest.raises(TimeoutError, match="transition timed out"):
        vllm.resume("http://native", {}, 2, timeout=10)
    assert calls == [("POST", "http://native/wake_up")]


def test_host_backup_budget_accounts_for_parallel_workers():
    record = {
        "args": {
            "tensor-parallel-size": 2,
            "pipeline-parallel-size": 2,
            "data-parallel-size": 8,
            "data-parallel-size-local": 2,
        }
    }
    modes = vllm.offload_modes(record, {"memory_profile": {"weights_gib": 3}})
    assert modes[0].retained.host_gib == 28
    assert modes[0].retained.gpu_gib == ()
    assert modes[1].retained.host_gib == 52
    assert modes[1].resume.gpu_gib == ()
    for value in (None, True, -1, float("nan")):
        modes = vllm.offload_modes({}, {"memory_profile": {"weights_gib": value}})
        assert all(mode.retained.host_gib is None for mode in modes)
    for args in ({"cpu-offload-gb": 8}, {"offload-group-size": 2}):
        modes = vllm.offload_modes(
            {"args": args}, {"memory_profile": {"weights_gib": 3}}
        )
        assert modes[0].retained.host_gib == 7
        assert modes[1].retained.host_gib is None
