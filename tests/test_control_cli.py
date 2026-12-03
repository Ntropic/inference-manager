from __future__ import annotations

import argparse
import io
import json
import math
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from inference_manager.cli import benchmark as benchmark_cli
from inference_manager.backends import native_args
from inference_manager.backends import vllm as vllm_backend
from inference_manager.config import read_env


CONTROL = runpy.run_path(
    str(Path(__file__).resolve().parent.parent / "inference_manager" / "cli" / "main.py")
)
CONTROL.update(vars(benchmark_cli))


@pytest.fixture
def mock_install_configuration(monkeypatch):
    monkeypatch.setitem(
        CONTROL["cmd_install"].__globals__, "configure_installation",
        lambda _config, _backends, env, _args: env,
    )


@pytest.mark.parametrize(
    ("arguments", "path", "payload"),
    [
        (["--memory", "one", "two@small"], "/control/memory", {"names": ["one", "two@small"]}),
        (["--recalibrate", "one"], "/control/memory/recalibrate", {"name": "one"}),
    ],
)
def test_memory_cli_forwards_selectors_and_recalibration(
    monkeypatch, capsys, arguments, path, payload
) -> None:
    calls = []
    monkeypatch.setitem(
        CONTROL["cmd_memory"].__globals__,
        "request",
        lambda method, path, payload: (
            calls.append((method, path, payload))
            or {
                "fits": None,
            }
        ),
    )
    assert CONTROL["main"](["info", *arguments]) == 0
    assert calls == [("POST", path, payload)]
    assert json.loads(capsys.readouterr().out) == {"fits": None}


def test_memory_cli_rejects_ad_hoc_reserve_and_mixed_operations():
    with pytest.raises(SystemExit):
        CONTROL["main"](["info", "--memory", "--reserve-gib", "2"])
    with pytest.raises(SystemExit):
        CONTROL["main"](["info", "--memory", "one", "--recalibrate", "two"])


def test_backend_metrics_uses_public_auth(monkeypatch) -> None:
    calls = []
    globals_ = CONTROL["read_backend_metrics"].__globals__
    monkeypatch.setitem(globals_, "ENV", {"INFERENCE_MANAGER_PUBLIC_API_KEY": "test"})
    monkeypatch.setattr(globals_["requests"], "request", lambda method, url, **kwargs:
                        calls.append((method, url, kwargs)) or SimpleNamespace(text="metrics", raise_for_status=lambda: None))
    assert CONTROL["read_backend_metrics"]() == "metrics"
    assert calls[0][0] == "GET"
    assert calls[0][2]["headers"] == {"Authorization": "Bearer test"}
    assert calls[0][2]["timeout"] == 5
    def offline(*_args, **_kwargs):
        raise globals_["requests"].ConnectionError("offline")

    monkeypatch.setattr(globals_["requests"], "request", offline)
    assert CONTROL["read_backend_metrics"]() == ""


def test_completion_lists_local_model_names(tmp_path, monkeypatch, capsys) -> None:
    config_dir = tmp_path / ".inference-manager"
    config_dir.mkdir()
    (config_dir / "models.yaml").write_text(
        "models:\n  model:a:\n    variants: {mtp3: {}}\n  model:b: {}\n",
        encoding="utf-8",
    )
    monkeypatch.setitem(
        CONTROL["completion_candidates"].__globals__, "CONFIG_DIR", config_dir
    )

    assert CONTROL["main"](["__complete", "load", "model:"]) == 0
    assert capsys.readouterr().out == "model:a\nmodel:a@mtp3\nmodel:b\n"


def test_install_refuses_noninteractive_input(monkeypatch) -> None:
    monkeypatch.setattr(CONTROL["sys"], "stdin", io.StringIO())
    with pytest.raises(SystemExit) as exc:
        CONTROL["main"](["install"])
    assert exc.value.code == 2


def test_models_file_accepts_parked_limit_and_sleep_level(tmp_path) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(
        "parked_model_limit: 1\n"
        "backend_defaults:\n"
        "  vllm:\n"
        "    sleep_level: 1\n"
        "models:\n"
        "  example:\n"
        "    backend: vllm\n"
        "    load_target: org/example\n"
        "    variants:\n"
        "      cold:\n"
        "        sleep_level: 0\n",
        encoding="utf-8",
    )

    CONTROL["validate_models_file"](path)


def test_models_file_rejects_invalid_parked_limit(tmp_path) -> None:
    path = tmp_path / "models.yaml"
    path.write_text("parked_model_limit: true\nmodels: {}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="parked_model_limit"):
        CONTROL["validate_models_file"](path)


def test_install_interactively_dispatches_selected_backends(
    tmp_path, monkeypatch, mock_install_configuration
) -> None:
    class TTY(io.StringIO):
        def isatty(self) -> bool:
            return True

    config = tmp_path / ".inference-manager"
    config.mkdir()
    (config / "models.yaml").write_text("models: {}\n", encoding="utf-8")
    (config / ".env").write_text(
        "INFERENCE_MANAGER_BACKEND_API_KEY=secret\n", encoding="utf-8"
    )
    env = {
        "INFERENCE_MANAGER_HOST": "127.0.0.1",
        "INFERENCE_MANAGER_BACKEND_API_KEY": "secret",
    }
    calls = []
    backends = {
        name: SimpleNamespace(
            NAME=name,
            DISPLAY_NAME=name,
            install=lambda root, config_dir, selected_env, *, rebuild, name=name: (
                calls.append((name, root, config_dir, selected_env, rebuild)) or 0
            ),
        )
        for name in ("vllm", "llama.cpp", "third")
    }
    globals_ = CONTROL["cmd_install"].__globals__
    monkeypatch.setattr(CONTROL["sys"], "stdin", TTY())
    monkeypatch.setitem(globals_, "install_config_dir", lambda **_: config)
    monkeypatch.setitem(globals_, "load_backends", lambda **_: backends)
    monkeypatch.setitem(
        globals_, "validate_install_env", lambda _config, _backends=None: env
    )
    monkeypatch.setitem(globals_, "validate_models_file", lambda _: None)
    monkeypatch.setitem(globals_, "user_service_path", lambda: tmp_path / "no-service")
    monkeypatch.setitem(
        globals_,
        "select_install_actions",
        lambda *_args: {"vllm", "third"},
    )
    monkeypatch.setitem(
        globals_, "read_env", lambda _: {"INFERENCE_MANAGER_BACKEND_API_KEY": "secret"}
    )
    monkeypatch.setitem(globals_, "config_environment", lambda _: env)
    assert CONTROL["main"](["install", "--rebuild", "--yes"]) == 0
    assert calls == [
        ("vllm", CONTROL["ROOT"], config, env, True),
        ("third", CONTROL["ROOT"], config, env, True),
    ]


def test_install_env_runs_only_selected_backend_validators(
    tmp_path, monkeypatch
) -> None:
    config = tmp_path / ".inference-manager"
    config.mkdir()
    (config / ".env").write_text(
        "INFERENCE_MANAGER_HOST=127.0.0.1\n"
        "INFERENCE_MANAGER_PORT=8000\n"
        "INFERENCE_MANAGER_BACKEND_PORT=8001\n"
        "INFERENCE_MANAGER_HF_CACHE_DIR=/models\n"
        "INFERENCE_MANAGER_STATUS_FILE=state.json\n",
        encoding="utf-8",
    )
    called = []
    plugin = SimpleNamespace(
        validate_install_env=lambda root, config_dir, env: (
            called.append((root, config_dir, env)) or []
        )
    )
    globals_ = CONTROL["validate_install_env"].__globals__
    monkeypatch.setitem(
        globals_, "config_environment", lambda _: read_env(config / ".env")
    )

    env = CONTROL["validate_install_env"](config, {"selected": plugin})

    assert env["INFERENCE_MANAGER_PORT"] == "8000"
    assert called == [(CONTROL["ROOT"], config, env)]


def test_ls_distinguishes_selected_from_loaded(capsys, monkeypatch) -> None:
    monkeypatch.setitem(
        CONTROL["cmd_ls"].__globals__,
        "request",
        lambda *_: {
            "default_model": "pruned",
            "selected_model": "pruned",
            "loaded_model": None,
            "models": [
                {
                    "name": "pruned",
                    "backend": "vllm",
                    "args": {"max-model-len": 262144},
                    "cache": {"exists": True, "complete": True, "bytes": 1024},
                }
            ],
        },
    )

    assert CONTROL["cmd_ls"](argparse.Namespace()) == 0
    output = capsys.readouterr().out
    assert "SELECTED  LOADED" in output
    assert "*  yes               pruned" in output


def test_ls_uses_plugin_context_argument(capsys, monkeypatch) -> None:
    globals_ = CONTROL["cmd_ls"].__globals__
    monkeypatch.setitem(
        globals_, "load_backends",
        lambda: {"example": SimpleNamespace(MAX_CONTEXT_ARG="window-size")},
    )
    monkeypatch.setitem(
        globals_, "request",
        lambda *_args: {
            "models": [{
                "name": "custom-model", "backend": "example",
                "args": {"window-size": 131072, "max-model-len": 42, "ctx-size": 99},
            }]
        },
    )
    assert CONTROL["cmd_ls"](argparse.Namespace()) == 0
    row = capsys.readouterr().out.splitlines()[1].split()
    assert row == ["custom-model", "example", "131072", "missing"]


def test_ls_marks_variant_selector_state(capsys, monkeypatch) -> None:
    monkeypatch.setitem(
        CONTROL["cmd_ls"].__globals__,
        "request",
        lambda *_: {
            "default_model": "qwen@mtp3",
            "selected_model": "qwen@mtp3",
            "loaded_model": "qwen@mtp3",
            "models": [
                {
                    "name": "qwen",
                    "selector": "qwen@mtp3",
                    "backend": "vllm",
                    "args": {},
                    "cache": {"exists": True, "complete": True, "bytes": 0},
                }
            ],
        },
    )

    assert CONTROL["cmd_ls"](argparse.Namespace()) == 0
    assert "*  yes       yes     qwen@mtp3" in capsys.readouterr().out


def test_ls_distinguishes_invalid_manifest_from_partial(capsys, monkeypatch) -> None:
    monkeypatch.setitem(
        CONTROL["cmd_ls"].__globals__,
        "request",
        lambda *_: {
            "models": [
                {
                    "name": "invalid",
                    "backend": "vllm",
                    "args": {},
                    "cache": {
                        "exists": True,
                        "complete": False,
                        "bytes": 1024,
                        "incomplete_files": 0,
                    },
                },
                {
                    "name": "partial",
                    "backend": "vllm",
                    "args": {},
                    "cache": {
                        "exists": True,
                        "complete": False,
                        "bytes": 1024,
                        "incomplete_files": 2,
                    },
                },
            ]
        },
    )

    assert CONTROL["cmd_ls"](argparse.Namespace()) == 0
    output = capsys.readouterr().out
    assert "invalid manifest" in output
    assert "partial 0.0G/2" in output


def test_load_progress_omits_cache_incomplete_and_pid(capsys) -> None:
    job = {
        "id": "job",
        "model": "example",
        "load_target": "org/example",
        "status": "complete",
        "message": "ready",
        "cache": {"bytes": 1024, "incomplete_files": 2},
        "backend_launch_status": {"pid": 1234},
        "served_names": ["example"],
    }

    assert CONTROL["print_load_progress"](job, 5, False) == 0
    output = capsys.readouterr().out
    assert "cache " not in output
    assert "incomplete" not in output
    assert "pid 1234" not in output
    assert "elapsed" in output


def test_basalt_monitor_uses_vllm_columns() -> None:
    assert CONTROL["format_basalt_monitor_line"]({"live": {"state": "idle"}}) is None
    row = CONTROL["format_basalt_monitor_line"]({
        "live": {"state": "generating", "prefill_tok_s_mean": 3100, "tok_s": 160.5,
                 "slots": {"active": 1}, "queued": 0},
        "totals": {"prompt": 4096, "reused": 2048},
        "requests": [{"hit_rate": 0.93}],
    })
    assert len(row.splitlines()) == 1
    assert [cell.strip() for cell in row.split(" │ ")][1:] == [
        "0.0", "160.5", "1", "0", "-", "50.0", "-",
    ]


def test_monitor_line_is_compact() -> None:
    line = (
        "INFO 08-21 12:21:31 [loggers.py:310] Engine 000: "
        "Avg prompt throughput: 2048.5 tokens/s, Avg generation throughput: 93.0 tokens/s, "
        "Running: 1 reqs, Waiting: 0 reqs, GPU KV cache usage: 27.7%, "
        "Prefix cache hit rate: 81.2%"
    )
    values = vllm_backend.monitor_line(line)
    assert values is not None
    assert CONTROL["format_monitor_line"](values) == (
        "12:21:31 │        2048.5 │             93.0 │      1 │ "
        "     0 │          27.7 │         81.2 │            -"
    )
    assert CONTROL["format_monitor_line"](values, 0.625) == (
        "12:21:31 │        2048.5 │             93.0 │      1 │ "
        "     0 │          27.7 │         81.2 │         62.5"
    )
    deferred = vllm_backend.monitor_line(
        line.replace("Waiting: 0 reqs,", "Waiting: 0 reqs, Deferred: 2 reqs,")
    )
    assert deferred and CONTROL["format_monitor_line"](deferred)


@pytest.mark.parametrize('extra', ['', 'Deferred: 2 reqs, ', 'Preemptions: 3, ',
                                   'Deferred: 2 reqs, Preemptions: 3, ',
                                   'Finished: 0 reqs, ',
                                   'Deferred: 2 reqs, Preemptions: 3, Finished: 4 reqs, '])
@pytest.mark.parametrize('prefix', [None, 0.0, 81.2])
def test_monitor_optional_fields(extra, prefix):
    line = (
        '(APIServer pid=3016456) INFO 10-06 12:15:17 [loggers.py:320] Engine 000: '
        'Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 16.6 tokens/s, '
        f'Running: 1 reqs, Waiting: 0 reqs, {extra}GPU KV cache usage: 2.6%'
    )
    if prefix is not None:
        line += f', Prefix cache hit rate: {prefix}%'
    # Other cache statistics must not be mistaken for the local prefix rate.
    line += ', External prefix cache hit rate: 42.0%, MM cache hit rate: 60.0%'
    values = vllm_backend.monitor_line(line)
    assert values is not None
    assert values['generation'] == 16.6
    assert values['active'] == 1
    assert values['prefix_hit'] == prefix
    row = CONTROL['format_monitor_line'](values).split(' │ ')
    assert row[-2].strip() == ('-' if prefix is None else f'{prefix:.1f}')
    assert vllm_backend.monitor_line('unrelated log message') is None


def test_kernel_events_compact_repeated_numeric_variants() -> None:
    events = [
        (1.0, "NVRM: GPU0 rpc failed for sequence 3951 @ file.c:273"),
        (1.1, "NVRM: GPU0 rpc failed for sequence 3952 @ file.c:273"),
        (1.2, "NVRM: GPU0 rpc failed for sequence 3953 @ file.c:844"),
    ]

    lines = CONTROL["compact_kernel_events"](events)

    assert len(lines) == 1
    assert "x3" in lines[0]
    assert "sequence {3951..3953}" in lines[0]
    assert "file.c:{273,844}" in lines[0]


def test_crash_journal_reader_keeps_bounded_window_and_detects_failure() -> None:
    from collections import deque
    from threading import Event

    stream = [
        json.dumps({"__REALTIME_TIMESTAMP": str(timestamp), "MESSAGE": message}) + "\n"
        for timestamp, message in [
            (1_000_000, "old"),
            (7_000_000, "still running"),
            (8_000_000, "EngineCore encountered a fatal error"),
        ]
    ]
    events = deque(maxlen=50_000)
    failure, crash_time = Event(), []

    CONTROL["_read_crash_journal"](stream, events, failure, crash_time, 5)

    assert list(events) == [
        (7.0, "still running"),
        (8.0, "EngineCore encountered a fatal error"),
    ]
    assert failure.is_set()
    assert crash_time == [8.0]


def test_privileged_kernel_window_retries_root_authentication_and_filters_noise(
    monkeypatch,
) -> None:
    calls = []
    output = "\n".join(
        [
            json.dumps(
                {"__REALTIME_TIMESTAMP": "7000000", "MESSAGE": "unrelated kernel line"}
            ),
            json.dumps(
                {"__REALTIME_TIMESTAMP": "8000000", "MESSAGE": "NVRM: GPU0 Xid 79"}
            ),
        ]
    )

    def fake_run(command, **_):
        calls.append(command)
        return SimpleNamespace(returncode=0 if len(calls) == 2 else 127, stdout=output)

    monkeypatch.setattr(CONTROL["os"], "geteuid", lambda: 1000)
    monkeypatch.setattr(CONTROL["subprocess"], "run", fake_run)

    assert CONTROL["_privileged_kernel_window"](5, 10) == [(8.0, "NVRM: GPU0 Xid 79")]
    assert len(calls) == 2
    assert calls[0][0:4] == ["su", "--shell", "/bin/sh", "--command"]
    assert calls[0][-1] == "root"
    assert "/usr/bin/journalctl -k" in calls[0][4]
    assert "--since" in calls[0][4] and "--until" in calls[0][4]


def test_crash_watch_keeps_service_log_when_authentication_fails(
    tmp_path, monkeypatch
) -> None:
    class Process:
        stdout = [
            json.dumps(
                {
                    "__REALTIME_TIMESTAMP": "8000000",
                    "MESSAGE": "EngineCore encountered a fatal error",
                }
            )
            + "\n"
        ]

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self):
            return 0

    class Thread:
        def __init__(self, target, args, **_):
            self.target, self.args = target, args

        def start(self):
            self.target(*self.args)

        def join(self, **_):
            pass

    output = tmp_path / "crash.log"
    monkeypatch.setattr(
        CONTROL["subprocess"], "Popen", lambda *_args, **_kwargs: Process()
    )
    monkeypatch.setattr(CONTROL["threading"], "Thread", Thread)
    monkeypatch.setitem(
        CONTROL["cmd_crash_watch"].__globals__,
        "_privileged_kernel_window",
        lambda *_: (_ for _ in ()).throw(SystemExit("authentication failed")),
    )

    with pytest.raises(SystemExit, match="authentication failed"):
        CONTROL["cmd_crash_watch"](
            argparse.Namespace(
                before=5,
                after=0,
                output=output,
            )
        )

    saved = output.read_text(encoding="utf-8")
    assert "EngineCore encountered a fatal error" in saved
    assert "[kernel]\nauthentication failed" in saved


def test_load_command_sends_temporary_backend_overrides(capsys, monkeypatch) -> None:
    requests = []
    watcher_args = []

    def fake_request(method, path, payload=None):
        requests.append((method, path, payload))
        if path == "/control/jobs/job1":
            return {"id": "job1", "status": "complete"}
        return {"id": "job1", "status": "starting"}

    def fake_watcher(args):
        assert requests[-1] == ("GET", "/control/jobs/job1", None)
        watcher_args.append(args)
        return 0

    monkeypatch.setitem(CONTROL["cmd_load"].__globals__, "request", fake_request)
    monkeypatch.setitem(
        CONTROL["cmd_load"].__globals__,
        "backend_for_selector",
        lambda _name: vllm_backend,
    )
    monkeypatch.setitem(
        CONTROL["cmd_load"].__globals__,
        "cmd_crash_watch",
        fake_watcher,
    )
    assert (
        CONTROL["main"](
            [
                "load",
                "qwen3.6:35b",
                "--no-stream",
                "--interval",
                "1",
                "--sanitize-cuda",
                "--sanitize-kernel",
                "triton_red_fused",
                "--sanitize-kernel",
                "cutlass",
                "--max-model-len",
                "32768",
                "--max-num-seqs",
                "1",
                "--enforce-eager",
                "--attention-backend",
                "TRITON_ATTN",
                "--moe-backend",
                "marlin",
                "--kv-cache-dtype",
                "turboquant_k8v4",
                "--kv-cache-layout",
                "HND",
                "--speculative-config",
                '{"method":"mtp","num_speculative_tokens":0}',
                "--parallel",
                "1",
                "--metrics",
            ]
        )
        == 0
    )
    assert requests == [
        (
            "POST",
            "/control/models/load-async",
            {
                "name": "qwen3.6:35b",
                "sanitize_cuda": True,
                "sanitize_kernels": ["triton_red_fused", "cutlass"],
                "extra_args": {
                    "max-model-len": "32768",
                    "max-num-seqs": "1",
                    "enforce-eager": True,
                    "attention-backend": "TRITON_ATTN",
                    "moe-backend": "marlin",
                    "kv-cache-dtype": "turboquant_k8v4",
                    "kv-cache-layout": "HND",
                    "speculative-config": '{"method":"mtp","num_speculative_tokens":0}',
                    "parallel": "1",
                    "metrics": True,
                },
            },
        ),
        ("GET", "/control/jobs/job1", None),
    ]
    assert '"status": "complete"' in capsys.readouterr().out
    assert len(watcher_args) == 1
    assert vars(watcher_args[0]) == {"before": 5, "after": 3, "output": None}


def test_forwarded_boolean_values_render_native_flags() -> None:
    for disabled, enabled in [("true", "false"), ("false", "true")]:
        parsed = CONTROL["parse_forwarded_args"](
            ["--no-async-scheduling", disabled, f"--async-scheduling={enabled}"]
        )
        assert native_args({"no-async-scheduling": True, **parsed}) == [
            "--no-async-scheduling" if disabled == "true" else "--async-scheduling"
        ]

    preserved = {
        "max-num-seqs": "10",
        "gpu-memory-utilization": "0.90",
        "speculative-config": '{"method":"mtp","disable_padded_drafter_batch":false}',
        "string-value": "False",
        "another-string": "true-ish",
        "null-value": "null",
    }
    tokens = [item for key, value in preserved.items() for item in (f"--{key}", value)]
    parsed = CONTROL["parse_forwarded_args"](
        [*tokens, "--repeat", "false", "--repeat", "text", "--repeat=true", "--bare"]
    )
    assert parsed == {**preserved, "repeat": [False, "text", True], "bare": True}
    assert native_args(parsed) == [*tokens, "--repeat", "text", "--repeat", "--bare"]


def test_sanitize_kernel_requires_sanitize_cuda(monkeypatch) -> None:
    monkeypatch.setitem(
        CONTROL["cmd_load"].__globals__,
        "request",
        lambda *_args, **_kwargs: pytest.fail("request should not be sent"),
    )
    monkeypatch.setitem(
        CONTROL["cmd_load"].__globals__,
        "backend_for_selector",
        lambda _name: vllm_backend,
    )

    with pytest.raises(SystemExit, match="--sanitize-kernel requires --sanitize-cuda"):
        CONTROL["main"](["load", "qwen3.6:35b", "--sanitize-kernel", "triton_red"])


def test_crash_time_reads_configured_status_file(tmp_path, monkeypatch) -> None:
    status = tmp_path / "state" / "backend.json"
    status.parent.mkdir()
    status.write_text('{"updated_at": 123.5}\n', encoding="utf-8")
    monkeypatch.setitem(CONTROL["_event_time"].__globals__, "STATUS_FILE", status)

    assert CONTROL["_event_time"]() == 123.5


def test_unload_command_calls_control_route(capsys) -> None:
    requests = []

    def fake_request(method, path, payload=None):
        requests.append((method, path, payload))
        return {"backend_launch_status": {"load_target": "org/example"}}

    CONTROL["cmd_unload"].__globals__["request"] = fake_request
    args = argparse.Namespace(json=False)

    assert CONTROL["cmd_unload"](args) == 0
    assert requests == [("POST", "/control/models/unload", None)]
    assert "previous target: org/example" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("arguments", "route", "payload"),
    [
        (["unload", "one"], "unload", {"name": "one"}),
        (["unload", "--instance-id", "instance"], "unload", {"instance_id": "instance"}),
        (["offload", "one", "--mode", "release"], "offload", {"name": "one", "mode": "release"}),
        (["offload", "--instance-id", "instance"], "offload", {"instance_id": "instance"}),
    ],
)
def test_resident_controls_forward_named_targets(monkeypatch, capsys, arguments, route, payload):
    calls = []
    monkeypatch.setitem(CONTROL["cmd_unload"].__globals__, "request", lambda method, path, body: (
        calls.append((method, path, body)) or {"name": "one", "offload_mode": "release"}
    ))
    assert CONTROL["main"](arguments) == 0
    assert calls == [("POST", f"/control/models/{route}", payload)]
    assert capsys.readouterr().out


def test_info_watch_is_compact_and_delegates_backend_details(monkeypatch, capsys):
    calls = []
    payload = {
        "selected_model": "one", "loaded_model": None, "backend_status": "ready",
        "record": {"backend": "fake", "args": {"secret-detail": "not printed"}},
        "backend_launch_status": {'gpu_memory': {'devices': [{'uuid': 'GPU-a', 'name': 'test GPU'}]}},
        "residents": [{"model": "one", "backend": "fake", "instance_id": "resident", "state": "offloaded",
                       "offload_mode": "release", "gpu_ids": ["GPU-a"], "active_requests": 0,
                       "current": {"gpu_gib": [["GPU-a", 1.5]]},
                       "calibration": {"successful_operations": 1, "target_operations": 3, "sampling": False}}],
        "running": [],
        "waiting": [{"request_id": "request", "name": "two", "kind": "inference", "reason": "GPU occupied"}],
    }
    globals_ = CONTROL["cmd_info"].__globals__
    def request(method, path, *, timeout):
        assert timeout == 5
        assert path == '/control/models/current'
        calls.append((method, path))
        return payload
    monkeypatch.setitem(globals_, 'request', request)
    def metrics(_selector):
        output = capsys.readouterr().out  # Printed before fetching details.
        assert 'Loaded: none' in output and 'GPU: test GPU' in output
        assert 'secret-detail' not in output and 'Current:' not in output
        return 'native metrics'
    monkeypatch.setitem(globals_, 'read_backend_metrics', metrics)
    def info(current, text):
        assert current is payload and text == 'native metrics'
        return ['Compact backend detail']
    monkeypatch.setitem(globals_, 'load_backends', lambda: {'fake': SimpleNamespace(info=info)})

    def sleep(_interval):
        if len(calls) == 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(globals_["time"], "sleep", sleep)
    assert CONTROL["main"](["info", "--watch", "--interval", "0.1"]) == 0
    assert calls == [('GET', '/control/models/current')] * 2
    output = capsys.readouterr().out
    assert output == 'Compact backend detail\n'


def test_info_json_only_fetches_requested_current_status(monkeypatch, capsys):
    globals_ = CONTROL['cmd_info'].__globals__
    def request(method, path, *, timeout):
        assert path == '/control/models/current' and timeout == 5
        return {'selected_model': 'one', 'loaded_model': None}
    monkeypatch.setitem(globals_, 'request', request)
    assert CONTROL['main'](['info', '--json']) == 0
    report = json.loads(capsys.readouterr().out)
    assert report['selected_model'] == 'one'
    assert report == {'selected_model': 'one', 'loaded_model': None}


def test_vllm_info_restores_cache_summary():
    payload = {'record': {'name': 'one'}, 'backend_launch_status': {
        'args': {'kv-offloading-size': 16}, 'memory_profile': {'allocated_kv_cache_gib': 8}}}
    text = '\n'.join([
        'vllm:kv_cache_usage_perc 0.25',
        'vllm:cache_config_info{kv_cache_size_tokens="100000"} 1',
        'vllm:kv_offload_cpu_cache_usage_perc 0.5',
        'vllm:kv_offload_load_bytes_total 1073741824',
        'vllm:kv_offload_store_bytes_total 2147483648',
    ])
    lines = vllm_backend.info(payload, text)
    assert lines == [
        'GPU KV cache: 2.00/8.00 GiB active (25.0%); capacity 100,000 tokens',
        'CPU KV offload: 16.00 GiB configured (resident occupancy unavailable); capacity ~200,000 tokens',
        'CPU transfer pressure: 8.00 GiB pinned (50.0%)',
        'KV transferred: 2.00 GiB GPU→CPU, 1.00 GiB CPU→GPU',
    ]
    assert vllm_backend.info({}, '') == ['GPU KV cache: unavailable', 'CPU KV offload: disabled']


def test_info_timeout_is_reported_without_a_traceback(monkeypatch):
    globals_ = CONTROL['cmd_info'].__globals__
    def request(*args, **kwargs):
        assert kwargs['timeout'] == 5
        raise globals_['requests'].Timeout('manager timed out')
    monkeypatch.setitem(globals_, 'request', request)
    with pytest.raises(SystemExit, match='status request failed: manager timed out'):
        CONTROL['main'](['info'])


def test_readable_info_preserves_allocations_and_hides_nested_hashes():
    original = {'request_id': 'task-hash', 'resident': {'instance_id': 'resident-hash',
                'identity': 'config-hash', 'gpu_ids': ['GPU-a', 'GPU-b'],
                'estimates': {'GPU-a': 1.5, 'GPU-b': 2.5}}}
    devices = [{'uuid': 'GPU-a', 'name': 'RTX 5090', 'index': 0},
               {'uuid': 'GPU-b', 'name': 'RTX 5090', 'index': 1}]
    result = CONTROL['readable_info'](original, devices)
    assert result == {'resident': {'gpu_ids': ['RTX 5090 (GPU 0)', 'RTX 5090 (GPU 1)'],
                                  'estimates': {'RTX 5090 (GPU 0)': 1.5, 'RTX 5090 (GPU 1)': 2.5}}}
    assert original['request_id'] == 'task-hash'
    assert CONTROL['readable_info']({'gpu_ids': ['GPU-missing']}, []) == {'gpu_ids': ['GPU-missing']}


@pytest.mark.parametrize("interval", ["0", "-1", "nan", "inf"])
def test_info_rejects_invalid_watch_interval(interval):
    with pytest.raises(SystemExit, match="positive finite"):
        CONTROL["main"](["info", "--watch", "--interval", interval])


def test_load_failure_message_includes_backend_error(monkeypatch) -> None:
    monkeypatch.setitem(
        CONTROL["load_failure_message"].__globals__,
        "latest_runtime_oom",
        lambda *_: "oom-kill",
    )

    message = CONTROL["load_failure_message"](
        {
            "message": "backend emitted an error",
            "backend_launch_status": {
                "started_at": 1.0,
                "last_log": "Traceback (most recent call last):",
                "error_excerpt": "RuntimeError: backend broke",
            },
        },
        "fallback",
    )

    assert "last backend log: Traceback" in message
    assert "RuntimeError: backend broke" in message
    assert "oom-kill" in message


def test_benchmark_config_loads_merged_models(tmp_path, monkeypatch) -> None:
    config_dir = tmp_path / ".inference-manager"
    config_dir.mkdir()
    monkeypatch.setitem(
        CONTROL["load_benchmark_record"].__globals__, "CONFIG_DIR", config_dir
    )
    (config_dir / "models.yaml").write_text(
        yaml.safe_dump(
            {
                "backend_defaults": {
                    "vllm": {"args": {"kv-cache-dtype": "fp8_e4m3", "max-num-seqs": 8}}
                },
                "models": {
                    "a": {
                        "backend": "vllm",
                        "load_target": "org/base",
                        "args": {"max-model-len": 2048},
                    },
                    "b": {
                        "backend": "vllm",
                        "load_target": "org/base",
                        "args": {"max-model-len": 4096, "max-num-seqs": 2},
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    record = CONTROL["load_benchmark_record"]("a")

    assert record["args"]["kv-cache-dtype"] == "fp8_e4m3"
    assert record["args"]["max-num-seqs"] == 8
    assert record["source_model"] == "org/base"


def test_benchmark_tokenizer_uses_pruned_load_target(tmp_path, monkeypatch) -> None:
    monkeypatch.setitem(
        CONTROL["benchmark_tokenizer_ref"].__globals__, "ROOT", tmp_path
    )

    tokenizer = CONTROL["benchmark_tokenizer_ref"](
        {
            "source_model": "org/base",
            "load_target": "/models/pruned/pruned",
        }
    )

    assert tokenizer == "/models/pruned/pruned"


def test_benchmark_missing_config_fails_cleanly(tmp_path, monkeypatch) -> None:
    monkeypatch.setitem(
        CONTROL["load_benchmark_record"].__globals__, "CONFIG_DIR", tmp_path
    )

    with pytest.raises(SystemExit, match="config file not found"):
        CONTROL["load_benchmark_record"]("a")


def test_benchmark_speed_uses_vllm_completion_path(monkeypatch) -> None:
    calls = []

    class Response:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"usage": {"prompt_tokens": 3, "completion_tokens": 5}}

    def fake_post(method, url, headers=None, json=None, timeout=None):
        assert method == "POST"
        calls.append((url, headers, json, timeout))
        return Response()

    monkeypatch.setitem(
        CONTROL["run_completion_benchmark"].__globals__,
        "read_control_url",
        lambda _env: "http://proxy",
    )
    monkeypatch.setattr(CONTROL["requests"], "request", fake_post)

    result = CONTROL["run_completion_benchmark"]("model-a", ["hello"], 1, 7)

    assert calls == [
        (
            "http://proxy/v1/completions",
            {},
            {"model": "model-a", "prompt": "hello", "max_tokens": 7, "temperature": 0},
            600,
        )
    ]
    assert result["totals"]["completion_tokens"] == 5


def test_clean_json_numbers_replaces_non_finite_values() -> None:
    payload = {
        "a": math.nan,
        "b": [math.inf, -math.inf, 1.5],
        "c": (math.nan,),
        "d": True,
    }

    assert CONTROL["clean_json_numbers"](payload) == {
        "a": 0,
        "b": [0, 0, 1.5],
        "c": [0],
        "d": True,
    }


def test_clean_lm_eval_payload_uses_actual_token_logprobs_only() -> None:
    payload = {"echo": True, "logprobs": 1, "temperature": math.nan}

    assert CONTROL["clean_lm_eval_payload"](payload) == {
        "echo": True,
        "logprobs": 0,
        "temperature": 0,
    }


def test_report_json_handles_lm_eval_metadata() -> None:
    output = CONTROL["report_json"]({"value": math.nan, "callable": lambda: None})

    assert '"value": 0' in output
    assert '"callable":' in output


def test_fill_chat_reasoning_content_uses_reasoning_when_content_is_null() -> None:
    output = {"choices": [{"message": {"content": None, "reasoning": "answer"}}]}

    assert (
        CONTROL["fill_chat_reasoning_content"](output)[0]["choices"][0]["message"][
            "content"
        ]
        == "answer"
    )


def test_benchmark_load_forwards_unknown_args(monkeypatch) -> None:
    calls = []

    class Completed:
        returncode = 0

    def fake_run(command, text=None, check=None):
        calls.append((command, text, check))
        return Completed()

    monkeypatch.setattr(CONTROL["subprocess"], "run", fake_run)

    CONTROL["load_benchmark_model"]("qwen3.6:27b", 1, ["--max-model-len", "32768"])

    assert calls == [
        (
            [
                CONTROL["sys"].executable, "-m", "inference_manager.cli.main",
                "load",
                "qwen3.6:27b",
                "--interval",
                "1",
                "--max-model-len",
                "32768",
            ],
            True,
            False,
        )
    ]


def test_benchmark_report_shape_and_partial_failure(
    tmp_path, monkeypatch, capsys
) -> None:
    output = tmp_path / "report.json"
    args = argparse.Namespace(
        models=["a"],
        prompt_corpus="wikitext2",
        prompt_limit=2,
        prompt_min_chars=10,
        prompt_max_chars=12000,
        tasks="task1",
        repetitions=1,
        max_new_tokens=4,
        concurrent=3,
        task_limit=None,
        skip_speed=False,
        skip_quality=False,
        output=output,
        load_interval=1,
        load_args=["--max-model-len", "32768"],
    )
    loads = []

    monkeypatch.setitem(
        CONTROL["cmd_benchmark"].__globals__, "check_benchmark_deps", lambda *args: None
    )
    monkeypatch.setitem(
        CONTROL["cmd_benchmark"].__globals__,
        "load_prompt_corpus",
        lambda *args: ["some corpus text"],
    )
    monkeypatch.setitem(
        CONTROL["cmd_benchmark"].__globals__,
        "load_benchmark_record",
        lambda *_: {"name": "a", "source_model": "org/a", "load_target": "org/a"},
    )
    monkeypatch.setitem(
        CONTROL["cmd_benchmark"].__globals__,
        "run_lm_eval",
        lambda *args: {"results": {"acc": 1}},
    )
    monkeypatch.setitem(
        CONTROL["cmd_benchmark"].__globals__,
        "load_benchmark_model",
        lambda *args: loads.append(args),
    )

    def fake_completion(model, *_):
        return {
            "status": "ok",
            "samples": [
                {
                    "prompt_index": 0,
                    "repetition": 1,
                    "prompt_tokens": 1,
                    "completion_tokens": 2,
                    "elapsed_seconds": 0.5,
                }
            ],
            "totals": {
                "requests": 1,
                "prompt_tokens": 1,
                "completion_tokens": 2,
                "seconds": 0.5,
            },
            "latency_seconds": {"mean": 0.5, "max": 0.5},
            "prompt_tokens_per_second": 2.0,
        }

    monkeypatch.setitem(
        CONTROL["cmd_benchmark"].__globals__,
        "run_completion_benchmark",
        fake_completion,
    )

    assert CONTROL["cmd_benchmark"](args) == 0
    report = json.loads(output.read_text(encoding="utf-8"))

    assert loads == [("a", 1, ["--max-model-len", "32768"])]
    assert report["model"]["status"] == "ok"
    assert report["params"]["load_args"] == ["--max-model-len", "32768"]
    assert report["params"]["concurrent"] == 3
    assert report["params"]["task_token_policy"] == {
        "task1": {"max_tokens": 4, "source": "CLI ceiling", "ceiling": 4}
    }
    assert report["benchmarks"]["speed"]["prompt_tokens_per_second"] == 2.0
    assert "wrote" in capsys.readouterr().err


def test_benchmark_keeps_speed_result_when_quality_fails(tmp_path, monkeypatch) -> None:
    output = tmp_path / "report.json"
    args = argparse.Namespace(
        models=["a"],
        prompt_corpus="wikitext2",
        prompt_limit=2,
        prompt_min_chars=10,
        prompt_max_chars=12000,
        tasks="task1",
        repetitions=1,
        max_new_tokens=4,
        concurrent=1,
        task_limit=None,
        skip_speed=False,
        skip_quality=False,
        output=output,
        load_interval=1,
        load_args=[],
    )

    monkeypatch.setitem(
        CONTROL["cmd_benchmark"].__globals__, "check_benchmark_deps", lambda *args: None
    )
    monkeypatch.setitem(
        CONTROL["cmd_benchmark"].__globals__,
        "load_prompt_corpus",
        lambda *args: ["some corpus text"],
    )
    monkeypatch.setitem(
        CONTROL["cmd_benchmark"].__globals__,
        "load_benchmark_record",
        lambda *_: {"name": "a", "source_model": "org/a", "load_target": "org/a"},
    )
    monkeypatch.setitem(
        CONTROL["cmd_benchmark"].__globals__, "load_benchmark_model", lambda *args: None
    )
    monkeypatch.setitem(
        CONTROL["cmd_benchmark"].__globals__,
        "run_completion_benchmark",
        lambda *args: {
            "status": "ok",
            "totals": {"requests": 1},
            "latency_seconds": {"mean": 0.1, "max": 0.1},
            "prompt_tokens_per_second": 10.0,
        },
    )
    monkeypatch.setitem(
        CONTROL["cmd_benchmark"].__globals__,
        "run_lm_eval",
        lambda *args: (_ for _ in ()).throw(RuntimeError("nan response")),
    )

    assert CONTROL["cmd_benchmark"](args) == 1
    report = json.loads(output.read_text(encoding="utf-8"))

    assert report["model"]["status"] == "ok"
    assert report["benchmarks"]["speed"]["status"] == "ok"
    assert report["benchmarks"]["quality"]["status"] == "error"
    assert "nan response" in report["benchmarks"]["quality"]["error"]


def test_lm_eval_family_uses_chat_template_and_cache(tmp_path, monkeypatch) -> None:
    calls = []

    class LocalCompletionsAPI:
        def _create_payload(self):
            return {}

    class LocalChatCompletion:
        def _create_payload(self):
            return {"max_tokens": 2048}

        @staticmethod
        def parse_generations(outputs, **kwargs):
            return outputs

    original_payload = LocalChatCompletion._create_payload
    original_parser = LocalChatCompletion.parse_generations

    openai_completions = argparse.Namespace(
        LocalCompletionsAPI=LocalCompletionsAPI, LocalChatCompletion=LocalChatCompletion
    )

    def simple_evaluate(**kwargs):
        kwargs["payload"] = LocalChatCompletion()._create_payload()
        calls.append(kwargs)
        return {"results": {}}

    evaluator = argparse.Namespace(simple_evaluate=simple_evaluate)

    def fake_import(name):
        return evaluator if name == "lm_eval.evaluator" else openai_completions

    monkeypatch.setitem(CONTROL["run_lm_eval"].__globals__, "ROOT", tmp_path)
    monkeypatch.setitem(
        CONTROL["run_lm_eval"].__globals__,
        "BENCHMARK_FILES_DIR",
        tmp_path / "benchmark-files",
    )
    monkeypatch.setitem(
        CONTROL["run_lm_eval"].__globals__["importlib"].__dict__,
        "import_module",
        fake_import,
    )
    monkeypatch.setitem(
        CONTROL["run_lm_eval"].__globals__, "read_control_url", lambda _env: "http://control"
    )

    CONTROL["run_lm_eval"](
        "qwen3.6:27b",
        "Qwen/Qwen3.6-27B",
        ["mmlu_pro", "aime25"],
        5,
        None,
        4,
        "qwen3_5",
        {
            "benchmark": {
                "apply_chat_template": True,
                "fewshot_as_multiturn": False,
                "gen_kwargs": {"top_k": 20},
            }
        },
    )

    assert [call["tasks"] for call in calls] == [["mmlu_pro"], ["aime25"]]
    assert calls[0]["apply_chat_template"] is True
    assert calls[0]["fewshot_as_multiturn"] is False
    assert calls[0]["model"] == "local-chat-completions"
    assert "base_url=http://control/v1/chat/completions" in calls[0]["model_args"]
    assert "num_concurrent=4" in calls[0]["model_args"]
    assert calls[0]["gen_kwargs"]["top_k"] == 20
    assert "max_gen_toks" not in calls[0]["gen_kwargs"]
    assert calls[0]["payload"]["max_tokens"] == 2048
    assert calls[1]["payload"]["max_tokens"] == 2048
    assert calls[0]["use_cache"].endswith("qwen3.6:27b-qwen3_5.sqlite")
    assert LocalChatCompletion._create_payload is original_payload
    assert LocalChatCompletion.parse_generations is original_parser


def test_lm_eval_max_new_tokens_is_optional_ceiling(tmp_path, monkeypatch) -> None:
    calls = []

    class LocalCompletionsAPI:
        def _create_payload(self):
            return {"max_tokens": 32768}

    openai_completions = argparse.Namespace(
        LocalCompletionsAPI=LocalCompletionsAPI, LocalChatCompletion=LocalCompletionsAPI
    )

    def simple_evaluate(**kwargs):
        kwargs["payload"] = LocalCompletionsAPI()._create_payload()
        calls.append(kwargs)
        return {"results": {}}

    evaluator = argparse.Namespace(simple_evaluate=simple_evaluate)
    monkeypatch.setitem(CONTROL["run_lm_eval"].__globals__, "ROOT", tmp_path)
    monkeypatch.setitem(
        CONTROL["run_lm_eval"].__globals__,
        "BENCHMARK_FILES_DIR",
        tmp_path / "benchmark-files",
    )
    monkeypatch.setitem(
        CONTROL["run_lm_eval"].__globals__["importlib"].__dict__,
        "import_module",
        lambda name: evaluator if name == "lm_eval.evaluator" else openai_completions,
    )
    monkeypatch.setitem(
        CONTROL["run_lm_eval"].__globals__, "read_control_url", lambda _env: "http://control"
    )

    CONTROL["run_lm_eval"](
        "model", "tok", ["aime25", "ifeval"], None, 2048, 1, "plain", {}
    )

    assert [call["payload"]["max_tokens"] for call in calls] == [2048, 2048]


def test_lm_eval_omits_max_gen_toks_for_harness_default(tmp_path, monkeypatch) -> None:
    calls = []

    class LocalCompletionsAPI:
        def _create_payload(self):
            return {"max_tokens": 32768}

    openai_completions = argparse.Namespace(
        LocalCompletionsAPI=LocalCompletionsAPI, LocalChatCompletion=LocalCompletionsAPI
    )
    evaluator = argparse.Namespace(
        simple_evaluate=lambda **kwargs: calls.append(kwargs) or {"results": {}}
    )
    monkeypatch.setitem(CONTROL["run_lm_eval"].__globals__, "ROOT", tmp_path)
    monkeypatch.setitem(
        CONTROL["run_lm_eval"].__globals__,
        "BENCHMARK_FILES_DIR",
        tmp_path / "benchmark-files",
    )
    monkeypatch.setitem(
        CONTROL["run_lm_eval"].__globals__["importlib"].__dict__,
        "import_module",
        lambda name: evaluator if name == "lm_eval.evaluator" else openai_completions,
    )
    monkeypatch.setitem(
        CONTROL["run_lm_eval"].__globals__, "read_control_url", lambda _env: "http://control"
    )

    CONTROL["run_lm_eval"]("model", "tok", ["gsm8k"], None, None, 1, "plain", {})

    assert "max_gen_toks" not in calls[0]["model_args"]


def test_lm_eval_skips_gated_dataset_task(tmp_path, monkeypatch) -> None:
    calls = []

    class LocalCompletionsAPI:
        def _create_payload(self):
            return {"max_tokens": 32768}

    openai_completions = argparse.Namespace(
        LocalCompletionsAPI=LocalCompletionsAPI, LocalChatCompletion=LocalCompletionsAPI
    )

    def simple_evaluate(**kwargs):
        task = kwargs["tasks"][0]
        calls.append(task)
        if task == "gpqa_diamond_zeroshot":
            raise RuntimeError(
                "DatasetNotFoundError: Dataset 'Idavidrein/gpqa' is a gated dataset on the Hub. "
                "Visit the dataset page at https://huggingface.co/datasets/Idavidrein/gpqa to ask for access."
            )
        return {"results": {task: {"acc": 1.0}}}

    evaluator = argparse.Namespace(simple_evaluate=simple_evaluate)
    monkeypatch.setitem(CONTROL["run_lm_eval"].__globals__, "ROOT", tmp_path)
    monkeypatch.setitem(
        CONTROL["run_lm_eval"].__globals__,
        "BENCHMARK_FILES_DIR",
        tmp_path / "benchmark-files",
    )
    monkeypatch.setitem(
        CONTROL["run_lm_eval"].__globals__["importlib"].__dict__,
        "import_module",
        lambda name: evaluator if name == "lm_eval.evaluator" else openai_completions,
    )
    monkeypatch.setitem(
        CONTROL["run_lm_eval"].__globals__, "read_control_url", lambda _env: "http://control"
    )

    result = CONTROL["run_lm_eval"](
        "model",
        "tok",
        ["mmlu_pro", "gpqa_diamond_zeroshot", "ifeval"],
        None,
        None,
        1,
        "plain",
        {},
    )

    assert calls == ["mmlu_pro", "gpqa_diamond_zeroshot", "ifeval"]
    assert result["results"]["mmlu_pro"]["acc"] == 1.0
    assert result["results"]["ifeval"]["acc"] == 1.0
    assert result["skipped_tasks"][0]["task"] == "gpqa_diamond_zeroshot"
    assert (
        result["skipped_tasks"][0]["access_url"]
        == "https://huggingface.co/datasets/Idavidrein/gpqa"
    )


def test_model_family_detected_from_cached_config(tmp_path, monkeypatch) -> None:
    snapshot = tmp_path / "hf-cache" / "models--org--model" / "snapshots" / "abc"
    benchmark_config_dir = tmp_path / ".inference-manager" / "benchmarks"
    snapshot.mkdir(parents=True)
    benchmark_config_dir.mkdir(parents=True)
    (snapshot / "config.json").write_text(
        '{"model_type":"qwen3_5","architectures":["Qwen3_5ForConditionalGeneration"]}',
        encoding="utf-8",
    )
    (snapshot / "model.safetensors").write_bytes(b"weight")
    from inference_manager.checkpoint_manifest import write_checkpoint_manifest

    write_checkpoint_manifest(
        snapshot.parents[1], model="org/model", snapshot_path=snapshot
    )
    (benchmark_config_dir / "qwen3_5.yaml").write_text(
        "benchmark:\n  apply_chat_template: true\n", encoding="utf-8"
    )
    monkeypatch.setitem(
        CONTROL["load_model_family"].__globals__, "HF_CACHE_DIR", tmp_path / "hf-cache"
    )
    monkeypatch.setitem(
        CONTROL["load_model_family"].__globals__,
        "BENCHMARK_CONFIG_DIR",
        benchmark_config_dir,
    )

    family_id, family = CONTROL["load_model_family"](
        {"load_target": "org/model", "source_model": "org/model"}
    )

    assert family_id == "qwen3_5"
    assert family["benchmark"]["apply_chat_template"] is True


def test_benchmark_missing_deps_one_install_hint(monkeypatch) -> None:
    monkeypatch.setitem(
        CONTROL["check_benchmark_deps"].__globals__,
        "ensure_benchmark_uv_env",
        lambda *_: None,
    )
    monkeypatch.setitem(
        CONTROL["check_benchmark_deps"].__globals__,
        "ensure_benchmark_data",
        lambda: None,
    )
    monkeypatch.setitem(
        CONTROL["check_benchmark_deps"].__globals__,
        "benchmark_missing_deps",
        lambda *_: ["lm-eval"],
    )

    with pytest.raises(SystemExit, match="uv pip install lm-eval"):
        CONTROL["check_benchmark_deps"]()


def test_benchmark_data_stays_under_configured_root(tmp_path, monkeypatch) -> None:
    calls = []

    class Data:
        @staticmethod
        def find(_name, *, paths):
            calls.append(("find", paths))
            raise LookupError

    nltk = argparse.Namespace(
        data=Data(),
        download=lambda name, **kwargs: calls.append((name, kwargs)) or True,
    )
    globals_ = CONTROL["ensure_benchmark_data"].__globals__
    monkeypatch.setitem(globals_, "BENCHMARK_FILES_DIR", tmp_path)
    monkeypatch.setitem(
        globals_["importlib"].__dict__, "import_module", lambda _name: nltk
    )

    CONTROL["ensure_benchmark_data"]()

    expected = str(tmp_path / "nltk_data")
    assert calls[0] == ("find", [expected])
    assert [call[1]["download_dir"] for call in calls[1:]] == [expected, expected]


def test_benchmark_uv_env_reexecs_when_not_inside_env(tmp_path, monkeypatch) -> None:
    calls = []
    python = tmp_path / "tools" / "benchmark" / "bin" / "python"

    def fake_exists(self):
        return self == python

    class Completed:
        returncode = 0

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        if command[0] == str(python):
            return type("Reexec", (), {"returncode": 7})()
        return Completed()

    globals_ = CONTROL["ensure_benchmark_uv_env"].__globals__
    monkeypatch.setitem(globals_, "CONFIG_DIR", tmp_path)
    monkeypatch.setitem(globals_, "runtime_versions", lambda: {})
    monkeypatch.setitem(globals_, "expected_runtime_versions", lambda: {})
    monkeypatch.setattr(
        CONTROL["shutil"], "which", lambda name: "/usr/bin/uv" if name == "uv" else None
    )
    monkeypatch.setattr(CONTROL["Path"], "exists", fake_exists)
    monkeypatch.setattr(CONTROL["subprocess"], "run", fake_run)
    monkeypatch.setattr(CONTROL["sys"], "argv", ["inference-manager", "benchmark", "model-a"])
    monkeypatch.delenv("INFERENCE_MANAGER_BENCHMARK_VENV", raising=False)

    with pytest.raises(SystemExit) as exc:
        CONTROL["ensure_benchmark_uv_env"](skip_quality=True)

    assert exc.value.code == 7
    assert calls[0][0][:4] == ["/usr/bin/uv", "pip", "install", "--python"]
    assert "datasets==4.1.1" in calls[0][0]
    assert "lm-eval[api]==0.4.9.2" not in calls[0][0]
    assert calls[1][0] == [
        str(python),
        "-m",
        "inference_manager.cli.main",
        "benchmark",
        "model-a",
    ]
    assert calls[1][1]["env"]["INFERENCE_MANAGER_BENCHMARK_VENV"] == "1"


def test_benchmark_uv_env_creates_missing_venv(tmp_path, monkeypatch) -> None:
    calls = []

    class Completed:
        returncode = 0

    def fake_run(command, **kwargs):
        calls.append(command)
        if command[0].endswith("python"):
            return type("Reexec", (), {"returncode": 0})()
        return Completed()

    globals_ = CONTROL["ensure_benchmark_uv_env"].__globals__
    monkeypatch.setitem(
        globals_, "RUNTIME_VENV", tmp_path / "benchmark-files" / "venv-benchmark"
    )
    monkeypatch.setitem(globals_, "runtime_versions", lambda: {})
    monkeypatch.setitem(globals_, "expected_runtime_versions", lambda: {})
    monkeypatch.setattr(
        CONTROL["shutil"], "which", lambda name: "/usr/bin/uv" if name == "uv" else None
    )
    monkeypatch.setattr(CONTROL["subprocess"], "run", fake_run)
    monkeypatch.setattr(CONTROL["sys"], "argv", ["inference-manager", "benchmark", "model-a"])
    monkeypatch.delenv("INFERENCE_MANAGER_BENCHMARK_VENV", raising=False)

    with pytest.raises(SystemExit):
        CONTROL["ensure_benchmark_uv_env"](skip_quality=True)

    assert calls[0][:3] == ["/usr/bin/uv", "venv", "--python"]
    assert calls[1][:4] == ["/usr/bin/uv", "pip", "install", "--python"]


def test_lazy_extras_skip_vllm_pins_for_llama_only_runtime(
    tmp_path, monkeypatch
) -> None:
    venv = tmp_path / ".venv"
    python = venv / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.touch()
    globals_ = CONTROL["ensure_uv_env"].__globals__
    monkeypatch.setitem(globals_, "RUNTIME_VENV", venv)
    monkeypatch.setitem(
        globals_,
        "runtime_versions",
        lambda: {"huggingface-hub": "1", "requests": "2", "pyyaml": "3"},
    )
    monkeypatch.setitem(
        globals_,
        "expected_runtime_versions",
        lambda: {
            "huggingface-hub": "1",
            "requests": "2",
            "pyyaml": "3",
        },
    )
    monkeypatch.setattr(CONTROL["shutil"], "which", lambda _name: "/usr/bin/uv")
    monkeypatch.setattr(
        CONTROL["subprocess"],
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=0),
    )

    assert CONTROL["ensure_uv_env"](venv, [], "eval") == python


def test_eval_install_only_installs_tool_env(tmp_path, monkeypatch) -> None:
    calls = []
    python = tmp_path / "benchmark-files" / "venv-livecodebench" / "bin" / "python"

    def fake_ensure(venv, packages, description):
        calls.append((venv, packages, description))
        return python

    monkeypatch.setitem(CONTROL["cmd_eval"].__globals__, "ensure_uv_env", fake_ensure)
    args = argparse.Namespace(
        tool="livecodebench",
        models=[],
        install_only=True,
        load_arg=None,
        tool_args=[],
    )

    assert CONTROL["cmd_eval"](args) == 0
    assert calls == [
        (
            CONTROL["CONFIG_DIR"] / "tools/livecodebench",
            CONTROL["EVAL_TOOLS"]["livecodebench"],
            "livecodebench",
        )
    ]


def test_eval_livecodebench_loads_and_runs_harness(tmp_path, monkeypatch) -> None:
    calls = []
    python = tmp_path / "python"

    class Completed:
        returncode = 0

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return Completed()

    monkeypatch.setitem(
        CONTROL["cmd_eval"].__globals__, "ensure_uv_env", lambda *args: python
    )
    monkeypatch.setitem(
        CONTROL["run_eval_model"].__globals__,
        "load_benchmark_record",
        lambda model: {"name": model, "backend": "vllm"},
    )
    monkeypatch.setitem(
        CONTROL["run_eval_model"].__globals__,
        "load_benchmark_model",
        lambda *args: calls.append(("load", args)),
    )
    monkeypatch.setitem(
        CONTROL["run_eval_model"].__globals__,
        "EVAL_OUTPUT_DIR",
        tmp_path / "eval-results",
    )
    monkeypatch.setattr(CONTROL["subprocess"], "run", fake_run)
    args = argparse.Namespace(
        tool="livecodebench",
        models=["model-a"],
        install_only=False,
        load_interval=2,
        load_arg=["--max-model-len", "32768"],
        tool_args=["--", "--continue_existing"],
        harness_model="harness-a",
        scenario="codegeneration",
        release_version="release_v6",
    )

    assert CONTROL["cmd_eval"](args) == 0
    assert calls[0] == ("load", ("model-a", 2, ["--max-model-len", "32768"]))
    command = calls[1][0]
    assert command[:5] == [
        str(python),
        "-m",
        "lcb_runner.runner.main",
        "--model",
        "harness-a",
    ]
    assert "--continue_existing" in command
    assert calls[1][1]["env"]["OPENAI_API_BASE"].endswith("/v1")
    assert calls[1][1]["env"]["INFERENCE_MANAGER_MODEL"] == "model-a"


def test_eval_terminal_bench_uses_tb_binary(tmp_path, monkeypatch) -> None:
    calls = []
    bindir = tmp_path / "bin"
    bindir.mkdir()
    python = bindir / "python"
    tb = bindir / "tb"
    tb.write_text("", encoding="utf-8")

    class Completed:
        returncode = 3

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return Completed()

    monkeypatch.setitem(
        CONTROL["cmd_eval"].__globals__, "ensure_uv_env", lambda *args: python
    )
    monkeypatch.setitem(
        CONTROL["run_eval_model"].__globals__,
        "load_benchmark_record",
        lambda model: {"name": model, "backend": "vllm"},
    )
    monkeypatch.setitem(
        CONTROL["run_eval_model"].__globals__,
        "load_benchmark_model",
        lambda *args: None,
    )
    monkeypatch.setitem(
        CONTROL["run_eval_model"].__globals__,
        "EVAL_OUTPUT_DIR",
        tmp_path / "eval-results",
    )
    monkeypatch.setattr(CONTROL["subprocess"], "run", fake_run)
    args = argparse.Namespace(
        tool="terminal-bench",
        models=["model-a"],
        install_only=False,
        load_interval=1,
        load_arg=None,
        tool_args=["--task-id", "example"],
        harness_model=None,
        agent="terminus",
        dataset_name="terminal-bench-core",
        dataset_version="0.1.1",
        n_concurrent=2,
    )

    assert CONTROL["cmd_eval"](args) == 3
    command = calls[0][0]
    assert command[:6] == [str(tb), "run", "--agent", "terminus", "--model", "model-a"]
    assert "--task-id" in command


def test_eval_requires_model_unless_install_only(monkeypatch) -> None:
    monkeypatch.setitem(
        CONTROL["cmd_eval"].__globals__,
        "ensure_uv_env",
        lambda *args: Path("/tmp/python"),
    )
    args = argparse.Namespace(
        tool="terminal-bench",
        models=[],
        install_only=False,
        load_arg=None,
        tool_args=[],
    )

    with pytest.raises(SystemExit, match="requires at least one model"):
        CONTROL["cmd_eval"](args)


def test_benchmark_builtin_prompt_and_task_sets(monkeypatch) -> None:
    args = argparse.Namespace(
        prompt_corpus="wikitext2",
        prompt_limit=1,
        prompt_min_chars=0,
        prompt_max_chars=12000,
        tasks="gsm8k",
    )
    monkeypatch.setitem(
        CONTROL["resolve_benchmark_prompts"].__globals__,
        "load_prompt_corpus",
        lambda *args: ["corpus text"],
    )

    prompt_source, prompts = CONTROL["resolve_benchmark_prompts"](args)
    task_source, tasks = CONTROL["resolve_benchmark_tasks"](args)

    assert prompt_source == "wikitext2"
    assert prompts == ["corpus text"]
    assert task_source == "gsm8k"
    assert tasks == ["gsm8k"]


def test_benchmark_task_preset_expands() -> None:
    task_source, tasks = CONTROL["resolve_benchmark_tasks"](
        argparse.Namespace(tasks="smoke")
    )

    assert task_source == "smoke"
    assert tasks == ["mmlu_pro", "ifeval"]


def test_shipped_storage_defaults_are_portable() -> None:
    env = read_env(
        Path(__file__).resolve().parent.parent / ".inference-manager" / ".env.example"
    )

    assert "INFERENCE_MANAGER_HF_CACHE_DIR" not in env
    for key in (
        "INFERENCE_MANAGER_BENCHMARK_ROOT",
        "INFERENCE_MANAGER_PROFILE_ROOT",
    ):
        assert not Path(env[key]).is_absolute()
