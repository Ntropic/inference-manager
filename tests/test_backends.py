from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

from inference_manager.backends import (
    BackendPluginError,
    backend_source_digest,
    comfyui,
    llama_cpp,
    load_backends,
    native_args,
    vllm,
)

ROOT = Path(__file__).resolve().parent.parent


def test_shipped_plugins_are_discovered() -> None:
    plugins = load_backends()

    assert set(plugins) == {"vllm", "llama.cpp", "comfyui", "basalt"}
    assert plugins["vllm"].DISPLAY_NAME == "vLLM"
    assert plugins["llama.cpp"].DISPLAY_NAME == "llama.cpp"
    assert plugins["comfyui"].OPENAI_API is False
    assert all(backend_source_digest(plugin) for plugin in plugins.values())


def test_active_configuration_owns_plugin_sources(tmp_path):
    (tmp_path / "config.yaml").write_text("{}\n")
    plugin = tmp_path / "backends/custom"
    plugin.mkdir(parents=True)
    (plugin / "__init__.py").write_text(
        "from inference_manager.backends import native_args\n"
        "NAME = DISPLAY_NAME = 'custom'\nRESERVED_ARGS = frozenset()\n"
        "def build_command(*args, **kwargs): return native_args({'port': 1234})\n"
        "def install_status(*args): return 'not installed'\n"
        "def install(*args, **kwargs): return 0\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", "from inference_manager.backends import load_backends; "
         "plugins = load_backends(); assert set(plugins) == {'custom'}; "
         "assert plugins['custom'].build_command() == ['--port', '1234']; "
         "print(plugins['custom'].__file__)"],
        env={**os.environ, "INFERENCE_MANAGER_CONFIG_DIR": str(tmp_path)},
        capture_output=True, text=True, check=True,
    )
    assert result.stdout.strip() == str(plugin / "__init__.py")


def test_install_bootstraps_an_existing_catalog_without_plugin_code(tmp_path):
    (tmp_path / "config.yaml").write_text("autoload: false\n")
    catalog = tmp_path / "backends/vllm/models.yaml"
    catalog.parent.mkdir(parents=True)
    catalog.write_text("models: {}\n")
    env = {**os.environ, "INFERENCE_MANAGER_CONFIG_DIR": str(tmp_path)}
    for command in (
        "from inference_manager.config import install_config_dir; install_config_dir()",
        "from inference_manager.backends import load_backends; "
        f"assert all(p.__file__.startswith({str(tmp_path)!r}) for p in load_backends().values())",
    ):
        result = subprocess.run([sys.executable, "-c", command], env=env, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
    assert not catalog.exists()
    assert (tmp_path / "models/models.yaml").is_file()


def test_vllm_blocks_every_pinned_dev_route() -> None:
    assert vllm.INTERNAL_ROUTES == {
        "/abort_requests",
        "/collective_rpc",
        "/finish_weight_update",
        "/get_world_size",
        "/init_weight_transfer_engine",
        "/is_paused",
        "/is_sleeping",
        "/pause",
        "/reset_encoder_cache",
        "/reset_mm_cache",
        "/reset_prefix_cache",
        "/resume",
        "/server_info",
        "/sleep",
        "/start_draft_weight_update",
        "/start_weight_update",
        "/update_weight_version",
        "/update_weights",
        "/wake_up",
        "/weight_info",
    }


def test_discovery_supports_flat_and_package_plugins(tmp_path, monkeypatch) -> None:
    package = tmp_path / "demo_backends"
    nested = package / "nested"
    nested.mkdir(parents=True)
    package.joinpath("__init__.py").write_text("", encoding="utf-8")
    implementation = """
NAME = {name!r}
DISPLAY_NAME = {name!r}
RESERVED_ARGS = frozenset()
def build_command(*args, **kwargs): return [NAME]
def install_status(*args): return 'not installed'
def install(*args, **kwargs): return 0
"""
    flat = package / "flat.py"
    flat.write_text(
        implementation.format(name="flat")
        + "INTERNAL_ROUTES = frozenset({'/private-control'})\n",
        encoding="utf-8",
    )
    nested.joinpath("__init__.py").write_text(
        implementation.format(name="nested").replace(
            "def install(*args, **kwargs): return 0",
            "def install_runtime(*args): pass\ndef verify_runtime(*args): pass\n"
            "OFFLOAD_MODES = ('release',)\n"
            "def offload_modes(*args): return ()\n"
            "def offload(*args): pass\n"
            "def resume_offload(*args): pass",
        ),
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()

    plugins = load_backends("demo_backends")
    digest = backend_source_digest(plugins["flat"])
    flat.write_text(flat.read_text() + "\n# changed\n", encoding="utf-8")

    assert set(plugins) == {"flat", "nested"}
    assert plugins["flat"].INTERNAL_ROUTES == {"/private-control"}
    assert backend_source_digest(plugins["flat"]) == digest


def test_discovery_rejects_incomplete_plugin(tmp_path, monkeypatch) -> None:
    package = tmp_path / "bad_backends"
    package.mkdir()
    package.joinpath("__init__.py").write_text("", encoding="utf-8")
    package.joinpath("broken.py").write_text(
        "NAME='bad'\nDISPLAY_NAME='Bad'\nRESERVED_ARGS=frozenset()\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()

    with pytest.raises(BackendPluginError, match="missing required hook"):
        load_backends("bad_backends")

    sys.modules.pop("bad_backends.broken", None)
    sys.modules.pop("bad_backends", None)


@pytest.mark.parametrize(
    ("modules", "error"),
    (
        (
            {
                "one.py": "NAME='same'\nDISPLAY_NAME='One'\n",
                "two.py": "NAME='same'\nDISPLAY_NAME='Two'\n",
            },
            "duplicate backend name",
        ),
        (
            {"one.py": "NAME='one'\nDISPLAY_NAME='One'\nOFFLOAD_MODES=('release',)\n"
             "def offload_modes(*args): return ()\ndef offload(*args): pass\n"},
            "offloading requires resume_offload",
        ),
        (
            {"one.py": "NAME='one'\nDISPLAY_NAME='One'\nmetrics=1\n"},
            "optional hook metrics must be callable",
        ),
        (
            {"one.py": "NAME='one'\nDISPLAY_NAME='One'\ndef submitted_job(payload): return 'id'\n"},
            "must be provided together",
        ),
        (
            {"one.py": "NAME='one'\nDISPLAY_NAME='One'\nMODEL_REQUIRED='no'\n"},
            "MODEL_REQUIRED must be a boolean",
        ),
        (
            {"one.py": "NAME='one'\nDISPLAY_NAME='One'\ndef install_runtime(*args): pass\n"},
            "install_runtime\\(\\) and verify_runtime\\(\\) must be provided together",
        ),
    ),
)
def test_discovery_rejects_duplicate_or_partial_contracts(
    tmp_path, monkeypatch, modules, error
) -> None:
    package_name = "contract_backends"
    package = tmp_path / package_name
    package.mkdir()
    package.joinpath("__init__.py").write_text("", encoding="utf-8")
    hooks = """
RESERVED_ARGS=frozenset()
def build_command(*args, **kwargs): return []
def install_status(*args): return 'not installed'
def install(*args, **kwargs): return 0
"""
    for name, source in modules.items():
        package.joinpath(name).write_text(source + hooks, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()

    with pytest.raises(BackendPluginError, match=error):
        load_backends(package_name)

    for name in tuple(sys.modules):
        if name == package_name or name.startswith(f"{package_name}."):
            sys.modules.pop(name)


def test_native_arguments_forward_exact_backend_names() -> None:
    assert native_args(
        {
            "flag": True,
            "disabled": False,
            "empty": None,
            "count": 3,
            "repeat": ["a", "b"],
            "object": {"method": "mtp"},
        }
    ) == [
        "--flag",
        "--count",
        "3",
        "--repeat",
        "a",
        "--repeat",
        "b",
        "--object",
        '{"method": "mtp"}',
    ]
    with pytest.raises(BackendPluginError, match="manager-owned --model"):
        native_args({"model": "bad"}, reserved=frozenset({"model"}))


def test_backend_commands_forward_native_arguments_once(tmp_path) -> None:
    from inference_manager.runtime import launch_environment

    vllm_command = vllm.build_command(
        "/models/base",
        {"tensor-parallel-size": 1},
        ["base", "base:fim"],
        host="127.0.0.1",
        port=8001,
        api_key="secret",
        root=tmp_path,
        env=launch_environment(vllm, tmp_path, {}),
    )
    llama_command = llama_cpp.build_command(
        "/models/base.gguf",
        {"ctx-size": 4096},
        ["base", "ignored"],
        host="127.0.0.1",
        port="8001",
        api_key="",
        root=tmp_path,
        env={"INFERENCE_MANAGER_LLAMA_SERVER_BIN": "/opt/llama-server"},
    )

    assert vllm_command.count("--tensor-parallel-size") == 1
    assert vllm_command[-3:] == ["--served-model-name", "base", "base:fim"]
    assert llama_command == [
        "/opt/llama-server",
        "--model",
        "/models/base.gguf",
        "--host",
        "127.0.0.1",
        "--port",
        "8001",
        "--ctx-size",
        "4096",
        "--alias",
        "base",
    ]


def test_comfyui_launches_existing_environment_and_uses_native_health(
    tmp_path, monkeypatch
):
    checkout = tmp_path / "ComfyUI"
    checkout.mkdir()
    (checkout / "main.py").write_text("", encoding="utf-8")
    record = {"name": "images", "load_target": str(checkout)}
    comfyui.validate_record(record)
    command = comfyui.build_command(
        str(checkout),
        {"cpu": True},
        ["images"],
        host="127.0.0.1",
        port=8001,
        api_key="manager-secret",
        root=tmp_path,
        env={"INFERENCE_MANAGER_COMFYUI_PYTHON": sys.executable},
    )
    assert command == [
        sys.executable,
        "-u",
        str(checkout / "main.py"),
        "--listen",
        "127.0.0.1",
        "--port",
        "8001",
        "--disable-auto-launch",
        "--cpu",
    ]
    calls = []
    payload = {"system": {}, "devices": []}

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return payload

    monkeypatch.setattr(
        comfyui.requests,
        "request",
        lambda method, url, **kwargs: calls.append((url, kwargs)) or Response(),
    )
    assert comfyui.model_names("http://localhost:8001", {}, record) == ["images"]
    assert calls[-1][0] == "http://localhost:8001/system_stats"
    payload = {"queue_running": [[1, "prompt"]], "queue_pending": []}
    assert comfyui.busy("http://localhost:8001", {}) is True
    payload["queue_running"] = []
    assert comfyui.busy("http://localhost:8001", {}) is False
    payload["queue_pending"] = [[2, "prompt"]]
    assert comfyui.busy("http://localhost:8001", {}) is True
    assert calls[-1][0] == "http://localhost:8001/queue"
    with pytest.raises(BackendPluginError, match="local checkout"):
        comfyui.validate_record({"load_target": "org/model"})
    with pytest.raises(BackendPluginError, match="main.py not found"):
        comfyui.build_command(
            str(tmp_path),
            {},
            [],
            host="127.0.0.1",
            port=8001,
            api_key="",
            root=tmp_path,
            env={},
        )


def test_vllm_offload_modes_report_resources_and_native_eligibility() -> None:
    modes = vllm.offload_modes(
        {"args": {"speculative-config": {"method": "mtp"}}},
        {"memory_profile": {"weights_gib": 20}},
    )
    assert [mode.name for mode in modes] == ["sleep-1", "sleep-2"]
    assert modes[0].retained.host_gib == 24
    assert modes[0].ineligible_reason is None
    assert modes[1].ineligible_reason == "speculative level 2 sleep is not safely reloadable"
    assert modes[0].resume.gpu_gib == ()  # no GPU estimate claimed


def test_prepare_launch_fingerprints_backend_inputs(tmp_path) -> None:
    bundle = tmp_path / "monkey_patches"
    bundle.mkdir()
    bundle.joinpath("fix.py").write_text("PATCH = 1\n", encoding="utf-8")
    patches = [{"root": str(bundle), "paths": ["fix.py"]}]
    payload = bundle / "fix"
    payload.mkdir()
    payload.joinpath("runtime.py").write_text("RUNTIME = 1\n", encoding="utf-8")
    speculative = {"method": "dflash", "linear_backend": "auto"}
    managed = vllm.prepare_launch(
        {
            "args": {"speculative-config": speculative},
            "launch_env": {},
            "sleep_level": 1,
            "monkey_patches": patches,
            "_config_dir": tmp_path,
            "_runtime_env": {"ignored": "value"},
        },
        parking_enabled=True,
    )
    llama = llama_cpp.prepare_launch(
        {
            "args": {},
            "_runtime_env": {"INFERENCE_MANAGER_LLAMA_SERVER_BIN": "/custom/server"},
        },
        parking_enabled=False,
    )

    assert managed["args"]["enable-sleep-mode"] is True
    assert managed["launch_env"]["VLLM_SERVER_DEV_MODE"] == "1"
    assert managed["launch_env"]["VLLM_ENABLE_STARTUP_PLAN"] == "1"
    assert managed["launch_env"][vllm.DRAFT_LINEAR_BACKEND_ENV] == "auto"
    assert managed["args"]["speculative-config"] == {"method": "dflash"}
    assert managed["_plugin_launch_fingerprint"]["draft_linear_backend"] == "auto"
    assert speculative == {"method": "dflash", "linear_backend": "auto"}
    from_json = vllm.prepare_launch(
        {
            "args": {
                "speculative-config": '{"method":"dflash","linear_backend":"auto"}'
            },
            "_runtime_env": {},
        },
        parking_enabled=False,
    )
    assert from_json["args"]["speculative-config"] == {"method": "dflash"}
    assert from_json["launch_env"][vllm.DRAFT_LINEAR_BACKEND_ENV] == "auto"
    digest = managed["_plugin_launch_fingerprint"]["patches"][0]["sha256"]
    pycache = payload / "__pycache__"
    pycache.mkdir()
    pycache.joinpath("runtime.pyc").write_bytes(b"ignored")
    unchanged = vllm.prepare_launch(
        {
            "args": {},
            "monkey_patches": patches,
            "_config_dir": tmp_path,
            "_runtime_env": {},
        },
        parking_enabled=False,
    )
    payload.joinpath("runtime.py").write_text("RUNTIME = 2\n", encoding="utf-8")
    changed = vllm.prepare_launch(
        {
            "args": {},
            "monkey_patches": patches,
            "_config_dir": tmp_path,
            "_runtime_env": {},
        },
        parking_enabled=False,
    )
    assert digest == unchanged["_plugin_launch_fingerprint"]["patches"][0]["sha256"]
    assert (
        digest
        and digest != changed["_plugin_launch_fingerprint"]["patches"][0]["sha256"]
    )
    assert "_config_dir" not in managed and "_runtime_env" not in managed
    assert llama["_plugin_launch_fingerprint"] == {"executable": "/custom/server"}


@pytest.mark.parametrize(
    ("launch_env", "runtime_env", "expected"),
    [
        ({"VLLM_ENABLE_STARTUP_PLAN": "0"}, {}, "0"),
        ({}, {"VLLM_ENABLE_STARTUP_PLAN": "0"}, "0"),
        (
            {"VLLM_ENABLE_STARTUP_PLAN": "0"},
            {"VLLM_ENABLE_STARTUP_PLAN": "1"},
            "0",
        ),
    ],
)
def test_vllm_startup_plan_can_be_disabled(launch_env, runtime_env, expected) -> None:
    managed = vllm.prepare_launch(
        {
            "args": {},
            "launch_env": launch_env,
            "_runtime_env": runtime_env,
        },
        parking_enabled=False,
    )

    assert managed["launch_env"]["VLLM_ENABLE_STARTUP_PLAN"] == expected


def test_backend_metrics_share_canonical_shape() -> None:
    vllm_text = (
        'vllm:request_prefill_kv_computed_tokens_sum{model_name="m"} 100\n'
        'vllm:request_prefill_time_seconds_sum{model_name="m"} 2\n'
        'vllm:generation_tokens_total{model_name="m"} 12\n'
        'vllm:request_decode_time_seconds_count{model_name="m"} 2\n'
        'vllm:request_decode_time_seconds_sum{model_name="m"} 1\n'
        'vllm:spec_decode_num_drafts_total{model_name="m"} 5\n'
        'vllm:spec_decode_num_draft_tokens_total{model_name="m"} 15\n'
        'vllm:spec_decode_num_accepted_tokens_total{model_name="m"} 8\n'
        "vllm:spec_decode_num_accepted_tokens_per_pos_total"
        '{model_name="m",position="1"} 3'
    )
    llama_text = (
        'llamacpp:prompt_tokens_total{model_name="m"} 50\n'
        'llamacpp:prompt_seconds_total{model_name="m"} 1\n'
        'llamacpp:tokens_predicted_total{model_name="m"} 10\n'
        'llamacpp:tokens_predicted_seconds_total{model_name="m"} 2'
    )

    parsed_vllm = vllm.metrics(vllm_text, "m")
    parsed_llama = llama_cpp.metrics(llama_text, "m")

    canonical = {
        "prefill_tokens",
        "prefill_seconds",
        "generation_tokens",
        "completed_requests",
        "decode_tokens",
        "decode_seconds",
        "drafts",
        "draft_tokens",
        "accepted_tokens",
        "accepted_per_position",
    }
    assert canonical <= parsed_vllm.keys()
    assert canonical <= parsed_llama.keys()
    assert parsed_vllm["decode_tokens"] == 10
    assert parsed_vllm["accepted_per_position"] == {1: 3}
    assert parsed_llama["decode_tokens"] == 10
    for plugin, prefix in ((vllm, "vllm"), (llama_cpp, "llamacpp")):
        metric = prefix + ":spec_decode_num_accepted_tokens_per_pos_total"
        text = "\n".join(
            f"{metric}{labels} {value}" for labels, value in (
                ('{model_name="m",position="1",worker="a"}', 3),
                ('{model_name="m",position="1",worker="b"}', 2),
                ('{model_name="other",position="1"}', 100),
                ('{model_name="m",position="invalid"}', 100),
                ('{model_name="m"}', 100),
            )
        )
        assert plugin.metrics(text, "m")["accepted_per_position"] == {1: 5}


def test_vllm_patch_validation_preserves_root_and_variant_rules():
    record = {"args": {}, "monkey_patches": []}
    vllm.validate_record(record)
    assert record["monkey_patches"] == []
    for variant, message in (
        ({"vllm_patches": None}, "variant 'alt' vllm_patches is obsolete.*migrate-config"),
        ({"monkey_patches": None}, "monkey_patches must be a list of relative files or directories"),
        ({"launch_env": {"INFERENCE_MANAGER_PATCHES": "[]"}},
         "variant 'alt' launch_env cannot override manager-owned INFERENCE_MANAGER_PATCHES"),
    ):
        with pytest.raises(ValueError, match=message):
            vllm.validate_record({"args": {}, "variants": {"alt": variant}})


def test_vllm_log_and_monitor_hooks() -> None:
    assert vllm.parse_log("Available KV cache memory: 10.75 GiB") == {
        "memory_profile": {
            "available_kv_cache_gib": 10.75,
            "allocated_kv_cache_gib": 10.75,
        },
        "stage": "capturing CUDA graphs",
    }
    line = (
        "INFO x 15:30:33 Avg prompt throughput: 1291.3 tokens/s, "
        "Avg generation throughput: 18.9 tokens/s, Running: 1 reqs, "
        "Waiting: 0 reqs, GPU KV cache usage: 25.6%, "
        "Prefix cache hit rate: 75.0%"
    )
    assert vllm.monitor_line(line) == {
        "time": "15:30:33",
        "prefill": 1291.3,
        "generation": 18.9,
        "active": 1,
        "queued": 0,
        "gpu_kv_usage": 25.6,
        "prefix_hit": 75.0,
    }


def test_comfyui_service_checkout_comes_from_plugin_environment(tmp_path, monkeypatch):
    source = tmp_path / "Comfy UI"
    source.mkdir()
    source.joinpath("main.py").write_text("", encoding="utf-8")
    env = {
        "INFERENCE_MANAGER_COMFYUI_SOURCE_DIR": "Comfy UI",
        "INFERENCE_MANAGER_CONFIG_DIR": str(tmp_path),
        "INFERENCE_MANAGER_COMFYUI_PYTHON": sys.executable,
    }
    command = comfyui.build_command(
        "",
        {"cpu": True},
        ["images"],
        host="127.0.0.1",
        port=8001,
        api_key="",
        root=tmp_path / "unrelated",
        env=env,
    )
    assert command[0] == sys.executable
    assert command[2] == str(source / "main.py")
    fingerprint = comfyui.prepare_launch(
        {"load_target": "", "_runtime_env": env}, parking_enabled=False
    )["_plugin_launch_fingerprint"]
    assert fingerprint["source"] == str(source)
    with pytest.raises(BackendPluginError, match="INFERENCE_MANAGER_COMFYUI_SOURCE_DIR"):
        comfyui.build_command(
            "", {}, [], host="127.0.0.1", port=8001, api_key="", root=tmp_path, env={}
        )
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    legacy.joinpath("main.py").write_text("", encoding="utf-8")
    command = comfyui.build_command(
        str(legacy),
        {},
        [],
        host="127.0.0.1",
        port=8001,
        api_key="",
        root=tmp_path,
        env=env,
    )
    assert command[2] == str(legacy / "main.py")


def test_comfyui_classifies_job_submission_separately_from_observation():
    assert comfyui.classify_request("POST", "/prompt") == "job"
    assert comfyui.classify_request("POST", "/api/prompt?clientId=browser") == "job"
    for path in ("/", "/ws", "/queue", "/history/job", "/view", "/prompt"):
        assert comfyui.classify_request("GET", path) == "observation"
    assert comfyui.classify_request("POST", "/free") == "control"
    assert comfyui.submitted_job({"prompt_id": "job", "number": 1}) == "job"
    assert comfyui.submitted_job({"prompt_id": "job", "error": "invalid"}) is None
    assert comfyui.submitted_job({"number": 1}) is None


@pytest.mark.parametrize(
    ("queue", "history", "expected"),
    [
        ({"queue_running": [[1, "job"]], "queue_pending": []}, {}, "running"),
        ({"queue_running": [], "queue_pending": [[1, "job"]]}, {}, "queued"),
        (
            {"queue_running": [], "queue_pending": []},
            {"job": {"status": {"status_str": "success", "completed": True}}},
            "succeeded",
        ),
        (
            {"queue_running": [], "queue_pending": []},
            {"job": {"status": {"status_str": "success", "completed": False}}},
            "unknown",
        ),
        (
            {"queue_running": [], "queue_pending": []},
            {"job": {"status": {"status_str": "error", "completed": False}}},
            "failed",
        ),
        ({"queue_running": [], "queue_pending": []}, {}, "unknown"),
        (
            {"queue_running": [], "queue_pending": []},
            {"job": {"outputs": {}}},
            "unknown",
        ),
    ],
)
def test_comfyui_job_status_requires_native_completion(
    monkeypatch, queue, history, expected
):
    class Response:
        def __init__(self, payload):
            self.payload = payload

        def raise_for_status(self):
            pass

        def json(self):
            return self.payload

    monkeypatch.setattr(
        comfyui.requests,
        "request",
        lambda method, url, **kwargs: Response(queue if url.endswith("/queue") else history),
    )
    assert comfyui.job_status("http://localhost:8001", {}, "job") == expected


def test_comfyui_job_status_transport_failure_is_unknown(monkeypatch):
    def unavailable(*args, **kwargs):
        raise comfyui.requests.ConnectionError("offline")

    monkeypatch.setattr(comfyui.requests, "request", unavailable)
    assert comfyui.job_status("http://localhost:8001", {}, "job") == "unknown"
