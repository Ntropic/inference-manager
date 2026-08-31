from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import requests

from .schemas import served_names
from .start_vllm import (
    LAUNCH_KEY_ENV,
    child_env_for_vllm,
    cleanup_stale_vllm_processes,
    gpu_memory_snapshot,
    launch_child,
    prepare_gpu_for_launch,
    stop_child,
    stream_child_logs,
    write_status,
)


class BackendError(RuntimeError):
    pass


ENGINE_ENV_PREFIXES = (
    "CUDA_",
    "FLASHINFER_",
    "NCCL_",
    "NVIDIA_",
    "PYTORCH_",
    "TORCH_",
    "TRITON_",
    "VLLM_",
)
ENGINE_ENV_NAMES = {"CC", "CUDAHOSTCXX", "CXX", "LD_LIBRARY_PATH"}


def _patch_fingerprints(
    record: dict[str, Any], runtime_env: dict[str, str]
) -> list[dict[str, str | None]]:
    config_dir = runtime_env.get("LLM_CONTROL_CONFIG_DIR")
    fingerprints = []
    for name in record.get("vllm_patches") or []:
        digest = None
        if config_dir:
            try:
                contents = (
                    Path(config_dir) / "bugfixes" / f"{name}.py"
                ).read_bytes()
                digest = hashlib.sha256(contents).hexdigest()
            except OSError:
                pass
        fingerprints.append({"name": name, "sha256": digest})
    return fingerprints


def launch_key(record: dict[str, Any], runtime_env: dict[str, str]) -> str:
    launch_env = {
        str(key): str(value) for key, value in (record.get("launch_env") or {}).items()
    }
    launch_env.pop(LAUNCH_KEY_ENV, None)
    launch_env.pop("LLM_CONTROL_PATCHES", None)
    effective_env = child_env_for_vllm(runtime_env)
    effective_env.update(launch_env)
    engine_env = {
        key: value
        for key, value in effective_env.items()
        if key in ENGINE_ENV_NAMES or key.startswith(ENGINE_ENV_PREFIXES)
    }
    payload = {
        "schema": 1,
        "backend": record["backend"],
        "load_target": record["load_target"],
        "args": record.get("args") or {},
        "dependencies": record.get("resolved_dependencies") or {},
        "launch_env": launch_env,
        "served_names": served_names(record),
        "patches": _patch_fingerprints(record, runtime_env),
        "engine_env": engine_env,
        "llama_server_bin": runtime_env.get("LLM_CONTROL_LLAMA_SERVER_BIN", ""),
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), default=str
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def launch_identity(status: dict[str, Any]) -> tuple[Any, Any] | None:
    if status.get("state") == "unloaded":
        return None
    pid = status.get("pid")
    started_at = status.get("started_at")
    if pid is None:
        return None
    return pid, started_at


class BackendManager:
    def __init__(
        self,
        root: Path,
        backend_base_url: str,
        backend_api_key: str = "",
        runtime_env: dict[str, str] | None = None,
    ) -> None:
        self.root = root
        self._backend_base_url = backend_base_url
        self.backend_api_key = backend_api_key
        self.runtime_env = dict(os.environ if runtime_env is None else runtime_env)
        self._child: subprocess.Popen[str] | None = None
        self._child_lock = threading.RLock()

    def backend_url(self) -> str:
        return self._backend_base_url

    def _launch_config(self, record: dict[str, Any]) -> dict[str, str]:
        launch_env = dict(record.get("launch_env") or {})
        launch_env.pop(LAUNCH_KEY_ENV, None)
        launch_env.pop("LLM_CONTROL_PATCHES", None)
        if patches := record.get("vllm_patches"):
            launch_env["LLM_CONTROL_PATCHES"] = json.dumps(patches)
        key = launch_key(record, self.runtime_env)
        if record["backend"] == "vllm":
            launch_env[LAUNCH_KEY_ENV] = key
        return {
            "backend": record["backend"],
            "load_target": record["load_target"],
            "launch_id": uuid.uuid4().hex,
            "launch_key": key,
            "args": json.dumps(record.get("args") or {}),
            "launch_env": json.dumps(launch_env),
            "served_names": json.dumps(served_names(record)),
            "port": self.runtime_env.get("LLM_CONTROL_BACKEND_PORT", "8001"),
            "api_key": self.backend_api_key,
            "llama_server_bin": self.runtime_env.get("LLM_CONTROL_LLAMA_SERVER_BIN", ""),
        }

    def launch(self, record: dict[str, Any]) -> str:
        config = self._launch_config(record)
        status_path = self.status_path()
        with self._child_lock:
            baseline = prepare_gpu_for_launch(
                status_path,
                {
                    "state": "reloading",
                    "stage": "preparing GPU for reload",
                    "load_target": config["load_target"],
                    "launch_id": config["launch_id"],
                    "launch_key": config["launch_key"],
                },
                self._child,
            )
            child = launch_child(config, self.runtime_env)
            status = {
                "state": "running",
                "stage": "launched backend process",
                "backend": config["backend"],
                "load_target": config["load_target"],
                "args": record.get("args") or {},
                "launch_id": config["launch_id"],
                "launch_key": config["launch_key"],
                "pid": child.pid,
                "started_at": time.time(),
                "restart_count": 0,
                "baseline_gpu_memory": baseline,
            }
            self._child = child
            write_status(status_path, dict(status, gpu_memory=gpu_memory_snapshot()))
            stream_child_logs(child, status_path, status)
            threading.Thread(
                target=self._watch_child,
                args=(child, status),
                daemon=True,
            ).start()
        return config["launch_id"]

    def is_ready(self, record: dict[str, Any]) -> bool:
        status = self.launch_status()
        if (
            status.get("state") != "running"
            or status.get("launch_key") != launch_key(record, self.runtime_env)
        ):
            return False
        try:
            names = set(self.model_names())
        except (requests.RequestException, TypeError, ValueError):
            return False
        return bool(names.intersection(served_names(record)))

    def _watch_child(
        self,
        child: subprocess.Popen[str],
        status: dict[str, Any],
    ) -> None:
        return_code = child.wait()
        with self._child_lock:
            if self._child is not child:
                return
            self._child = None
            previous = self.launch_status()
            write_status(
                self.status_path(),
                dict(
                    status,
                    state="failed",
                    stage=f"backend exited with code {return_code}",
                    fatal_error=f"backend exited with code {return_code}",
                    return_code=return_code,
                    gpu_memory=gpu_memory_snapshot(),
                    previous_error_excerpt=previous.get("error_excerpt"),
                ),
            )

    def unload(self) -> None:
        with self._child_lock:
            child, self._child = self._child, None
            stop_child(child)
            cleanup_stale_vllm_processes()
            write_status(
                self.status_path(),
                {
                    "state": "unloaded",
                    "stage": "backend unloaded",
                    "load_target": "",
                    "launch_id": "",
                    "pid": None,
                    "gpu_memory": gpu_memory_snapshot(),
                }
            )

    def close(self) -> None:
        with self._child_lock:
            child, self._child = self._child, None
            if child is None:
                return
            write_status(
                self.status_path(),
                {
                    "state": "stopping",
                    "stage": "stopping backend process",
                    "load_target": self.launch_status().get("load_target", ""),
                    "launch_id": self.launch_status().get("launch_id", ""),
                    "pid": child.pid,
                }
            )
            stop_child(child)

    def launch_status(self) -> dict[str, Any]:
        path = self.status_path()
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return payload if isinstance(payload, dict) else {}

    def status_path(self) -> Path:
        status_file = self.runtime_env.get("LLM_CONTROL_STATUS_FILE")
        return Path(status_file) if status_file else self.root / "run" / "backend-status.json"

    def auth_headers(self) -> dict[str, str]:
        return (
            {"Authorization": f"Bearer {self.backend_api_key}"}
            if self.backend_api_key
            else {}
        )

    def gpu_total_gib(self) -> float | None:
        return gpu_memory_snapshot().get("total_gib")

    def wait_ready(
        self,
        expected_names: list[str],
        timeout: int = 300,
        previous_launch_status: dict[str, Any] | None = None,
        expected_load_target: str | None = None,
        expected_launch_id: str | None = None,
    ) -> None:
        deadline = time.time() + timeout
        url = self.backend_url() + "/v1/models"
        last_error = "backend did not become ready"
        previous_identity = launch_identity(previous_launch_status or {})
        while time.time() < deadline:
            launch_status = self.launch_status()
            if previous_identity is not None and launch_identity(launch_status) == previous_identity:
                last_error = "waiting for previous backend process to stop"
                time.sleep(2)
                continue
            if expected_load_target and launch_status.get("load_target") != expected_load_target:
                last_error = "waiting for requested backend process to start"
                time.sleep(2)
                continue
            if expected_launch_id and launch_status.get("launch_id") != expected_launch_id:
                last_error = "waiting for requested backend process to start"
                time.sleep(2)
                continue
            try:
                response = requests.get(url, headers=self.auth_headers(), timeout=5)
                response.raise_for_status()
                payload = response.json()
                names = [item.get("id") for item in payload.get("data", []) if isinstance(item, dict)]
                if any(name in names for name in expected_names):
                    return
                last_error = f"backend reported unexpected models: {names}"
            except requests.RequestException as exc:
                last_error = str(exc)
            time.sleep(2)
        raise BackendError(last_error)

    def status(self) -> str:
        try:
            response = requests.get(
                self.backend_url() + "/v1/models",
                headers=self.auth_headers(),
                timeout=5,
            )
            response.raise_for_status()
        except requests.RequestException:
            return "unreachable"
        return "ready"

    def model_names(self) -> list[str]:
        response = requests.get(
            self.backend_url() + "/v1/models",
            headers=self.auth_headers(),
            timeout=5,
        )
        response.raise_for_status()
        payload = response.json()
        return [item.get("id") for item in payload.get("data", []) if isinstance(item, dict) and item.get("id")]
