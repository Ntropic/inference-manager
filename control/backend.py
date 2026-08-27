from __future__ import annotations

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
    cleanup_stale_vllm_processes,
    launch_child,
    prepare_gpu_for_launch,
    stop_child,
    stream_child_logs,
    write_status,
)


class BackendError(RuntimeError):
    pass


def launch_identity(status: dict[str, Any]) -> tuple[Any, Any] | None:
    if status.get("state") == "unloaded":
        return None
    pid = status.get("pid")
    started_at = status.get("started_at")
    if pid is None:
        return None
    return pid, started_at


def parse_env(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if not path.exists():
        return env
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.lstrip().startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        env[key] = value
    return env


class BackendManager:
    def __init__(
        self,
        root: Path,
        backend_base_url: str,
    ) -> None:
        self.root = root
        self._backend_base_url = backend_base_url
        self._child: subprocess.Popen[str] | None = None
        self._child_lock = threading.RLock()

    def backend_url(self) -> str:
        return self._backend_base_url

    def _launch_config(self, record: dict[str, Any]) -> dict[str, str]:
        launch_env = dict(record.get("launch_env") or {})
        launch_env.pop("VLLM_CONTROL_PATCHES", None)
        if patches := record.get("vllm_patches"):
            launch_env["VLLM_CONTROL_PATCHES"] = json.dumps(patches)
        return {
            "unloaded": "",
            "backend": record["backend"],
            "load_target": record["load_target"],
            "launch_id": uuid.uuid4().hex,
            "args": json.dumps(record.get("args") or {}),
            "launch_env": json.dumps(launch_env),
            "served_names": json.dumps(served_names(record)),
            "port": os.environ.get("VLLM_BACKEND_PORT", "8001"),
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
                },
                self._child,
            )
            child = launch_child(config)
            status = {
                "state": "running",
                "stage": "launched backend process",
                "backend": config["backend"],
                "load_target": config["load_target"],
                "args": record.get("args") or {},
                "launch_id": config["launch_id"],
                "pid": child.pid,
                "started_at": time.time(),
                "restart_count": 0,
                "baseline_gpu_memory": baseline,
            }
            self._child = child
            write_status(status_path, dict(status, gpu_memory=self.gpu_memory_snapshot()))
            stream_child_logs(child, status_path, status)
            threading.Thread(
                target=self._watch_child,
                args=(child, status),
                daemon=True,
            ).start()
        return config["launch_id"]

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
                    gpu_memory=self.gpu_memory_snapshot(),
                    previous_error_excerpt=previous.get("error_excerpt"),
                ),
            )

    def unload(self) -> None:
        with self._child_lock:
            child, self._child = self._child, None
            stop_child(child)
            cleanup_stale_vllm_processes()
            self.write_launch_status(
                {
                    "state": "unloaded",
                    "stage": "backend unloaded",
                    "load_target": "",
                    "launch_id": "",
                    "pid": None,
                    "gpu_memory": self.gpu_memory_snapshot(),
                }
            )

    def close(self) -> None:
        with self._child_lock:
            child, self._child = self._child, None
            if child is None:
                return
            self.write_launch_status(
                {
                    "state": "stopping",
                    "stage": "stopping backend process",
                    "load_target": self.launch_status().get("load_target", ""),
                    "launch_id": self.launch_status().get("launch_id", ""),
                    "pid": child.pid,
                }
            )
            stop_child(child)

    def logs(self) -> str:
        return ""

    def launch_status(self) -> dict[str, Any]:
        path = self.status_path()
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return payload if isinstance(payload, dict) else {}

    def status_path(self) -> Path:
        status_file = os.environ.get("VLLM_STATUS_FILE") or os.environ.get("CONTROL_STATUS_FILE")
        return Path(status_file) if status_file else self.root / "run" / "backend-status.json"

    def write_launch_status(self, payload: dict[str, Any]) -> None:
        path = self.status_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(payload, updated_at=time.time())
        path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")

    def gpu_memory_snapshot(self) -> dict[str, Any]:
        try:
            output = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=5,
            )
            used_mib, total_mib = [float(part.strip()) for part in output.splitlines()[0].split(",", 1)]
            return {
                "used_gib": used_mib / 1024,
                "total_gib": total_mib / 1024,
                "free_gib": (total_mib - used_mib) / 1024,
                "used_fraction": used_mib / total_mib if total_mib else None,
            }
        except (subprocess.SubprocessError, OSError, ValueError, IndexError):
            return {}

    def gpu_total_gib(self) -> float | None:
        try:
            output = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.total",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=5,
            )
            return float(output.splitlines()[0].strip()) / 1024
        except (subprocess.SubprocessError, OSError, ValueError, IndexError):
            return None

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
                response = requests.get(url, timeout=5)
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
            response = requests.get(self.backend_url() + "/v1/models", timeout=5)
            response.raise_for_status()
        except requests.RequestException:
            return "unreachable"
        return "ready"

    def model_names(self) -> list[str]:
        response = requests.get(self.backend_url() + "/v1/models", timeout=5)
        response.raise_for_status()
        payload = response.json()
        return [item.get("id") for item in payload.get("data", []) if isinstance(item, dict) and item.get("id")]
