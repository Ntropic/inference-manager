"""Generic backend-process helpers; legacy module name kept for compatibility."""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any

from .gpu import gpu_memory_snapshot, selected_gpu_snapshot
from .runtime import read_json_object


_STATUS_LOCK = threading.RLock()
SUPERVISOR_ENV = {
    "INFERENCE_MANAGER_BACKEND_API_KEY",
    "INFERENCE_MANAGER_BACKEND_PORT",
    "INFERENCE_MANAGER_API_MODEL_SWITCHING",
    "INFERENCE_MANAGER_HF_CACHE_DIR",
    "INFERENCE_MANAGER_HOST",
    "INFERENCE_MANAGER_PORT",
    "INFERENCE_MANAGER_PUBLIC_API_KEY",
    "INFERENCE_MANAGER_ROOT",
    "INFERENCE_MANAGER_STATE_FILE",
    "INFERENCE_MANAGER_STATUS_FILE",
}


# audit: purpose=environment.resolve,auth.check; effects=pure; role=shared-helper
def child_env_for_backend(source_env: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if source_env is None else source_env)
    for key in SUPERVISOR_ENV:
        env.pop(key, None)
    return env


# audit: purpose=process.launch; effects=unknown; role=adapter
def build_args(
    config: dict[str, Any], runtime_env: dict[str, str], plugin,
) -> list[str]:
    """Adapt a validated launch configuration to the plugin command contract."""
    return plugin.build_command(
        config["load_target"],
        deepcopy(config["args"]),
        list(config["served_names"]),
        host="127.0.0.1",
        port=int(config["port"]),
        api_key=config.get("api_key", ""),
        root=config["root"],
        env=runtime_env,
    )


# audit: purpose=state.write; effects=filesystem,terminal; role=shared-helper
def write_status(path: Path, payload: dict[str, Any]) -> None:
    with _STATUS_LOCK:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {**payload, "updated_at": time.time()}
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_text(
                json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8"
            )
            temporary.replace(path)
        except OSError as exc:
            print(
                json.dumps(
                    {
                        "event": "status_write_failed",
                        "path": str(path),
                        "error": str(exc),
                    }
                ),
                flush=True,
            )


# audit: purpose=state.write; effects=filesystem,terminal; role=shared-helper
def merge_status(
    path: Path, *, expected_launch_id: str | None = None, **updates: Any
) -> None:
    with _STATUS_LOCK:
        current = read_json_object(path)
        if (
            expected_launch_id is not None
            and current.get("launch_id") != expected_launch_id
        ):
            return
        if (
            current.get("state") in {"failed", "stopping"}
            and updates.get("state") == "running"
        ):
            updates.pop("state")
        if isinstance(current.get("memory_profile"), dict) and isinstance(
            updates.get("memory_profile"), dict
        ):
            updates["memory_profile"] = {
                **current["memory_profile"],
                **updates["memory_profile"],
            }
        if (
            current.get("fatal_error")
            and updates.get("fatal_error")
            and current["fatal_error"] != updates["fatal_error"]
        ):
            updates["secondary_fatal_error"] = updates["fatal_error"]
            updates["fatal_error"] = current["fatal_error"]
        current.update(updates)
        write_status(path, current)


# audit: purpose=process.observe,metrics.parse; effects=filesystem,process,state,terminal,unknown; role=shared-helper
def stream_child_logs(
    child: subprocess.Popen[str],
    status_path: Path,
    base_status: dict[str, Any],
    mirror_path: Path | None = None,
    mirror_when: Callable[[], bool] | None = None,
    parse_log: Callable[[str], dict[str, Any]] | None = None,
    extract_error: Callable[[list[str]], str] | None = None,
) -> threading.Thread:
    # audit: purpose=process.observe,metrics.parse; effects=filesystem,process,terminal,unknown; role=callback
    def stream() -> None:
        assert child.stdout is not None
        recent_lines: list[str] = []
        best_error_excerpt = ""
        for line in child.stdout:
            print(line, end="", flush=True)
            recent_lines.append(line.rstrip())
            recent_lines[:] = recent_lines[-500:]
            parsed = parse_log(line) if parse_log else {}
            stage = parsed.get("stage")
            memory = dict(parsed.get("memory_profile") or {})
            fatal_error = parsed.get("fatal_error")
            if (
                not parse_log
                and " warning " not in line.lower()
                and (
                    re.search(r"\berror\b", line.lower())
                    or "traceback (most recent call last)" in line.lower()
                )
            ):
                stage = "backend emitted an error"
            if extract_error and (excerpt := extract_error(recent_lines)):
                best_error_excerpt = excerpt
            if not (stage or memory or fatal_error or best_error_excerpt):
                continue
            updates: dict[str, Any] = {
                **base_status,
                "state": "failed"
                if fatal_error
                else base_status.get("state", "running"),
                "last_log": line.rstrip(),
                "gpu_memory": selected_gpu_snapshot(
                    gpu_memory_snapshot(), base_status.get("device_env", {})
                ),
            }
            if stage:
                updates["stage"] = stage
            if memory:
                updates["memory_profile"] = memory
            if best_error_excerpt:
                updates["error_excerpt"] = best_error_excerpt
            if fatal_error:
                updates["fatal_error"] = fatal_error
                if "needed_kv_cache_gib" in memory:
                    updates["root_cause_log"] = line.rstrip()
            expected_launch_id = updates.get("launch_id")
            merge_status(
                status_path,
                expected_launch_id=expected_launch_id,
                **updates,
            )
            if mirror_path is not None and (mirror_when is None or mirror_when()):
                merge_status(
                    mirror_path,
                    expected_launch_id=expected_launch_id,
                    **updates,
                )

    thread = threading.Thread(target=stream, daemon=True)
    thread.start()
    return thread


# audit: purpose=process.stop; effects=process; role=shared-helper
def stop_child(child: subprocess.Popen[str] | None, timeout: int = 30) -> None:
    if child is None:
        return
    if os.name == "nt":
        if child.poll() is None:
            subprocess.run(["taskkill", "/PID", str(child.pid), "/T", "/F"], check=False, capture_output=True)
            child.wait(timeout=timeout)
        return
    deadline = time.monotonic() + timeout
    running = child.poll() is None
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except OSError:
        if not running:
            return
        child.terminate()
    if running:
        try:
            child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            pass
    while time.monotonic() < deadline:
        try:
            os.killpg(child.pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except OSError:
        if child.poll() is None:
            child.kill()
    if child.poll() is None:
        child.wait(timeout=10)


# audit: purpose=process.launch; effects=filesystem,process,state,terminal,unknown; role=shared-helper
def launch_child(
    config: dict[str, Any], plugin,
) -> subprocess.Popen[str]:
    child_env = child_env_for_backend(config["launch_env"])
    child_env["INFERENCE_MANAGER_CHILD_ENV_RESOLVED"] = "1"
    args = build_args(config, child_env, plugin)
    if wrap := getattr(plugin, "wrap_command", None):
        args = wrap(args, child_env)
    logged_args = list(args)
    if "--api-key" in logged_args:
        logged_args[logged_args.index("--api-key") + 1] = "***"
    print(
        json.dumps(
            {
                "event": "launch",
                "load_target": config["load_target"],
                "args": logged_args,
            }
        ),
        flush=True,
    )
    return subprocess.Popen(
        args,
        env=child_env,
        # A manager reinstall can unlink the running parent's package directory.
        cwd=child_env.get("INFERENCE_MANAGER_CONFIG_DIR") or config["root"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
    )
