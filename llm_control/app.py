from __future__ import annotations

import json
import os
import threading
import time
import uuid
from http import HTTPStatus
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import requests
from huggingface_hub import HfApi

from .backend import BackendError, BackendManager, launch_identity
from .cache import cache_summary, is_local_model, repo_id_for_record
from .config import (
    config_environment,
    find_config_dir,
    resolve_huggingface_token,
    resolve_path,
    sync_managed_patches,
)
from .downloader import Downloader
from .proxy import ProxyHandler
from .registry import Registry, RegistryError
from .schemas import normalize_args, normalize_model_payload, served_names
from .start_vllm import gpu_memory_snapshot


CUDA_DEBUG_ENV = {
    "VLLM_LOGGING_LEVEL": "DEBUG",
    "TORCH_SHOW_CPP_STACKTRACES": "1",
    "CUDA_LAUNCH_BLOCKING": "1",
}
CUDA_SANITIZER_ENV = {
    "VLLM_LOGGING_LEVEL": "DEBUG",
    "TORCH_SHOW_CPP_STACKTRACES": "1",
    "LLM_CONTROL_COMPUTE_SANITIZER": "1",
}


class HttpError(RuntimeError):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


def huggingface_token_source(env: dict[str, str]) -> str:
    if "HUGGING_FACE_HUB_TOKEN" in env:
        return "HUGGING_FACE_HUB_TOKEN" if env["HUGGING_FACE_HUB_TOKEN"] else "none"
    if "HF_TOKEN" in env:
        return "HF_TOKEN" if env["HF_TOKEN"] else "none"
    return "none"


def apply_load_overrides(
    record: dict[str, Any], payload: dict[str, Any]
) -> dict[str, Any]:
    if payload.get("extra_args") is not None:
        extra_args = normalize_args(
            payload["extra_args"], record["backend"], "extra_args"
        )
        record["args"] = {**(record.get("args") or {}), **extra_args}
    if payload.get("debug_cuda"):
        if record["backend"] != "vllm":
            raise ValueError("CUDA debugging requires the vllm backend")
        record["launch_env"] = {**(record.get("launch_env") or {}), **CUDA_DEBUG_ENV}
        record["args"] = {
            **(record.get("args") or {}),
            "enable-logging-iteration-details": True,
        }
    sanitize_kernels = payload.get("sanitize_kernels")
    if sanitize_kernels is not None and not payload.get("sanitize_cuda"):
        raise ValueError("sanitize_kernels require sanitize_cuda")
    if payload.get("sanitize_cuda"):
        if record["backend"] != "vllm":
            raise ValueError("CUDA sanitizing requires the vllm backend")
        if sanitize_kernels is not None and (
            not isinstance(sanitize_kernels, list)
            or not sanitize_kernels
            or any(
                not isinstance(name, str)
                or not name.strip()
                or "," in name
                or "\0" in name
                for name in sanitize_kernels
            )
        ):
            raise ValueError(
                "sanitize_kernels must be a non-empty list of kernel-name substrings"
            )
        record["launch_env"] = {
            **(record.get("launch_env") or {}),
            **CUDA_SANITIZER_ENV,
        }
        if sanitize_kernels:
            record["launch_env"]["LLM_CONTROL_COMPUTE_SANITIZER_KERNELS"] = json.dumps(
                [name.strip() for name in sanitize_kernels]
            )
        record["args"] = {
            **(record.get("args") or {}),
            "enable-logging-iteration-details": True,
        }
    return record


class ControlService:
    def __init__(self) -> None:
        config_dir = sync_managed_patches(find_config_dir())
        env = config_environment(config_dir)
        root = resolve_path(
            config_dir,
            env.get("LLM_CONTROL_ROOT", str(Path(__file__).resolve().parent.parent)),
        )
        registry_path = config_dir / "models.yaml"
        state_path = resolve_path(
            config_dir,
            env.get("LLM_CONTROL_STATE_FILE", "state/control-state.json"),
        )
        self.env = env
        self.cache_root = resolve_path(
            config_dir,
            env.get("LLM_CONTROL_HF_CACHE_DIR", "hf-cache"),
        )
        self.registry = Registry(registry_path, self.cache_root, state_path)
        runtime_env = os.environ.copy()
        runtime_env.update(
            {
                key: value
                for key, value in env.items()
                if key != "LLM_CONTROL_CONFIG_DIR"
            }
        )
        runtime_env.setdefault("VLLM_ENABLE_STARTUP_PLAN", "1")
        runtime_env["LLM_CONTROL_CONFIG_DIR"] = str(config_dir.resolve())
        runtime_env["LLM_CONTROL_STATUS_FILE"] = str(
            resolve_path(
                config_dir,
                env.get("LLM_CONTROL_STATUS_FILE", "state/backend-status.json"),
            )
        )
        runtime_env["LLM_CONTROL_LOG_DIR"] = str(
            resolve_path(
                config_dir,
                env.get("LLM_CONTROL_LOG_DIR", "state/logs"),
            )
        )
        for key in (
            "LLM_CONTROL_LLAMA_SERVER_BIN",
            "LLM_CONTROL_COMPUTE_SANITIZER_BIN",
        ):
            if runtime_env.get(key):
                runtime_env[key] = str(resolve_path(config_dir, runtime_env[key]))
        self.backend_api_key = env.get("LLM_CONTROL_BACKEND_API_KEY", "")
        self.public_api_key = env.get("LLM_CONTROL_PUBLIC_API_KEY", "")
        settings = self.registry.load()
        self.api_model_switching = bool(settings.get("api_model_switching", False))
        self.pull_on_load = bool(settings.get("pull_on_load", True))
        if not self.backend_api_key:
            raise RuntimeError(
                "LLM_CONTROL_BACKEND_API_KEY is required; run llm-control install"
            )
        backend_port = env.get("LLM_CONTROL_BACKEND_PORT", "8001")
        self.backend = BackendManager(
            root,
            f"http://127.0.0.1:{backend_port}",
            self.backend_api_key,
            runtime_env,
        )
        self.downloader = Downloader(self.cache_root, resolve_huggingface_token(env))
        self.huggingface_token_source = huggingface_token_source(env)
        self.mutation_lock = threading.Lock()
        self.jobs_lock = threading.Lock()
        self.jobs: dict[str, dict[str, Any]] = {}

    def start(self) -> None:
        name, _record = self.registry.default()
        if name is None:
            self.backend.unload()
            return
        self.registry.set_active(name)
        job = self.start_load_model({"name": name})
        print(
            json.dumps(
                {"event": "default_model_load", "model": name, "job_id": job["id"]}
            ),
            flush=True,
        )

    def close(self) -> None:
        self.backend.close()

    def backend_url(self) -> str:
        return self.backend.backend_url()

    def _loaded_model(
        self, selected_name: str | None, record: dict | None
    ) -> str | None:
        if not selected_name or not record:
            return None
        return selected_name if self.backend.is_ready(record) else None

    def list_models(self) -> dict[str, Any]:
        payload = self.registry.response_payload()
        selected_name = payload.get("active_model")
        _active, selected_record = self.registry.current()
        loaded_name = self._loaded_model(selected_name, selected_record)
        payload.update(
            selected_model=selected_name,
            loaded_model=loaded_name,
            active_model=loaded_name,
        )
        return payload

    def backend_headers(self) -> dict[str, str]:
        return self.backend.auth_headers()

    def current_model(self) -> dict[str, Any]:
        selected_name, selected_record = self.registry.current()
        loaded_name = self._loaded_model(selected_name, selected_record)
        return {
            "selected_model": selected_name,
            "loaded_model": loaded_name,
            "active_model": loaded_name,
            "record": dict(selected_record, served_names=served_names(selected_record))
            if selected_record
            else None,
            "backend_status": self.backend.status(),
            "backend_launch_status": self.backend.launch_status(),
            "backend_url": self.backend.backend_url(),
        }

    def request_models(self) -> dict[str, Any]:
        active, record = self.registry.current()
        names = self.registry.request_model_names() if self.api_model_switching else (
            [active, *[f"{active}:{name}" for name in sorted((record or {}).get("request_profiles") or {})]]
            if active and record
            else []
        )
        return {
            "object": "list",
            "data": [
                {
                    "id": name,
                    "object": "model",
                    "created": 0,
                    "owned_by": "llm-control",
                }
                for name in names
            ],
        }

    def unload_model(self) -> dict[str, Any]:
        with self.mutation_lock:
            previous_launch_status = self.backend.launch_status()
            self.backend.unload()
            self.registry.set_active(None)
        return {
            "active_model": None,
            "backend_status": self.backend.status(),
            "backend_launch_status": previous_launch_status,
            "backend_url": self.backend.backend_url(),
        }

    def overhead(self) -> dict[str, Any]:
        active_name, active_record = self.registry.current()
        status = self.backend.launch_status()
        memory = (
            status.get("memory_profile")
            if isinstance(status.get("memory_profile"), dict)
            else {}
        )
        gpu = (
            status.get("gpu_memory")
            if isinstance(status.get("gpu_memory"), dict)
            else {}
        )
        total_gib = gpu.get("total_gib") or self.backend.gpu_total_gib()

        non_torch = memory.get("non_torch_gib")
        torch_peak = memory.get("torch_peak_gib")
        cuda_graph = memory.get("cuda_graph_gib")
        known_components = [
            float(value)
            for value in (non_torch, torch_peak, cuda_graph)
            if isinstance(value, (int, float))
        ]
        non_weight_non_kv = sum(known_components)
        fraction = non_weight_non_kv / float(total_gib) if total_gib else None
        complete = all(
            isinstance(value, (int, float))
            for value in (non_torch, torch_peak, cuda_graph)
        )

        return {
            "active_model": active_name,
            "record": dict(active_record, served_names=served_names(active_record))
            if active_record
            else None,
            "overhead_definition": "non-weight non-KV GPU memory: non-torch/runtime + peak activation + CUDA graph",
            "overhead_gib": non_weight_non_kv,
            "overhead_fraction": fraction,
            "components_gib": {
                "non_torch_runtime": non_torch,
                "peak_activation": torch_peak,
                "cuda_graph": cuda_graph,
            },
            "known_overhead_components": [
                key
                for key in ("non_torch_gib", "torch_peak_gib", "cuda_graph_gib")
                if key in memory
            ],
            "weights_gib": memory.get("weights_gib"),
            "available_kv_cache_gib": memory.get("available_kv_cache_gib"),
            "allocated_kv_cache_gib": memory.get("allocated_kv_cache_gib"),
            "needed_kv_cache_gib": memory.get("needed_kv_cache_gib"),
            "estimated_max_model_len": memory.get("estimated_max_model_len"),
            "gpu_total_gib": total_gib,
            "gpu_memory": gpu,
            "backend_launch_status": status,
            "complete": complete and total_gib is not None,
        }

    def _record_with_overrides(
        self, name: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        try:
            record = dict(self.registry.get_model(name))
        except RegistryError as exc:
            raise HttpError(HTTPStatus.NOT_FOUND, str(exc)) from exc
        try:
            record = apply_load_overrides(record, payload)
            normalized = normalize_model_payload(dict(record, name=name))
            # Normalization deliberately returns only persisted schema fields;
            # keep selector resolution needed to refresh managed dependencies.
            return {
                **normalized,
                **{
                    key: record[key]
                    for key in ("selector", "variant", "resolved_dependencies", "dependency_args")
                    if key in record
                },
            }
        except ValueError as exc:
            raise HttpError(HTTPStatus.BAD_REQUEST, str(exc)) from exc

    def _cache_entries(self, record: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        entries = [("model", record)]
        entries.extend((name, dependency) for name, dependency in (record.get("dependencies") or {}).items())
        return entries

    def _missing_cache_entries(self, record: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        return [(name, item) for name, item in self._cache_entries(record) if not cache_summary(self.cache_root, item)["complete"]]

    def _ensure_cached(self, record: dict[str, Any], *, allow_pull: bool | None = None) -> None:
        missing = self._missing_cache_entries(record)
        if not missing:
            return
        local_missing = [name for name, item in missing if is_local_model(item)]
        if local_missing:
            raise BackendError("missing local model path: " + ", ".join(local_missing))
        if allow_pull is None:
            allow_pull = self.pull_on_load
        if not allow_pull:
            raise BackendError("missing cache content; run llm-control pull first")
        for _name, item in missing:
            self.downloader.download(item)
        # Re-resolve only after the manifest is present; launch must never hand
        # a remote dependency ID to vLLM after llm-control downloaded it.
        refreshed = self.registry.get_model(record["selector"])
        record.update(refreshed)

    def _load_model(self, name: str, payload: dict[str, Any]) -> dict[str, Any]:
        record = self._record_with_overrides(name, payload)
        try:
            self._ensure_cached(record)
        except BackendError as exc:
            raise HttpError(HTTPStatus.CONFLICT, str(exc)) from exc
        if self.backend.is_ready(record):
            self.registry.set_active(name)
            return {
                "active_model": name,
                "record": dict(record, served_names=served_names(record)),
                "backend_url": self.backend.backend_url(),
                "reused": True,
            }
        previous_launch_status = self.backend.launch_status()
        previous_active, _ = self.registry.current()
        try:
            launch_id = self.backend.launch(record)
            self.backend.wait_ready(
                served_names(record),
                previous_launch_status=previous_launch_status,
                expected_load_target=record["load_target"],
                expected_launch_id=launch_id,
            )
        except BackendError as exc:
            if previous_active:
                try:
                    previous_record = self.registry.get_model(previous_active)
                    self.backend.launch(previous_record)
                except Exception:
                    pass
            else:
                self.backend.unload()
            raise HttpError(HTTPStatus.BAD_GATEWAY, str(exc)) from exc
        self.registry.set_active(name)
        return {
            "active_model": name,
            "record": dict(record, served_names=served_names(record)),
            "backend_url": self.backend.backend_url(),
        }

    def load_model(self, payload: dict[str, Any]) -> dict[str, Any]:
        name = payload.get("name")
        if not isinstance(name, str) or not name:
            raise HttpError(HTTPStatus.BAD_REQUEST, "name is required")
        with self.mutation_lock:
            return self._load_model(name, payload)

    def ensure_request_model(self, name: str) -> None:
        with self.mutation_lock:
            active_name, active_record = self.registry.current()
            if active_name == name and self._loaded_model(active_name, active_record):
                return
            self._load_model(name, {"name": name})

    @staticmethod
    def model_not_loaded(name: str) -> HttpError:
        return HttpError(
            HTTPStatus.CONFLICT,
            f"model '{name}' is not loaded; enable api_model_switching or load it explicitly",
        )

    def start_load_model(self, payload: dict[str, Any]) -> dict[str, Any]:
        name = payload.get("name")
        if not isinstance(name, str) or not name:
            raise HttpError(HTTPStatus.BAD_REQUEST, "name is required")
        record = self._record_with_overrides(name, payload)
        active_name, active_record = self.registry.current()
        backend_status = self.backend.status()
        launch_status = self.backend.launch_status()
        gpu_memory = gpu_memory_snapshot()
        if not gpu_memory and isinstance(launch_status.get("gpu_memory"), dict):
            gpu_memory = launch_status["gpu_memory"]
        pre_load = {
            "active_model": active_name,
            "active_load_target": active_record.get("load_target")
            if active_record
            else None,
            "backend_status": backend_status,
            "backend_launch_status": launch_status,
            "gpu_memory": gpu_memory,
        }

        job_id = uuid.uuid4().hex
        job = {
            "id": job_id,
            "kind": "load",
            "model": name,
            "load_target": record["load_target"],
            "served_names": served_names(record),
            "record": dict(record, served_names=served_names(record)),
            "status": "starting",
            "message": "queued",
            "pre_load": pre_load,
            "created_at": time.time(),
            "updated_at": time.time(),
        }
        with self.jobs_lock:
            self.jobs[job_id] = job
        thread = threading.Thread(
            target=self._run_load_job, args=(job_id, name, record), daemon=True
        )
        thread.start()
        return job

    def start_pull_model(self, payload: dict[str, Any]) -> dict[str, Any]:
        name = payload.get("name")
        if not isinstance(name, str) or not name:
            raise HttpError(HTTPStatus.BAD_REQUEST, "name is required")
        try:
            record = self.registry.get_model(name)
        except RegistryError as exc:
            raise HttpError(HTTPStatus.NOT_FOUND, str(exc)) from exc

        job_id = uuid.uuid4().hex
        if any(is_local_model(item) and not cache_summary(self.cache_root, item)["complete"] for _name, item in self._cache_entries(record)):
            raise HttpError(
                HTTPStatus.BAD_REQUEST, f"local model path is missing for '{name}'"
            )
        total_bytes = self._download_total_bytes(record)
        cache = cache_summary(self.cache_root, record)
        if not self._missing_cache_entries(record):
            cached_record = dict(record)
            job = {
                "id": job_id,
                "kind": "pull",
                "model": name,
                "load_target": record["load_target"],
                "status": "complete",
                "message": "already downloaded",
                "hf_token": self.huggingface_token_source,
                "created_at": time.time(),
                "updated_at": time.time(),
                "cache": dict(cache, total_bytes=total_bytes),
                "record": dict(cached_record, served_names=served_names(cached_record)),
            }
            with self.jobs_lock:
                self.jobs[job_id] = job
            return job

        job = {
            "id": job_id,
            "kind": "pull",
            "model": name,
            "load_target": record["load_target"],
            "status": "starting",
            "message": "queued",
            "hf_token": self.huggingface_token_source,
            "created_at": time.time(),
            "updated_at": time.time(),
        }
        with self.jobs_lock:
            self.jobs[job_id] = job
        thread = threading.Thread(
            target=self._run_pull_job, args=(job_id, name), daemon=True
        )
        thread.start()
        return job

    def _update_job(self, job_id: str, **updates: Any) -> None:
        with self.jobs_lock:
            job = self.jobs[job_id]
            job.update(updates)
            job["updated_at"] = time.time()

    def _backend_disappeared(self, launch_status: dict[str, Any]) -> bool:
        updated_at = launch_status.get("updated_at")
        if not isinstance(updated_at, (int, float)) or time.time() - updated_at < 10:
            return False
        memory = (
            launch_status.get("memory_profile")
            if isinstance(launch_status.get("memory_profile"), dict)
            else {}
        )
        gpu = (
            launch_status.get("gpu_memory")
            if isinstance(launch_status.get("gpu_memory"), dict)
            else {}
        )
        return (
            isinstance(memory.get("weights_gib"), (int, float))
            and float(gpu.get("used_gib") or 0) < 1.0
        )

    def _download_total_bytes(self, record: dict[str, Any]) -> int:
        total = 0
        for _name, item in self._cache_entries(record):
            if is_local_model(item):
                continue
            try:
                api = HfApi(token=self.downloader.token or None)
                info = api.model_info(repo_id_for_record(item), files_metadata=True)
                total += sum((getattr(sibling, "size", None) or 0) for sibling in info.siblings)
            except Exception:
                pass
        return total

    def _run_load_job(
        self, job_id: str, name: str, override_record: dict[str, Any] | None = None
    ) -> None:
        last_launch_status: dict[str, Any] = {}
        try:
            with self.mutation_lock:
                record = override_record or self.registry.get_model(name)
                self._ensure_cached(record)
                self._update_job(
                    job_id,
                    status="starting",
                    message="launching backend",
                    cache=cache_summary(self.cache_root, record),
                    pre_load=self.jobs[job_id].get("pre_load"),
                )
                if self.backend.is_ready(record):
                    names = self.backend.model_names()
                    self.registry.set_active(name)
                    self._update_job(
                        job_id,
                        status="complete",
                        message="already ready",
                        cache=cache_summary(self.cache_root, record),
                        active_model=name,
                        backend_models=names,
                        backend_launch_status=self.backend.launch_status(),
                        record=dict(record, served_names=served_names(record)),
                        reused=True,
                    )
                    return
                previous_launch_status = self.backend.launch_status()
                expected_launch_id = self.backend.launch(record)
                previous_identity = launch_identity(previous_launch_status)
                backend_replaced = previous_identity is None
                self._update_job(
                    job_id, status="loading", message="waiting for backend readiness"
                )
                deadline = time.time() + 3600
                expected = served_names(record)
                last_message = "waiting for backend"
                last_restart_count = 0
                while time.time() < deadline:
                    cache = cache_summary(self.cache_root, record)
                    launch_status = self.backend.launch_status()
                    if isinstance(launch_status, dict) and launch_status:
                        last_launch_status = launch_status
                    if (
                        not backend_replaced
                        and launch_identity(launch_status) != previous_identity
                    ):
                        backend_replaced = True
                    launch_matches = launch_status.get("load_target") == record[
                        "load_target"
                    ] and (
                        not expected_launch_id
                        or launch_status.get("launch_id") == expected_launch_id
                    )
                    if backend_replaced and launch_matches:
                        if launch_status.get("state") == "failed":
                            self._update_job(
                                job_id, backend_launch_status=launch_status, cache=cache
                            )
                            summary = str(
                                launch_status.get("fatal_error")
                                or launch_status.get("stage")
                                or "backend failed"
                            )
                            raise BackendError(
                                self._format_backend_failure(summary, launch_status)
                            )
                        stage = launch_status.get("stage")
                        if isinstance(stage, str) and stage:
                            last_message = stage
                        fatal_error = launch_status.get("fatal_error")
                        if isinstance(fatal_error, str) and fatal_error:
                            self._update_job(
                                job_id, backend_launch_status=launch_status, cache=cache
                            )
                            raise BackendError(
                                self._format_backend_failure(fatal_error, launch_status)
                            )
                        error_excerpt = launch_status.get(
                            "error_excerpt"
                        ) or launch_status.get("previous_error_excerpt")
                        if stage == "backend emitted an error" and error_excerpt:
                            self._update_job(
                                job_id, backend_launch_status=launch_status, cache=cache
                            )
                            raise BackendError(
                                self._format_backend_failure(stage, launch_status)
                            )
                        restart_count = int(launch_status.get("restart_count", 0) or 0)
                        if restart_count > last_restart_count and last_restart_count:
                            self._update_job(
                                job_id, backend_launch_status=launch_status, cache=cache
                            )
                            raise BackendError(
                                self._format_backend_failure(
                                    "backend restarted while loading", launch_status
                                )
                            )
                        last_restart_count = restart_count
                    elif not backend_replaced:
                        last_message = "waiting for previous backend process to stop"
                    else:
                        last_message = "waiting for requested backend process to start"
                    try:
                        if not backend_replaced or not launch_matches:
                            raise requests.ConnectionError(last_message)
                        names = self.backend.model_names()
                        if any(model_name in names for model_name in expected):
                            self.registry.set_active(name)
                            self._update_job(
                                job_id,
                                status="complete",
                                message="ready",
                                cache=cache,
                                active_model=name,
                                backend_models=names,
                                backend_launch_status=launch_status,
                                record=dict(record, served_names=served_names(record)),
                            )
                            return
                        last_message = f"backend reported unexpected models: {names}"
                    except requests.ConnectionError:
                        if last_message == "waiting for backend":
                            last_message = "backend process is starting"
                    except requests.Timeout:
                        last_message = "backend readiness check timed out"
                    except requests.RequestException as exc:
                        last_message = f"backend readiness check failed: {exc}"
                        if (
                            backend_replaced
                            and launch_matches
                            and self._backend_disappeared(launch_status)
                        ):
                            raise BackendError(
                                self._format_backend_failure(
                                    "backend process disappeared while loading",
                                    launch_status,
                                )
                            )
                    self._update_job(
                        job_id,
                        status="loading",
                        message=last_message,
                        cache=cache,
                        backend_launch_status=launch_status,
                    )
                    time.sleep(2)
                self.backend.unload()
                raise BackendError(last_message)
        except Exception as exc:  # noqa: BLE001
            updates: dict[str, Any] = {"status": "failed", "message": str(exc)}
            if last_launch_status:
                updates["backend_launch_status"] = last_launch_status
            self._update_job(job_id, **updates)

    def _format_backend_failure(
        self, summary: str, launch_status: dict[str, Any]
    ) -> str:
        lines = [summary]
        memory = (
            launch_status.get("memory_profile")
            if isinstance(launch_status.get("memory_profile"), dict)
            else {}
        )
        needed_kv = memory.get("needed_kv_cache_gib")
        allocated_kv = memory.get("allocated_kv_cache_gib") or memory.get(
            "available_kv_cache_gib"
        )
        estimated_max_len = memory.get("estimated_max_model_len")
        if isinstance(needed_kv, (int, float)) or isinstance(
            allocated_kv, (int, float)
        ):
            kv_parts = []
            if isinstance(allocated_kv, (int, float)):
                kv_parts.append(f"tried to allocate {allocated_kv:.2f} GiB")
            if isinstance(needed_kv, (int, float)):
                kv_parts.append(f"needed {needed_kv:.2f} GiB")
            if isinstance(estimated_max_len, int):
                kv_parts.append(f"estimated max model length {estimated_max_len}")
            lines.append("KV cache: " + "; ".join(kv_parts))
        last_log = launch_status.get("root_cause_log") or launch_status.get("last_log")
        if isinstance(last_log, str) and last_log:
            lines.append(f"last backend log: {last_log}")
            if (
                "KV cache is needed" in last_log
                and "available KV cache memory" in last_log
            ):
                summary = "not enough KV cache memory for configured context"
                lines[0] = summary
        error_excerpt = launch_status.get("error_excerpt") or launch_status.get(
            "previous_error_excerpt"
        )
        if isinstance(error_excerpt, str) and error_excerpt.strip():
            lines.append("backend exception:\n" + error_excerpt.strip())
        gpu = launch_status.get("gpu_memory")
        if isinstance(gpu, dict) and gpu:
            used = gpu.get("used_gib")
            total = gpu.get("total_gib")
            if used is not None and total is not None:
                lines.append(f"GPU memory: {used:.2f} GiB used / {total:.2f} GiB total")
        if any(
            term in summary.lower() for term in ("memory", "kv cache", "allocation")
        ):
            lines.append(
                "Try a lower --vram-budget, --vram-budget-gb, or a smaller context/profile."
            )
        return "\n".join(lines)

    def _run_pull_job(self, job_id: str, name: str) -> None:
        try:
            record = self.registry.get_model(name)
            total_bytes = self._download_total_bytes(record)
            result: dict[str, Any] = {}
            error: list[BaseException] = []

            def download() -> None:
                try:
                    self._ensure_cached(record, allow_pull=True)
                    result["record"] = record
                except BaseException as exc:  # noqa: BLE001
                    error.append(exc)

            worker = threading.Thread(target=download, daemon=True)
            worker.start()
            while worker.is_alive():
                self._update_job(
                    job_id,
                    status="pulling",
                    message="downloading",
                    hf_token=self.huggingface_token_source,
                    cache=dict(
                        cache_summary(self.cache_root, record), total_bytes=total_bytes
                    ),
                )
                time.sleep(2)
            worker.join()
            if error:
                raise error[0]
            downloaded_record = result["record"]
            self._update_job(
                job_id,
                status="complete",
                message="downloaded",
                hf_token=self.huggingface_token_source,
                cache=dict(
                    cache_summary(self.cache_root, downloaded_record),
                    total_bytes=total_bytes,
                ),
                record=dict(
                    downloaded_record, served_names=served_names(downloaded_record)
                ),
            )
        except Exception as exc:  # noqa: BLE001
            self._update_job(job_id, status="failed", message=str(exc))

    def job_status(self, job_id: str) -> dict[str, Any]:
        with self.jobs_lock:
            job = self.jobs.get(job_id)
            if not job:
                raise HttpError(HTTPStatus.NOT_FOUND, f"unknown job '{job_id}'")
            return dict(job)


def main() -> int:
    service = ControlService()
    host = service.env.get("LLM_CONTROL_HOST", "127.0.0.1")
    port = int(service.env.get("LLM_CONTROL_PORT", "8000"))
    if not service.public_api_key and host not in {"127.0.0.1", "::1", "localhost"}:
        print(
            json.dumps(
                {
                    "warning": "API has no public key and is bound beyond loopback",
                    "host": host,
                }
            ),
            flush=True,
        )
    server = ThreadingHTTPServer((host, port), ProxyHandler)
    server.service = service  # type: ignore[attr-defined]
    service.start()
    print(
        json.dumps({"host": host, "port": port, "backend_url": service.backend_url()})
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        service.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
