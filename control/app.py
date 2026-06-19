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

from .backend import BackendError, BackendManager, launch_identity, parse_env
from .cache import cache_summary, resolve_cache_path, snapshot_cache_path
from .downloader import DownloadError, Downloader
from .proxy import ProxyHandler
from .registry import Registry, RegistryError
from .schemas import normalize_model_payload, served_names


class HttpError(RuntimeError):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


def resolve_huggingface_token(env: dict[str, str]) -> str:
    if env.get("HUGGING_FACE_HUB_TOKEN"):
        return env["HUGGING_FACE_HUB_TOKEN"]
    if os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        return os.environ["HUGGING_FACE_HUB_TOKEN"]
    return os.environ.get("HF_TOKEN", "")


def apply_load_overrides(record: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("max_model_len") is not None:
        record["max_model_len"] = payload["max_model_len"]
    if payload.get("enforce_eager") is not None:
        record["enforce_eager"] = payload["enforce_eager"]
    if payload.get("gpu_memory_utilization") is not None:
        record["gpu_memory_utilization"] = payload["gpu_memory_utilization"]
        record["gpu_memory_budget_gb"] = None
        record["kv_cache_memory_gb"] = None
    if payload.get("gpu_memory_budget_gb") is not None:
        record["gpu_memory_budget_gb"] = payload["gpu_memory_budget_gb"]
        record["gpu_memory_utilization"] = None
        record["kv_cache_memory_gb"] = None
    if payload.get("kv_cache_memory_gb") is not None:
        record["kv_cache_memory_gb"] = payload["kv_cache_memory_gb"]
        record["gpu_memory_utilization"] = None
        record["gpu_memory_budget_gb"] = None
    if payload.get("attention_backend") is not None:
        record["attention_backend"] = payload["attention_backend"]
    if payload.get("moe_backend") is not None:
        record["moe_backend"] = payload["moe_backend"]
    if payload.get("kv_cache_dtype") is not None:
        record["kv_cache_dtype"] = payload["kv_cache_dtype"]
    if payload.get("kv_cache_layout") is not None:
        record["kv_cache_layout"] = payload["kv_cache_layout"]
    if payload.get("speculative_config") is not None:
        record["speculative_config"] = payload["speculative_config"]
    if payload.get("num_speculative_tokens") is not None:
        try:
            num_speculative_tokens = int(payload["num_speculative_tokens"])
        except (TypeError, ValueError) as exc:
            raise ValueError("num_speculative_tokens must be an integer") from exc
        if num_speculative_tokens < 0:
            raise ValueError("num_speculative_tokens must be at least 0")
        if num_speculative_tokens == 0:
            record["speculative_config"] = None
            return record
        speculative_config = record.get("speculative_config") or {}
        if isinstance(speculative_config, str):
            try:
                speculative_config = json.loads(speculative_config)
            except json.JSONDecodeError as exc:
                raise ValueError("existing speculative_config is not valid JSON") from exc
        if not isinstance(speculative_config, dict):
            raise ValueError("num_speculative_tokens override requires an object speculative_config")
        speculative_config = dict(speculative_config)
        speculative_config.setdefault("method", "mtp")
        speculative_config["num_speculative_tokens"] = num_speculative_tokens
        record["speculative_config"] = speculative_config
    if payload.get("mtp_moe_backend") is not None:
        speculative_config = record.get("speculative_config") or {}
        if isinstance(speculative_config, str):
            try:
                speculative_config = json.loads(speculative_config)
            except json.JSONDecodeError as exc:
                raise ValueError("existing speculative_config is not valid JSON") from exc
        if not isinstance(speculative_config, dict):
            raise ValueError("MTP MoE backend override requires an object speculative_config")
        speculative_config = dict(speculative_config)
        speculative_config.setdefault("method", "mtp")
        speculative_config["moe_backend"] = payload["mtp_moe_backend"]
        record["speculative_config"] = speculative_config
    if payload.get("vllm_args") is not None:
        record["vllm_args"] = payload["vllm_args"]
    return record


class ControlService:
    def __init__(self) -> None:
        root = Path(os.environ.get("CONTROL_ROOT", Path(__file__).resolve().parent.parent))
        env_path = root / ".env"
        runtime_env_path = root / ".env.vllm-runtime"
        registry_path = root / "models.yaml"
        state_path = root / "run" / "control-state.json"
        self.root = root
        self.env_path = env_path
        self.runtime_env_path = runtime_env_path
        self.registry_path = registry_path

        env = parse_env(env_path)
        self.env = env
        self.cache_root = (root / env.get("HF_CACHE_DIR", "./hf-cache")).resolve()
        self.registry = Registry(registry_path, self.cache_root, state_path)
        self.backend = BackendManager(
            root,
            env_path,
            runtime_env_path,
            os.environ.get("BACKEND_BASE_URL", f"http://127.0.0.1:{env.get('VLLM_BACKEND_PORT', '8001')}"),
        )
        self.downloader = Downloader(root, self.cache_root, resolve_huggingface_token(env))
        self.mutation_lock = threading.Lock()
        self.jobs_lock = threading.Lock()
        self.jobs: dict[str, dict[str, Any]] = {}
        self.startup_removed: list[str] = []

    def backend_url(self) -> str:
        return self.backend.backend_url()

    def list_models(self) -> dict[str, Any]:
        payload = self.registry.response_payload()
        if self.startup_removed:
            payload["startup_removed"] = self.startup_removed
        return payload

    def current_model(self) -> dict[str, Any]:
        active_name, active_record = self.registry.current()
        return {
            "active_model": active_name,
            "record": dict(active_record, served_names=served_names(active_record)) if active_record else None,
            "backend_status": self.backend.status(),
            "backend_launch_status": self.backend.launch_status(),
            "backend_url": self.backend.backend_url(),
        }

    def unload_model(self) -> dict[str, Any]:
        with self.mutation_lock:
            previous_launch_status = self.backend.launch_status()
            self.backend.write_unload_runtime()
            self.backend.restart()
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
        memory = status.get("memory_profile") if isinstance(status.get("memory_profile"), dict) else {}
        gpu = status.get("gpu_memory") if isinstance(status.get("gpu_memory"), dict) else {}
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
        complete = all(isinstance(value, (int, float)) for value in (non_torch, torch_peak, cuda_graph))

        return {
            "active_model": active_name,
            "record": dict(active_record, served_names=served_names(active_record)) if active_record else None,
            "overhead_definition": "non-weight non-KV GPU memory: non-torch/runtime + peak activation + CUDA graph",
            "overhead_gib": non_weight_non_kv,
            "overhead_fraction": fraction,
            "components_gib": {
                "non_torch_runtime": non_torch,
                "peak_activation": torch_peak,
                "cuda_graph": cuda_graph,
            },
            "known_overhead_components": [key for key in ("non_torch_gib", "torch_peak_gib", "cuda_graph_gib") if key in memory],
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

    def add_model(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self.mutation_lock:
            try:
                normalized = normalize_model_payload(payload)
                self.registry.validate_unique(self.registry.load(), normalized)
                self.downloader.download(normalized)
                record = self.registry.add_model(normalized)
            except ValueError as exc:
                raise HttpError(HTTPStatus.BAD_REQUEST, str(exc)) from exc
            except RegistryError as exc:
                raise HttpError(HTTPStatus.CONFLICT, str(exc)) from exc
            except DownloadError as exc:
                raise HttpError(HTTPStatus.BAD_GATEWAY, str(exc)) from exc
        response = dict(record)
        response["served_names"] = served_names(record)
        return response

    def _record_with_overrides(self, name: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            record = dict(self.registry.get_model(name))
        except RegistryError as exc:
            raise HttpError(HTTPStatus.NOT_FOUND, str(exc)) from exc
        try:
            record = apply_load_overrides(record, payload)
            return normalize_model_payload(dict(record, name=name))
        except ValueError as exc:
            raise HttpError(HTTPStatus.BAD_REQUEST, str(exc)) from exc

    def load_model(self, payload: dict[str, Any]) -> dict[str, Any]:
        name = payload.get("name")
        if not isinstance(name, str) or not name:
            raise HttpError(HTTPStatus.BAD_REQUEST, "name is required")
        with self.mutation_lock:
            record = self._record_with_overrides(name, payload)
            missing = [rel for rel in record.get("cache_paths", []) if not resolve_cache_path(self.cache_root, rel).exists()]
            if missing:
                raise HttpError(HTTPStatus.CONFLICT, f"model '{name}' is missing cache content")
            previous_launch_status = self.backend.launch_status()
            try:
                previous_runtime = self.backend.write_runtime(record)
            except ValueError as exc:
                raise HttpError(HTTPStatus.BAD_REQUEST, str(exc)) from exc
            runtime_changed = previous_runtime != parse_env(self.runtime_env_path)
            previous_active, _ = self.registry.current()
            try:
                self.backend.restart()
                self.backend.wait_ready(
                    served_names(record),
                    previous_launch_status=previous_launch_status if runtime_changed else None,
                    expected_load_target=record["load_target"],
                )
            except BackendError as exc:
                self.backend.restore_runtime(previous_runtime)
                if previous_active:
                    try:
                        previous_record = self.registry.get_model(previous_active)
                        self.backend.write_runtime(previous_record)
                        self.backend.restart()
                    except Exception:
                        pass
                logs = self.backend.logs()
                detail = str(exc)
                if logs:
                    detail = f"{detail}\n\nLast backend logs:\n{logs}"
                raise HttpError(HTTPStatus.BAD_GATEWAY, detail) from exc
            self.registry.set_active(name)
        return {
            "active_model": name,
            "record": dict(record, served_names=served_names(record)),
            "backend_url": self.backend.backend_url(),
        }

    def start_load_model(self, payload: dict[str, Any]) -> dict[str, Any]:
        name = payload.get("name")
        if not isinstance(name, str) or not name:
            raise HttpError(HTTPStatus.BAD_REQUEST, "name is required")
        record = self._record_with_overrides(name, payload)
        active_name, active_record = self.registry.current()
        backend_status = self.backend.status()
        launch_status = self.backend.launch_status()
        gpu_memory = self.backend.gpu_memory_snapshot()
        if not gpu_memory and isinstance(launch_status.get("gpu_memory"), dict):
            gpu_memory = launch_status["gpu_memory"]
        pre_load = {
            "active_model": active_name,
            "active_load_target": active_record.get("load_target") if active_record else None,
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
        thread = threading.Thread(target=self._run_load_job, args=(job_id, name, record), daemon=True)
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
        total_bytes = self._download_total_bytes(record)
        cache = cache_summary(self.cache_root, record)
        cached_enough = cache["exists"] and cache["incomplete_files"] == 0
        if cached_enough and (not total_bytes or cache["bytes"] >= int(total_bytes * 0.99)):
            cached_record = dict(record)
            job = {
                "id": job_id,
                "kind": "pull",
                "model": name,
                "load_target": record["load_target"],
                "status": "complete",
                "message": "already downloaded",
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
            "created_at": time.time(),
            "updated_at": time.time(),
        }
        with self.jobs_lock:
            self.jobs[job_id] = job
        thread = threading.Thread(target=self._run_pull_job, args=(job_id, name), daemon=True)
        thread.start()
        return job

    def _update_job(self, job_id: str, **updates: Any) -> None:
        with self.jobs_lock:
            job = self.jobs[job_id]
            job.update(updates)
            job["updated_at"] = time.time()

    def _snapshot_cache_path(self, record: dict[str, Any]) -> str | None:
        return snapshot_cache_path(self.cache_root, record)

    def _backend_disappeared(self, launch_status: dict[str, Any]) -> bool:
        updated_at = launch_status.get("updated_at")
        if not isinstance(updated_at, (int, float)) or time.time() - updated_at < 10:
            return False
        memory = launch_status.get("memory_profile") if isinstance(launch_status.get("memory_profile"), dict) else {}
        gpu = launch_status.get("gpu_memory") if isinstance(launch_status.get("gpu_memory"), dict) else {}
        return isinstance(memory.get("weights_gib"), (int, float)) and float(gpu.get("used_gib") or 0) < 1.0

    def _download_total_bytes(self, record: dict[str, Any]) -> int:
        try:
            api = HfApi(token=self.downloader.token or None)
            info = api.model_info(record["load_target"], files_metadata=True)
            return sum((getattr(sibling, "size", None) or 0) for sibling in info.siblings)
        except Exception:
            return 0

    def _run_load_job(self, job_id: str, name: str, override_record: dict[str, Any] | None = None) -> None:
        last_launch_status: dict[str, Any] = {}
        try:
            with self.mutation_lock:
                record = override_record or self.registry.get_model(name)
                missing = [rel for rel in record.get("cache_paths", []) if not resolve_cache_path(self.cache_root, rel).exists()]
                if missing:
                    raise BackendError(f"model '{name}' is missing cache content")
                self._update_job(
                    job_id,
                    status="starting",
                    message="writing runtime config",
                    cache=cache_summary(self.cache_root, record),
                    pre_load=self.jobs[job_id].get("pre_load"),
                )
                try:
                    previous_launch_status = self.backend.launch_status()
                    previous_runtime = self.backend.write_runtime(record)
                except ValueError as exc:
                    raise BackendError(str(exc)) from exc
                runtime_changed = previous_runtime != parse_env(self.runtime_env_path)
                previous_identity = launch_identity(previous_launch_status)
                backend_replaced = not runtime_changed or previous_identity is None
                self._update_job(job_id, status="loading", message="waiting for backend readiness")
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
                    launch_matches = launch_status.get("load_target") == record["load_target"]
                    if backend_replaced and launch_matches:
                        if launch_status.get("state") == "failed":
                            self._update_job(job_id, backend_launch_status=launch_status, cache=cache)
                            summary = str(launch_status.get("fatal_error") or launch_status.get("stage") or "backend failed")
                            raise BackendError(self._format_backend_failure(summary, launch_status))
                        stage = launch_status.get("stage")
                        if isinstance(stage, str) and stage:
                            last_message = stage
                        fatal_error = launch_status.get("fatal_error")
                        if isinstance(fatal_error, str) and fatal_error:
                            self._update_job(job_id, backend_launch_status=launch_status, cache=cache)
                            raise BackendError(self._format_backend_failure(fatal_error, launch_status))
                        error_excerpt = launch_status.get("error_excerpt") or launch_status.get(
                            "previous_error_excerpt"
                        )
                        updated_at = launch_status.get("updated_at")
                        error_is_stale = isinstance(updated_at, (int, float)) and time.time() - updated_at > 10
                        if stage == "backend emitted an error" and (error_excerpt or error_is_stale):
                            self._update_job(job_id, backend_launch_status=launch_status, cache=cache)
                            raise BackendError(self._format_backend_failure(stage, launch_status))
                        restart_count = int(launch_status.get("restart_count", 0) or 0)
                        if restart_count > last_restart_count and last_restart_count:
                            self._update_job(job_id, backend_launch_status=launch_status, cache=cache)
                            raise BackendError(self._format_backend_failure("backend restarted while loading", launch_status))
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
                        if backend_replaced and launch_matches and self._backend_disappeared(launch_status):
                            raise BackendError(self._format_backend_failure("backend process disappeared while loading", launch_status))
                    self._update_job(
                        job_id,
                        status="loading",
                        message=last_message,
                        cache=cache,
                        backend_launch_status=launch_status,
                    )
                    time.sleep(2)
                raise BackendError(last_message)
        except Exception as exc:  # noqa: BLE001
            updates: dict[str, Any] = {"status": "failed", "message": str(exc)}
            if last_launch_status:
                updates["backend_launch_status"] = last_launch_status
            self._update_job(job_id, **updates)

    def _format_backend_failure(self, summary: str, launch_status: dict[str, Any]) -> str:
        lines = [summary]
        memory = launch_status.get("memory_profile") if isinstance(launch_status.get("memory_profile"), dict) else {}
        needed_kv = memory.get("needed_kv_cache_gib")
        allocated_kv = memory.get("allocated_kv_cache_gib") or memory.get("available_kv_cache_gib")
        estimated_max_len = memory.get("estimated_max_model_len")
        if isinstance(needed_kv, (int, float)) or isinstance(allocated_kv, (int, float)):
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
            if "KV cache is needed" in last_log and "available KV cache memory" in last_log:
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
        lines.append("Try a lower --vram-budget, --vram-budget-gb, or a smaller context/profile.")
        return "\n".join(lines)

    def _run_pull_job(self, job_id: str, name: str) -> None:
        try:
            record = self.registry.get_model(name)
            total_bytes = self._download_total_bytes(record)
            result: dict[str, Any] = {}
            error: list[BaseException] = []

            def download() -> None:
                try:
                    result["record"] = self.downloader.download(record)
                except BaseException as exc:  # noqa: BLE001
                    error.append(exc)

            worker = threading.Thread(target=download, daemon=True)
            worker.start()
            while worker.is_alive():
                self._update_job(
                    job_id,
                    status="pulling",
                    message="downloading",
                    cache=dict(cache_summary(self.cache_root, record), total_bytes=total_bytes),
                )
                time.sleep(2)
            worker.join()
            if error:
                raise error[0]
            self._update_job(
                job_id,
                status="complete",
                message="downloaded",
                cache=dict(cache_summary(self.cache_root, record), total_bytes=total_bytes),
                record=dict(record, served_names=served_names(record)),
            )
        except Exception as exc:  # noqa: BLE001
            self._update_job(job_id, status="failed", message=str(exc))

    def job_status(self, job_id: str) -> dict[str, Any]:
        with self.jobs_lock:
            job = self.jobs.get(job_id)
            if not job:
                raise HttpError(HTTPStatus.NOT_FOUND, f"unknown job '{job_id}'")
            return dict(job)

    def remove_model(self, name: str) -> dict[str, Any]:
        with self.mutation_lock:
            try:
                record = self.registry.get_model(name)
                if self.registry.load().get("active_model") == name:
                    raise RegistryError("cannot remove the active model")
                removed_cache = self.downloader.purge(record)
                self.registry.remove_model(name)
            except RegistryError as exc:
                raise HttpError(HTTPStatus.BAD_REQUEST, str(exc)) from exc
        return {"removed": name, "purged_cache_paths": removed_cache}


def main() -> int:
    service = ControlService()
    host = os.environ.get("CONTROL_BIND_HOST", service.env.get("CONTROL_HOST", "127.0.0.1"))
    port = int(os.environ.get("CONTROL_PORT", service.env.get("CONTROL_PORT", "8000")))
    server = ThreadingHTTPServer((host, port), ProxyHandler)
    server.service = service  # type: ignore[attr-defined]
    print(json.dumps({"host": host, "port": port, "backend_url": service.backend_url()}))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
