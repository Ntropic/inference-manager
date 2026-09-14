from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import uuid
from copy import deepcopy
from dataclasses import asdict
from http import HTTPStatus
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

from .backend import BackendBusyError, BackendError, BackendManager
from .backends import load_backends
from .cache import (
    cache_summary,
    is_local_model,
    model_cache_summary,
    repo_dir_for_record,
    repo_id_for_record,
)
from .config import (
    config_environment,
    config_path,
    find_config_dir,
    gateway_ports,
    huggingface_cache_dir,
    resolve_huggingface_token,
    resolve_path,
)
from .downloader import Downloader
from .contracts import mutable_copy
from .proxy import serve
from .registry import Registry, RegistryError
from .schemas import (
    expand_dotted_args,
    merge_args,
    normalize_args,
    normalize_model_payload,
    served_names,
)
from .start_vllm import gpu_memory_snapshot


class HttpError(RuntimeError):
    # audit: purpose=errors.handle; effects=state; role=internal
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


# audit: purpose=auth.check; effects=pure; role=shared-helper
def huggingface_token_source(env: dict[str, str]) -> str:
    if "HUGGING_FACE_HUB_TOKEN" in env:
        return "HUGGING_FACE_HUB_TOKEN" if env["HUGGING_FACE_HUB_TOKEN"] else "none"
    if "HF_TOKEN" in env:
        return "HF_TOKEN" if env["HF_TOKEN"] else "none"
    return "none"


# audit: purpose=config.resolve; effects=filesystem,state,unknown; role=shared-helper
def apply_load_overrides(
    record: dict[str, Any],
    payload: dict[str, Any],
    backends: dict[str, Any] | None = None,
) -> dict[str, Any]:
    definitions = backends or load_backends()
    if payload.get("extra_args") is not None:
        extra_args = normalize_args(
            expand_dotted_args(payload["extra_args"]),
            record["backend"],
            "extra_args",
            definitions,
        )
        record["args"] = merge_args(record.get("args") or {}, extra_args)
    if hook := getattr(definitions[record["backend"]], "apply_load_overrides", None):
        record = hook(record, payload)
    return record


_MANAGED_RECORD_FIELDS = frozenset(
    {
        "backend",
        "dependencies",
        "dependency_args",
        "load_target",
        "name",
        "quant_variant",
        "resolved_dependencies",
        "selector",
        "source_model",
        "variant",
    }
)


# audit: purpose=config.resolve; effects=pure; role=internal
def _record_overrides(
    base: dict[str, Any], effective: dict[str, Any]
) -> dict[str, Any]:
    changed: dict[str, Any] = {}
    for key, value in effective.items():
        if key in _MANAGED_RECORD_FIELDS:
            continue
        if key == "args":
            base_args = _canonical_args(base)
            effective_args = _canonical_args(effective)
            delta = {
                name: item
                for name, item in effective_args.items()
                if name not in base_args or item != base_args[name]
            }
            if delta:
                changed[key] = delta
        elif key == "launch_env":
            previous = base.get(key) or {}
            delta = {
                name: item
                for name, item in value.items()
                if name not in previous or item != previous[name]
            }
            if delta:
                changed[key] = delta
        elif key not in base or value != base[key]:
            changed[key] = value
    return changed


# audit: purpose=data.transform; effects=pure; role=internal
def _replace_strings(value: Any, replacements: dict[str, str]) -> Any:
    if isinstance(value, dict):
        return {
            key: _replace_strings(item, replacements) for key, item in value.items()
        }
    if isinstance(value, list):
        return [_replace_strings(item, replacements) for item in value]
    return replacements.get(value, value) if isinstance(value, str) else value


# audit: purpose=config.resolve; effects=pure; role=internal
def _canonical_args(record: dict[str, Any]) -> dict[str, Any]:
    replacements = {
        str(target): f"${{dependency:{name}}}"
        for name, target in (record.get("resolved_dependencies") or {}).items()
    }
    return _replace_strings(record.get("args") or {}, replacements)


# audit: purpose=config.resolve; effects=state; role=internal
def _refresh_record(
    record: dict[str, Any], refreshed: dict[str, Any], overrides: dict[str, Any]
) -> None:
    effective = {**refreshed, **overrides}
    effective["args"] = {
        **(refreshed.get("args") or {}),
        **(overrides.get("args") or {}),
    }
    effective["launch_env"] = {
        **(refreshed.get("launch_env") or {}),
        **(overrides.get("launch_env") or {}),
    }
    effective["args"] = _replace_strings(
        effective["args"],
        {
            f"${{dependency:{name}}}": str(target)
            for name, target in (refreshed.get("resolved_dependencies") or {}).items()
        },
    )
    record.clear()
    record.update(effective)


# audit: purpose=identity.hash; effects=pure; role=internal
def _load_job_identity(record: dict[str, Any]) -> str:
    dependencies = record.get("dependencies") or {}
    identity = {
        **record,
        "load_target": record.get("source_model") or record["load_target"],
        "args": _canonical_args(record),
        "resolved_dependencies": {
            name: dependency.get("source_model")
            for name, dependency in dependencies.items()
        },
    }
    identity.pop("dependency_args", None)
    return json.dumps(identity, sort_keys=True, default=str)


class ControlService:
    # audit: purpose=lifecycle.manage,config.read; effects=filesystem,state,unknown; role=internal
    def __init__(self) -> None:
        self.backends = load_backends()
        config_dir = find_config_dir()
        env = config_environment(config_dir)
        gateway_ports(env, self.backends)
        root = resolve_path(
            config_dir,
            env.get("INFERENCE_MANAGER_ROOT", str(Path(__file__).resolve().parent.parent)),
        )
        registry_path = config_path(config_dir)
        state_path = resolve_path(
            config_dir,
            env.get("INFERENCE_MANAGER_STATE_FILE", "state/control-state.json"),
        )
        self.env = env
        self.cache_root = huggingface_cache_dir(config_dir, env)
        self.registry = Registry(
            registry_path, self.cache_root, state_path, self.backends
        )
        runtime_env = os.environ.copy()
        runtime_env.update(
            {
                key: value
                for key, value in env.items()
                if key != "INFERENCE_MANAGER_CONFIG_DIR"
            }
        )
        runtime_env["INFERENCE_MANAGER_CONFIG_DIR"] = str(config_dir.resolve())
        runtime_env["INFERENCE_MANAGER_STATUS_FILE"] = str(
            resolve_path(
                config_dir,
                env.get("INFERENCE_MANAGER_STATUS_FILE", "state/backend-status.json"),
            )
        )
        runtime_env["INFERENCE_MANAGER_LOG_DIR"] = str(
            resolve_path(
                config_dir,
                env.get("INFERENCE_MANAGER_LOG_DIR", "state/logs"),
            )
        )
        self.backend_api_key = env.get("INFERENCE_MANAGER_BACKEND_API_KEY", "")
        self.public_api_key = env.get("INFERENCE_MANAGER_PUBLIC_API_KEY", "")
        settings = self.registry.load()
        self.autoload = settings.get("autoload", True)
        self.api_model_switching = bool(settings.get("api_model_switching", False))
        self.pull_on_load = bool(settings.get("pull_on_load", True))
        if not self.backend_api_key:
            raise RuntimeError(
                "INFERENCE_MANAGER_BACKEND_API_KEY is required; run inference-manager install"
            )
        backend_port = env.get("INFERENCE_MANAGER_BACKEND_PORT", "8001")
        self.backend = BackendManager(
            root,
            f"http://127.0.0.1:{backend_port}",
            self.backend_api_key,
            runtime_env,
            parked_model_limit=settings.get("parked_model_limit", 0),
            backends=self.backends,
        )
        self.internal_backend_paths = frozenset(
            path
            for plugin in self.backends.values()
            for path in getattr(plugin, "INTERNAL_ROUTES", ())
        )
        self.downloader = Downloader(self.cache_root, resolve_huggingface_token(env))
        self.huggingface_token_source = huggingface_token_source(env)
        self.jobs_lock = threading.Lock()
        self.jobs: dict[str, dict[str, Any]] = {}
        self.inflight_jobs: dict[tuple[str, str, str], str] = {}
        self.download_locks: dict[str, threading.Lock] = {}
        from .admission import RequestAdmission

        self.admission = RequestAdmission(self)

    # audit: purpose=lifecycle.manage; effects=filesystem,network,process,state,terminal,unknown; role=shared-helper
    def start(self) -> None:
        if not getattr(self, "autoload", True):
            self.backend.unload()
            return
        name, record = self.registry.current()
        if record is None:
            name, _record = self.registry.default()
        if name is None:
            self.backend.unload()
            return
        job = self.start_load_model({"name": name})
        print(
            json.dumps(
                {"event": "default_model_load", "model": name, "job_id": job["id"]}
            ),
            flush=True,
        )

    # audit: purpose=lifecycle.manage; effects=filesystem,network,process,state,terminal,unknown; role=shared-helper
    def close(self) -> None:
        self.admission.close_sync()
        self.backend.close()

    # audit: purpose=lifecycle.ready,model.resolve; effects=filesystem,network,process,state,terminal,unknown; role=internal
    def _loaded_model(
        self, selected_name: str | None, record: dict | None
    ) -> str | None:
        if not selected_name or not record:
            return None
        record = self._effective_active_record(selected_name, record)
        configuration = self.registry.resolve_configuration(record)
        return selected_name if self.backend.is_ready(configuration) else None

    # audit: purpose=config.resolve; effects=pure; role=internal
    def _effective_active_record(
        self, selected_name: str, configured_record: dict[str, Any]
    ) -> dict[str, Any]:
        hook = getattr(getattr(self, "backend", None), "active_record", None)
        active = hook() if hook else None
        return (
            {**configured_record, **active}
            if active
            and (active.get("selector") or active.get("name")) == selected_name
            else configured_record
        )

    # audit: purpose=model.resolve; effects=filesystem,state,unknown; role=shared-helper
    def request_record(self, name: str) -> dict[str, Any]:
        configured = self.registry.get_model(name)
        active_name, _record = self.registry.current()
        return (
            self._effective_active_record(name, configured)
            if active_name == name
            else configured
        )

    # audit: purpose=catalog.manage,state.observe; effects=filesystem,network,process,state,terminal,unknown; role=shared-helper
    def list_models(self) -> dict[str, Any]:
        payload = self.registry.response_payload()
        selected_name = payload.get("active_model")
        _active, selected_record = self.registry.current()
        if selected_name and selected_record:
            selected_record = self._effective_active_record(
                selected_name, selected_record
            )
        loaded_name = self._loaded_model(selected_name, selected_record)
        payload.update(
            selected_model=selected_name,
            loaded_model=loaded_name,
            active_model=loaded_name,
            backend_pool=self.backend.pool_status(),
        )
        return payload

    # audit: purpose=request.prepare; effects=unknown; role=adapter
    def prepare_request(
        self, payload: dict[str, Any], record: dict[str, Any]
    ) -> dict[str, Any]:
        hook = getattr(self.backends[record["backend"]], "prepare_request", None)
        return hook(payload, record) if hook else payload

    # audit: purpose=state.observe; effects=filesystem,network,process,state,terminal,unknown; role=shared-helper
    def current_model(self) -> dict[str, Any]:
        selected_name, selected_record = self.registry.current()
        if selected_name and selected_record:
            selected_record = self._effective_active_record(
                selected_name, selected_record
            )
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
            "backend_pool": self.backend.pool_status(),
        }

    # audit: purpose=state.observe; effects=filesystem,state,unknown; role=shared-helper
    def control_status(self) -> dict[str, Any]:
        with self.backend._child_lock:
            pool = self.backend.pool_status()
            for resident in pool["residents"]:
                entry = self.backend.residents[resident["instance_id"]]
                resident.update(
                    identity=entry.identity.key(),
                    current=asdict(entry.current),
                    offload_modes=list(entry.configuration.get("offload_modes", ())),
                    calibration=self.backend.calibration.status(entry.instance_id),
                )
        admission = getattr(self, "admission", None)
        return {
            "selected_model": self.registry.current()[0],
            **pool,
            **(admission.status() if admission else {}),
        }

    # audit: purpose=memory.budget,memory.profile; effects=filesystem,process,state,unknown; role=shared-helper
    def memory_report(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("payload must be a JSON object")
        names = payload.get("names", [])
        if not isinstance(names, list) or any(
            not isinstance(name, str) or not name for name in names
        ):
            raise ValueError("names must be a list of model selectors")
        if "reserve_gib" in payload:
            raise ValueError("configure memory.sharing_margin_gib in the catalog")
        names = list(dict.fromkeys(names or self.registry.load()["models"]))
        configurations = []
        identities = set()
        for name in names:
            configuration = self.registry.resolve_configuration(self.request_record(name))
            identity = self.backend.configuration_identity(configuration)
            if identity.key() in identities:
                continue
            identities.add(identity.key())
            configurations.append((configuration, identity))
        devices = gpu_memory_snapshot().get("devices", [])
        with self.backend._child_lock:
            residents = tuple(self.backend.residents.values())
            reports = []
            for configuration, identity in configurations:
                reports.append({
                    "name": configuration["name"],
                    "backend": configuration["backend"],
                    "identity": identity.key(),
                    "gpu_ids": list(configuration.get("gpu_ids", ())),
                    "estimates_gib": self.backend.memory.estimates(configuration, identity),
                    "sharing_budget_gib": self.backend.memory.sharing_budget(configuration, identity),
                    "sharing_margin_gib": configuration["memory"]["sharing_margin_gib"],
                    "profile": self.backend.memory.get(identity),
                    "residents": [
                        {
                            "instance_id": entry.instance_id,
                            "state": entry.state,
                            "offload_mode": entry.offload_mode,
                            "calibration": self.backend.calibration.status(entry.instance_id),
                        }
                        for entry in residents if entry.identity == identity
                    ],
                })
            resident_gpus = [tuple(entry.configuration.get("gpu_ids", ())) for entry in residents]
        # This compares active budgets with current free memory. Admission and
        # projected transitions belong to the scheduler, not this observation.
        reason = None
        required = {}
        for report in reports:
            if report["residents"]:
                reason = "a requested configuration is already resident"
            if not report["gpu_ids"]:
                reason = "a requested configuration has no stable GPU assignment"
            for gpu in report["gpu_ids"]:
                budget = report["sharing_budget_gib"].get(gpu)
                shared = (
                    sum(gpu in item["gpu_ids"] for item in reports)
                    + sum(gpu in assignment for assignment in resident_gpus)
                ) > 1
                if budget is None:
                    reason = "a requested configuration has an unknown sharing budget"
                elif required.get(gpu, 0.0) is not None:
                    required[gpu] = required.get(gpu, 0.0) + budget + (
                        report["sharing_margin_gib"] if shared else 0.0
                    )
                if budget is None:
                    required[gpu] = None
        if residents and any(not assignment for assignment in resident_gpus):
            reason = "a resident has no stable GPU assignment"
        elif any(set(assignment).intersection(required) for assignment in resident_gpus):
            reason = "a resident shares a requested GPU; projected memory use is unknown"
        available = {gpu["uuid"]: gpu.get("free_gib") for gpu in devices}
        if any(available.get(gpu) is None for gpu in required):
            reason = "GPU capacity telemetry is unavailable"
        fits = None if reason or not reports else all(
            amount <= available[gpu] for gpu, amount in required.items()
        )
        return {
            "devices": devices,
            "configurations": reports,
            "comparison_state": "active",
            "required_gib": required,
            "fits": fits,
            "reason": reason,
        }

    # audit: purpose=memory.profile; effects=filesystem,process,state,unknown; role=shared-helper
    def memory_recalibrate(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("payload must be a JSON object")
        name = payload.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("name must be a model selector")
        configuration = self.registry.resolve_configuration(self.request_record(name))
        identity = self.backend.configuration_identity(configuration)
        try:
            calibration = self.admission.run_sync(self.admission.reset_memory(identity))
        except BackendBusyError as exc:
            raise HttpError(409, str(exc)) from exc
        return {"name": name, "identity": identity.key(), "calibration": calibration}

    # audit: purpose=state.observe; effects=filesystem,network,process,state,terminal,unknown; role=shared-helper
    def request_models(self) -> dict[str, Any]:
        active, record = self.registry.current()
        if active and record:
            record = self._effective_active_record(active, record)
        loaded = self._loaded_model(active, record)
        if record and not getattr(
            getattr(self, "backends", {}).get(record.get("backend")),
            "OPENAI_API",
            True,
        ):
            loaded = None
        names = (
            self.registry.request_model_names()
            if self.api_model_switching
            else (
                [
                    loaded,
                    *[
                        f"{loaded}:{name}"
                        for name in sorted((record or {}).get("request_profiles") or {})
                    ],
                ]
                if loaded and record
                else []
            )
        )
        return {
            "object": "list",
            "data": [
                {
                    "id": name,
                    "object": "model",
                    "created": 0,
                    "owned_by": "inference-manager",
                }
                for name in names
            ],
        }

    # audit: purpose=model.resolve,config.validate; effects=pure; role=internal
    def _control_instance(self, payload: dict[str, Any]):
        if not isinstance(payload, dict):
            raise ValueError("payload must be a JSON object")
        name, instance_id = payload.get("name"), payload.get("instance_id")
        if any(key in payload and (not isinstance(payload[key], str) or not payload[key])
               for key in ("name", "instance_id")):
            raise ValueError("name and instance_id must be non-empty strings")
        if name and instance_id:
            raise ValueError("provide name or instance_id, not both")
        with self.backend._child_lock:
            if name:
                matches = [entry for entry in self.backend.residents.values()
                           if entry.configuration["name"] == name]
                if len(matches) > 1:
                    raise HttpError(409, "multiple residents match; provide instance_id")
                instance_id = matches[0].instance_id if matches else None
            elif not instance_id:
                instance_id = self.backend.selected_instance_id
            entry = self.backend.residents.get(instance_id)
            if entry is None and (name or payload.get("instance_id")):
                raise HttpError(404, "requested configuration is not resident")
            return entry

    # audit: purpose=lifecycle.offload,process.stop; effects=filesystem,network,process,state,gpu,terminal,unknown; role=adapter
    def _resident_control(self, instance_id: str, action: str, mode=None) -> None:
        try:
            self.admission.run_sync(self.admission.control(instance_id, action, mode))
        except BackendBusyError as exc:
            raise HttpError(409, str(exc)) from exc

    # audit: purpose=process.stop,lifecycle.manage; effects=filesystem,network,process,state,terminal,unknown; role=shared-helper
    def unload_model(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        entry = self._control_instance({} if payload is None else payload)
        previous_launch_status = dict(entry.status) if entry else {}
        if entry:
            self._resident_control(entry.instance_id, "stop")
        with self.backend._child_lock:
            if self.backend.selected_instance_id is None:
                self.registry.set_active(None)
        return {
            "active_model": self.registry.current()[0],
            "instance_id": entry.instance_id if entry else None,
            "backend_status": self.backend.status(),
            "backend_launch_status": previous_launch_status,
            "backend_url": self.backend.backend_url(),
        }

    # audit: purpose=lifecycle.offload; effects=filesystem,network,process,state,gpu,terminal,unknown; role=shared-helper
    def offload_model(self, payload: dict[str, Any]) -> dict[str, Any]:
        entry = self._control_instance(payload)
        if entry is None:
            raise HttpError(404, "no selected resident")
        mode = payload.get("mode")
        if "mode" in payload and (not isinstance(mode, str) or not mode):
            raise ValueError("mode must be a non-empty string")
        if mode is None:
            mode = next(iter(entry.configuration.get("offload_modes", ())), None)
        if mode is None:
            raise ValueError("no offload mode is configured")
        self._resident_control(entry.instance_id, "offload", mode)
        return {"instance_id": entry.instance_id, "name": entry.configuration["name"],
                "state": entry.state, "offload_mode": entry.offload_mode}

    # audit: purpose=memory.measure,metrics.aggregate; effects=filesystem,process,state,unknown; role=shared-helper
    def overhead(self) -> dict[str, Any]:
        active_name, active_record = self.registry.current()
        if active_name and active_record:
            active_record = self._effective_active_record(active_name, active_record)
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

    # audit: purpose=config.resolve,config.validate; effects=filesystem,state,unknown; role=internal
    def _record_with_overrides(
        self, name: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        try:
            record = dict(self.registry.get_model(name))
        except RegistryError as exc:
            raise HttpError(HTTPStatus.NOT_FOUND, str(exc)) from exc
        try:
            record = apply_load_overrides(record, payload, self.backends)
            normalized = normalize_model_payload(record, self.backends)
            # Normalization deliberately returns only persisted schema fields;
            # keep selector resolution needed to refresh managed dependencies.
            return {
                **normalized,
                **{
                    key: record[key]
                    for key in (
                        "_managed_artifact",
                        "selector",
                        "variant",
                        "resolved_dependencies",
                        "dependency_args",
                    )
                    if key in record
                },
            }
        except ValueError as exc:
            raise HttpError(HTTPStatus.BAD_REQUEST, str(exc)) from exc

    # audit: purpose=model.resolve; effects=pure; role=internal
    def _cache_entries(
        self, record: dict[str, Any]
    ) -> list[tuple[str, dict[str, Any]]]:
        entries = [] if record.get("_model_less") else [("model", record)]
        entries.extend(
            (name, dependency)
            for name, dependency in (record.get("dependencies") or {}).items()
        )
        return entries

    # audit: purpose=model.resolve; effects=filesystem; role=internal
    def _missing_cache_entries(
        self, record: dict[str, Any]
    ) -> list[tuple[str, dict[str, Any]]]:
        return [
            (name, item)
            for name, item in self._cache_entries(record)
            if not cache_summary(self.cache_root, item)["complete"]
        ]

    # audit: purpose=model.download,config.resolve; effects=filesystem,network,state,unknown; role=shared-helper
    def _ensure_cached(
        self, record: dict[str, Any], *, allow_pull: bool | None = None
    ) -> None:
        selector = record.get("selector")
        persisted = self.registry.get_model(selector) if selector else None
        temporary_overrides = (
            _record_overrides(persisted, record) if persisted is not None else {}
        )
        missing = self._missing_cache_entries(record)
        if not missing:
            if selector:
                _refresh_record(
                    record,
                    self.registry.get_model(selector),
                    temporary_overrides,
                )
            return
        local_missing = [name for name, item in missing if is_local_model(item)]
        if local_missing:
            raise BackendError("missing local model path: " + ", ".join(local_missing))
        if allow_pull is None:
            allow_pull = self.pull_on_load
        if not allow_pull:
            raise BackendError("missing cache content; run inference-manager pull first")
        for _name, item in missing:
            key = str(repo_dir_for_record(self.cache_root, item).resolve())
            with self.jobs_lock:
                lock = self.download_locks.setdefault(key, threading.Lock())
            with lock:
                if not cache_summary(self.cache_root, item)["complete"]:
                    self.downloader.download(item)
        # Re-resolve only after the manifest is present; launch must never hand
        # a remote dependency ID to vLLM after inference-manager downloaded it.
        refreshed = self.registry.get_model(record["selector"])
        _refresh_record(record, refreshed, temporary_overrides)

    # audit: purpose=lifecycle.manage; effects=filesystem,network,process,state,terminal,unknown; role=adapter
    def load_model(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.admission.run_sync(self.load_model_async(payload))

    # audit: purpose=lifecycle.manage; effects=filesystem,network,process,state,terminal,unknown; role=shared-helper
    async def load_model_async(self, payload):
        name = payload.get("name")
        if not isinstance(name, str) or not name:
            raise HttpError(HTTPStatus.BAD_REQUEST, "name is required")
        record = await asyncio.to_thread(self._record_with_overrides, name, payload)
        try:
            await asyncio.to_thread(self._ensure_cached, record)
        except BackendError as exc:
            raise HttpError(HTTPStatus.CONFLICT, str(exc)) from exc
        return await self._scheduled_load_async(name, record)

    # audit: purpose=lifecycle.manage; effects=filesystem,network,process,state,terminal,unknown; role=internal
    async def _scheduled_load_async(self, name, record, job_id=None):
        configuration = mutable_copy(await asyncio.to_thread(self.registry.resolve_configuration, record))
        with self.backend._child_lock:
            reused = any(entry.configuration == configuration
                         for entry in self.backend.residents.values())

        # audit: purpose=state.write,model.resolve; effects=filesystem,state,terminal; role=callback
        def select(instance_id):
            with self.backend._child_lock:
                entry = self.backend.residents[instance_id]
                entry.public_record = deepcopy(record)
                self.backend.select_instance(instance_id)
                status = deepcopy(entry.status)
            self.registry.set_active(name)
            return {
                "active_model": name,
                "instance_id": instance_id,
                "record": dict(record, served_names=served_names(record)),
                "backend_url": self.backend.backend_url(instance_id),
                "backend_launch_status": status,
                "backend_models": list(configuration.get("served_names", ())),
                "reused": reused,
            }

        task = asyncio.create_task(self.admission.ensure(
            name, configuration=configuration, resume=True, control=True, on_ready=select
        ))
        try:
            while job_id and not task.done():
                await asyncio.wait({task}, timeout=0.5)
                if task.done():
                    break
                waiting = next((item for item in self.admission.status().get("waiting", ())
                                if item["name"] == name), {})
                updates = {"status": "loading", "message": waiting.get("reason") or "waiting for backend readiness"}
                with self.backend._child_lock:
                    entry = next((item for item in self.backend.residents.values()
                                  if item.configuration == configuration), None)
                    if entry:
                        updates["backend_launch_status"] = dict(entry.status)
                        if not waiting.get("reason"):
                            updates["message"] = entry.status.get("stage") or updates["message"]
                self._update_job(job_id, **updates)
            return await task
        except BackendError as exc:
            status = getattr(exc, "launch_status", {})
            if job_id and status:
                self._update_job(job_id, backend_launch_status=status)
            raise HttpError(HTTPStatus.BAD_GATEWAY, self._format_backend_failure(str(exc), status)) from exc
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    # audit: purpose=errors.handle; effects=pure; role=shared-helper
    @staticmethod
    def model_not_loaded(name: str) -> HttpError:
        return HttpError(
            HTTPStatus.CONFLICT,
            f"model '{name}' is not loaded; enable api_model_switching or load it explicitly",
        )

    # audit: purpose=lifecycle.manage; effects=filesystem,network,process,state,terminal,unknown; role=shared-helper
    def start_load_model(self, payload: dict[str, Any]) -> dict[str, Any]:
        name = payload.get("name")
        if not isinstance(name, str) or not name:
            raise HttpError(HTTPStatus.BAD_REQUEST, "name is required")
        record = self._record_with_overrides(name, payload)
        job_key = (
            "load",
            name,
            _load_job_identity(record),
        )
        active_name, active_record = self.registry.current()
        backend_status = self.backend.status()
        launch_status = self.backend.launch_status()
        gpu_memory = getattr(self.backend, "gpu_memory_snapshot", gpu_memory_snapshot)()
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
            existing_id = self.inflight_jobs.get(job_key)
            if existing := self.jobs.get(existing_id or ""):
                if existing.get("status") not in {"complete", "failed"}:
                    return dict(existing)
            self.jobs[job_id] = job
            self.inflight_jobs[job_key] = job_id
        thread = threading.Thread(
            target=self._run_load_job,
            args=(job_id, name, record, job_key),
            daemon=True,
        )
        try:
            thread.start()
        except Exception:
            with self.jobs_lock:
                if self.inflight_jobs.get(job_key) == job_id:
                    self.inflight_jobs.pop(job_key, None)
            raise
        return job

    # audit: purpose=model.download; effects=filesystem,network,state,unknown; role=shared-helper
    def start_pull_model(self, payload: dict[str, Any]) -> dict[str, Any]:
        name = payload.get("name")
        if not isinstance(name, str) or not name:
            raise HttpError(HTTPStatus.BAD_REQUEST, "name is required")
        try:
            record = self.registry.get_model(name)
        except RegistryError as exc:
            raise HttpError(HTTPStatus.NOT_FOUND, str(exc)) from exc

        job_id = uuid.uuid4().hex
        if any(
            is_local_model(item)
            and not cache_summary(self.cache_root, item)["complete"]
            for _name, item in self._cache_entries(record)
        ):
            raise HttpError(
                HTTPStatus.BAD_REQUEST, f"local model path is missing for '{name}'"
            )
        job_key = ("pull", name, "")
        with self.jobs_lock:
            existing_id = self.inflight_jobs.get(job_key)
            if existing := self.jobs.get(existing_id or ""):
                if existing.get("status") not in {"complete", "failed"}:
                    return dict(existing)
        total_bytes = self._download_total_bytes(record)
        cache = model_cache_summary(self.cache_root, record, managed_only=True)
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
            existing_id = self.inflight_jobs.get(job_key)
            if existing := self.jobs.get(existing_id or ""):
                if existing.get("status") not in {"complete", "failed"}:
                    return dict(existing)
            self.jobs[job_id] = job
            self.inflight_jobs[job_key] = job_id
        thread = threading.Thread(
            target=self._run_pull_job, args=(job_id, name, job_key), daemon=True
        )
        try:
            thread.start()
        except Exception:
            with self.jobs_lock:
                if self.inflight_jobs.get(job_key) == job_id:
                    self.inflight_jobs.pop(job_key, None)
            raise
        return job

    # audit: purpose=state.update; effects=state; role=internal
    def _update_job(self, job_id: str, **updates: Any) -> None:
        with self.jobs_lock:
            job = self.jobs[job_id]
            job.update(updates)
            job["updated_at"] = time.time()

    # audit: purpose=model.resolve,metrics.aggregate; effects=network; role=internal
    def _download_total_bytes(self, record: dict[str, Any]) -> int:
        total = 0
        seen: set[str] = set()
        for _name, item in self._cache_entries(record):
            if is_local_model(item):
                continue
            repo_id = repo_id_for_record(item)
            if repo_id in seen:
                continue
            seen.add(repo_id)
            try:
                api = HfApi(token=self.downloader.token or None)
                info = api.model_info(repo_id, files_metadata=True)
                total += sum(
                    (getattr(sibling, "size", None) or 0) for sibling in info.siblings
                )
            except Exception:
                pass
        return total

    # audit: purpose=lifecycle.manage; effects=filesystem,network,process,state,terminal,unknown; role=callback
    def _run_load_job(
        self,
        job_id: str,
        name: str,
        override_record: dict[str, Any] | None = None,
        job_key: tuple[str, str, str] | None = None,
    ) -> None:
        try:
            record = override_record or self.registry.get_model(name)
            self._ensure_cached(record)
            self._update_job(job_id, status="loading", message="waiting for resources",
                             cache=model_cache_summary(self.cache_root, record))
            result = self.admission.run_sync(self._scheduled_load_async(name, record, job_id))
            self._update_job(job_id, status="complete", message="ready", **result)
        except Exception as exc:  # noqa: BLE001 - failures are returned through job status.
            self._update_job(job_id, status="failed", message=str(exc))
        finally:
            if job_key is not None:
                with self.jobs_lock:
                    if self.inflight_jobs.get(job_key) == job_id:
                        self.inflight_jobs.pop(job_key, None)

    # audit: purpose=errors.handle,ui.format; effects=pure; role=internal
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

    # audit: purpose=model.download; effects=filesystem,network,state,unknown; role=callback
    def _run_pull_job(
        self,
        job_id: str,
        name: str,
        job_key: tuple[str, str, str] | None = None,
    ) -> None:
        try:
            record = self.registry.get_model(name)
            total_bytes = self._download_total_bytes(record)
            result: dict[str, Any] = {}
            error: list[BaseException] = []

            # audit: purpose=model.download; effects=filesystem,network,state,unknown; role=callback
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
                        model_cache_summary(self.cache_root, record, managed_only=True),
                        total_bytes=total_bytes,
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
                    model_cache_summary(
                        self.cache_root, downloaded_record, managed_only=True
                    ),
                    total_bytes=total_bytes,
                ),
                record=dict(
                    downloaded_record, served_names=served_names(downloaded_record)
                ),
            )
        except Exception as exc:  # noqa: BLE001
            self._update_job(job_id, status="failed", message=str(exc))
        finally:
            if job_key is not None:
                with self.jobs_lock:
                    if self.inflight_jobs.get(job_key) == job_id:
                        self.inflight_jobs.pop(job_key, None)

    # audit: purpose=state.observe; effects=pure; role=shared-helper
    def job_status(self, job_id: str) -> dict[str, Any]:
        with self.jobs_lock:
            job = self.jobs.get(job_id)
            if not job:
                raise HttpError(HTTPStatus.NOT_FOUND, f"unknown job '{job_id}'")
            return dict(job)


# audit: purpose=cli.dispatch,http.route,lifecycle.manage; effects=filesystem,network,process,state,terminal,unknown; role=entrypoint
def main() -> int:
    service = ControlService()
    host = service.env.get("INFERENCE_MANAGER_HOST", "127.0.0.1")
    port = int(service.env.get("INFERENCE_MANAGER_PORT", "8000"))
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
    print(json.dumps({"host": host, "port": port}))
    try:
        asyncio.run(serve(service))
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
