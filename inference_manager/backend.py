from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import threading
import time
import uuid
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import requests

from .backends import backend_source_digest, load_backends
from .contracts import (
    ConfigurationIdentity,
    LifecycleEvent,
    OffloadMode,
    RequestBinding,
    RequestNotification,
    ResolvedConfiguration,
    Resources,
    mutable_copy,
)
from .gpu import device_environment, hardware_identity, selected_gpu_snapshot
from .identity import IdentityStore, digest
from .memory import MemoryCalibration, MemoryProfiles
from .resources import host_available_gib
from .runtime import read_json_object
from .schemas import served_names
from .start_vllm import (
    gpu_memory_snapshot,
    launch_child,
    stop_child,
    stream_child_logs,
    write_status,
)


class BackendError(RuntimeError):
    pass


class BackendBusyError(BackendError):
    """A switch was refused before touching the running backend."""


# audit: purpose=identity.hash; effects=pure; role=shared-helper
def launch_key(record: dict[str, Any], runtime_env: dict[str, str]) -> str:
    launch_env = {
        str(key): str(value) for key, value in (record.get("launch_env") or {}).items()
    }
    payload = {
        "schema": 1,
        "backend": record["backend"],
        "load_target": record["load_target"],
        "args": record.get("args") or {},
        "dependencies": record.get("resolved_dependencies") or {},
        "launch_env": launch_env,
        "device_env": device_environment({**runtime_env, **launch_env}),
        "served_names": served_names(record),
        "plugin": record.get("_backend_source_digest"),
        "plugin_launch": record.get("_plugin_launch_fingerprint"),
    }
    if record.get("sleep_level"):
        payload["sleep_level"] = record["sleep_level"]
    return digest(payload)


@dataclass
class Resident:
    instance_id: str
    configuration: dict[str, Any]
    identity: ConfigurationIdentity
    record: dict[str, Any]
    config: dict[str, Any]
    url: str
    status_path: Path
    status: dict[str, Any]
    child: subprocess.Popen[str] | None = None
    state: str = "starting"
    current: Resources = field(default_factory=Resources)
    offload_mode: str | None = None
    requests: dict[str, RequestBinding] = field(default_factory=dict)
    launching: bool = True
    public_record: dict[str, Any] = field(default_factory=dict)
    reservation: Resources = field(default_factory=lambda: Resources(host_gib=0.0))


class BackendManager:
    """Resident process supervision with async lifecycle adapters."""

    # audit: purpose=lifecycle.manage; effects=filesystem,state,unknown; role=internal
    def __init__(
        self,
        root: Path,
        backend_base_url: str,
        backend_api_key: str = "",
        runtime_env: dict[str, str] | None = None,
        parked_model_limit: int = 0,
        backends: dict[str, Any] | None = None,
    ) -> None:
        self.root = root
        self._backend_base_url = backend_base_url
        self.backend_api_key = backend_api_key
        self.runtime_env = dict(os.environ if runtime_env is None else runtime_env)
        self.backends = backends if backends is not None else load_backends()
        self.parked_model_limit = parked_model_limit  # Historical display setting only.
        self.residents: dict[str, Resident] = {}
        self.selected_instance_id: str | None = None
        self._child_lock = threading.RLock()
        self._listeners = []
        self.memory = MemoryProfiles(
            self.status_path().with_name("memory-profiles.json")
        )
        self.identities = IdentityStore(
            self.status_path().with_name("identity-cache.json")
        )
        self._hardware = None
        self.calibration = MemoryCalibration(self, self.memory)

    # audit: purpose=state.observe; effects=pure; role=internal
    @property
    def _active_entry(self) -> Resident | None:
        return self.residents.get(self.selected_instance_id)

    # audit: purpose=state.observe; effects=state; role=shared-helper
    def subscribe(self, callback):
        self._listeners.append(callback)
        return lambda: self._listeners.remove(callback)

    # audit: purpose=state.observe; effects=filesystem,process,state,terminal,unknown; role=internal
    def _emit(self, event) -> None:
        for listener in tuple(self._listeners):
            try:
                listener(event)
            except Exception as exc:  # noqa: BLE001 - observers cannot break process ownership.
                print(
                    json.dumps(
                        {"event": "lifecycle_listener_failed", "error": str(exc)}
                    ),
                    flush=True,
                )

    # audit: purpose=data.transform; effects=pure; role=internal
    @staticmethod
    def _record(configuration):
        names = configuration.get("served_names") or (configuration["name"],)
        return {
            **deepcopy(configuration.get("artifacts") or {}),
            **deepcopy(configuration.get("backend_options") or {}),
            "name": names[0],
            "selector": configuration["name"],
            "backend": configuration["backend"],
            "load_target": configuration.get("load_target") or "",
            "args": deepcopy(configuration.get("args") or {}),
            "paths": deepcopy(configuration.get("paths") or {}),
            "launch_env": deepcopy(configuration.get("environment") or {}),
            "gpu_ids": tuple(configuration.get("gpu_ids") or ()),
            "offload_modes": tuple(configuration.get("offload_modes") or ()),
            "memory": deepcopy(configuration.get("memory") or {}),
            "scheduling_policy": configuration.get("scheduling_policy", "fair"),
            "served_names": tuple(names),
        }

    # audit: purpose=identity.hash; effects=filesystem,process,state,unknown; role=internal
    def _identity(self, configuration, managed):
        if self._hardware is None:
            self._hardware = gpu_memory_snapshot().get("devices", [])
        gpu_ids = configuration.get("gpu_ids") or ()
        devices = [
            gpu for gpu in self._hardware if not gpu_ids or gpu["uuid"] in gpu_ids
        ]
        return self.identities.resolve(
            configuration,
            self.backends[configuration["backend"]],
            managed,
            hardware_identity(devices),
        )

    # audit: purpose=identity.hash; effects=filesystem,process,state,unknown; role=shared-helper
    def configuration_identity(self, configuration: ResolvedConfiguration):
        configuration = mutable_copy(configuration)
        return self._identity(
            configuration, self._managed_record(self._record(configuration))
        )

    # audit: purpose=config.resolve,process.launch; effects=filesystem,unknown; role=internal
    def _managed_record(self, record: dict[str, Any]) -> dict[str, Any]:
        managed = {
            **record,
            "args": dict(record.get("args") or {}),
            "launch_env": dict(record.get("launch_env") or {}),
            "_config_dir": self.runtime_env.get("INFERENCE_MANAGER_CONFIG_DIR", ""),
            "_runtime_env": self.runtime_env,
        }
        plugin = self.backends[record["backend"]]
        if prepare := getattr(plugin, "prepare_launch", None):
            managed = prepare(
                managed,
                parking_enabled=bool(
                    record.get("offload_modes") or record.get("sleep_level")
                ),
            )
        managed.pop("_config_dir", None)
        managed.pop("_runtime_env", None)
        managed["_backend_source_digest"] = backend_source_digest(plugin)
        return managed

    # audit: purpose=process.launch,identity.hash; effects=pure; role=internal
    def _launch_config(
        self, record: dict[str, Any], port: int
    ) -> dict[str, Any]:
        launch_env = dict(record.get("launch_env") or {})
        plugin = self.backends[record["backend"]]
        key_env = getattr(plugin, "LAUNCH_KEY_ENV", None)
        if key_env:
            launch_env.pop(key_env, None)
        keyed_record = {**record, "launch_env": launch_env}
        key = launch_key(keyed_record, self.runtime_env)
        if key_env := getattr(plugin, "LAUNCH_KEY_ENV", None):
            launch_env[key_env] = key
        return {
            "backend": record["backend"],
            "load_target": record.get("load_target") or "",
            "launch_id": uuid.uuid4().hex,
            "launch_key": key,
            "args": record.get("args") or {},
            "launch_env": launch_env,
            "device_env": device_environment(launch_env),
            "served_names": record.get("served_names") or served_names(record),
            "port": port,
            "api_key": self.backend_api_key,
            "root": self.root,
        }

    # audit: purpose=state.observe; effects=pure; role=internal
    def _entry(self, instance_id: str) -> Resident:
        try:
            return self.residents[instance_id]
        except KeyError as exc:
            raise BackendError(f"unknown resident instance {instance_id!r}") from exc

    # audit: purpose=http.route; effects=pure; role=shared-helper
    def backend_url(self, instance_id: str | None = None) -> str:
        with self._child_lock:
            entry = self._entry(instance_id) if instance_id else self._active_entry
            return entry.url if entry else self._backend_base_url

    # audit: purpose=state.observe; effects=pure; role=shared-helper
    def active_record(self) -> dict[str, Any] | None:
        with self._child_lock:
            entry = self._active_entry
            return deepcopy(entry.public_record) if entry else None

    # audit: purpose=state.write; effects=filesystem,state,terminal; role=shared-helper
    def select_instance(self, instance_id: str | None) -> None:
        with self._child_lock:
            entry = self._entry(instance_id) if instance_id else None
            self.selected_instance_id = instance_id
            write_status(
                self.status_path(),
                read_json_object(entry.status_path)
                if entry
                else self._unloaded_status(),
            )

    # audit: purpose=memory.budget; effects=pure; role=internal
    def _resources(self, configuration, state: str, identity=None) -> Resources:
        estimates = (
            self.memory.estimates(configuration, identity).get(state, {})
            if identity
            else configuration.get("memory", {}).get("estimates", {}).get(state, {})
        )
        return Resources(
            tuple((gpu, estimates.get(gpu)) for gpu in configuration.get("gpu_ids", ()))
        )

    # audit: purpose=state.write; effects=filesystem,state,terminal; role=internal
    def _write_entry(self, entry: Resident) -> None:
        previous = read_json_object(entry.status_path)
        entry.status.update(
            {key: value for key, value in previous.items() if key not in entry.status}
        )
        entry.status.update(state=entry.state, offload_mode=entry.offload_mode)
        write_status(entry.status_path, entry.status)
        if self._active_entry is entry:
            write_status(self.status_path(), entry.status)

    # audit: purpose=lifecycle.manage; effects=filesystem,process,state,terminal,unknown; role=internal
    def _transition(
        self,
        entry,
        state,
        operation,
        outcome,
        *,
        current=None,
        error=None,
        offload_mode=None,
    ):
        previous = entry.state
        entry.state = state
        if current is not None:
            entry.current = current
        entry.status["stage"] = error or f"{operation} {outcome}"
        if error:
            entry.status["fatal_error"] = str(error)
        self._write_entry(entry)
        self._emit(
            LifecycleEvent(
                instance_id=entry.instance_id,
                state=state,
                previous_state=previous,
                action=operation,
                outcome=outcome,
                current=entry.current,
                error=error,
                offload_mode=offload_mode or entry.offload_mode,
            )
        )

    # audit: purpose=process.launch,lifecycle.manage; effects=filesystem,network,process,state,terminal,unknown; role=shared-helper
    def start_instance(self, configuration: ResolvedConfiguration, *, identity=None) -> str:
        configuration = mutable_copy(configuration)
        managed = self._managed_record(self._record(configuration))
        identity = identity or self._identity(configuration, managed)
        with self._child_lock:
            port = self._next_port_locked()
            config = self._launch_config(managed, port)
            instance_id = config["launch_id"]
            entry = Resident(
                instance_id,
                configuration,
                identity,
                managed,
                config,
                f"http://127.0.0.1:{port}",
                self._entry_status_path(instance_id),
                {
                    "instance_id": instance_id,
                    "launch_id": instance_id,
                    "launch_key": config["launch_key"],
                    "backend": config["backend"],
                    "load_target": config["load_target"],
                    "args": managed.get("args") or {},
                    "device_env": dict(config["device_env"]),
                    "started_at": time.time(),
                    "pid": None,
                },
                current=self._resources(configuration, "startup", identity),
            )
            entry.public_record = {
                key: deepcopy(value)
                for key, value in self._record(configuration).items()
                if key != "launch_env"
                and (
                    not key.startswith("_")
                    or key in {"_model_less", "_managed_artifact"}
                )
            }
            entry.status["gpu_memory"] = selected_gpu_snapshot(
                gpu_memory_snapshot(),
                {
                    **self.runtime_env,
                    **managed.get("launch_env", {}),
                    **config["device_env"],
                },
            )
            self.residents[instance_id] = entry
            self._transition(entry, "starting", "load", "started")
        try:
            child = launch_child(config, self.backends[managed["backend"]])
            with self._child_lock:
                entry.child = child
                entry.status["pid"] = child.pid
            if hook := getattr(self.backends[managed["backend"]], "after_launch", None):
                hook(managed, entry.status["started_at"])
            with self._child_lock:
                self._write_entry(entry)
            stream_child_logs(
                child,
                entry.status_path,
                entry.status,
                self.status_path(),
                lambda: self._active_entry is entry,
                getattr(self.backends[managed["backend"]], "parse_log", None),
                getattr(
                    self.backends[managed["backend"]], "error_excerpt_from_lines", None
                ),
            )
            threading.Thread(
                target=self._watch_entry, args=(entry,), daemon=True
            ).start()
            with self._child_lock:
                entry.launching = False
        except Exception as exc:
            error = str(exc)
            if entry.child is not None:
                try:
                    stop_child(entry.child)
                    if entry.child.poll() is None:
                        raise BackendError("backend process did not stop")
                    self._after_stop(entry.record)
                except Exception as cleanup_error:  # noqa: BLE001 - keep the failed resident owned.
                    error += f"; startup rollback failed: {cleanup_error}"
            with self._child_lock:
                entry.launching = False
                self._transition(entry, "failed", "load", "failed", error=error)
            raise BackendError(f"failed to launch backend: {error}") from exc
        return instance_id

    # audit: purpose=http.route; effects=network; role=internal
    def _next_port_locked(self) -> int:
        used = {int(entry.config["port"]) for entry in self.residents.values()}
        for _ in range(100):
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            if port not in used:
                return port
        raise BackendError("no private backend port available")

    # audit: purpose=path.resolve; effects=pure; role=internal
    def _entry_status_path(self, instance_id: str) -> Path:
        path = self.status_path()
        return path.with_name(f"{path.stem}-{instance_id}{path.suffix}")

    # audit: purpose=lifecycle.ready,http.request; effects=network,unknown; role=internal
    def _query_names(self, entry: Resident):
        record, url = entry.record, entry.url
        hook = getattr(self.backends[record["backend"]], "model_names", None)
        if hook:
            return hook(url, self.auth_headers(), record)
        response = requests.get(
            url + "/v1/models", headers=self.auth_headers(), timeout=5
        )
        response.raise_for_status()
        return [
            item["id"]
            for item in response.json().get("data", [])
            if isinstance(item, dict) and item.get("id")
        ]

    # audit: purpose=lifecycle.ready; effects=filesystem,network,process,state,terminal,unknown; role=shared-helper
    def ready_instance(self, instance_id: str) -> bool:
        with self._child_lock:
            entry = self._entry(instance_id)
            if entry.launching or entry.state not in {
                "starting",
                "idle",
                "executing",
                "resuming",
            }:
                return False
            if entry.child is None or entry.child.poll() is not None:
                return False
            latest = read_json_object(entry.status_path)
            if latest.get("fatal_error"):
                self._transition(
                    entry, "failed", "load", "failed", error=latest["fatal_error"]
                )
                return False
        try:
            names = self._query_names(entry)
        except (requests.RequestException, ValueError, TypeError):
            return False
        with self._child_lock:
            if (
                self.residents.get(instance_id) is not entry
                or entry.launching
                or entry.state not in {"starting", "idle", "executing", "resuming"}
                or entry.child.poll() is not None
                or not set(names).intersection(
                    entry.configuration.get("served_names")
                    or served_names(entry.record)
                )
            ):
                return False
            entry.status["served_names"] = list(names)
            if entry.state == "starting":
                self._transition(
                    entry,
                    "idle",
                    "load",
                    "confirmed",
                    current=self._resources(
                        entry.configuration, "idle", entry.identity
                    ),
                )
            return True

    # audit: purpose=lifecycle.offload,memory.budget; effects=filesystem,unknown; role=shared-helper
    def offload_modes(self, instance_id: str) -> tuple[OffloadMode, ...]:
        entry = self._entry(instance_id)
        hook = getattr(self.backends[entry.record["backend"]], "offload_modes", None)
        if not hook:
            return ()
        configured = entry.configuration.get("offload_modes", ())
        estimates = self.memory.estimates(entry.configuration, entry.identity)
        explicit = entry.configuration.get("memory", {}).get("estimates", {})
        modes = []
        for mode in hook(entry.record, read_json_object(entry.status_path)):
            if mode.name not in configured:
                continue
            retained = dict(mode.retained.gpu_gib)
            retained.update(
                {
                    gpu: value
                    for gpu, value in estimates.get(
                        f"offloaded:{mode.name}", {}
                    ).items()
                    if value is not None
                    or gpu in explicit.get(f"offloaded:{mode.name}", {})
                }
            )
            resume = dict(mode.resume.gpu_gib)
            resume.update(
                {
                    gpu: value
                    for gpu, value in estimates.get(f"resume:{mode.name}", {}).items()
                    if value is not None
                    or gpu in explicit.get(f"resume:{mode.name}", {})
                }
            )
            modes.append(
                replace(
                    mode,
                    retained=replace(mode.retained, gpu_gib=tuple(retained.items())),
                    resume=replace(mode.resume, gpu_gib=tuple(resume.items())),
                )
            )
        return tuple(modes)

    # audit: purpose=request.complete,process.observe; effects=network,process,unknown; role=internal
    def _check_idle(self, entry=None) -> None:
        entry = entry or self._active_entry
        if entry is None:
            return
        if any(
            binding.kind in {"inference", "job"} for binding in entry.requests.values()
        ):
            raise BackendBusyError("backend has active inference or unfinished jobs")
        if entry.child is None or entry.child.poll() is not None:
            return
        hook = getattr(self.backends[entry.record["backend"]], "busy", None)
        if hook:
            try:
                busy = hook(entry.url, self.auth_headers())
            except Exception as exc:
                raise BackendBusyError(
                    f"cannot confirm backend is idle: {exc}"
                ) from exc
            if busy:
                raise BackendBusyError(
                    "backend has queued or running jobs; wait for completion before offloading or stopping"
                )

    # audit: purpose=lifecycle.offload; effects=filesystem,network,process,state,gpu,terminal,unknown; role=shared-helper
    def offload_instance(self, instance_id: str, mode: str) -> None:
        with self._child_lock:
            entry = self._entry(instance_id)
            if entry.state != "idle":
                raise BackendBusyError(
                    f"cannot offload resident in {entry.state} state"
                )
            self._check_idle(entry)
            spec = next(
                (item for item in self.offload_modes(instance_id) if item.name == mode),
                None,
            )
            if spec is None:
                raise BackendError(
                    f"offload mode {mode!r} is not configured and supported"
                )
            if spec.ineligible_reason:
                raise BackendError(spec.ineligible_reason)
            required = spec.retained.host_gib
            available = host_available_gib()
            if available is not None:
                available -= sum(
                    item.reservation.host_gib or 0.0 for item in self.residents.values()
                )
            if required is None or (required > 0 and available is None):
                raise BackendError(
                    f"cannot prove enough host RAM for offload mode {mode!r}"
                )
            if required > 0 and available < required:
                raise BackendError(
                    f"offload mode {mode!r} needs {required:.1f} GiB host RAM; {available:.1f} GiB available"
                )
            hook = getattr(self.backends[entry.record["backend"]], "offload", None)
            if hook is None:
                raise BackendError("backend does not support native offloading")
            entry.reservation = Resources(host_gib=required)
            self._transition(
                entry, "offloading", "offload", "started", offload_mode=mode
            )
        try:
            hook(entry.url, self.auth_headers(), entry.record, mode)
            if entry.child.poll() is not None:
                raise BackendError("backend exited while offloading")
            with self._child_lock:
                if entry.state != "offloading" or entry.child.poll() is not None:
                    raise BackendError("backend failed while offloading")
                entry.offload_mode = mode
                entry.reservation = Resources(host_gib=0.0)
                self._transition(
                    entry, "offloaded", "offload", "confirmed", current=spec.retained
                )
        except Exception as exc:
            with self._child_lock:
                self._transition(
                    entry,
                    "failed",
                    "offload",
                    "failed",
                    error=str(exc),
                    offload_mode=mode,
                )
            raise BackendError(f"failed to offload backend: {exc}") from exc

    # audit: purpose=lifecycle.resume; effects=filesystem,network,process,state,gpu,terminal,unknown; role=shared-helper
    def resume_instance(self, instance_id: str, *, timeout: float = 300) -> None:
        with self._child_lock:
            entry = self._entry(instance_id)
            if entry.state != "offloaded":
                raise BackendError(f"cannot resume resident in {entry.state} state")
            mode = entry.offload_mode
            hook = getattr(
                self.backends[entry.record["backend"]], "resume_offload", None
            )
            if hook is None:
                raise BackendError("backend does not support native resume")
            self._transition(entry, "resuming", "resume", "started")
        try:
            hook(entry.url, self.auth_headers(), entry.record, mode)
            deadline = time.monotonic() + timeout
            while not self.ready_instance(instance_id):
                if entry.state == "failed" or entry.child.poll() is not None:
                    raise BackendError("backend failed while resuming")
                if time.monotonic() >= deadline:
                    raise BackendError("backend did not become ready after resume")
                time.sleep(min(0.1, max(0, deadline - time.monotonic())))
            with self._child_lock:
                if entry.state != "resuming" or entry.child.poll() is not None:
                    raise BackendError("backend failed while resuming")
                entry.offload_mode = None
                entry.reservation = Resources(host_gib=0.0)
                self._transition(
                    entry,
                    "idle",
                    "resume",
                    "confirmed",
                    current=self._resources(
                        entry.configuration, "idle", entry.identity
                    ),
                    offload_mode=mode,
                )
        except Exception as exc:
            with self._child_lock:
                self._transition(entry, "failed", "resume", "failed", error=str(exc))
            raise BackendError(f"failed to resume backend: {exc}") from exc

    # audit: purpose=process.stop,lifecycle.manage; effects=filesystem,network,process,state,terminal,unknown; role=shared-helper
    def stop_instance(self, instance_id: str) -> None:
        with self._child_lock:
            entry = self._entry(instance_id)
            if entry.state in {"offloading", "resuming", "stopping"} or entry.launching:
                raise BackendBusyError(f"cannot stop resident in {entry.state} state")
            self._check_idle(entry)
            self._transition(entry, "stopping", "stop", "started")
        try:
            stop_child(entry.child)
            if entry.child is not None and entry.child.poll() is None:
                raise BackendError("backend process did not stop")
            self._after_stop(entry.record)
            with self._child_lock:
                self._transition(
                    entry,
                    "stopping",
                    "stop",
                    "confirmed",
                    current=Resources(
                        tuple(
                            (gpu, 0.0) for gpu in entry.configuration.get("gpu_ids", ())
                        ),
                        0.0,
                    ),
                )
                self.residents.pop(instance_id)
                if self.selected_instance_id == instance_id:
                    self.select_instance(None)
        except Exception as exc:
            with self._child_lock:
                self._transition(entry, "failed", "stop", "failed", error=str(exc))
            raise BackendError(f"failed to stop backend: {exc}") from exc

    # audit: purpose=request.admit; effects=filesystem,process,state,terminal,unknown; role=shared-helper
    def bind_request(
        self, instance_id: str, request_id: str | None = None, *, kind="inference"
    ) -> RequestBinding:
        if kind not in {"inference", "job", "observation", "control"}:
            raise BackendError(f"unknown request kind {kind!r}")
        with self._child_lock:
            entry = self._entry(instance_id)
            if entry.state not in {"idle", "executing"}:
                raise BackendBusyError(f"cannot admit work in {entry.state} state")
            request_id = request_id or uuid.uuid4().hex
            if any(request_id in item.requests for item in self.residents.values()):
                raise BackendError(f"request {request_id!r} is already bound")
            binding = RequestBinding(
                request_id, instance_id, entry.configuration, entry.identity, kind
            )
            entry.requests[request_id] = binding
            if kind in {"inference", "job"}:
                entry.state = "executing"
                entry.current = self._resources(
                    entry.configuration, "active", entry.identity
                )
                self._write_entry(entry)
            self._emit(RequestNotification(binding=binding, event="admitted"))
            return binding

    # audit: purpose=request.complete; effects=filesystem,process,state,terminal,unknown; role=shared-helper
    def request_event(self, request_id: str, event: str) -> None:
        if event not in {
            "submitted",
            "completed",
            "failed",
            "cancel_requested",
            "cancelled",
        }:
            raise BackendError(f"invalid request event {event!r}")
        with self._child_lock:
            entry = next(
                (
                    item
                    for item in self.residents.values()
                    if request_id in item.requests
                ),
                None,
            )
            if entry is None:
                raise BackendError(f"unknown owned request {request_id!r}")
            binding = entry.requests[request_id]
            if event in {"completed", "failed", "cancelled"}:
                del entry.requests[request_id]
                if entry.state == "executing" and not any(
                    item.kind in {"inference", "job"}
                    for item in entry.requests.values()
                ):
                    entry.state = "idle"
                    entry.current = self._resources(
                        entry.configuration, "idle", entry.identity
                    )
                    self._write_entry(entry)
            self._emit(RequestNotification(binding=binding, event=event))

    # audit: purpose=process.launch,lifecycle.manage; effects=filesystem,network,process,state,terminal,unknown; role=adapter
    async def start(self, configuration) -> str:
        return await asyncio.to_thread(self.start_instance, configuration)

    # audit: purpose=lifecycle.ready; effects=filesystem,network,process,state,terminal,unknown; role=adapter
    async def ready(self, instance_id: str) -> bool:
        return await asyncio.to_thread(self.ready_instance, instance_id)

    # audit: purpose=lifecycle.offload; effects=filesystem,network,process,state,gpu,terminal,unknown; role=adapter
    async def offload(self, instance_id: str, mode: str) -> None:
        await asyncio.to_thread(self.offload_instance, instance_id, mode)

    # audit: purpose=lifecycle.resume; effects=filesystem,network,process,state,gpu,terminal,unknown; role=adapter
    async def resume(self, instance_id: str) -> None:
        await asyncio.to_thread(self.resume_instance, instance_id)

    # audit: purpose=process.stop,lifecycle.manage; effects=filesystem,network,process,state,terminal,unknown; role=adapter
    async def stop(self, instance_id: str) -> None:
        await asyncio.to_thread(self.stop_instance, instance_id)

    # audit: purpose=process.stop,errors.handle; effects=terminal,unknown; role=internal
    def _after_stop(self, record: dict[str, Any]) -> None:
        try:
            if hook := getattr(self.backends[record["backend"]], "after_stop", None):
                hook(record)
        except Exception as exc:  # noqa: BLE001
            print(
                json.dumps(
                    {
                        "event": "backend_after_stop_failed",
                        "backend": record["backend"],
                        "error": str(exc),
                    }
                ),
                flush=True,
            )

    # audit: purpose=process.observe,process.stop; effects=filesystem,process,state,terminal,unknown; role=callback
    def _watch_entry(self, entry: Resident) -> None:
        return_code = entry.child.wait()
        with self._child_lock:
            if (
                self.residents.get(entry.instance_id) is not entry
                or entry.state == "stopping"
            ):
                return
            self._transition(
                entry,
                "failed",
                "stop",
                "failed",
                error=f"backend exited with code {return_code}",
            )
            entry.status["return_code"] = return_code
        stop_child(entry.child)
        self._after_stop(entry.record)
        with self._child_lock:
            for request_id in tuple(entry.requests):
                self.request_event(request_id, "failed")

    # audit: purpose=process.stop,lifecycle.manage; effects=filesystem,network,process,state,terminal,unknown; role=shared-helper
    def unload(self) -> None:
        if self.selected_instance_id:
            self.stop_instance(self.selected_instance_id)
        else:
            self.select_instance(None)

    # audit: purpose=process.stop,lifecycle.manage; effects=filesystem,network,process,state,terminal,unknown; role=shared-helper
    def close(self) -> None:
        with self._child_lock:
            entries = tuple(self.residents.values())
            for entry in entries:
                self._check_idle(entry)
        for entry in entries:
            self.stop_instance(entry.instance_id)
        self.select_instance(None)
        self.calibration.close()

    # audit: purpose=state.observe; effects=pure; role=internal
    @staticmethod
    def _unloaded_status():
        return {
            "state": "unloaded",
            "stage": "backend unloaded",
            "load_target": "",
            "launch_id": "",
            "pid": None,
        }

    # audit: purpose=state.read; effects=filesystem; role=shared-helper
    def launch_status(self) -> dict[str, Any]:
        with self._child_lock:
            entry = self._active_entry
            return read_json_object(entry.status_path if entry else self.status_path())

    # audit: purpose=path.resolve; effects=pure; role=shared-helper
    def status_path(self) -> Path:
        status_file = self.runtime_env.get("INFERENCE_MANAGER_STATUS_FILE")
        return (
            Path(status_file)
            if status_file
            else self.root / "run" / "backend-status.json"
        )

    # audit: purpose=auth.check; effects=pure; role=shared-helper
    def auth_headers(self) -> dict[str, str]:
        return (
            {"Authorization": f"Bearer {self.backend_api_key}"}
            if self.backend_api_key
            else {}
        )

    # audit: purpose=memory.measure; effects=process; role=shared-helper
    def gpu_total_gib(self) -> float | None:
        return self.gpu_memory_snapshot().get("total_gib")

    # audit: purpose=memory.measure; effects=process; role=shared-helper
    def gpu_memory_snapshot(self) -> dict[str, Any]:
        with self._child_lock:
            entry = self._active_entry
            env = dict(self.runtime_env)
            if entry:
                env.update(entry.record.get("launch_env") or {})
                env.update(entry.config["device_env"])
        return selected_gpu_snapshot(gpu_memory_snapshot(), env)

    # audit: purpose=lifecycle.ready; effects=filesystem,network,process,state,terminal,unknown; role=shared-helper
    def is_ready(self, configuration: ResolvedConfiguration) -> bool:
        if self._active_entry is None:
            return False
        configuration = mutable_copy(configuration)
        managed = self._managed_record(self._record(configuration))
        with self._child_lock:
            entry = self._active_entry
            if entry is None or entry.identity != self._identity(
                configuration, managed
            ):
                return False
            instance_id = entry.instance_id
        return self.ready_instance(instance_id)

    # audit: purpose=state.observe,lifecycle.ready; effects=filesystem,network,process,state,terminal,unknown; role=shared-helper
    def status(self) -> str:
        with self._child_lock:
            entry = self._active_entry
        if entry:
            return "ready" if self.ready_instance(entry.instance_id) else "unreachable"
        # The fallback URL is a public gateway now. Probing it would itself
        # request a backend launch; status must only observe owned residents.
        return "unreachable"

    # audit: purpose=state.observe; effects=pure; role=shared-helper
    def pool_status(self) -> dict[str, Any]:
        with self._child_lock:
            entries = [
                {
                    "instance_id": entry.instance_id,
                    "model": entry.configuration["name"],
                    "backend": entry.record["backend"],
                    "state": entry.state,
                    "pid": entry.child.pid if entry.child else None,
                    "offload_mode": entry.offload_mode,
                    "active_requests": sum(
                        binding.kind in {"inference", "job"}
                        for binding in entry.requests.values()
                    ),
                    "gpu_ids": list(entry.configuration.get("gpu_ids", ())),
                    "reservation": asdict(entry.reservation),
                }
                for entry in self.residents.values()
            ]
            return {
                "limit": self.parked_model_limit,
                "active": self._active_entry.configuration["name"]
                if self._active_entry
                else None,
                "selected_instance_id": self.selected_instance_id,
                "residents": entries,
                "parked": [entry for entry in entries if entry["state"] == "offloaded"],
                "last_skip": None,
            }
