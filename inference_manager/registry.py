import threading
from pathlib import Path
from typing import Any

from .backends import load_backends
from .cache import (
    cache_summary,
    managed_load_target,
    managed_snapshot_target,
    model_cache_summary,
)
from .catalog import Catalog, resolve_record_paths
from .config import backend_env_prefix, backend_paths, config_environment, config_path
from .contracts import ResolvedConfiguration
from .runtime import _write_json, read_json_object
from .schemas import (
    merge_args,
    merge_backend_defaults,
    normalize_backend_defaults,
    normalize_model_payload,
    normalize_parked_model_limit,
    normalize_paths,
    optional_env_object,
    served_names,
)
from .settings import POLICY_KEYS, normalize_manager_settings, resolve_policy


class RegistryError(RuntimeError):
    pass


class Registry:
    # audit: purpose=catalog.manage; effects=filesystem,state,unknown; role=internal
    def __init__(
        self,
        path: Path,
        cache_root: Path,
        state_path: Path | None = None,
        backends: dict[str, Any] | None = None,
    ) -> None:
        self.path = config_path(path) if path.is_dir() else path
        self.cache_root = cache_root
        self.state_path = state_path or self.path.with_name("control-state.json")
        self.backends = backends or load_backends()
        self.catalog = Catalog(self.path, self.backends)
        self.lock = threading.RLock()

    # audit: purpose=config.read,config.resolve; effects=filesystem,state,unknown; role=internal
    def _load_config(self) -> dict[str, Any]:
        with self.lock:
            data = self.catalog.load()
            if not self.catalog.modular:
                data.pop("active_model", None)
            return self._normalize_config(data)

    # audit: purpose=config.validate; effects=unknown; role=internal
    def _normalize_config(self, data: dict[str, Any]) -> dict[str, Any]:
        allowed = {
            "models",
            "backend_defaults",
            "default_model",
            "api_model_switching",
            "autoload",
            "pull_on_load",
            "parked_model_limit",
            "paths",
            "launch_env",
            *POLICY_KEYS,
            *(
                key
                for plugin in self.backends.values()
                for key in getattr(plugin, "MODEL_KEYS", ())
            ),
        }
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(
                f"{self.path}: unknown manager settings: {', '.join(map(str, unknown))}"
            )
        normalize_backend_defaults(data.get("backend_defaults") or {}, self.backends)
        if "paths" in data:
            normalize_paths(data["paths"])
        optional_env_object(data, "launch_env")
        return normalize_manager_settings(data, legacy=not self.catalog.modular)

    # audit: purpose=catalog.manage,config.read; effects=filesystem,state,unknown; role=shared-helper
    def load(self) -> dict[str, Any]:
        data = self._load_config()
        state = read_json_object(self.state_path)
        active_model = state.get("active_model")
        return {
            **data,
            "default_model": data["default_model"],
            "backend_defaults": data["backend_defaults"],
            "models": data["models"],
            "api_model_switching": bool(data["api_model_switching"]),
            "pull_on_load": bool(data["pull_on_load"]),
            "parked_model_limit": normalize_parked_model_limit(
                data["parked_model_limit"]
            ),
            "active_model": active_model,
        }

    # audit: purpose=catalog.manage,config.write; effects=filesystem,state,unknown; role=shared-helper
    def save(self, data: dict[str, Any]) -> None:
        with self.lock:
            raw = self.catalog.load()
            output = dict(data)
            output.pop("active_model", None)
            output = self._normalize_config(output)
            output.setdefault("models", {})
            output.setdefault("backend_defaults", {})
            if self.catalog.modular:
                defaults = normalize_manager_settings({})
                output = {
                    key: value
                    for key, value in output.items()
                    if key in raw or key not in defaults or value != defaults[key]
                }
            self.catalog.save(output)

    # audit: purpose=config.resolve; effects=filesystem,state,unknown; role=shared-helper
    def backend_defaults(self) -> dict[str, dict[str, Any]]:
        defaults = self._load_config().get("backend_defaults") or {}
        return normalize_backend_defaults(
            {backend: resolve_record_paths(record, self.catalog.defaults_sources.get(backend, self.path).parent,
                                           self.backends[backend], config_dir=self.path.parent)
             for backend, record in defaults.items()}, self.backends
        )

    # audit: purpose=model.resolve; effects=pure; role=internal
    @staticmethod
    def _split_selector(name: str) -> tuple[str, str | None]:
        base, separator, variant = name.partition("@")
        if not base or (separator and not variant) or "@" in variant:
            raise RegistryError(f"invalid model selector '{name}'")
        return base, variant or None

    # audit: purpose=config.resolve,model.resolve; effects=filesystem,state,unknown; role=internal
    def _merged_record(
        self, name: str, record: dict[str, Any], variant: str | None = None
    ) -> dict[str, Any]:
        with self.lock:
            return self._resolve_record(name, record, variant)

    # audit: purpose=config.resolve,model.resolve; effects=filesystem,state,unknown; role=internal
    def _resolve_record(
        self, name: str, record: dict[str, Any], variant: str | None
    ) -> dict[str, Any]:
        data = self._load_config()
        backend = record.get("backend")
        if not isinstance(backend, str) or backend not in self.backends:
            raise ValueError(f"model {name!r} has an unknown backend")
        plugin = self.backends[backend]
        defaults = (data.get("backend_defaults") or {}).get(backend, {})
        defaults = resolve_record_paths(
            defaults,
            self.catalog.defaults_sources.get(backend, self.path).parent,
            plugin,
            config_dir=self.path.parent,
        )
        global_defaults = resolve_record_paths(
            {
                key: data[key]
                for key in {"launch_env", "paths", *getattr(plugin, "MODEL_KEYS", ())}
                if key in data
            },
            self.path.parent,
            plugin,
            config_dir=self.path.parent,
        )
        merged_defaults = merge_backend_defaults(global_defaults, defaults)
        merged_defaults["paths"] = {
            **global_defaults.get("paths", {}),
            **defaults.get("paths", {}),
        }
        if merge_record := getattr(plugin, "merge_record", None):
            merged_defaults = merge_record(global_defaults, merged_defaults)
        defaults = merged_defaults
        record = resolve_record_paths(
            record, self.catalog.sources.get(name, self.path).parent, plugin, config_dir=self.path.parent
        )
        explicit_plain = variant == "plain"
        selected_variant = variant
        if selected_variant is None:
            selected_variant = record.get("default_variant")
        if selected_variant == "plain":
            selected_variant = None
        variant_payload = (record.get("variants") or {}).get(selected_variant, {})
        if selected_variant is not None and selected_variant not in (
            record.get("variants") or {}
        ):
            raise RegistryError(f"unknown variant '{selected_variant}' for '{name}'")
        merged = merge_backend_defaults(defaults, {**record, "name": name})
        if merge_record := getattr(plugin, "merge_record", None):
            merged = merge_record(defaults, merged)
        merged["args"] = merge_args(
            merged.get("args", {}), variant_payload.get("args", {})
        )
        merged["launch_env"] = {
            **(merged.get("launch_env") or {}),
            **(variant_payload.get("launch_env") or {}),
        }
        if "sleep_level" in variant_payload:
            merged["sleep_level"] = variant_payload["sleep_level"]
        merged["dependencies"] = {
            **defaults.get("dependencies", {}),
            **record.get("dependencies", {}),
            **variant_payload.get("dependencies", {}),
        }
        merged["paths"] = {
            **defaults.get("paths", {}),
            **record.get("paths", {}),
            **variant_payload.get("paths", {}),
        }
        if merge_variant := getattr(plugin, "merge_variant", None):
            merged = merge_variant(merged, variant_payload)
        else:
            merged.update(
                {
                    key: variant_payload[key]
                    for key in getattr(plugin, "VARIANT_KEYS", frozenset())
                    if key in variant_payload
                }
            )
        env = config_environment(self.path.parent)
        merged.update(
            resolve_policy(
                self._gpu_environment(env, "INFERENCE_MANAGER_GPU_IDS"),
                data,
                self._gpu_environment(env, f"{backend_env_prefix(backend)}_GPU_IDS"),
                defaults,
                record,
                variant_payload,
                backend=plugin,
            )
        )
        normalized = normalize_model_payload(
            merged, self.backends, config_dir=self.path.parent
        )
        target = normalized["load_target"]
        if Path(target).is_absolute() or target.startswith(("./", "../", "~/")):
            normalized["load_target"] = str(
                (self.path.parent / Path(target).expanduser()).resolve()
                if not Path(target).expanduser().is_absolute()
                else Path(target).expanduser().resolve()
            )
        normalized["_managed_artifact"] = not normalized.get("_model_less") and not (
            not normalized.get("quant_variant")
            and Path(normalized["load_target"]).is_absolute()
        )
        if not normalized.get("_model_less"):
            normalized["load_target"] = managed_load_target(self.cache_root, normalized)
        normalized["variant"] = selected_variant
        normalized["selector"] = (
            f"{name}@plain"
            if explicit_plain
            else f"{name}@{selected_variant}"
            if selected_variant
            else name
        )
        dependencies = normalized.get("dependencies") or {}
        resolved = {
            dependency_name: managed_snapshot_target(self.cache_root, dependency)
            for dependency_name, dependency in dependencies.items()
        }
        normalized["resolved_dependencies"] = resolved
        normalized["dependency_args"] = normalized["args"]
        normalized["args"] = self._resolve_dependencies(
            normalized["dependency_args"], resolved
        )
        return normalized

    # audit: purpose=gpu.assign; effects=pure; role=internal
    @staticmethod
    def _gpu_environment(env: dict[str, str], key: str) -> dict[str, Any]:
        if key not in env:
            return {}
        devices = [item.strip() for item in env[key].split(",") if item.strip()]
        return {"gpu_ids": devices}

    # audit: purpose=path.resolve; effects=filesystem,state,unknown; role=shared-helper
    def source_path(self, name: str) -> Path:
        with self.lock:
            self._load_config()
            base, _variant = self._split_selector(name)
            try:
                return self.catalog.sources[base]
            except KeyError as exc:
                raise RegistryError(f"unknown model '{name}'") from exc

    # audit: purpose=config.resolve; effects=filesystem,state,unknown; role=shared-helper
    def get_resolved_configuration(self, name: str) -> ResolvedConfiguration:
        return self.resolve_configuration(self.get_model(name))

    # audit: purpose=config.resolve,environment.resolve; effects=filesystem,unknown; role=shared-helper
    def resolve_configuration(self, record: dict[str, Any]) -> ResolvedConfiguration:
        """Resolve a catalog entry or its validated, temporary load overrides."""
        from .runtime import launch_environment

        env = {**config_environment(self.path.parent), **record.get("launch_env", {})}
        plugin = self.backends[record["backend"]]
        paths = {
            **backend_paths(self.path.parent, record["backend"], env),
            **record.get("paths", {}),
        }
        prefix = backend_env_prefix(record["backend"])
        env = launch_environment(
            plugin, self.path.parent, env, paths=record.get("paths"),
            overrides=record.get("launch_env"), gpu_ids=record["gpu_ids"],
        )
        paths.update({kind: env.get(f"{prefix}_{kind.upper()}_DIR", paths[kind]) for kind in ("runtime", "source")})
        # Include the final selected paths after legacy/managed runtime resolution.
        # Re-resolving a resident's explicit paths must produce the same identity.
        env.update({f"{prefix}_{kind.upper()}_DIR": paths[kind] for kind in ("runtime", "source")})
        return {
            "name": record.get("selector") or record["name"],
            "backend": record["backend"],
            "load_target": record["load_target"] or None,
            "args": record["args"],
            "paths": {key: str(value) for key, value in paths.items()},
            "environment": env,
            "gpu_ids": tuple(record["gpu_ids"]),
            "offload_modes": tuple(record["offload_modes"]),
            "memory": record["memory"],
            "scheduling_policy": record["scheduling_policy"],
            "backend_options": {
                key: record[key]
                for key in getattr(plugin, "MODEL_KEYS", ())
                if key in record
            },
            "served_names": tuple(served_names(record)),
            "artifacts": {
                key: record[key] for key in (
                    "source_model", "quant_variant", "dependencies", "resolved_dependencies",
                    "dependency_args", "_managed_artifact", "_model_less", "variant",
                ) if key in record
            },
        }

    # audit: purpose=model.resolve; effects=pure; role=internal
    @staticmethod
    def _resolve_dependencies(value: Any, dependencies: dict[str, str]) -> Any:
        if isinstance(value, dict):
            return {
                key: Registry._resolve_dependencies(item, dependencies)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [
                Registry._resolve_dependencies(item, dependencies) for item in value
            ]
        if (
            isinstance(value, str)
            and value.startswith("${dependency:")
            and value.endswith("}")
        ):
            name = value[len("${dependency:") : -1]
            if name not in dependencies:
                raise RegistryError(f"unknown dependency reference '{name}'")
            return dependencies[name]
        return value

    # audit: purpose=model.resolve; effects=filesystem,state,unknown; role=shared-helper
    def get_model(self, name: str) -> dict[str, Any]:
        with self.lock:
            data = self.load()
            try:
                base, variant = self._split_selector(name)
                return self._merged_record(base, data["models"][base], variant)
            except KeyError as exc:
                raise RegistryError(f"unknown model '{name}'") from exc

    # audit: purpose=request.prepare; effects=filesystem,state,unknown; role=shared-helper
    def resolve_request_profile(
        self, served_name: str
    ) -> tuple[str, dict[str, Any]] | None:
        data = self.load()
        for model_name, record in data["models"].items():
            profiles = record.get("request_profiles") or {}
            for profile_name, profile in profiles.items():
                selector = served_name.removesuffix(f":{profile_name}")
                try:
                    base, _variant = self._split_selector(selector)
                except RegistryError:
                    continue
                if base == model_name and selector != served_name:
                    return model_name, profile
        return None

    # audit: purpose=model.resolve; effects=filesystem,state,unknown; role=shared-helper
    def selector_for_request(self, served_name: str) -> str:
        profile = self.resolve_request_profile(served_name)
        if profile:
            for suffix in (
                self.load()["models"][profile[0]].get("request_profiles") or {}
            ):
                if served_name.endswith(f":{suffix}"):
                    return served_name[: -len(suffix) - 1]
        return served_name

    # audit: purpose=request.prepare; effects=filesystem,state,unknown; role=shared-helper
    def request_profile(self, served_name: str) -> dict[str, Any]:
        data = self.load()
        record = data["models"].get(served_name)
        return record.get("request_profile") or {} if isinstance(record, dict) else {}

    # audit: purpose=model.resolve; effects=filesystem,state,unknown; role=shared-helper
    def request_model_names(self) -> list[str]:
        names = []
        for model_name, record in sorted(self.load()["models"].items()):
            if not getattr(
                self.backends.get(record.get("backend")), "OPENAI_API", True
            ):
                continue
            selectors = [
                model_name,
                *[
                    f"{model_name}@{name}"
                    for name in sorted((record.get("variants") or {}))
                ],
            ]
            if record.get("default_variant"):
                selectors.append(f"{model_name}@plain")
            for selector in dict.fromkeys(selectors):
                names.append(selector)
                names.extend(
                    f"{selector}:{profile_name}"
                    for profile_name in sorted((record.get("request_profiles") or {}))
                )
        return names

    # audit: purpose=state.write; effects=filesystem; role=shared-helper
    def set_active(self, name: str | None) -> None:
        with self.lock:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            _write_json(self.state_path, {"active_model": name})

    # audit: purpose=model.resolve; effects=filesystem,state,unknown; role=shared-helper
    def default(self) -> tuple[str | None, dict[str, Any] | None]:
        data = self.load()
        name = data.get("default_model")
        if name is None:
            return None, None
        if not isinstance(name, str):
            raise RegistryError(f"unknown default model '{name}'")
        try:
            return name, self.get_model(name)
        except RegistryError as exc:
            raise RegistryError(f"unknown default model '{name}'") from exc

    # audit: purpose=catalog.manage,config.write; effects=filesystem,state,unknown; role=shared-helper
    def remove_model(self, name: str) -> dict[str, Any]:
        with self.lock:
            data = self.load()
            active = data.get("active_model")
            active_base = self._split_selector(active)[0] if active else None
            if active_base == name:
                raise RegistryError("cannot remove the active model")
            try:
                record = data["models"].pop(name)
            except KeyError as exc:
                raise RegistryError(f"unknown model '{name}'") from exc
            default = data.get("default_model")
            default_base = self._split_selector(default)[0] if default else None
            if default_base == name:
                data["default_model"] = None
            self.save(data)
        return record

    # audit: purpose=model.resolve; effects=filesystem,state,unknown; role=shared-helper
    def current(self) -> tuple[str | None, dict[str, Any] | None]:
        data = self.load()
        active = data.get("active_model")
        if active is None:
            return None, None
        try:
            return active, self.get_model(active)
        except RegistryError:
            return active, None

    # audit: purpose=state.observe,model.resolve; effects=filesystem,state,unknown; role=shared-helper
    def cache_issues(self) -> list[dict[str, Any]]:
        issues = []
        for name, raw_record in sorted(self.load()["models"].items()):
            selectors = [
                name,
                *[
                    f"{name}@{variant}"
                    for variant in (raw_record.get("variants") or {})
                ],
            ]
            for selector in selectors:
                record = self.get_model(selector)
                entries = [
                    ("model", record),
                    *((record.get("dependencies") or {}).items()),
                ]
                for dependency_name, entry in entries:
                    cache = cache_summary(self.cache_root, entry)
                    if cache["complete"]:
                        continue
                    kind = (
                        "not-downloaded" if cache["managed"] else "missing-local-path"
                    )
                    if cache["exists"]:
                        kind = (
                            "incomplete-cache"
                            if cache["incomplete_files"]
                            else "invalid-manifest"
                        )
                    issues.append(
                        {
                            "name": selector,
                            "dependency": dependency_name,
                            "kind": kind,
                            "stale": not cache["managed"],
                            "action": "pull" if cache["managed"] else "remove",
                            "cache": cache,
                        }
                    )
        return issues

    # audit: purpose=state.observe,model.resolve; effects=filesystem,state,unknown; role=shared-helper
    def response_payload(self) -> dict[str, Any]:
        data = self.load()
        models = []
        for name, record in sorted(data["models"].items()):
            selectors = [
                name,
                *(f"{name}@{variant}" for variant in (record.get("variants") or {})),
            ]
            if record.get("default_variant"):
                selectors.append(f"{name}@plain")
            for selector in dict.fromkeys(selectors):
                _base, variant = self._split_selector(selector)
                payload = self._merged_record(name, record, variant)
                payload["selector"] = selector
                payload["served_names"] = served_names(payload)
                payload["cache"] = model_cache_summary(self.cache_root, payload)
                payload["cached"] = payload["cache"]["complete"]
                models.append(payload)
        return {
            **data,
            "default_model": data.get("default_model"),
            "active_model": data.get("active_model"),
            "api_model_switching": data.get("api_model_switching", False),
            "pull_on_load": data.get("pull_on_load", True),
            "parked_model_limit": data.get("parked_model_limit", 0),
            "backend_defaults": self.backend_defaults(),
            "models": models,
        }
