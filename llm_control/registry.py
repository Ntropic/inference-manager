import json
import threading
from pathlib import Path
from typing import Any

import yaml

from .cache import cache_summary, managed_load_target, managed_snapshot_target
from .schemas import merge_backend_defaults, normalize_backend_defaults, normalize_model_payload, served_names


class RegistryError(RuntimeError):
    pass


class Registry:
    def __init__(self, path: Path, cache_root: Path, state_path: Path | None = None) -> None:
        self.path = path
        self.cache_root = cache_root
        self.state_path = state_path or path.with_name("control-state.json")
        self.lock = threading.Lock()

    def _load_config(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"default_model": None, "backend_defaults": {}, "models": {}}
        data = yaml.safe_load(self.path.read_text(encoding="utf-8")) or {}
        data.setdefault("default_model", None)
        data.setdefault("backend_defaults", {})
        data.setdefault("models", {})
        data.setdefault("api_model_switching", False)
        data.setdefault("pull_on_load", True)
        return data

    def _load_state(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return {}
        try:
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return state if isinstance(state, dict) else {}

    def _save_state(self, state: dict[str, Any]) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(state, sort_keys=True) + "\n", encoding="utf-8")
        tmp_path.replace(self.state_path)

    def load(self) -> dict[str, Any]:
        data = self._load_config()
        state = self._load_state()
        active_model = state.get("active_model")
        return {
            "default_model": data["default_model"],
            "backend_defaults": data["backend_defaults"],
            "models": data["models"],
            "api_model_switching": bool(data["api_model_switching"]),
            "pull_on_load": bool(data["pull_on_load"]),
            "active_model": active_model,
        }

    def save(self, data: dict[str, Any]) -> None:
        models = {}
        for name, record in data.get("models", {}).items():
            models[name] = {
                key: value
                for key, value in record.items()
                if key != "name"
            }
        output = {
            "default_model": data.get("default_model"),
            "backend_defaults": data.get("backend_defaults", {}),
            "models": models,
            "api_model_switching": bool(data.get("api_model_switching", False)),
            "pull_on_load": bool(data.get("pull_on_load", True)),
        }
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(yaml.safe_dump(output, sort_keys=False), encoding="utf-8")
        temporary.replace(self.path)

    def backend_defaults(self) -> dict[str, dict[str, Any]]:
        return normalize_backend_defaults(self._load_config().get("backend_defaults") or {})

    @staticmethod
    def _split_selector(name: str) -> tuple[str, str | None]:
        base, separator, variant = name.partition("@")
        if not base or (separator and not variant) or "@" in variant:
            raise RegistryError(f"invalid model selector '{name}'")
        return base, variant or None

    def _merged_record(self, name: str, record: dict[str, Any], variant: str | None = None) -> dict[str, Any]:
        backend = record.get("backend")
        defaults = self.backend_defaults().get(backend, {})
        selected_variant = variant
        if selected_variant is None:
            selected_variant = record.get("default_variant")
        if selected_variant == "plain":
            selected_variant = None
        variant_payload = (record.get("variants") or {}).get(selected_variant, {})
        if selected_variant is not None and not variant_payload:
            raise RegistryError(f"unknown variant '{selected_variant}' for '{name}'")
        merged = merge_backend_defaults(defaults, {**record, "name": name})
        merged["args"] = {**merged.get("args", {}), **variant_payload.get("args", {})}
        merged["vllm_patches"] = [
            *dict.fromkeys([*(merged.get("vllm_patches") or []), *(variant_payload.get("vllm_patches") or [])])
        ]
        merged["dependencies"] = {
            **merged.get("dependencies", {}),
            **variant_payload.get("dependencies", {}),
        }
        normalized = normalize_model_payload(merged)
        target = normalized["load_target"]
        if Path(target).is_absolute() or target.startswith(("./", "../", "~/")):
            normalized["load_target"] = str(
                (self.path.parent / Path(target).expanduser()).resolve()
                if not Path(target).expanduser().is_absolute()
                else Path(target).expanduser().resolve()
            )
        normalized["load_target"] = managed_load_target(self.cache_root, normalized)
        normalized["variant"] = selected_variant
        normalized["selector"] = f"{name}@{selected_variant}" if selected_variant else name
        dependencies = normalized.get("dependencies") or {}
        resolved = {
            dependency_name: managed_snapshot_target(self.cache_root, dependency)
            for dependency_name, dependency in dependencies.items()
        }
        normalized["resolved_dependencies"] = resolved
        normalized["dependency_args"] = normalized["args"]
        normalized["args"] = self._resolve_dependencies(normalized["dependency_args"], resolved)
        return normalized

    @staticmethod
    def _resolve_dependencies(value: Any, dependencies: dict[str, str]) -> Any:
        if isinstance(value, dict):
            return {key: Registry._resolve_dependencies(item, dependencies) for key, item in value.items()}
        if isinstance(value, list):
            return [Registry._resolve_dependencies(item, dependencies) for item in value]
        if isinstance(value, str) and value.startswith("${dependency:") and value.endswith("}"):
            name = value[len("${dependency:") : -1]
            if name not in dependencies:
                raise RegistryError(f"unknown dependency reference '{name}'")
            return dependencies[name]
        return value

    def get_model(self, name: str) -> dict[str, Any]:
        data = self.load()
        try:
            base, variant = self._split_selector(name)
            return self._merged_record(base, data["models"][base], variant)
        except KeyError as exc:
            raise RegistryError(f"unknown model '{name}'") from exc

    def resolve_request_profile(self, served_name: str) -> tuple[str, dict[str, Any]] | None:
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

    def selector_for_request(self, served_name: str) -> str:
        profile = self.resolve_request_profile(served_name)
        if profile:
            for suffix in (self.load()["models"][profile[0]].get("request_profiles") or {}):
                if served_name.endswith(f":{suffix}"):
                    return served_name[: -len(suffix) - 1]
        return served_name

    def request_profile(self, served_name: str) -> dict[str, Any]:
        data = self.load()
        record = data["models"].get(served_name)
        return record.get("request_profile") or {} if isinstance(record, dict) else {}

    def request_model_names(self) -> list[str]:
        names = []
        for model_name, record in sorted(self.load()["models"].items()):
            selectors = [model_name, *[f"{model_name}@{name}" for name in sorted((record.get("variants") or {}))]]
            if record.get("default_variant"):
                selectors.append(f"{model_name}@plain")
            for selector in dict.fromkeys(selectors):
                names.append(selector)
                names.extend(f"{selector}:{profile_name}" for profile_name in sorted((record.get("request_profiles") or {})))
        return names

    def set_active(self, name: str | None) -> None:
        with self.lock:
            self._save_state({"active_model": name})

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

    def remove_model(self, name: str) -> dict[str, Any]:
        with self.lock:
            data = self.load()
            if data.get("active_model") == name:
                raise RegistryError("cannot remove the active model")
            try:
                record = data["models"].pop(name)
            except KeyError as exc:
                raise RegistryError(f"unknown model '{name}'") from exc
            if data.get("default_model") == name:
                data["default_model"] = None
            self.save(data)
        return record

    def current(self) -> tuple[str | None, dict[str, Any] | None]:
        data = self.load()
        active = data.get("active_model")
        if active is None:
            return None, None
        try:
            return active, self.get_model(active)
        except RegistryError:
            return active, None

    def cache_issues(self) -> list[dict[str, Any]]:
        issues = []
        for name, raw_record in sorted(self.load()["models"].items()):
            selectors = [name, *[f"{name}@{variant}" for variant in (raw_record.get("variants") or {})]]
            for selector in selectors:
                record = self.get_model(selector)
                entries = [("model", record), *((record.get("dependencies") or {}).items())]
                for dependency_name, entry in entries:
                    cache = cache_summary(self.cache_root, entry)
                    if cache["complete"]:
                        continue
                    kind = "not-downloaded" if cache["managed"] else "missing-local-path"
                    if cache["exists"]:
                        kind = "incomplete-cache" if cache["incomplete_files"] else "invalid-manifest"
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

    def response_payload(self) -> dict[str, Any]:
        data = self.load()
        models = []
        for name, record in sorted(data["models"].items()):
            payload = self._merged_record(name, record)
            payload["served_names"] = served_names(payload)
            payload["cache"] = cache_summary(self.cache_root, payload)
            payload["cached"] = payload["cache"]["complete"]
            models.append(payload)
        return {
            "default_model": data.get("default_model"),
            "active_model": data.get("active_model"),
            "api_model_switching": data.get("api_model_switching", False),
            "pull_on_load": data.get("pull_on_load", True),
            "backend_defaults": self.backend_defaults(),
            "models": models,
        }
