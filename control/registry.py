import json
import threading
from pathlib import Path
from typing import Any

import yaml

from .cache import cache_summary, resolve_cache_path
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
        if active_model is None:
            active_model = data.get("active_model")
        return {
            "default_model": data["default_model"],
            "backend_defaults": data["backend_defaults"],
            "models": data["models"],
            "active_model": active_model,
        }

    def save(self, data: dict[str, Any]) -> None:
        models = {}
        for name, record in data.get("models", {}).items():
            models[name] = {
                key: value for key, value in record.items() if key not in {"name", "alias"}
            }
        output = {
            "default_model": data.get("default_model"),
            "backend_defaults": data.get("backend_defaults", {}),
            "models": models,
        }
        self.path.write_text(yaml.safe_dump(output, sort_keys=False), encoding="utf-8")

    def backend_defaults(self) -> dict[str, dict[str, Any]]:
        return normalize_backend_defaults(self._load_config().get("backend_defaults") or {})

    def _merged_record(self, name: str, record: dict[str, Any]) -> dict[str, Any]:
        backend = record.get("backend")
        defaults = self.backend_defaults().get(backend, {})
        return normalize_model_payload(merge_backend_defaults(defaults, {**record, "name": name}))

    def validate_unique(self, data: dict[str, Any], record: dict[str, Any], ignore_name: str | None = None) -> None:
        for name, existing in data["models"].items():
            if ignore_name and name == ignore_name:
                continue
            if name == record["name"]:
                raise RegistryError(f"model name '{record['name']}' already exists")
            if existing["load_target"] == record["load_target"]:
                raise RegistryError(f"load_target '{record['load_target']}' already exists")

    def add_model(self, record: dict[str, Any]) -> dict[str, Any]:
        normalized = normalize_model_payload(record)
        with self.lock:
            data = self.load()
            self.validate_unique(data, normalized)
            data["models"][normalized["name"]] = normalized
            self.save(data)
        return normalized

    def get_model(self, name: str) -> dict[str, Any]:
        data = self.load()
        try:
            return self._merged_record(name, data["models"][name])
        except KeyError as exc:
            raise RegistryError(f"unknown model '{name}'") from exc

    def resolve_request_profile(self, served_name: str) -> tuple[str, dict[str, Any]] | None:
        data = self.load()
        for model_name, record in data["models"].items():
            profiles = record.get("request_profiles") or {}
            for profile_name, profile in profiles.items():
                if served_name == f"{model_name}:{profile_name}":
                    return model_name, profile
        return None

    def request_profile(self, served_name: str) -> dict[str, Any]:
        data = self.load()
        record = data["models"].get(served_name)
        return record.get("request_profile") or {} if isinstance(record, dict) else {}

    def set_active(self, name: str | None) -> None:
        with self.lock:
            self._save_state({"active_model": name})

    def default(self) -> tuple[str | None, dict[str, Any] | None]:
        data = self.load()
        name = data.get("default_model")
        if name is None:
            return None, None
        if not isinstance(name, str) or name not in data["models"]:
            raise RegistryError(f"unknown default model '{name}'")
        return name, self._merged_record(name, data["models"][name])

    def update_model(self, name: str, record: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            data = self.load()
            if name not in data["models"]:
                raise RegistryError(f"unknown model '{name}'")
            data["models"][name] = record
            self.save(data)
        return record

    def remove_model(self, name: str) -> dict[str, Any]:
        with self.lock:
            data = self.load()
            if data.get("active_model") == name:
                raise RegistryError("cannot remove the active model")
            if data.get("default_model") == name:
                raise RegistryError("cannot remove the default model")
            try:
                record = data["models"].pop(name)
            except KeyError as exc:
                raise RegistryError(f"unknown model '{name}'") from exc
            self.save(data)
        return record

    def current(self) -> tuple[str | None, dict[str, Any] | None]:
        data = self.load()
        active = data.get("active_model")
        if active is None:
            return None, None
        record = data["models"].get(active)
        return active, self._merged_record(active, record) if record else None

    def cleanup_missing_cache(self) -> list[str]:
        with self.lock:
            data = self.load()
            removed: list[str] = []
            for name, record in list(data["models"].items()):
                cache_paths = record.get("cache_paths") or []
                if not cache_paths:
                    continue
                missing = [rel for rel in cache_paths if not resolve_cache_path(self.cache_root, rel).exists()]
                if missing:
                    removed.append(name)
                    del data["models"][name]
            if data.get("active_model") in removed:
                self._save_state({"active_model": None})
            if removed:
                self.save(data)
            return removed

    def response_payload(self) -> dict[str, Any]:
        data = self.load()
        models = []
        for name, record in sorted(data["models"].items()):
            payload = self._merged_record(name, record)
            payload["served_names"] = served_names(payload)
            cache_paths = record.get("cache_paths", [])
            payload["cache"] = dict(cache_summary(self.cache_root, record), recorded=bool(cache_paths))
            payload["cached"] = payload["cache"]["complete"]
            models.append(payload)
        return {
            "default_model": data.get("default_model"),
            "active_model": data.get("active_model"),
            "backend_defaults": self.backend_defaults(),
            "models": models,
        }
