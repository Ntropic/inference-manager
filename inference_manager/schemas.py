from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .backends import load_backends
from .settings import POLICY_KEYS, normalize_paths, normalize_policy

_SHIPPED_BACKENDS = load_backends()


# audit: purpose=catalog.manage; effects=pure; role=internal
def _backends(
    backends: dict[str, Any] | None,
) -> dict[str, Any]:
    return _SHIPPED_BACKENDS if backends is None else backends


# audit: purpose=config.validate; effects=pure; role=shared-helper
def normalize_parked_model_limit(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("parked_model_limit must be a non-negative integer")
    return value


# audit: purpose=config.validate; effects=pure; role=shared-helper
def normalize_sleep_level(
    value: Any,
    backend: str,
    key: str = "sleep_level",
    backends: dict[str, Any] | None = None,
) -> int:
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{key} must be 0, 1, or 2")
    if value not in {0, 1, 2}:
        raise ValueError(f"{key} must be 0, 1, or 2")
    definition = _backends(backends).get(backend)
    if value and (
        definition is None or value not in getattr(definition, "SLEEP_LEVELS", ())
    ):
        raise ValueError(f"{key} is not supported by the {backend} backend")
    return value


# audit: purpose=config.validate; effects=pure; role=shared-helper
def optional_object(payload: dict[str, Any], key: str) -> dict[str, Any] | None:
    value = payload.get(key)
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a JSON object when provided")
    return value


# audit: purpose=config.validate; effects=pure; role=shared-helper
def optional_env_object(payload: dict[str, Any], key: str) -> dict[str, str] | None:
    value = optional_object(payload, key)
    if value is None:
        return None
    out: dict[str, str] = {}
    for env_key, env_value in value.items():
        if not isinstance(env_key, str) or not env_key:
            raise ValueError(f"{key} keys must be non-empty strings")
        if isinstance(env_value, (list, dict)):
            raise ValueError(f"{key} values must be scalar")
        out[env_key] = str(env_value)
    return out


# audit: purpose=config.validate; effects=pure; role=shared-helper
def normalize_args(
    value: Any,
    backend: str,
    key: str = "args",
    backends: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a JSON object")
    out: dict[str, Any] = {}
    for flag, flag_value in value.items():
        if (
            not isinstance(flag, str)
            or not flag
            or flag.startswith("--")
            or "_" in flag
        ):
            raise ValueError(
                f"{key} keys must be exact hyphenated option names without leading --"
            )
        if flag in _backends(backends)[backend].RESERVED_ARGS:
            raise ValueError(f"{key} cannot override manager-owned --{flag}")
        out[flag] = flag_value
    return out


# audit: purpose=config.resolve; effects=pure; role=shared-helper
def merge_args(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in overrides.items():
        previous = merged.get(key)
        merged[key] = (
            merge_args(previous, value)
            if isinstance(previous, dict) and isinstance(value, dict)
            else value
        )
    return merged


# audit: purpose=config.resolve; effects=pure; role=shared-helper
def expand_dotted_args(value: dict[str, Any]) -> dict[str, Any]:
    expanded = {key: item for key, item in value.items() if "." not in key}
    for option, item in value.items():
        path = option.split(".")
        if len(path) == 1:
            continue
        if any(not key for key in path):
            raise ValueError(f"invalid dotted backend option '{option}'")
        root = expanded.get(path[0], {})
        if isinstance(root, str):
            try:
                root = json.loads(root)
            except json.JSONDecodeError as exc:
                raise ValueError(f"--{path[0]} must be a JSON object") from exc
        if not isinstance(root, dict):
            raise ValueError(f"--{path[0]} must be a JSON object")
        target = root = merge_args({}, root)
        for key in path[1:-1]:
            child = target.setdefault(key, {})
            if not isinstance(child, dict):
                raise ValueError(f"--{option} crosses non-object field '{key}'")
            target = child
        if isinstance(item, str):
            try:
                item = json.loads(item)
            except json.JSONDecodeError:
                pass
        target[path[-1]] = item
        expanded[path[0]] = root
    return expanded


# audit: purpose=config.validate; effects=pure; role=shared-helper
def normalize_request_profile(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("request_profile must be a JSON object")
    parameters = value.get("parameters") or {}
    subprofiles = value.get("subprofiles") or []
    if not isinstance(parameters, dict):
        raise ValueError("request_profile.parameters must be a JSON object")
    if not isinstance(subprofiles, list):
        raise ValueError("request_profile.subprofiles must be a list")
    normalized_subprofiles = []
    for index, subprofile in enumerate(subprofiles):
        if not isinstance(subprofile, dict):
            raise ValueError(
                f"request_profile.subprofiles[{index}] must be a JSON object"
            )
        conditions = subprofile.get("conditions") or {}
        sub_parameters = subprofile.get("parameters") or {}
        if not isinstance(conditions, dict) or not conditions:
            raise ValueError(
                f"request_profile.subprofiles[{index}].conditions must be a non-empty object"
            )
        if any(
            not isinstance(path, str)
            or not path
            or any(not part for part in path.split("."))
            for path in conditions
        ):
            raise ValueError(
                f"request_profile.subprofiles[{index}].conditions keys must be dotted paths"
            )
        if not isinstance(sub_parameters, dict):
            raise ValueError(
                f"request_profile.subprofiles[{index}].parameters must be a JSON object"
            )
        normalized_subprofiles.append(
            {"conditions": conditions, "parameters": sub_parameters}
        )
    return {"parameters": parameters, "subprofiles": normalized_subprofiles}


# audit: purpose=config.validate; effects=pure; role=shared-helper
def normalize_virtual_profiles(value: Any) -> dict[str, dict[str, Any]]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("request_profiles must be a JSON object")
    for name, profile in value.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("request_profiles keys must be non-empty strings")
        if not isinstance(profile, dict):
            raise ValueError(f"request profile '{name}' must be a JSON object")
    return value


# audit: purpose=config.validate; effects=pure; role=shared-helper
def normalize_dependencies(value: Any) -> dict[str, dict[str, str]]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("dependencies must be a YAML mapping")
    dependencies: dict[str, dict[str, str]] = {}
    for name, payload in value.items():
        if not isinstance(name, str) or not name or any(char in name for char in "@:$"):
            raise ValueError("dependency names must be non-empty selector-safe strings")
        source_model = (
            payload
            if isinstance(payload, str)
            else payload.get("source_model")
            if isinstance(payload, dict)
            else None
        )
        if not isinstance(source_model, str) or not source_model.strip():
            raise ValueError(f"dependency '{name}' requires source_model")
        dependencies[name] = {
            "source_model": source_model.strip(),
            "load_target": source_model.strip(),
        }
    return dependencies


# audit: purpose=config.validate; effects=unknown; role=shared-helper
def normalize_variants(
    value: Any,
    backend: str,
    backends: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("variants must be a YAML mapping")
    variants: dict[str, dict[str, Any]] = {}
    definition = _backends(backends)[backend]
    backend_keys = getattr(definition, "VARIANT_KEYS", frozenset())
    for name, payload in value.items():
        if not isinstance(name, str) or not name or any(char in name for char in "@:"):
            raise ValueError("variant names must be non-empty selector-safe strings")
        if name == "plain":
            raise ValueError("plain is implicit and must not be declared as a variant")
        if not isinstance(payload, dict):
            raise ValueError(f"variant '{name}' must be a YAML mapping")
        unknown = set(payload) - {
            "args",
            "launch_env",
            "dependencies",
            "sleep_level",
            "paths",
            *POLICY_KEYS,
            *backend_keys,
        }
        if unknown:
            raise ValueError(
                f"variant '{name}' has unknown keys: {', '.join(sorted(unknown))}"
            )
        variants[name] = {
            **(
                {"launch_env": optional_env_object(payload, "launch_env") or {}}
                if "launch_env" in payload
                else {}
            ),
            "args": normalize_args(
                payload.get("args"),
                backend,
                f"variants.{name}.args",
                backends,
            ),
            "dependencies": normalize_dependencies(payload.get("dependencies")),
            **{key: payload[key] for key in backend_keys if key in payload},
            **normalize_policy(payload, backend=definition),
            **({"paths": normalize_paths(payload["paths"])} if "paths" in payload else {}),
        }
        if "launch_env" in variants[name]:
            variants[name]["launch_env"] = (
                optional_env_object(payload, "launch_env") or {}
            )
        if "sleep_level" in payload:
            variants[name]["sleep_level"] = normalize_sleep_level(
                payload["sleep_level"],
                backend,
                f"variants.{name}.sleep_level",
                backends,
            )
    return variants


# audit: purpose=config.validate; effects=filesystem,unknown; role=shared-helper
def normalize_model_payload(
    payload: dict[str, Any],
    backends: dict[str, Any] | None = None,
    *,
    config_dir: Path | None = None,
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("payload must be a JSON object")
    name = payload.get("name")
    backend = payload.get("backend")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name is required")
    definitions = _backends(backends)
    if backend not in definitions:
        choices = ", ".join(sorted(definitions))
        raise ValueError(f"backend must be one of: {choices}")

    source_model = payload.get("source_model")
    quant_variant = payload.get("quant_variant")
    load_target = payload.get("load_target")
    if load_target is None:
        load_target = (
            f"{source_model}:{quant_variant}"
            if source_model and quant_variant
            else source_model
        )
    model_required = getattr(definitions[backend], "MODEL_REQUIRED", True)
    if load_target is None and not model_required:
        load_target = ""
    if not isinstance(load_target, str) or (model_required and not load_target.strip()):
        raise ValueError("load_target is required")
    if source_model is not None and (
        not isinstance(source_model, str) or not source_model.strip()
    ):
        raise ValueError("source_model must be a non-empty string when provided")
    if quant_variant is not None and (
        not isinstance(quant_variant, str) or not quant_variant.strip()
    ):
        raise ValueError("quant_variant must be a non-empty string when provided")

    args = normalize_args(payload.get("args"), backend, backends=definitions)
    dependencies = normalize_dependencies(payload.get("dependencies"))
    variants = normalize_variants(payload.get("variants"), backend, definitions)
    default_variant = payload.get("default_variant")
    if default_variant is not None and (
        not isinstance(default_variant, str) or default_variant not in variants
    ):
        raise ValueError("default_variant must name a declared variant")
    launch_env = optional_env_object(payload, "launch_env") or {}
    record = {
        "name": name.strip(),
        "backend": backend,
        "source_model": source_model.strip()
        if isinstance(source_model, str)
        else load_target.strip().split(":", 1)[0] or None,
        "quant_variant": quant_variant.strip()
        if isinstance(quant_variant, str)
        else None,
        "load_target": load_target.strip(),
        **({"_model_less": True} if not model_required else {}),
        "args": args,
        "dependencies": dependencies,
        "variants": variants,
        "default_variant": default_variant,
        "request_profile": normalize_request_profile(payload.get("request_profile")),
        "request_profiles": normalize_virtual_profiles(payload.get("request_profiles")),
        "launch_env": launch_env,
        "sleep_level": normalize_sleep_level(
            payload.get("sleep_level"), backend, backends=definitions
        ),
        **{
            key: payload[key]
            for key in getattr(definitions[backend], "MODEL_KEYS", frozenset())
            if key in payload
        },
        **normalize_policy(payload, backend=definitions[backend]),
        **({"paths": normalize_paths(payload["paths"])} if "paths" in payload else {}),
    }
    if validate := getattr(definitions[backend], "validate_record", None):
        if config_dir is not None:
            record["_config_dir"] = config_dir
        try:
            validate(record)
        finally:
            record.pop("_config_dir", None)
    return record


# audit: purpose=config.validate; effects=unknown; role=shared-helper
def normalize_backend_defaults(
    payload: Any,
    backends: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise ValueError("backend_defaults must be a YAML mapping")
    definitions = _backends(backends)
    normalized: dict[str, dict[str, Any]] = {}
    for backend, config in payload.items():
        if backend not in definitions:
            raise ValueError(f"unknown backend default '{backend}'")
        if not isinstance(config, dict):
            raise ValueError(f"backend_defaults.{backend} must be a mapping")
        normalized[backend] = {
            **config,
            **normalize_policy(config, backend=definitions[backend]),
            **({"paths": normalize_paths(config["paths"])} if "paths" in config else {}),
            "args": normalize_args(
                config.get("args"),
                backend,
                f"backend_defaults.{backend}.args",
                definitions,
            ),
        }
        if "sleep_level" in config:
            normalized[backend]["sleep_level"] = normalize_sleep_level(
                config["sleep_level"],
                backend,
                f"backend_defaults.{backend}.sleep_level",
                definitions,
            )
    return normalized


# audit: purpose=config.resolve; effects=pure; role=shared-helper
def merge_backend_defaults(
    defaults: dict[str, Any], record: dict[str, Any]
) -> dict[str, Any]:
    merged = {
        **defaults,
        **record,
        "args": merge_args(defaults.get("args") or {}, record.get("args") or {}),
        "launch_env": {
            **(defaults.get("launch_env") or {}),
            **(record.get("launch_env") or {}),
        },
    }
    if "memory" in defaults or "memory" in record:
        merged["memory"] = merge_args(defaults.get("memory") or {}, record.get("memory") or {})
    if "paths" in defaults or "paths" in record:
        merged["paths"] = {**(defaults.get("paths") or {}), **(record.get("paths") or {})}
    return merged


# audit: purpose=model.resolve; effects=pure; role=shared-helper
def served_names(record: dict[str, Any]) -> list[str]:
    return [record["name"]]
