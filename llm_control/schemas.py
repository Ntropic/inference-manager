from __future__ import annotations

from typing import Any

from .patches import validate_patch_names


SUPPORTED_BACKENDS = {"vllm", "llama.cpp"}
MANAGER_ARGS = {
    "vllm": {"model", "host", "port", "served-model-name", "api-key"},
    "llama.cpp": {"model", "host", "port", "alias", "api-key"},
}


def optional_object(payload: dict[str, Any], key: str) -> dict[str, Any] | None:
    value = payload.get(key)
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a JSON object when provided")
    return value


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


def normalize_args(value: Any, backend: str, key: str = "args") -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a JSON object")
    out: dict[str, Any] = {}
    for flag, flag_value in value.items():
        if not isinstance(flag, str) or not flag or flag.startswith("--") or "_" in flag:
            raise ValueError(f"{key} keys must be exact hyphenated option names without leading --")
        if flag in MANAGER_ARGS[backend]:
            raise ValueError(f"{key} cannot override manager-owned --{flag}")
        out[flag] = flag_value
    return out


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
            raise ValueError(f"request_profile.subprofiles[{index}] must be a JSON object")
        conditions = subprofile.get("conditions") or {}
        sub_parameters = subprofile.get("parameters") or {}
        if not isinstance(conditions, dict) or not conditions:
            raise ValueError(f"request_profile.subprofiles[{index}].conditions must be a non-empty object")
        if any(not isinstance(path, str) or not path or any(not part for part in path.split(".")) for path in conditions):
            raise ValueError(f"request_profile.subprofiles[{index}].conditions keys must be dotted paths")
        if not isinstance(sub_parameters, dict):
            raise ValueError(f"request_profile.subprofiles[{index}].parameters must be a JSON object")
        normalized_subprofiles.append({"conditions": conditions, "parameters": sub_parameters})
    return {"parameters": parameters, "subprofiles": normalized_subprofiles}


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


def normalize_dependencies(value: Any) -> dict[str, dict[str, str]]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("dependencies must be a YAML mapping")
    dependencies: dict[str, dict[str, str]] = {}
    for name, payload in value.items():
        if not isinstance(name, str) or not name or any(char in name for char in "@:$"):
            raise ValueError("dependency names must be non-empty selector-safe strings")
        source_model = payload if isinstance(payload, str) else payload.get("source_model") if isinstance(payload, dict) else None
        if not isinstance(source_model, str) or not source_model.strip():
            raise ValueError(f"dependency '{name}' requires source_model")
        dependencies[name] = {"source_model": source_model.strip(), "load_target": source_model.strip()}
    return dependencies


def normalize_variants(value: Any, backend: str) -> dict[str, dict[str, Any]]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("variants must be a YAML mapping")
    variants: dict[str, dict[str, Any]] = {}
    for name, payload in value.items():
        if not isinstance(name, str) or not name or any(char in name for char in "@:"):
            raise ValueError("variant names must be non-empty selector-safe strings")
        if name == "plain":
            raise ValueError("plain is implicit and must not be declared as a variant")
        if not isinstance(payload, dict):
            raise ValueError(f"variant '{name}' must be a YAML mapping")
        unknown = set(payload) - {"args", "dependencies", "vllm_patches"}
        if unknown:
            raise ValueError(f"variant '{name}' has unknown keys: {', '.join(sorted(unknown))}")
        variants[name] = {
            "args": normalize_args(payload.get("args"), backend, f"variants.{name}.args"),
            "dependencies": normalize_dependencies(payload.get("dependencies")),
            "vllm_patches": payload.get("vllm_patches") or [],
        }
        if not isinstance(variants[name]["vllm_patches"], list) or any(not isinstance(patch, str) for patch in variants[name]["vllm_patches"]):
            raise ValueError(f"variant '{name}' vllm_patches must be a list of names")
        validate_patch_names(variants[name]["vllm_patches"])
    return variants


def normalize_model_payload(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("payload must be a JSON object")
    name = payload.get("name")
    backend = payload.get("backend")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name is required")
    if backend not in SUPPORTED_BACKENDS:
        raise ValueError("backend must be 'vllm' or 'llama.cpp'")

    source_model = payload.get("source_model")
    quant_variant = payload.get("quant_variant")
    load_target = payload.get("load_target")
    if load_target is None:
        load_target = f"{source_model}:{quant_variant}" if source_model and quant_variant else source_model
    if not isinstance(load_target, str) or not load_target.strip():
        raise ValueError("load_target is required")
    if source_model is not None and (not isinstance(source_model, str) or not source_model.strip()):
        raise ValueError("source_model must be a non-empty string when provided")
    if quant_variant is not None and (not isinstance(quant_variant, str) or not quant_variant.strip()):
        raise ValueError("quant_variant must be a non-empty string when provided")

    vision_device = payload.get("vision_device")
    if vision_device not in {None, "cpu"}:
        raise ValueError("vision_device must be 'cpu' when provided")
    if backend != "vllm" and vision_device:
        raise ValueError("vision_device requires the vllm backend")

    patches = payload.get("vllm_patches") or []
    if not isinstance(patches, list) or any(not isinstance(name, str) for name in patches):
        raise ValueError("vllm_patches must be a list of names")
    if backend != "vllm" and patches:
        raise ValueError("vllm_patches require the vllm backend")
    validate_patch_names(patches)

    args = normalize_args(payload.get("args"), backend)
    dependencies = normalize_dependencies(payload.get("dependencies"))
    variants = normalize_variants(payload.get("variants"), backend)
    default_variant = payload.get("default_variant")
    if default_variant is not None and (
        not isinstance(default_variant, str) or default_variant not in variants
    ):
        raise ValueError("default_variant must name a declared variant")
    launch_env = optional_env_object(payload, "launch_env") or {}
    manager_env = {"LLM_CONTROL_LAUNCH_KEY", "LLM_CONTROL_PATCHES"}
    if blocked := manager_env.intersection(launch_env):
        key = min(blocked)
        raise ValueError(f"launch_env cannot override manager-owned {key}")
    if vision_device == "cpu":
        args.update({
            "language-model-only": False,
            "enable-mm-embeds": True,
            "limit-mm-per-prompt": {"image": 0, "video": 0},
        })
    record = {
        "name": name.strip(),
        "backend": backend,
        "source_model": source_model.strip() if isinstance(source_model, str) else load_target.split(":", 1)[0],
        "quant_variant": quant_variant.strip() if isinstance(quant_variant, str) else None,
        "load_target": load_target.strip(),
        "args": args,
        "dependencies": dependencies,
        "variants": variants,
        "default_variant": default_variant,
        "request_profile": normalize_request_profile(payload.get("request_profile")),
        "request_profiles": normalize_virtual_profiles(payload.get("request_profiles")),
        "launch_env": launch_env,
        "vision_device": vision_device,
        "vllm_patches": patches,
    }
    return record


def normalize_backend_defaults(payload: Any) -> dict[str, dict[str, Any]]:
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise ValueError("backend_defaults must be a YAML mapping")
    normalized: dict[str, dict[str, Any]] = {}
    for backend, config in payload.items():
        if backend not in SUPPORTED_BACKENDS:
            raise ValueError(f"unknown backend default '{backend}'")
        if not isinstance(config, dict):
            raise ValueError(f"backend_defaults.{backend} must be a mapping")
        normalized[backend] = {
            **config,
            "args": normalize_args(config.get("args"), backend, f"backend_defaults.{backend}.args"),
        }
    return normalized


def merge_backend_defaults(defaults: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    return {
        **defaults,
        **record,
        "args": {**(defaults.get("args") or {}), **(record.get("args") or {})},
    }


def served_names(record: dict[str, Any]) -> list[str]:
    return [record["name"]]
