from __future__ import annotations

import json
from typing import Any


SUPPORTED_KV_CACHE_DTYPES = {
    "auto",
    "float16",
    "bfloat16",
    "fp8",
    "fp8_e4m3",
    "fp8_e5m2",
    "int8_per_token_head",
    "fp8_per_token_head",
    "turboquant_k8v4",
    "turboquant_4bit_nc",
    "turboquant_k3v4_nc",
    "turboquant_3bit_nc",
    "nvfp4",
}
SUPPORTED_KV_CACHE_LAYOUTS = {"HND", "NHD"}
DEFAULT_MODEL_NAME = "__defaults__"
DEFAULT_LOAD_TARGET = "__defaults__/model"

NVFP4_REQUIRED_ATTENTION_BACKEND = "FLASHINFER"
NVFP4_REQUIRED_KV_CACHE_LAYOUT = "HND"


def optional_int(payload: dict[str, Any], key: str) -> int | None:
    value = payload.get(key)
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be an integer") from exc


def optional_float(payload: dict[str, Any], key: str) -> float | None:
    value = payload.get(key)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be a number") from exc


def optional_fraction(payload: dict[str, Any], key: str) -> float | None:
    value = optional_float(payload, key)
    if value is None:
        return None
    if not 0 < value <= 1:
        raise ValueError(f"{key} must be greater than 0 and at most 1")
    return value


def optional_str(payload: dict[str, Any], key: str) -> str | None:
    value = payload.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string when provided")
    return value.strip()


def optional_json_text(payload: dict[str, Any], key: str) -> str | None:
    value = payload.get(key)
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError(f"{key} must be a JSON string or object when provided")
        return stripped
    if isinstance(value, (dict, list)):
        return json.dumps(value)
    raise ValueError(f"{key} must be a JSON string or object when provided")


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


def optional_bool(payload: dict[str, Any], key: str, default: bool = False) -> bool:
    value = payload.get(key, default)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def normalize_backend_name(value: str | None) -> str | None:
    return value.upper().replace("-", "_") if value else None


def normalize_kv_cache_layout(value: str | None) -> str | None:
    layout = value.upper() if value else None
    if layout is not None and layout not in SUPPORTED_KV_CACHE_LAYOUTS:
        allowed = ", ".join(sorted(SUPPORTED_KV_CACHE_LAYOUTS))
        raise ValueError(f"kv_cache_layout must be one of: {allowed}")
    return layout


def apply_kv_cache_constraints(record: dict[str, Any]) -> dict[str, Any]:
    if record.get("kv_cache_dtype") != "nvfp4":
        return record

    attention_backend = normalize_backend_name(record.get("attention_backend"))
    kv_cache_layout = normalize_kv_cache_layout(record.get("kv_cache_layout"))

    if attention_backend and attention_backend != NVFP4_REQUIRED_ATTENTION_BACKEND:
        raise ValueError(
            "kv_cache_dtype=nvfp4 requires attention_backend=FLASHINFER; "
            f"got {record.get('attention_backend')}"
        )
    if kv_cache_layout and kv_cache_layout != NVFP4_REQUIRED_KV_CACHE_LAYOUT:
        raise ValueError(
            "kv_cache_dtype=nvfp4 requires kv_cache_layout=HND; "
            f"got {record.get('kv_cache_layout')}"
        )

    record["attention_backend"] = NVFP4_REQUIRED_ATTENTION_BACKEND
    record["kv_cache_layout"] = NVFP4_REQUIRED_KV_CACHE_LAYOUT
    return record


def normalize_model_payload(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("payload must be a JSON object")

    name = payload.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name is required")

    source_model = payload.get("source_model")
    quant_variant = payload.get("quant_variant")
    load_target = payload.get("load_target")
    if load_target is None:
        if source_model and quant_variant:
            load_target = f"{source_model}:{quant_variant}"
        elif source_model:
            load_target = source_model

    if not isinstance(load_target, str) or not load_target.strip():
        raise ValueError("load_target is required")
    if source_model is not None and (not isinstance(source_model, str) or not source_model.strip()):
        raise ValueError("source_model must be a non-empty string when provided")
    if quant_variant is not None and (not isinstance(quant_variant, str) or not quant_variant.strip()):
        raise ValueError("quant_variant must be a non-empty string when provided")

    tokenizer = optional_str(payload, "tokenizer")

    dtype = payload.get("dtype", "auto")
    if not isinstance(dtype, str) or not dtype.strip():
        raise ValueError("dtype must be a non-empty string")

    quantization = optional_str(payload, "quantization")
    kv_cache_dtype = optional_str(payload, "kv_cache_dtype")
    if kv_cache_dtype is not None and kv_cache_dtype not in SUPPORTED_KV_CACHE_DTYPES:
        allowed = ", ".join(sorted(SUPPORTED_KV_CACHE_DTYPES))
        raise ValueError(f"kv_cache_dtype must be one of: {allowed}")
    kv_cache_layout = normalize_kv_cache_layout(optional_str(payload, "kv_cache_layout"))
    attention_backend = normalize_backend_name(optional_str(payload, "attention_backend"))
    moe_backend = optional_str(payload, "moe_backend")
    reasoning_parser = optional_str(payload, "reasoning_parser")
    tool_call_parser = optional_str(payload, "tool_call_parser")
    speculative_config = payload.get("speculative_config")
    if speculative_config is not None and not isinstance(speculative_config, (dict, list, str)):
        raise ValueError("speculative_config must be a JSON object, array, or string when provided")
    vllm_args = optional_object(payload, "vllm_args") or {}
    hf_overrides = optional_json_text(payload, "hf_overrides")
    diffusion_config = optional_json_text(payload, "diffusion_config")
    if hf_overrides is not None:
        vllm_args = dict(vllm_args)
        vllm_args.setdefault("hf-overrides", hf_overrides)
    if diffusion_config is not None:
        vllm_args = dict(vllm_args)
        vllm_args.setdefault("diffusion-config", diffusion_config)

    trust_remote_code = optional_bool(payload, "trust_remote_code")
    enable_prefix_caching = optional_bool(payload, "enable_prefix_caching")
    enable_chunked_prefill = optional_bool(payload, "enable_chunked_prefill")
    async_scheduling = optional_bool(payload, "async_scheduling")
    enable_expert_parallel = optional_bool(payload, "enable_expert_parallel")
    enforce_eager = optional_bool(payload, "enforce_eager")

    max_model_len_value = payload.get("max_model_len", "auto")
    if isinstance(max_model_len_value, str) and max_model_len_value.strip().lower() == "auto":
        max_model_len: int | str = "auto"
    else:
        try:
            max_model_len = int(max_model_len_value)
        except (TypeError, ValueError) as exc:
            raise ValueError("max_model_len must be an integer or 'auto'") from exc

    max_num_seqs = optional_int(payload, "max_num_seqs")
    max_num_batched_tokens = optional_int(payload, "max_num_batched_tokens")
    gpu_memory_utilization = optional_fraction(payload, "gpu_memory_utilization")
    gpu_memory_budget_gb = optional_float(payload, "gpu_memory_budget_gb")
    if gpu_memory_budget_gb is not None and gpu_memory_budget_gb <= 0:
        raise ValueError("gpu_memory_budget_gb must be greater than 0")
    kv_cache_memory_gb = optional_float(payload, "kv_cache_memory_gb")
    if kv_cache_memory_gb is not None and kv_cache_memory_gb <= 0:
        raise ValueError("kv_cache_memory_gb must be greater than 0")
    record = {
        "name": name.strip(),
        "source_model": source_model.strip() if isinstance(source_model, str) else None,
        "quant_variant": quant_variant.strip() if isinstance(quant_variant, str) else None,
        "load_target": load_target.strip(),
        "tokenizer": tokenizer,
        "dtype": dtype.strip(),
        "max_model_len": max_model_len,
        "max_num_seqs": max_num_seqs,
        "max_num_batched_tokens": max_num_batched_tokens,
        "gpu_memory_utilization": gpu_memory_utilization,
        "gpu_memory_budget_gb": gpu_memory_budget_gb,
        "kv_cache_memory_gb": kv_cache_memory_gb,
        "quantization": quantization.strip() if isinstance(quantization, str) else None,
        "kv_cache_dtype": kv_cache_dtype.strip() if isinstance(kv_cache_dtype, str) else None,
        "kv_cache_layout": kv_cache_layout.strip() if isinstance(kv_cache_layout, str) else None,
        "attention_backend": attention_backend,
        "moe_backend": moe_backend,
        "enable_prefix_caching": enable_prefix_caching,
        "enable_chunked_prefill": enable_chunked_prefill,
        "async_scheduling": async_scheduling,
        "enable_expert_parallel": enable_expert_parallel,
        "enforce_eager": enforce_eager,
        "reasoning_parser": reasoning_parser,
        "tool_call_parser": tool_call_parser,
        "speculative_config": speculative_config,
        "vllm_args": vllm_args,
        "launch_env": optional_env_object(payload, "launch_env") or {},
        "trust_remote_code": trust_remote_code,
        "cache_paths": list(payload.get("cache_paths", [])),
    }
    record = apply_kv_cache_constraints(record)
    if record["source_model"] is None:
        record["source_model"] = record["load_target"].split(":", 1)[0]
    return record


def normalize_model_defaults(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("defaults must be a YAML mapping")
    synthetic = {
        "name": DEFAULT_MODEL_NAME,
        "load_target": DEFAULT_LOAD_TARGET,
    }
    synthetic.update(payload)
    normalized = normalize_model_payload(synthetic)
    excluded = {
        "name",
        "source_model",
        "quant_variant",
        "load_target",
        "cache_paths",
    }
    return {key: value for key, value in normalized.items() if key not in excluded and key in payload}


def served_names(record: dict[str, Any]) -> list[str]:
    return [record["name"]]
