"""Validate declarative policy and resolve it once, without scheduling work."""

from __future__ import annotations

import math
from collections.abc import Mapping
from copy import deepcopy
from typing import Any

POLICY_KEYS = frozenset({"gpu_ids", "offload_modes", "memory", "scheduling_policy"})
_MEMORY_KEYS = frozenset(
    {
        "estimates",
        "service_budget_gib",
        "sharing_margin_gib",
        "calibration_operations",
        "exclusivity",
        "concurrency",
        "require_explicit_budget",
    }
)


# audit: purpose=config.validate; effects=pure; role=internal
def _mapping(value: Any, key: str) -> dict[str, Any]:
    if not isinstance(value, Mapping) or any(not isinstance(k, str) for k in value):
        raise ValueError(f"{key} must be a mapping with string keys")
    return dict(value)


# audit: purpose=config.validate; effects=pure; role=internal
def _gpu_id(value: Any, key: str) -> str:
    if not isinstance(value, str) or not value.strip() or value.strip().isdecimal():
        raise ValueError(f"{key} requires stable GPU identifiers, not numeric indices")
    return value.strip()


# audit: purpose=config.validate; effects=pure; role=shared-helper
def normalize_paths(value: Any) -> dict[str, str]:
    paths = _mapping(value, "paths")
    if any(
        not key.strip() or not isinstance(path, str) or not path.strip()
        for key, path in paths.items()
    ):
        raise ValueError("paths must be a mapping of non-empty strings")
    return paths


# audit: purpose=config.validate; effects=pure; role=internal
def _names(value: Any, key: str, *, gpu: bool = False) -> list[str]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{key} must be a list")  # noqa: TRY004 - configuration errors use ValueError.
    result = []
    for item in value:
        if gpu:
            item = _gpu_id(item, key)
        elif not isinstance(item, str) or not item.strip():
            raise ValueError(f"{key} must contain non-empty strings")
        else:
            item = item.strip()
        if item in result:
            raise ValueError(f"{key} contains duplicate {item!r}")
        result.append(item)
    return result


# audit: purpose=config.validate; effects=pure; role=internal
def _gib(value: Any, key: str, *, unknown: bool = False) -> float | None:
    if value is None and unknown:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{key} must be a finite, non-negative GiB value")
    return float(value)


# audit: purpose=config.validate; effects=pure; role=internal
def _integer(value: Any, key: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{key} must be an integer >= {minimum}")
    return value


# audit: purpose=config.validate; effects=pure; role=internal
def _gpu_estimates(value: Any, key: str, *, unknown: bool) -> dict[str, float | None]:
    result = {}
    for gpu, amount in _mapping(value, key).items():
        identifier = _gpu_id(gpu, key)
        if identifier in result:
            raise ValueError(f"{key} contains duplicate GPU identifier {identifier!r}")
        result[identifier] = _gib(amount, f"{key}.{gpu}", unknown=unknown)
    return result


# audit: purpose=config.validate; effects=unknown; role=shared-helper
def normalize_policy(
    layer: Mapping[str, Any], *, backend: Any = None
) -> dict[str, Any]:
    """Validate only declared fields; missing fields continue to inherit.

    Estimates use state keys startup/idle/active/resume or offloaded:<mode> and
    resume:<mode>, each containing a mapping of stable GPU IDs to GiB. None is
    an explicit unknown estimate, not an instruction to inherit a known value.
    """
    layer = _mapping(layer, "settings")
    result: dict[str, Any] = {}
    if "gpu_ids" in layer:
        result["gpu_ids"] = _names(layer["gpu_ids"], "gpu_ids", gpu=True)
    modes = layer.get("offload_modes")
    if "offload_modes" not in layer and "sleep_level" in layer:
        level = layer["sleep_level"]
        if level is None:
            level = 0
        _integer(level, "sleep_level")
        if level == 0:
            modes = []
        elif hook := getattr(backend, "legacy_offload_modes", None):
            modes = hook(level)
        elif backend is not None:
            raise ValueError(
                f"sleep_level is not supported by the {getattr(backend, 'NAME', 'selected')} backend"
            )
    if modes is not None or "offload_modes" in layer:
        result["offload_modes"] = _names(modes, "offload_modes")
        if backend is not None:
            unsupported = set(result["offload_modes"]) - set(
                getattr(backend, "OFFLOAD_MODES", ())
            )
            if unsupported:
                raise ValueError(
                    f"unsupported offload_modes: {', '.join(sorted(unsupported))}"
                )
    if "scheduling_policy" in layer:
        policy = layer["scheduling_policy"]
        if policy not in ("fair", "resident-first"):
            raise ValueError("scheduling_policy must be fair or resident-first")
        result["scheduling_policy"] = policy
    if "memory" not in layer:
        return result
    memory = _mapping(layer["memory"], "memory")
    unknown = set(memory) - _MEMORY_KEYS
    if unknown:
        raise ValueError(f"unknown memory settings: {', '.join(sorted(unknown))}")
    normalized: dict[str, Any] = {}
    if "require_explicit_budget" in memory:
        required = memory["require_explicit_budget"]
        if not isinstance(required, bool) or (
            backend is not None
            and required != getattr(backend, "REQUIRE_EXPLICIT_BUDGET", False)
        ):
            raise ValueError(
                "memory.require_explicit_budget is a backend capability and cannot be overridden"
            )
        normalized["require_explicit_budget"] = required
    if "estimates" in memory:
        estimates = {}
        for state, amounts in _mapping(memory["estimates"], "memory.estimates").items():
            kind, separator, mode = state.partition(":")
            if state not in {"startup", "idle", "active", "resume"}:
                if kind not in {"offloaded", "resume"} or not separator or not mode:
                    raise ValueError(f"unknown memory estimate state {state!r}")
                if backend is not None and mode not in getattr(
                    backend, "OFFLOAD_MODES", ()
                ):
                    raise ValueError(f"unsupported memory estimate mode {mode!r}")
            estimates[state] = _gpu_estimates(
                amounts, f"memory.estimates.{state}", unknown=True
            )
        normalized["estimates"] = estimates
    if "service_budget_gib" in memory:
        normalized["service_budget_gib"] = _gpu_estimates(
            memory["service_budget_gib"],
            "memory.service_budget_gib",
            unknown=False,
        )
    if "sharing_margin_gib" in memory:
        normalized["sharing_margin_gib"] = _gib(
            memory["sharing_margin_gib"], "memory.sharing_margin_gib"
        )
    if "calibration_operations" in memory:
        normalized["calibration_operations"] = _integer(
            memory["calibration_operations"], "memory.calibration_operations"
        )
    if "exclusivity" in memory:
        if memory["exclusivity"] not in ("none", "gpu", "manager"):
            raise ValueError("memory.exclusivity must be none, gpu, or manager")
        normalized["exclusivity"] = memory["exclusivity"]
    if "concurrency" in memory:
        value = memory["concurrency"]
        normalized["concurrency"] = (
            None if value is None else _integer(value, "memory.concurrency", 1)
        )
    result["memory"] = normalized
    return result


# audit: purpose=config.resolve; effects=pure; role=internal
def _merge(base: dict[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in overrides.items():
        previous = result.get(key)
        result[key] = (
            _merge(previous, value)
            if isinstance(previous, dict) and isinstance(value, Mapping)
            else deepcopy(value)
        )
    return result


# audit: purpose=config.resolve; effects=unknown; role=shared-helper
def resolve_policy(*layers: Mapping[str, Any], backend: Any) -> dict[str, Any]:
    """Return one independent effective policy, from least to most specific."""
    result: dict[str, Any] = {
        "gpu_ids": [],
        "offload_modes": [],
        "scheduling_policy": "fair",
        "memory": {
            "estimates": {},
            "service_budget_gib": {},
            "require_explicit_budget": getattr(
                backend, "REQUIRE_EXPLICIT_BUDGET", False
            ),
            "sharing_margin_gib": 2.0,
            "calibration_operations": 3,
            "exclusivity": "none",
            "concurrency": getattr(backend, "DEFAULT_CONCURRENCY", None),
        },
    }
    for layer in layers:
        result = _merge(result, normalize_policy(layer, backend=backend))
    result["gpu_ids"] = tuple(result["gpu_ids"])
    result["offload_modes"] = tuple(result["offload_modes"])
    return result


# audit: purpose=config.validate; effects=pure; role=shared-helper
def normalize_manager_settings(
    value: Mapping[str, Any], *, legacy: bool = False
) -> dict[str, Any]:
    """Validate manager preferences, keeping policy partial for inheritance."""
    result = _mapping(value, "manager settings")
    for key, default in {
        "api_model_switching": not legacy,
        "autoload": legacy,
        "pull_on_load": True,
    }.items():
        option = result.get(key, default)
        if not isinstance(option, bool):
            raise ValueError(f"{key} must be a boolean")  # noqa: TRY004 - public schema error contract.
        result[key] = option
    model = result.get("default_model")
    if model is not None and (not isinstance(model, str) or not model.strip()):
        raise ValueError("default_model must be a non-empty selector or null")
    result["default_model"] = model
    limit = result.get("parked_model_limit")
    result["parked_model_limit"] = _integer(
        0 if limit is None else limit, "parked_model_limit"
    )
    result.update(normalize_policy(value))
    if "paths" in value:
        result["paths"] = normalize_paths(value["paths"])
    return result
