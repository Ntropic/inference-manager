from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest

from inference_manager.backends import (
    BackendPluginError,
    _validate_plugin,
    comfyui,
    llama_cpp,
    vllm,
)
from inference_manager.schemas import normalize_backend_defaults, normalize_model_payload
from inference_manager.settings import (
    normalize_manager_settings,
    normalize_policy,
    resolve_policy,
)


def test_defaults_preserve_native_batching_and_comfy_service_limit() -> None:
    llm = resolve_policy({}, backend=vllm)
    assert llm == {
        "gpu_ids": (),
        "offload_modes": (),
        "scheduling_policy": "fair",
        "memory": {
            "estimates": {},
            "service_budget_gib": {},
            "sharing_margin_gib": 2.0,
            "calibration_operations": 3,
            "exclusivity": "none",
            "concurrency": None,
            "require_explicit_budget": False,
        },
    }
    assert resolve_policy({}, backend=comfyui)["memory"]["concurrency"] == 1
    assert normalize_policy({}) == {}
    assert "memory" not in normalize_manager_settings({})


def test_all_four_layers_resolve_without_mutation_or_lost_estimates() -> None:
    layers = [
        {
            "gpu_ids": ["GPU-A", "GPU-B"],
            "memory": {
                "estimates": {
                    "startup": {"GPU-A": 5, "GPU-B": 6},
                    "active": {"GPU-A": 12},
                },
                "sharing_margin_gib": 3,
                "calibration_operations": 5,
            },
        },
        {
            "offload_modes": ["sleep-1", "sleep-2"],
            "memory": {
                "estimates": {
                    "startup": {"GPU-A": 7},
                    "offloaded:sleep-1": {"GPU-A": 1},
                },
                "exclusivity": "gpu",
            },
        },
        {
            "gpu_ids": ["GPU-B"],
            "memory": {"estimates": {"startup": {"GPU-B": None}}, "concurrency": 4},
        },
        {
            "offload_modes": [],
            "scheduling_policy": "resident-first",
            "memory": {
                "estimates": {"resume:sleep-1": {"GPU-B": 8}},
                "sharing_margin_gib": 0,
            },
        },
    ]
    original = deepcopy(layers)
    policy = resolve_policy(*layers, backend=vllm)
    assert policy["gpu_ids"] == ("GPU-B",)
    assert policy["offload_modes"] == ()
    assert policy["scheduling_policy"] == "resident-first"
    assert policy["memory"] == {
        "estimates": {
            "startup": {"GPU-A": 7.0, "GPU-B": None},
            "active": {"GPU-A": 12.0},
            "offloaded:sleep-1": {"GPU-A": 1.0},
            "resume:sleep-1": {"GPU-B": 8.0},
        },
        "service_budget_gib": {},
        "sharing_margin_gib": 0.0,
        "calibration_operations": 5,
        "exclusivity": "gpu",
        "concurrency": 4,
        "require_explicit_budget": False,
    }
    policy["memory"]["estimates"]["active"]["GPU-A"] = 99
    assert layers == original


def test_plugin_declares_opaque_modes_and_native_defaults() -> None:
    plugin = SimpleNamespace(OFFLOAD_MODES=("hibernate",), DEFAULT_CONCURRENCY=6)
    policy = resolve_policy(
        {
            "offload_modes": ["hibernate"],
            "memory": {
                "estimates": {"offloaded:hibernate": {"vendor:device-A": 1}},
            },
        },
        backend=plugin,
    )
    assert policy["offload_modes"] == ("hibernate",)
    assert policy["memory"]["concurrency"] == 6
    with pytest.raises(ValueError, match="unsupported offload_modes"):
        resolve_policy({"offload_modes": ["sleep-1"]}, backend=plugin)


@pytest.mark.parametrize(
    "metadata",
    [
        {"OFFLOAD_MODES": ["hibernate"]},
        {"OFFLOAD_MODES": ("hibernate", "hibernate")},
        {"OFFLOAD_MODES": (None,)},
        {"DEFAULT_CONCURRENCY": True},
        {"DEFAULT_CONCURRENCY": 0},
        {"REQUIRE_EXPLICIT_BUDGET": "true"},
        {"legacy_offload_modes": 1},
        {"migrate_environment": 1},
    ],
)
def test_invalid_plugin_policy_declarations_fail_discovery(metadata) -> None:
    plugin = SimpleNamespace(
        __name__="test",
        NAME="test",
        DISPLAY_NAME="Test",
        RESERVED_ARGS=frozenset(),
        build_command=list,
        install_status=lambda: "",
        install=lambda: 0,
        **metadata,
    )
    with pytest.raises(BackendPluginError):
        _validate_plugin(plugin)


def test_explicit_service_budget_and_null_concurrency_override_plugin() -> None:
    memory = resolve_policy(
        {
            "memory": {
                "service_budget_gib": {"GPU-A": 8, "GPU-B": 4},
                "concurrency": None,
            }
        },
        backend=comfyui,
    )["memory"]
    assert memory["service_budget_gib"] == {"GPU-A": 8.0, "GPU-B": 4.0}
    assert memory["concurrency"] is None
    assert memory["require_explicit_budget"] is True


@pytest.mark.parametrize("value", [0, "GPU-A", [0], ["0"], [""], ["GPU-A", "GPU-A"]])
def test_gpu_selection_requires_unique_stable_ids(value) -> None:
    with pytest.raises(ValueError, match="gpu_ids"):
        normalize_policy({"gpu_ids": value})


@pytest.mark.parametrize(
    "memory",
    [
        [],
        {"unknown": 1},
        {"sharing_margin_gib": -1},
        {"sharing_margin_gib": True},
        {"sharing_margin_gib": float("inf")},
        {"calibration_operations": 1.5},
        {"concurrency": 0},
        {"concurrency": True},
        {"exclusivity": "global"},
        {"estimates": {"warm": {"GPU-A": 1}}},
        {"estimates": {"offloaded:": {"GPU-A": 1}}},
        {"estimates": {"active": {"GPU-A": float("nan")}}},
        {"estimates": {"active": {"0": 1}}},
        {"service_budget_gib": {"GPU-A": None}},
    ],
)
def test_invalid_memory_settings_fail_closed(memory) -> None:
    with pytest.raises(ValueError, match="memory"):
        normalize_policy({"memory": memory})


def test_legacy_levels_map_at_the_declaring_layer() -> None:
    assert resolve_policy({"sleep_level": 1}, backend=vllm)["offload_modes"] == (
        "sleep-1",
    )
    assert (
        resolve_policy({"sleep_level": 2}, {"sleep_level": 0}, backend=vllm)[
            "offload_modes"
        ]
        == ()
    )
    assert normalize_policy(
        {"sleep_level": 1, "offload_modes": ["sleep-2"]}, backend=vllm
    )["offload_modes"] == ["sleep-2"]
    assert resolve_policy({}, backend=llama_cpp)["offload_modes"] == ()


def test_entry_and_variant_schemas_preserve_partial_policy() -> None:
    record = normalize_model_payload(
        {
            "name": "example",
            "backend": "vllm",
            "load_target": "example/model",
            "memory": {"sharing_margin_gib": 1},
            "gpu_ids": ["GPU-A"],
            "variants": {
                "low": {"sleep_level": 1, "memory": {"concurrency": 2}, "gpu_ids": []}
            },
        }
    )
    assert record["memory"] == {"sharing_margin_gib": 1.0}
    assert "offload_modes" not in record
    assert record["variants"]["low"]["offload_modes"] == ["sleep-1"]
    assert record["variants"]["low"]["gpu_ids"] == []
    defaults = normalize_backend_defaults(
        {"vllm": {"memory": {"calibration_operations": 0}}}
    )
    assert defaults["vllm"]["memory"] == {"calibration_operations": 0}


def test_manager_fresh_and_legacy_loading_defaults_are_distinct() -> None:
    modern = normalize_manager_settings({})
    assert modern["api_model_switching"] is True
    assert modern["autoload"] is False
    legacy = normalize_manager_settings({}, legacy=True)
    assert legacy["api_model_switching"] is False
    assert legacy["autoload"] is True
    assert (
        normalize_manager_settings({"autoload": False}, legacy=True)["autoload"]
        is False
    )


@pytest.mark.parametrize("field", ["autoload", "api_model_switching", "pull_on_load"])
def test_manager_boolean_strings_are_not_truthy(field) -> None:
    with pytest.raises(ValueError, match=field):
        normalize_manager_settings({field: "false"})


def test_invalid_global_paths_fail_even_without_catalog_entries() -> None:
    with pytest.raises(ValueError, match="paths"):
        normalize_manager_settings({"paths": {"runtime": 3}})


def test_plugin_validation_uses_selected_config_without_leaking_context(
    tmp_path,
) -> None:
    validated = []
    plugin = SimpleNamespace(
        RESERVED_ARGS=frozenset(),
        validate_record=lambda record: validated.append(record["_config_dir"]),
    )
    record = normalize_model_payload(
        {"name": "example", "backend": "test", "load_target": "repo/model"},
        {"test": plugin},
        config_dir=tmp_path,
    )
    assert validated == [tmp_path]
    assert "_config_dir" not in record


def test_policy_round_trip_retains_derived_capability_but_cannot_override_it() -> None:
    policy = resolve_policy({}, backend=comfyui)
    assert (
        normalize_policy(policy, backend=comfyui)["memory"]["require_explicit_budget"]
        is True
    )
    with pytest.raises(ValueError, match="backend capability"):
        normalize_policy(
            {"memory": {"require_explicit_budget": False}}, backend=comfyui
        )


def test_variant_paths_and_invalid_unselected_policy_are_validated() -> None:
    payload = {
        "name": "example",
        "backend": "vllm",
        "load_target": "repo/model",
        "paths": {"source": "./source"},
        "variants": {"other": {"paths": {"runtime": "./env"}}},
    }
    record = normalize_model_payload(payload)
    assert record["paths"] == {"source": "./source"}
    assert record["variants"]["other"]["paths"] == {"runtime": "./env"}
    for invalid in (
        {"memory": {"concurrency": -1}},
        {"offload_modes": ["invalid"]},
        {"paths": {"runtime": 5}},
    ):
        payload["variants"]["other"] = invalid
        with pytest.raises(ValueError):
            normalize_model_payload(payload)
