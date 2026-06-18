from __future__ import annotations

import json

import yaml

from .registry import Registry


def test_active_model_is_stored_outside_models_yaml(tmp_path) -> None:
    models_path = tmp_path / "models.yaml"
    state_path = tmp_path / "run" / "control-state.json"
    cache_root = tmp_path / "hf-cache"
    models_path.write_text(
        yaml.safe_dump(
            {
                "models": {
                    "example": {
                        "load_target": "org/example",
                        "max_model_len": 2048,
                    }
                }
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    registry = Registry(models_path, cache_root, state_path)
    registry.set_active("example")

    assert registry.load()["active_model"] == "example"
    assert json.loads(state_path.read_text(encoding="utf-8")) == {"active_model": "example"}
    assert "active_model" not in yaml.safe_load(models_path.read_text(encoding="utf-8"))


def test_models_inherit_defaults_and_can_override(tmp_path) -> None:
    models_path = tmp_path / "models.yaml"
    cache_root = tmp_path / "hf-cache"
    models_path.write_text(
        yaml.safe_dump(
            {
                "defaults": {
                    "kv_cache_dtype": "fp8_e4m3",
                    "max_num_seqs": 32,
                    "max_num_batched_tokens": 8192,
                    "gpu_memory_utilization": 0.8,
                    "enable_prefix_caching": True,
                    "enable_chunked_prefill": True,
                },
                "models": {
                    "base": {
                        "load_target": "org/base",
                        "max_model_len": 32768,
                    },
                    "large": {
                        "load_target": "org/large",
                        "max_model_len": 32768,
                        "max_num_seqs": 2,
                        "enable_chunked_prefill": False,
                    },
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    registry = Registry(models_path, cache_root)
    base = registry.get_model("base")
    large = registry.get_model("large")

    assert base["kv_cache_dtype"] == "fp8_e4m3"
    assert base["max_num_seqs"] == 32
    assert base["max_num_batched_tokens"] == 8192
    assert base["gpu_memory_utilization"] == 0.8
    assert base["enable_prefix_caching"] is True
    assert base["enable_chunked_prefill"] is True
    assert large["kv_cache_dtype"] == "fp8_e4m3"
    assert large["max_num_seqs"] == 2
    assert large["max_num_batched_tokens"] == 8192
    assert large["enable_chunked_prefill"] is False


def test_model_max_len_keeps_inherited_and_model_gpu_budgets(tmp_path) -> None:
    models_path = tmp_path / "models.yaml"
    cache_root = tmp_path / "hf-cache"
    models_path.write_text(
        yaml.safe_dump(
            {
                "defaults": {
                    "gpu_memory_utilization": 0.8,
                    "gpu_memory_budget_gb": 26,
                    "kv_cache_dtype": "fp8_e4m3",
                },
                "models": {
                    "context_authoritative": {
                        "load_target": "org/context",
                        "max_model_len": 32768,
                    },
                    "model_budget": {
                        "load_target": "org/model-budget",
                        "max_model_len": 32768,
                        "gpu_memory_utilization": 0.84,
                    },
                    "default_budget": {
                        "load_target": "org/default-budget",
                    },
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    registry = Registry(models_path, cache_root)

    context_authoritative = registry.get_model("context_authoritative")
    model_budget = registry.get_model("model_budget")
    default_budget = registry.get_model("default_budget")

    assert context_authoritative["gpu_memory_utilization"] == 0.8
    assert context_authoritative["gpu_memory_budget_gb"] == 26
    assert model_budget["gpu_memory_utilization"] == 0.84
    assert model_budget["gpu_memory_budget_gb"] == 26
    assert default_budget["gpu_memory_utilization"] == 0.8
    assert default_budget["gpu_memory_budget_gb"] == 26


def test_save_preserves_defaults_and_cache_paths_without_generated_state(tmp_path) -> None:
    models_path = tmp_path / "models.yaml"
    cache_root = tmp_path / "hf-cache"
    registry = Registry(models_path, cache_root)

    registry.save(
        {
            "defaults": {"kv_cache_dtype": "fp8_e4m3", "max_num_seqs": 32},
            "active_model": "example",
            "models": {
                "example": {
                    "name": "example",
                    "load_target": "org/example",
                    "max_model_len": 2048,
                    "cache_paths": ["generated/cache/path"],
                }
            },
        }
    )

    saved = yaml.safe_load(models_path.read_text(encoding="utf-8"))
    assert saved["defaults"] == {"kv_cache_dtype": "fp8_e4m3", "max_num_seqs": 32}
    assert "active_model" not in saved
    assert "name" not in saved["models"]["example"]
    assert saved["models"]["example"]["cache_paths"] == ["generated/cache/path"]


def test_response_payload_adds_served_names_from_model_name(tmp_path) -> None:
    models_path = tmp_path / "models.yaml"
    cache_root = tmp_path / "hf-cache"
    models_path.write_text(
        yaml.safe_dump(
            {
                "models": {
                    "example": {
                        "load_target": "org/example",
                        "max_model_len": 2048,
                    }
                }
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    payload = Registry(models_path, cache_root).response_payload()

    assert payload["models"][0]["name"] == "example"
    assert payload["models"][0]["served_names"] == ["example"]
