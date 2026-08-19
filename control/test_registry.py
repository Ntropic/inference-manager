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
                        "backend": "vllm",
                        "load_target": "org/example",
                        "args": {"max-model-len": 2048},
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
                "backend_defaults": {"vllm": {"args": {
                    "kv-cache-dtype": "fp8_e4m3", "max-num-seqs": 32,
                    "max-num-batched-tokens": 8192, "gpu-memory-utilization": 0.8,
                    "enable-prefix-caching": True, "enable-chunked-prefill": True,
                }}},
                "models": {
                    "base": {
                        "backend": "vllm",
                        "load_target": "org/base",
                        "args": {"max-model-len": 32768},
                    },
                    "large": {
                        "backend": "vllm",
                        "load_target": "org/large",
                        "args": {"max-model-len": 32768, "max-num-seqs": 2, "enable-chunked-prefill": False},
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

    assert base["args"] == {
        "kv-cache-dtype": "fp8_e4m3", "max-num-seqs": 32,
        "max-num-batched-tokens": 8192, "gpu-memory-utilization": 0.8,
        "enable-prefix-caching": True, "enable-chunked-prefill": True,
        "max-model-len": 32768,
    }
    assert large["args"]["max-num-seqs"] == 2
    assert large["args"]["enable-chunked-prefill"] is False


def test_model_max_len_keeps_inherited_and_model_gpu_budgets(tmp_path) -> None:
    models_path = tmp_path / "models.yaml"
    cache_root = tmp_path / "hf-cache"
    models_path.write_text(
        yaml.safe_dump(
            {
                "backend_defaults": {"vllm": {"args": {
                    "gpu-memory-utilization": 0.8, "kv-cache-dtype": "fp8_e4m3",
                }}},
                "models": {
                    "context_authoritative": {
                        "backend": "vllm",
                        "load_target": "org/context",
                        "args": {"max-model-len": 32768},
                    },
                    "model_budget": {
                        "backend": "vllm",
                        "load_target": "org/model-budget",
                        "args": {"max-model-len": 32768, "gpu-memory-utilization": 0.84},
                    },
                    "default_budget": {
                        "backend": "vllm",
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

    assert context_authoritative["args"]["gpu-memory-utilization"] == 0.8
    assert model_budget["args"]["gpu-memory-utilization"] == 0.84
    assert default_budget["args"]["gpu-memory-utilization"] == 0.8


def test_save_preserves_defaults_and_cache_paths_without_generated_state(tmp_path) -> None:
    models_path = tmp_path / "models.yaml"
    cache_root = tmp_path / "hf-cache"
    registry = Registry(models_path, cache_root)

    registry.save(
        {
            "backend_defaults": {"vllm": {"args": {"kv-cache-dtype": "fp8_e4m3", "max-num-seqs": 32}}},
            "active_model": "example",
            "models": {
                "example": {
                    "name": "example",
                    "backend": "vllm",
                    "load_target": "org/example",
                    "args": {"max-model-len": 2048},
                    "cache_paths": ["generated/cache/path"],
                }
            },
        }
    )

    saved = yaml.safe_load(models_path.read_text(encoding="utf-8"))
    assert saved["backend_defaults"]["vllm"]["args"] == {"kv-cache-dtype": "fp8_e4m3", "max-num-seqs": 32}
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
                        "backend": "vllm",
                        "load_target": "org/example",
                        "args": {"max-model-len": 2048},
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


def test_resolve_request_profile_maps_virtual_name(tmp_path) -> None:
    models_path = tmp_path / "models.yaml"
    cache_root = tmp_path / "hf-cache"
    models_path.write_text(
        yaml.safe_dump(
            {
                "models": {
                    "example": {
                        "backend": "vllm",
                        "load_target": "org/example",
                        "request_profiles": {
                            "fim": {"endpoint": "completions", "fim": True},
                        },
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    resolved = Registry(models_path, cache_root).resolve_request_profile("example:fim")

    assert resolved == ("example", {"endpoint": "completions", "fim": True})
