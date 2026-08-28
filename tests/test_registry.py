from __future__ import annotations

import json

import pytest
import yaml

from llm_control.checkpoint_manifest import write_checkpoint_manifest
from llm_control.registry import Registry, RegistryError


def test_default_model_is_resolved_from_models_yaml(tmp_path) -> None:
    models_path = tmp_path / "models.yaml"
    models_path.write_text(
        yaml.safe_dump(
            {
                "default_model": "example",
                "backend_defaults": {"vllm": {"args": {"max-num-seqs": 4}}},
                "models": {
                    "example": {
                        "backend": "vllm",
                        "load_target": "org/example",
                    }
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    name, record = Registry(models_path, tmp_path / "cache").default()

    assert name == "example"
    assert record is not None
    assert record["args"]["max-num-seqs"] == 4


def test_unknown_default_model_fails_closed(tmp_path) -> None:
    models_path = tmp_path / "models.yaml"
    models_path.write_text("default_model: missing\nmodels: {}\n", encoding="utf-8")

    with pytest.raises(RegistryError, match="unknown default model"):
        Registry(models_path, tmp_path / "cache").default()


def test_yaml_active_model_is_ignored_and_state_is_stored_separately(tmp_path) -> None:
    models_path = tmp_path / "models.yaml"
    state_path = tmp_path / "run" / "control-state.json"
    cache_root = tmp_path / "hf-cache"
    models_path.write_text(
        yaml.safe_dump(
            {
                "active_model": "yaml-state-must-be-ignored",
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
    assert registry.load()["active_model"] is None
    registry.set_active("example")

    assert registry.load()["active_model"] == "example"
    assert json.loads(state_path.read_text(encoding="utf-8")) == {"active_model": "example"}
    assert yaml.safe_load(models_path.read_text(encoding="utf-8"))["active_model"] == "yaml-state-must-be-ignored"


def test_models_inherit_defaults_and_can_override(tmp_path) -> None:
    models_path = tmp_path / "models.yaml"
    cache_root = tmp_path / "hf-cache"
    models_path.write_text(
        yaml.safe_dump(
            {
                "backend_defaults": {"vllm": {
                    "vision_device": "cpu",
                    "args": {
                        "kv-cache-dtype": "fp8_e4m3", "max-num-seqs": 32,
                        "max-num-batched-tokens": 8192, "gpu-memory-utilization": 0.8,
                        "enable-prefix-caching": True, "enable-chunked-prefill": True,
                    },
                }},
                "models": {
                    "base": {
                        "backend": "vllm",
                        "load_target": "org/base",
                        "args": {"max-model-len": 32768},
                    },
                    "large": {
                        "backend": "vllm",
                        "load_target": "org/large",
                        "vision_device": None,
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
        "language-model-only": False, "enable-mm-embeds": True,
        "limit-mm-per-prompt": {"image": 0, "video": 0},
    }
    assert large["args"]["max-num-seqs"] == 2
    assert large["args"]["enable-chunked-prefill"] is False
    assert base["vision_device"] == "cpu"
    assert large["vision_device"] is None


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


def test_save_drops_generated_state(tmp_path) -> None:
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
                }
            },
        }
    )

    saved = yaml.safe_load(models_path.read_text(encoding="utf-8"))
    assert saved["backend_defaults"]["vllm"]["args"] == {"kv-cache-dtype": "fp8_e4m3", "max-num-seqs": 32}
    assert "active_model" not in saved
    assert "name" not in saved["models"]["example"]


def test_remove_default_model_clears_default(tmp_path) -> None:
    models_path = tmp_path / "models.yaml"
    models_path.write_text(
        yaml.safe_dump({
            "default_model": "example",
            "models": {"example": {"backend": "vllm", "load_target": "org/example"}},
        }),
        encoding="utf-8",
    )
    registry = Registry(models_path, tmp_path / "cache")

    registry.remove_model("example")

    assert registry.load()["default_model"] is None
    assert registry.load()["models"] == {}
    assert not models_path.with_suffix(".yaml.tmp").exists()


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


def test_response_payload_recognizes_absolute_local_model(tmp_path) -> None:
    model_path = tmp_path / "pruned"
    model_path.mkdir()
    (model_path / "model.safetensors").write_bytes(b"weights")
    write_checkpoint_manifest(model_path, model="pruned", snapshot_path=model_path)
    models_path = tmp_path / "models.yaml"
    models_path.write_text(
        yaml.safe_dump({"models": {"pruned": {
            "backend": "vllm", "load_target": str(model_path),
        }}}),
        encoding="utf-8",
    )

    record = Registry(models_path, tmp_path / "hf-cache").response_payload()["models"][0]

    assert record["cache"]["exists"] is True
    assert record["cache"]["complete"] is True
    assert record["cache"]["path"] == str(model_path)
    assert record["cache"]["bytes"] == len(b"weights") + (model_path / "hf_checkpoint_manifest.json").stat().st_size


def test_relative_local_model_resolves_from_config_directory(tmp_path) -> None:
    config_dir = tmp_path / "config"
    model_path = config_dir / "models" / "model.gguf"
    model_path.parent.mkdir(parents=True)
    model_path.write_bytes(b"weights")
    models_path = config_dir / "models.yaml"
    models_path.write_text(
        yaml.safe_dump({"models": {"local": {
            "backend": "llama.cpp", "load_target": "./models/model.gguf",
        }}}),
        encoding="utf-8",
    )

    record = Registry(models_path, tmp_path / "cache").get_model("local")

    assert record["load_target"] == str(model_path)


def test_cache_issues_distinguish_missing_local_and_remote(tmp_path) -> None:
    models_path = tmp_path / "models.yaml"
    models_path.write_text(
        yaml.safe_dump({"models": {
            "local": {"backend": "llama.cpp", "load_target": "./missing.gguf"},
            "remote": {"backend": "vllm", "load_target": "org/model"},
        }}),
        encoding="utf-8",
    )

    issues = Registry(models_path, tmp_path / "cache").cache_issues()

    assert [(item["name"], item["kind"], item["stale"]) for item in issues] == [
        ("local", "missing-local-path", True),
        ("remote", "not-downloaded", False),
    ]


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

    registry = Registry(models_path, cache_root)
    resolved = registry.resolve_request_profile("example:fim")

    assert resolved == ("example", {"endpoint": "completions", "fim": True})
    assert registry.request_model_names() == ["example", "example:fim"]
