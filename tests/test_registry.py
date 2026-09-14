from __future__ import annotations

import json
import types

import pytest
import yaml

from inference_manager.cache import cache_summary
from inference_manager.checkpoint_manifest import write_checkpoint_manifest
from inference_manager.registry import Registry, RegistryError


def test_registry_accepts_a_discovered_python_backend(tmp_path) -> None:
    custom = types.ModuleType("custom_backend")
    custom.NAME = "custom"
    custom.RESERVED_ARGS = frozenset({"model", "host", "port"})
    custom.SLEEP_LEVELS = frozenset()
    models_path = tmp_path / "models.yaml"
    models_path.write_text(
        "models:\n  example:\n    backend: custom\n    load_target: /models/example\n",
        encoding="utf-8",
    )

    record = Registry(
        models_path, tmp_path / "cache", backends={"custom": custom}
    ).get_model("example")

    assert record["backend"] == "custom"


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
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    registry = Registry(models_path, cache_root, state_path)
    assert registry.load()["active_model"] is None
    registry.set_active("example")

    assert registry.load()["active_model"] == "example"
    assert json.loads(state_path.read_text(encoding="utf-8")) == {
        "active_model": "example"
    }
    assert (
        yaml.safe_load(models_path.read_text(encoding="utf-8"))["active_model"]
        == "yaml-state-must-be-ignored"
    )


def test_models_inherit_defaults_and_can_override(tmp_path) -> None:
    models_path = tmp_path / "models.yaml"
    cache_root = tmp_path / "hf-cache"
    models_path.write_text(
        yaml.safe_dump(
            {
                "backend_defaults": {
                    "vllm": {
                        "vision_device": "cpu",
                        "args": {
                            "kv-cache-dtype": "fp8_e4m3",
                            "max-num-seqs": 32,
                            "max-num-batched-tokens": 8192,
                            "gpu-memory-utilization": 0.8,
                            "enable-prefix-caching": True,
                            "enable-chunked-prefill": True,
                        },
                    }
                },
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
                        "args": {
                            "max-model-len": 32768,
                            "max-num-seqs": 2,
                            "enable-chunked-prefill": False,
                        },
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
        "kv-cache-dtype": "fp8_e4m3",
        "max-num-seqs": 32,
        "max-num-batched-tokens": 8192,
        "gpu-memory-utilization": 0.8,
        "enable-prefix-caching": True,
        "enable-chunked-prefill": True,
        "max-model-len": 32768,
        "language-model-only": False,
        "enable-mm-embeds": True,
        "limit-mm-per-prompt": {"image": 0, "video": 0},
    }
    assert large["args"]["max-num-seqs"] == 2
    assert large["args"]["enable-chunked-prefill"] is False
    assert base["vision_device"] == "cpu"
    assert large["vision_device"] is None


def test_sleep_level_precedence_is_default_then_model_then_variant(tmp_path) -> None:
    models_path = tmp_path / "models.yaml"
    models_path.write_text(
        yaml.safe_dump(
            {
                "backend_defaults": {"vllm": {"sleep_level": 1}},
                "models": {
                    "inherited": {
                        "backend": "vllm",
                        "load_target": "org/inherited",
                    },
                    "overridden": {
                        "backend": "vllm",
                        "load_target": "org/overridden",
                        "sleep_level": 2,
                        "variants": {
                            "inherited": {"args": {"max-num-seqs": 1}},
                            "disabled": {
                                "sleep_level": 0,
                                "args": {"max-num-seqs": 1},
                            },
                        },
                    },
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    registry = Registry(models_path, tmp_path / "cache")

    assert registry.get_model("inherited")["sleep_level"] == 1
    assert registry.get_model("overridden")["sleep_level"] == 2
    assert registry.get_model("overridden@inherited")["sleep_level"] == 2
    assert registry.get_model("overridden@disabled")["sleep_level"] == 0


def test_parked_model_limit_round_trips_and_is_reported(tmp_path) -> None:
    models_path = tmp_path / "models.yaml"
    registry = Registry(models_path, tmp_path / "cache")
    registry.save({"parked_model_limit": 2, "models": {}})

    assert registry.load()["parked_model_limit"] == 2
    assert registry.response_payload()["parked_model_limit"] == 2
    assert (
        yaml.safe_load(models_path.read_text(encoding="utf-8"))["parked_model_limit"]
        == 2
    )


def test_model_max_len_keeps_inherited_and_model_gpu_budgets(tmp_path) -> None:
    models_path = tmp_path / "models.yaml"
    cache_root = tmp_path / "hf-cache"
    models_path.write_text(
        yaml.safe_dump(
            {
                "backend_defaults": {
                    "vllm": {
                        "args": {
                            "gpu-memory-utilization": 0.8,
                            "kv-cache-dtype": "fp8_e4m3",
                        }
                    }
                },
                "models": {
                    "context_authoritative": {
                        "backend": "vllm",
                        "load_target": "org/context",
                        "args": {"max-model-len": 32768},
                    },
                    "model_budget": {
                        "backend": "vllm",
                        "load_target": "org/model-budget",
                        "args": {
                            "max-model-len": 32768,
                            "gpu-memory-utilization": 0.84,
                        },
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
            "backend_defaults": {
                "vllm": {"args": {"kv-cache-dtype": "fp8_e4m3", "max-num-seqs": 32}}
            },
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
    assert saved["backend_defaults"]["vllm"]["args"] == {
        "kv-cache-dtype": "fp8_e4m3",
        "max-num-seqs": 32,
    }
    assert "active_model" not in saved
    assert "name" not in saved["models"]["example"]


def test_remove_default_model_clears_default(tmp_path) -> None:
    models_path = tmp_path / "models.yaml"
    models_path.write_text(
        yaml.safe_dump(
            {
                "default_model": "example",
                "models": {
                    "example": {"backend": "vllm", "load_target": "org/example"}
                },
            }
        ),
        encoding="utf-8",
    )
    registry = Registry(models_path, tmp_path / "cache")

    registry.remove_model("example")

    assert registry.load()["default_model"] is None
    assert registry.load()["models"] == {}
    assert not models_path.with_suffix(".yaml.tmp").exists()


def test_remove_model_handles_active_and_default_variant_selectors(tmp_path) -> None:
    models_path = tmp_path / "models.yaml"
    models_path.write_text(
        yaml.safe_dump(
            {
                "default_model": "example@mtp3",
                "models": {
                    "example": {
                        "backend": "vllm",
                        "load_target": "org/example",
                        "variants": {"mtp3": {"args": {}}},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    registry = Registry(models_path, tmp_path / "cache")
    registry.set_active("example@mtp3")

    with pytest.raises(RegistryError, match="active model"):
        registry.remove_model("example")

    registry.set_active(None)
    registry.remove_model("example")
    assert registry.load()["default_model"] is None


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


def test_response_payload_requires_dependency_cache(tmp_path) -> None:
    model_path = tmp_path / "model.safetensors"
    model_path.write_bytes(b"weights")
    models_path = tmp_path / "models.yaml"
    models_path.write_text(
        yaml.safe_dump(
            {
                "models": {
                    "example": {
                        "backend": "vllm",
                        "load_target": str(model_path),
                        "dependencies": {"draft": {"source_model": "org/draft"}},
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    record = Registry(models_path, tmp_path / "cache").response_payload()["models"][0]

    assert record["cache"]["artifacts"]["model"]["complete"] is True
    assert record["cache"]["artifacts"]["dependencies"]["draft"]["complete"] is False
    assert record["cached"] is False


def test_response_payload_recognizes_absolute_local_model(tmp_path) -> None:
    model_path = tmp_path / "pruned"
    model_path.mkdir()
    (model_path / "model.safetensors").write_bytes(b"weights")
    write_checkpoint_manifest(model_path, model="pruned", snapshot_path=model_path)
    models_path = tmp_path / "models.yaml"
    models_path.write_text(
        yaml.safe_dump(
            {
                "models": {
                    "pruned": {
                        "backend": "vllm",
                        "load_target": str(model_path),
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    record = Registry(models_path, tmp_path / "hf-cache").response_payload()["models"][
        0
    ]

    assert record["cache"]["exists"] is True
    assert record["cache"]["complete"] is True
    assert record["cache"]["path"] == str(model_path)
    assert (
        record["cache"]["bytes"]
        == len(b"weights") + (model_path / "hf_checkpoint_manifest.json").stat().st_size
    )


def test_relative_local_model_resolves_from_config_directory(tmp_path) -> None:
    config_dir = tmp_path / "config"
    model_path = config_dir / "models" / "model.gguf"
    model_path.parent.mkdir(parents=True)
    model_path.write_bytes(b"weights")
    models_path = config_dir / "models.yaml"
    models_path.write_text(
        yaml.safe_dump(
            {
                "models": {
                    "local": {
                        "backend": "llama.cpp",
                        "load_target": "./models/model.gguf",
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    record = Registry(models_path, tmp_path / "cache").get_model("local")

    assert record["load_target"] == str(model_path)


def test_explicit_local_target_remains_local_with_remote_provenance(tmp_path) -> None:
    model_path = tmp_path / "derived"
    model_path.mkdir()
    models_path = tmp_path / "models.yaml"
    models_path.write_text(
        yaml.safe_dump(
            {
                "models": {
                    "derived": {
                        "backend": "vllm",
                        "source_model": "org/base",
                        "load_target": str(model_path),
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    record = Registry(models_path, tmp_path / "cache").get_model("derived")

    assert record["load_target"] == str(model_path)
    assert record["_managed_artifact"] is False
    assert cache_summary(tmp_path / "cache", record)["managed"] is False


def test_cache_issues_distinguish_missing_local_and_remote(tmp_path) -> None:
    models_path = tmp_path / "models.yaml"
    models_path.write_text(
        yaml.safe_dump(
            {
                "models": {
                    "local": {"backend": "llama.cpp", "load_target": "./missing.gguf"},
                    "remote": {"backend": "vllm", "load_target": "org/model"},
                }
            }
        ),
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


def test_registry_model_less_plugin_skips_main_artifact(tmp_path, monkeypatch) -> None:
    service = types.SimpleNamespace(
        RESERVED_ARGS=frozenset(), MODEL_REQUIRED=False, OPENAI_API=False
    )
    catalog = tmp_path / "models.yaml"
    catalog.write_text("models:\n  service:\n    backend: custom\n", encoding="utf-8")
    registry = Registry(catalog, tmp_path / "cache", backends={"custom": service})

    def unexpected(*args, **kwargs):
        raise AssertionError("service must not resolve a model artifact")

    monkeypatch.setattr("inference_manager.registry.managed_load_target", unexpected)
    record = registry.get_model("service")
    assert record["load_target"] == ""
    assert record["_model_less"] is True
    assert record["_managed_artifact"] is False
    assert registry.cache_issues() == []
    assert registry.request_model_names() == []
    assert registry.response_payload()["models"][0]["cached"] is True


def test_comfyui_legacy_checkout_is_not_a_model_artifact(tmp_path) -> None:
    catalog = tmp_path / "models.yaml"
    catalog.write_text(
        "models:\n  images:\n    backend: comfyui\n    load_target: ./ComfyUI\n",
        encoding="utf-8",
    )
    registry = Registry(catalog, tmp_path / "cache")
    record = registry.get_model("images")
    assert record["load_target"] == str(tmp_path / "ComfyUI")
    assert record["_managed_artifact"] is False
    assert registry.cache_issues() == []
