from __future__ import annotations

import pytest

from inference_manager.schemas import (
    normalize_backend_defaults,
    normalize_model_payload,
    normalize_parked_model_limit,
)


def payload(**overrides):
    value = {
        "name": "test-model",
        "backend": "vllm",
        "load_target": "example/model",
        "args": {"max-model-len": 2048},
    }
    value.update(overrides)
    return value


def test_model_requires_explicit_backend() -> None:
    with pytest.raises(ValueError, match="backend must"):
        normalize_model_payload({"name": "model", "load_target": "model.gguf"})


def test_native_args_preserve_values_without_translation() -> None:
    args = {
        "max-model-len": "auto",
        "some-flag": True,
        "disabled": False,
        "diffusion-config": {"canvas_length": 256},
        "lora-modules": ["one", "two"],
    }
    assert normalize_model_payload(payload(args=args))["args"] == args


@pytest.mark.parametrize("key", ["--max-model-len", "max_model_len"])
def test_native_arg_names_must_be_exact(key: str) -> None:
    with pytest.raises(ValueError, match="exact hyphenated"):
        normalize_model_payload(payload(args={key: 1}))


@pytest.mark.parametrize(
    ("backend", "key"),
    [
        ("vllm", "model"),
        ("vllm", "host"),
        ("vllm", "served-model-name"),
        ("vllm", "api-key"),
        ("llama.cpp", "model"),
        ("llama.cpp", "alias"),
        ("llama.cpp", "api-key"),
    ],
)
def test_manager_owned_args_are_rejected(backend: str, key: str) -> None:
    with pytest.raises(ValueError, match="manager-owned"):
        normalize_model_payload(payload(backend=backend, args={key: "bad"}))


def test_backend_defaults_use_native_args() -> None:
    defaults = normalize_backend_defaults(
        {
            "vllm": {
                "vision_device": "cpu",
                "sleep_level": 1,
                "args": {"max-num-seqs": 8},
            },
            "llama.cpp": {"args": {"gpu-layers": "auto"}},
        }
    )
    assert defaults["vllm"]["args"] == {"max-num-seqs": 8}
    assert defaults["vllm"]["vision_device"] == "cpu"
    assert defaults["vllm"]["sleep_level"] == 1
    assert defaults["llama.cpp"]["args"] == {"gpu-layers": "auto"}

    with pytest.raises(ValueError, match="not supported by the llama.cpp backend"):
        normalize_backend_defaults({"llama.cpp": {"sleep_level": 1}})


def test_sleep_level_is_validated_for_its_backend() -> None:
    assert normalize_model_payload(payload(sleep_level=2))["sleep_level"] == 2
    assert (
        normalize_model_payload(payload(backend="llama.cpp", sleep_level=0))[
            "sleep_level"
        ]
        == 0
    )
    with pytest.raises(ValueError, match="not supported by the llama.cpp backend"):
        normalize_model_payload(payload(backend="llama.cpp", sleep_level=1))


@pytest.mark.parametrize("value", [True, -1, 3, 1.0, "1"])
def test_invalid_sleep_level_is_rejected(value: object) -> None:
    with pytest.raises(ValueError, match="sleep_level"):
        normalize_model_payload(payload(sleep_level=value))


@pytest.mark.parametrize("value", [True, -1, 1.0, "1"])
def test_invalid_parked_model_limit_is_rejected(value: object) -> None:
    with pytest.raises(ValueError, match="parked_model_limit"):
        normalize_parked_model_limit(value)


def test_parked_model_limit_defaults_to_zero() -> None:
    assert normalize_parked_model_limit(None) == 0


def test_request_profiles_are_preserved_and_validated() -> None:
    request_profile = {
        "parameters": {"temperature": 1.0},
        "subprofiles": [
            {
                "conditions": {"chat_template_kwargs.enable_thinking": False},
                "parameters": {"temperature": 0.7},
            }
        ],
    }
    virtual = {"fim": {"endpoint": "completions", "fim": True}}
    record = normalize_model_payload(
        payload(request_profile=request_profile, request_profiles=virtual)
    )
    assert record["request_profile"] == request_profile
    assert record["request_profiles"] == virtual


def test_cpu_vision_uses_native_limits() -> None:
    record = normalize_model_payload(payload(vision_device="cpu"))

    assert record["args"]["enable-mm-embeds"] is True
    assert record["args"]["language-model-only"] is False
    assert record["args"]["limit-mm-per-prompt"] == {"image": 0, "video": 0}
    assert record["vision_device"] == "cpu"
    assert not record.get("monkey_patches")
    assert "INFERENCE_MANAGER_PATCHES" not in record["launch_env"]


def test_legacy_vllm_patch_selection_requires_migration() -> None:
    with pytest.raises(ValueError, match="migrate-config"):
        normalize_model_payload(payload(vllm_patches=["arbitrary_code"]))


@pytest.mark.parametrize("path", ["../patch.py", "/patch.py", "patch-name"])
def test_patch_paths_must_be_explicit_and_relative(path: str) -> None:
    with pytest.raises(ValueError, match="monkey.patch|relative|path"):
        normalize_model_payload(payload(monkey_patches=[{"paths": [path]}]))


@pytest.mark.parametrize("key", ["INFERENCE_MANAGER_PATCHES", "INFERENCE_MANAGER_LAUNCH_KEY"])
def test_manager_env_cannot_be_injected_through_launch_env(key: str) -> None:
    with pytest.raises(ValueError, match=f"manager-owned {key}"):
        normalize_model_payload(payload(launch_env={key: "spoofed"}))


def test_model_less_capability_is_explicit_and_cannot_be_forged() -> None:
    from types import SimpleNamespace

    fake = SimpleNamespace(RESERVED_ARGS=frozenset())
    service = {"name": "worker", "backend": "fake"}
    with pytest.raises(ValueError, match="load_target is required"):
        normalize_model_payload({**service, "_model_less": True}, {"fake": fake})
    fake.MODEL_REQUIRED = False
    record = normalize_model_payload(service, {"fake": fake})
    assert record["load_target"] == ""
    assert record["source_model"] is None
    assert record["_model_less"] is True
    normalized_again = normalize_model_payload(record, {"fake": fake})
    assert normalized_again["load_target"] == ""
    assert normalized_again["_model_less"] is True


@pytest.mark.parametrize("backend", ["vllm", "llama.cpp"])
def test_model_backends_still_require_a_target(backend: str) -> None:
    with pytest.raises(ValueError, match="load_target is required"):
        normalize_model_payload({"name": "model", "backend": backend})


def test_comfyui_accepts_service_configuration_without_model() -> None:
    record = normalize_model_payload({"name": "images", "backend": "comfyui"})
    assert record["_model_less"] is True
    assert record["load_target"] == ""
    with pytest.raises(ValueError, match="quant_variant"):
        normalize_model_payload(
            {"name": "images", "backend": "comfyui", "quant_variant": "Q4_K_M"}
        )
