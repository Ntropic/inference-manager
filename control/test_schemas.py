from __future__ import annotations

import pytest

from .schemas import normalize_backend_defaults, normalize_model_payload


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
    [("vllm", "model"), ("vllm", "host"), ("vllm", "served-model-name"), ("llama.cpp", "model"), ("llama.cpp", "alias")],
)
def test_manager_owned_args_are_rejected(backend: str, key: str) -> None:
    with pytest.raises(ValueError, match="manager-owned"):
        normalize_model_payload(payload(backend=backend, args={key: "bad"}))


def test_backend_defaults_use_native_args() -> None:
    defaults = normalize_backend_defaults(
        {
            "vllm": {"vision_device": "cpu", "args": {"max-num-seqs": 8}},
            "llama.cpp": {"args": {"gpu-layers": "auto"}},
        }
    )
    assert defaults["vllm"]["args"] == {"max-num-seqs": 8}
    assert defaults["vllm"]["vision_device"] == "cpu"
    assert defaults["llama.cpp"]["args"] == {"gpu-layers": "auto"}


def test_request_profiles_are_preserved_and_validated() -> None:
    request_profile = {
        "parameters": {"temperature": 1.0},
        "subprofiles": [
            {"conditions": {"chat_template_kwargs.enable_thinking": False}, "parameters": {"temperature": 0.7}}
        ],
    }
    virtual = {"fim": {"endpoint": "completions", "fim": True}}
    record = normalize_model_payload(payload(request_profile=request_profile, request_profiles=virtual))
    assert record["request_profile"] == request_profile
    assert record["request_profiles"] == virtual


def test_vllm_patches_are_configured_and_cpu_vision_uses_native_limits() -> None:
    patches = ["native_kv_offload_safe_copy", "qwen_mtp_shared_weights"]
    record = normalize_model_payload(payload(vision_device="cpu", vllm_patches=patches))

    assert record["args"]["enable-mm-embeds"] is True
    assert record["args"]["language-model-only"] is False
    assert record["args"]["limit-mm-per-prompt"] == {"image": 0, "video": 0}
    assert record["vision_device"] == "cpu"
    assert record["vllm_patches"] == patches
    assert "VLLM_CONTROL_PATCHES" not in record["launch_env"]


def test_unknown_vllm_patch_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown vllm patch"):
        normalize_model_payload(payload(vllm_patches=["arbitrary_code"]))


@pytest.mark.parametrize("name", ["../patch", "patch.py", "patch-name"])
def test_vllm_patch_names_cannot_escape_the_config_directory(name: str) -> None:
    with pytest.raises(ValueError, match="invalid vllm patch name"):
        normalize_model_payload(payload(vllm_patches=[name]))


def test_vllm_patches_cannot_be_duplicated_or_injected_through_launch_env() -> None:
    with pytest.raises(ValueError, match="duplicate vllm patch"):
        normalize_model_payload(
            payload(vllm_patches=["qwen_mtp_shared_weights"] * 2)
        )
    with pytest.raises(ValueError, match="manager-owned VLLM_CONTROL_PATCHES"):
        normalize_model_payload(
            payload(launch_env={"VLLM_CONTROL_PATCHES": '["qwen_mtp_shared_weights"]'})
        )
