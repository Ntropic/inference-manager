from __future__ import annotations

import pytest

from .schemas import normalize_model_payload


def nvfp4_payload(**overrides):
    payload = {
        "name": "test-model",
        "load_target": "example/nvfp4-model",
        "kv_cache_dtype": "nvfp4",
    }
    payload.update(overrides)
    return payload


def test_nvfp4_kv_cache_pins_flashinfer_hnd() -> None:
    record = normalize_model_payload(nvfp4_payload())

    assert record["attention_backend"] == "FLASHINFER"
    assert record["kv_cache_layout"] == "HND"
    assert record["enforce_eager"] is False


@pytest.mark.parametrize("backend", ["FLASH_ATTN", "TRITON_ATTN", "TURBOQUANT"])
def test_nvfp4_kv_cache_rejects_incompatible_attention_backend(backend: str) -> None:
    with pytest.raises(ValueError, match="requires attention_backend=FLASHINFER"):
        normalize_model_payload(nvfp4_payload(attention_backend=backend))


def test_nvfp4_kv_cache_rejects_non_hnd_layout() -> None:
    with pytest.raises(ValueError, match="requires kv_cache_layout=HND"):
        normalize_model_payload(nvfp4_payload(kv_cache_layout="NHD"))


def test_max_model_len_accepts_auto() -> None:
    record = normalize_model_payload(nvfp4_payload(max_model_len="auto"))

    assert record["max_model_len"] == "auto"


def test_gpu_memory_utilization_must_be_fraction() -> None:
    with pytest.raises(ValueError, match="gpu_memory_utilization"):
        normalize_model_payload(nvfp4_payload(gpu_memory_utilization=1.5))


def test_max_model_len_keeps_gpu_memory_utilization() -> None:
    record = normalize_model_payload(
        nvfp4_payload(max_model_len=32768, gpu_memory_utilization=0.9)
    )

    assert record["max_model_len"] == 32768
    assert record["gpu_memory_utilization"] == 0.9


def test_gpu_memory_budget_gb_must_be_positive() -> None:
    with pytest.raises(ValueError, match="gpu_memory_budget_gb"):
        normalize_model_payload(nvfp4_payload(gpu_memory_budget_gb=0))


def test_kv_cache_memory_gb_must_be_positive() -> None:
    with pytest.raises(ValueError, match="kv_cache_memory_gb"):
        normalize_model_payload(nvfp4_payload(kv_cache_memory_gb=0))


def test_kv_cache_memory_gb_is_preserved() -> None:
    record = normalize_model_payload(nvfp4_payload(kv_cache_memory_gb=1.5))

    assert record["kv_cache_memory_gb"] == 1.5


def test_name_is_used_as_served_name_input_key() -> None:
    record = normalize_model_payload({"name": "short", "alias": "ignored", "load_target": "provider/model"})

    assert record["name"] == "short"
    assert "alias" not in record


def test_vllm_args_accepts_key_value_mapping() -> None:
    record = normalize_model_payload(
        nvfp4_payload(
            vllm_args={
                "max-model-len": 2048,
                "some-flag": True,
                "diffusion-config": {"canvas_length": 256},
            }
        )
    )

    assert record["vllm_args"]["max-model-len"] == 2048
    assert record["vllm_args"]["some-flag"] is True
    assert record["vllm_args"]["diffusion-config"] == {"canvas_length": 256}


def test_legacy_diffusion_fields_merge_into_vllm_args() -> None:
    record = normalize_model_payload(
        nvfp4_payload(
            hf_overrides={"diffusion_sampler": "entropy_bound", "diffusion_entropy_bound": 0.1},
            diffusion_config={"canvas_length": 256},
        )
    )

    assert record["vllm_args"] == {
        "hf-overrides": '{"diffusion_sampler": "entropy_bound", "diffusion_entropy_bound": 0.1}',
        "diffusion-config": '{"canvas_length": 256}',
    }
