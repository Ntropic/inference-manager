from __future__ import annotations

import copy
import sys
import types
import os

import pytest
import yaml

sys.modules.setdefault(
    "huggingface_hub",
    types.SimpleNamespace(
        HfApi=object,
        hf_hub_download=lambda *args, **kwargs: None,
        snapshot_download=lambda *args, **kwargs: None,
    ),
)

from .app import apply_load_overrides
from .app import resolve_huggingface_token


def test_load_override_replaces_speculative_config() -> None:
    record = {"speculative_config": {"method": "mtp", "num_speculative_tokens": 1}}

    apply_load_overrides(record, {"speculative_config": {"method": "ngram", "prompt_lookup_max": 4}})

    assert record["speculative_config"] == {"method": "ngram", "prompt_lookup_max": 4}


@pytest.mark.parametrize("tokens", [1, 2])
def test_load_override_updates_speculative_token_count(tokens: int) -> None:
    record = {"speculative_config": {"method": "mtp", "num_speculative_tokens": 1}}

    apply_load_overrides(record, {"num_speculative_tokens": tokens})

    assert record["speculative_config"] == {"method": "mtp", "num_speculative_tokens": tokens}


def test_load_override_adds_mtp_method_for_token_only_override() -> None:
    record = {"speculative_config": None}

    apply_load_overrides(record, {"num_speculative_tokens": 2})

    assert record["speculative_config"] == {"method": "mtp", "num_speculative_tokens": 2}


def test_load_override_sets_separate_mtp_moe_backend() -> None:
    record = {"speculative_config": None, "moe_backend": "flashinfer_b12x"}

    apply_load_overrides(
        record,
        {
            "num_speculative_tokens": 2,
            "mtp_moe_backend": "flashinfer_cutlass",
        },
    )

    assert record["moe_backend"] == "flashinfer_b12x"
    assert record["speculative_config"] == {
        "method": "mtp",
        "num_speculative_tokens": 2,
        "moe_backend": "flashinfer_cutlass",
    }


def test_load_override_disables_speculative_decoding() -> None:
    record = {"speculative_config": {"method": "mtp", "num_speculative_tokens": 2}}

    apply_load_overrides(record, {"num_speculative_tokens": 0})

    assert record["speculative_config"] is None


def test_load_override_rejects_negative_speculative_token_count() -> None:
    with pytest.raises(ValueError, match="at least 0"):
        apply_load_overrides({"speculative_config": {"method": "mtp"}}, {"num_speculative_tokens": -1})


def test_load_override_replaces_attention_moe_and_kv_settings() -> None:
    record = {
        "max_model_len": 65536,
        "enforce_eager": False,
        "attention_backend": "FLASHINFER",
        "moe_backend": "flashinfer_cutlass",
        "kv_cache_dtype": "fp8_e4m3",
        "kv_cache_layout": "HND",
    }

    apply_load_overrides(
        record,
        {
            "max_model_len": 32768,
            "enforce_eager": True,
            "attention_backend": "TRITON_ATTN",
            "moe_backend": "marlin",
            "kv_cache_dtype": "turboquant_k8v4",
            "kv_cache_layout": "NHD",
        },
    )

    assert record["max_model_len"] == 32768
    assert record["enforce_eager"] is True
    assert record["attention_backend"] == "TRITON_ATTN"
    assert record["moe_backend"] == "marlin"
    assert record["kv_cache_dtype"] == "turboquant_k8v4"
    assert record["kv_cache_layout"] == "NHD"


def test_load_overrides_do_not_modify_models_yaml(tmp_path) -> None:
    models_path = tmp_path / "models.yaml"
    stored = {
        "models": {
            "example": {
                "load_target": "org/example",
                "attention_backend": "FLASHINFER",
                "moe_backend": "flashinfer_cutlass",
            }
        }
    }
    models_path.write_text(yaml.safe_dump(stored, sort_keys=False), encoding="utf-8")
    original_text = models_path.read_text(encoding="utf-8")
    record = copy.deepcopy(stored["models"]["example"])

    apply_load_overrides(
        record,
        {
            "attention_backend": "TRITON_ATTN",
            "moe_backend": "marlin",
            "num_speculative_tokens": 2,
        },
    )

    assert record["attention_backend"] == "TRITON_ATTN"
    assert models_path.read_text(encoding="utf-8") == original_text


def test_resolve_huggingface_token_prefers_env_file(monkeypatch) -> None:
    env = {"HUGGING_FACE_HUB_TOKEN": "from_env_file", "HF_TOKEN": "fallback"}
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "from_process")
    monkeypatch.setenv("HF_TOKEN", "from_hf_token")
    assert resolve_huggingface_token(env) == "from_env_file"


def test_resolve_huggingface_token_falls_back_to_process_env(monkeypatch) -> None:
    env = {}
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "from_process")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert resolve_huggingface_token(env) == "from_process"


def test_resolve_huggingface_token_falls_back_to_hf_token(monkeypatch) -> None:
    env = {}
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.setenv("HF_TOKEN", "legacy_token")
    assert resolve_huggingface_token(env) == "legacy_token"
