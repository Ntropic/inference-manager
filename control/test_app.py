from __future__ import annotations

import sys
import types
import os

import pytest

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


def test_load_override_forwards_args_to_selected_backend() -> None:
    llama = {"backend": "llama.cpp", "args": {"metrics": True}}
    vllm = {"backend": "vllm", "args": {"trust-remote-code": True}}

    apply_load_overrides(llama, {"extra_args": {"parallel": "1"}})
    apply_load_overrides(vllm, {"extra_args": {"max-num-seqs": "1"}})

    assert llama["args"] == {"metrics": True, "parallel": "1"}
    assert vllm["args"] == {"trust-remote-code": True, "max-num-seqs": "1"}


def test_load_override_rejects_manager_plumbing() -> None:
    with pytest.raises(ValueError, match="manager-owned"):
        apply_load_overrides({"backend": "vllm", "args": {}}, {"extra_args": {"port": 9999}})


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
