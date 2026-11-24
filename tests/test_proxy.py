import pytest

from inference_manager.backends.vllm import merge_variant, prepare_request, validate_record
from inference_manager.proxy import (
    apply_request_defaults,
    apply_request_profile,
)

PROFILE = {
    "endpoint": "completions",
    "fim": True,
    "append_stop": ["<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"],
}


def test_fim_profile_maps_model_and_appends_stops() -> None:
    payload = apply_request_profile(
        "/v1/completions",
        {
            "model": "qwen:fim",
            "prompt": "<|fim_prefix|>left<|fim_suffix|>right<|fim_middle|>",
            "temperature": 0.8,
            "stop": ["client-stop", "<|fim_prefix|>"],
        },
        "qwen",
        PROFILE,
    )

    assert payload["model"] == "qwen"
    assert payload["temperature"] == 0.8
    assert payload["stop"] == [
        "client-stop",
        "<|fim_prefix|>",
        "<|fim_suffix|>",
        "<|fim_middle|>",
    ]


def test_fim_profile_rejects_chat_and_missing_markers() -> None:
    with pytest.raises(ValueError, match="requires /v1/completions"):
        apply_request_profile(
            "/v1/chat/completions", {"model": "qwen:fim"}, "qwen", PROFILE
        )

    with pytest.raises(ValueError, match="FIM request requires"):
        apply_request_profile(
            "/v1/completions",
            {"model": "qwen:fim", "prompt": "plain prefix"},
            "qwen",
            PROFILE,
        )


def test_request_defaults_select_most_specific_first_tie_and_merge_caller() -> None:
    profile = {
        "parameters": {"temperature": 1.0, "nested": {"base": 1, "caller": 0}},
        "subprofiles": [
            {"conditions": {"mode": "instruct"}, "parameters": {"temperature": 0.7}},
            {
                "conditions": {"mode": "instruct", "chat.enable_thinking": False},
                "parameters": {"temperature": 0.6, "top_p": 0.8},
            },
            {
                "conditions": {"mode": "instruct", "chat.enable_thinking": False},
                "parameters": {"temperature": 0.5},
            },
        ],
    }

    result = apply_request_defaults(
        {
            "mode": "instruct",
            "chat": {"enable_thinking": False},
            "nested": {"caller": 2},
        },
        profile,
    )

    assert result["temperature"] == 0.6
    assert result["top_p"] == 0.8
    assert result["nested"] == {"base": 1, "caller": 2}


def test_request_defaults_fall_back_and_models_without_profiles_are_unchanged() -> None:
    payload = {"model": "other", "temperature": 0.2}
    assert apply_request_defaults(payload, {}) == payload
    assert apply_request_defaults(
        payload, {"parameters": {"temperature": 1.0, "top_p": 0.9}}
    ) == {
        "model": "other",
        "temperature": 0.2,
        "top_p": 0.9,
    }


def test_cpu_vision_rewrites_image_url(monkeypatch) -> None:
    payload = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,AA=="},
                    },
                ],
            }
        ]
    }
    monkeypatch.setattr(
        "inference_manager.backends.vllm.vision_cpu.encode_image",
        lambda model, url: {"image_embeds": model, "image_grid_thw": url},
    )
    result = prepare_request(
        payload, {"vision_device": "cpu", "load_target": "/models/qwen"}
    )

    assert result["messages"][0]["content"][1] == {
        "type": "image_embeds",
        "image_embeds": {
            "image_embeds": "/models/qwen",
            "image_grid_thw": "data:image/png;base64,AA==",
        },
    }


def test_cpu_vision_rejects_client_embeds() -> None:
    with pytest.raises(ValueError, match="client-supplied image_embeds"):
        prepare_request(
            {
                "messages": [
                    {"content": [{"type": "image_embeds", "image_embeds": "unsafe"}]}
                ]
            },
            {"vision_device": "cpu", "load_target": "/models/qwen"},
        )


def test_cpu_vision_can_be_selected_per_variant():
    record = merge_variant(
        {"vision_device": None, "args": {}},
        {"vision_device": "cpu", "inherit_monkey_patches": False},
    )
    validate_record(record)
    assert record["vision_device"] == "cpu"
    assert record["args"]["enable-mm-embeds"] is True
    assert record["args"]["limit-mm-per-prompt"]["image"] == 0
