from __future__ import annotations

import argparse
import runpy
from pathlib import Path


CONTROL = runpy.run_path(str(Path(__file__).resolve().parent.parent / "vllm-control"))


def test_load_command_sends_temporary_backend_overrides(capsys) -> None:
    requests = []

    def fake_request(method, path, payload=None):
        requests.append((method, path, payload))
        return {"ok": True}

    CONTROL["cmd_load"].__globals__["request"] = fake_request
    args = argparse.Namespace(
        name="qwen3.6:35b",
        no_stream=True,
        interval=1,
        json=False,
        vram_budget=None,
        vram_budget_gb=None,
        kv_cache_gb=None,
        attention_backend="TRITON_ATTN",
        moe_backend="marlin",
        kv_cache_dtype="turboquant_k8v4",
        kv_cache_layout="HND",
        mtp_moe_backend="flashinfer_cutlass",
        speculative_config=None,
        speculative_tokens=0,
    )

    assert CONTROL["cmd_load"](args) == 0
    assert requests == [
        (
            "POST",
            "/control/models/load",
            {
                "name": "qwen3.6:35b",
                "attention_backend": "TRITON_ATTN",
                "moe_backend": "marlin",
                "kv_cache_dtype": "turboquant_k8v4",
                "kv_cache_layout": "HND",
                "num_speculative_tokens": 0,
                "mtp_moe_backend": "flashinfer_cutlass",
            },
        )
    ]
    assert '"ok": true' in capsys.readouterr().out


def test_unload_command_calls_control_route(capsys) -> None:
    requests = []

    def fake_request(method, path, payload=None):
        requests.append((method, path, payload))
        return {"backend_launch_status": {"load_target": "org/example"}}

    CONTROL["cmd_unload"].__globals__["request"] = fake_request
    args = argparse.Namespace(json=False)

    assert CONTROL["cmd_unload"](args) == 0
    assert requests == [("POST", "/control/models/unload", None)]
    assert "previous target: org/example" in capsys.readouterr().out
