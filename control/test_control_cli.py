from __future__ import annotations

import argparse
import json
import runpy
from pathlib import Path

import pytest
import yaml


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


def test_load_failure_message_includes_backend_error(monkeypatch) -> None:
    monkeypatch.setitem(CONTROL["load_failure_message"].__globals__, "latest_runtime_oom", lambda *_: "oom-kill")

    message = CONTROL["load_failure_message"](
        {
            "message": "backend emitted an error",
            "backend_launch_status": {
                "last_log": "Traceback (most recent call last):",
                "error_excerpt": "RuntimeError: backend broke",
            },
        },
        "fallback",
    )

    assert "last backend log: Traceback" in message
    assert "RuntimeError: backend broke" in message
    assert "oom-kill" in message


def test_benchmark_config_loads_merged_models(tmp_path, monkeypatch) -> None:
    monkeypatch.setitem(CONTROL, "ROOT", tmp_path)
    (tmp_path / "models.yaml").write_text(
        yaml.safe_dump(
            {
                "defaults": {"kv_cache_dtype": "fp8_e4m3", "max_num_seqs": 8},
                "models": {
                    "a": {"load_target": "org/base", "max_model_len": 2048},
                    "b": {"load_target": "org/base", "max_model_len": 4096, "max_num_seqs": 2},
                },
            }
        ),
        encoding="utf-8",
    )

    left, right = CONTROL["load_benchmark_records"]("a", "b")

    assert left["kv_cache_dtype"] == "fp8_e4m3"
    assert left["max_num_seqs"] == 8
    assert right["kv_cache_dtype"] == "fp8_e4m3"
    assert right["max_num_seqs"] == 2
    assert left["source_model"] == right["source_model"] == "org/base"


def test_benchmark_tokenizer_uses_pruned_load_target(tmp_path, monkeypatch) -> None:
    monkeypatch.setitem(CONTROL["benchmark_tokenizer_ref"].__globals__, "ROOT", tmp_path)

    tokenizer = CONTROL["benchmark_tokenizer_ref"](
        {
            "source_model": "org/base",
            "load_target": "/models/pruned-models/pruned",
        }
    )

    assert tokenizer == str(tmp_path / "pruned-models" / "pruned")


def test_benchmark_missing_config_fails_cleanly(tmp_path, monkeypatch) -> None:
    monkeypatch.setitem(CONTROL, "ROOT", tmp_path)

    with pytest.raises(SystemExit, match="config file not found"):
        CONTROL["load_benchmark_records"]("a", "b")


def test_benchmark_speed_uses_vllm_completion_path(monkeypatch) -> None:
    calls = []

    class Response:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"usage": {"prompt_tokens": 3, "completion_tokens": 5}}

    def fake_post(url, json=None, timeout=None):
        calls.append((url, json, timeout))
        return Response()

    monkeypatch.setitem(CONTROL["post_completion"].__globals__, "read_control_url", lambda: "http://proxy")
    monkeypatch.setattr(CONTROL["requests"], "post", fake_post)

    result = CONTROL["run_completion_benchmark"]("model-a", ["hello"], 1, 7)

    assert calls == [("http://proxy/v1/completions", {"model": "model-a", "prompt": "hello", "max_tokens": 7, "temperature": 0}, 600)]
    assert result["totals"]["completion_tokens"] == 5


def test_benchmark_report_shape_and_partial_failure(tmp_path, monkeypatch, capsys) -> None:
    output = tmp_path / "report.json"
    args = argparse.Namespace(
        model_a="a",
        model_b="b",
        prompt_corpus="wikitext2",
        prompt_limit=2,
        prompt_min_chars=10,
        tasks="task1",
        repetitions=1,
        max_new_tokens=4,
        task_limit=None,
        skip_quality=False,
        output=output,
    )
    loads = []

    monkeypatch.setitem(CONTROL["cmd_benchmark"].__globals__, "check_benchmark_deps", lambda *args: None)
    monkeypatch.setitem(CONTROL["cmd_benchmark"].__globals__, "load_prompt_corpus", lambda *args: ["some corpus text"])
    monkeypatch.setitem(
        CONTROL["cmd_benchmark"].__globals__,
        "load_benchmark_records",
        lambda *_: (
            {"name": "a", "source_model": "org/a", "load_target": "org/a"},
            {"name": "b", "source_model": "org/b", "load_target": "org/b"},
        ),
    )
    monkeypatch.setitem(CONTROL["cmd_benchmark"].__globals__, "run_lm_eval", lambda *args: {"results": {"acc": 1}})

    def fake_request(method, path, payload=None):
        loads.append((method, path, payload))
        return {"ok": True}

    def fake_completion(model, *_):
        if model == "b":
            raise RuntimeError("boom")
        return {
            "status": "ok",
            "samples": [{"prompt_index": 0, "repetition": 1, "prompt_tokens": 1, "completion_tokens": 2, "elapsed_seconds": 0.5}],
            "totals": {"requests": 1, "prompt_tokens": 1, "completion_tokens": 2, "seconds": 0.5},
            "latency_seconds": {"mean": 0.5, "max": 0.5},
            "prompt_tokens_per_second": 2.0,
        }

    monkeypatch.setitem(CONTROL["cmd_benchmark"].__globals__, "request", fake_request)
    monkeypatch.setitem(CONTROL["cmd_benchmark"].__globals__, "run_completion_benchmark", fake_completion)

    assert CONTROL["cmd_benchmark"](args) == 1
    report = json.loads(output.read_text(encoding="utf-8"))

    assert loads == [("POST", "/control/models/load", {"name": "a"}), ("POST", "/control/models/load", {"name": "b"})]
    assert report["model_a"]["status"] == "ok"
    assert report["model_b"]["status"] == "error"
    assert report["benchmarks"]["speed"]["model_a"]["prompt_tokens_per_second"] == 2.0
    assert report["benchmarks"]["token_delta"]["status"] == "error"
    assert "wrote" in capsys.readouterr().err


def test_benchmark_missing_deps_one_install_hint(monkeypatch) -> None:
    monkeypatch.setitem(CONTROL["check_benchmark_deps"].__globals__, "benchmark_missing_deps", lambda: ["lm-eval"])

    with pytest.raises(SystemExit, match="pip install lm-eval"):
        CONTROL["check_benchmark_deps"]()


def test_benchmark_builtin_prompt_and_task_sets(monkeypatch) -> None:
    args = argparse.Namespace(prompt_corpus="wikitext2", prompt_limit=1, prompt_min_chars=0, tasks="gsm8k")
    monkeypatch.setitem(CONTROL["resolve_benchmark_prompts"].__globals__, "load_prompt_corpus", lambda *args: ["corpus text"])

    prompt_source, prompts = CONTROL["resolve_benchmark_prompts"](args)
    task_source, tasks = CONTROL["resolve_benchmark_tasks"](args)

    assert prompt_source == "wikitext2"
    assert prompts == ["corpus text"]
    assert task_source == "gsm8k"
    assert tasks == ["gsm8k"]
