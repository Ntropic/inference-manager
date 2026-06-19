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
        max_model_len=32768,
        enforce_eager=True,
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
                "max_model_len": 32768,
                "enforce_eager": True,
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
                "started_at": 1.0,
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
    monkeypatch.setitem(CONTROL["load_benchmark_record"].__globals__, "ROOT", tmp_path)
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

    record = CONTROL["load_benchmark_record"]("a")

    assert record["kv_cache_dtype"] == "fp8_e4m3"
    assert record["max_num_seqs"] == 8
    assert record["source_model"] == "org/base"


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
    monkeypatch.setitem(CONTROL["load_benchmark_record"].__globals__, "ROOT", tmp_path)

    with pytest.raises(SystemExit, match="config file not found"):
        CONTROL["load_benchmark_record"]("a")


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


def test_benchmark_load_forwards_unknown_args(monkeypatch) -> None:
    calls = []

    class Completed:
        returncode = 0

    def fake_run(command, text=None, check=None):
        calls.append((command, text, check))
        return Completed()

    monkeypatch.setattr(CONTROL["subprocess"], "run", fake_run)

    CONTROL["load_benchmark_model"]("qwen3.6:27b", 1, ["--max-model-len", "32768"])

    assert calls == [
        (
            [
                str(Path(__file__).resolve().parent.parent / "vllm-control"),
                "load",
                "qwen3.6:27b",
                "--interval",
                "1",
                "--max-model-len",
                "32768",
            ],
            True,
            False,
        )
    ]


def test_benchmark_report_shape_and_partial_failure(tmp_path, monkeypatch, capsys) -> None:
    output = tmp_path / "report.json"
    args = argparse.Namespace(
        model="a",
        prompt_corpus="wikitext2",
        prompt_limit=2,
        prompt_min_chars=10,
        prompt_max_chars=12000,
        tasks="task1",
        repetitions=1,
        max_new_tokens=4,
        task_limit=None,
        skip_quality=False,
        output=output,
        load_interval=1,
        load_args=["--max-model-len", "32768"],
    )
    loads = []

    monkeypatch.setitem(CONTROL["cmd_benchmark"].__globals__, "check_benchmark_deps", lambda *args: None)
    monkeypatch.setitem(CONTROL["cmd_benchmark"].__globals__, "load_prompt_corpus", lambda *args: ["some corpus text"])
    monkeypatch.setitem(
        CONTROL["cmd_benchmark"].__globals__,
        "load_benchmark_record",
        lambda *_: {"name": "a", "source_model": "org/a", "load_target": "org/a"},
    )
    monkeypatch.setitem(CONTROL["cmd_benchmark"].__globals__, "run_lm_eval", lambda *args: {"results": {"acc": 1}})
    monkeypatch.setitem(CONTROL["cmd_benchmark"].__globals__, "load_benchmark_model", lambda *args: loads.append(args))

    def fake_completion(model, *_):
        return {
            "status": "ok",
            "samples": [{"prompt_index": 0, "repetition": 1, "prompt_tokens": 1, "completion_tokens": 2, "elapsed_seconds": 0.5}],
            "totals": {"requests": 1, "prompt_tokens": 1, "completion_tokens": 2, "seconds": 0.5},
            "latency_seconds": {"mean": 0.5, "max": 0.5},
            "prompt_tokens_per_second": 2.0,
        }

    monkeypatch.setitem(CONTROL["cmd_benchmark"].__globals__, "run_completion_benchmark", fake_completion)

    assert CONTROL["cmd_benchmark"](args) == 0
    report = json.loads(output.read_text(encoding="utf-8"))

    assert loads == [("a", 1, ["--max-model-len", "32768"])]
    assert report["model"]["status"] == "ok"
    assert report["params"]["load_args"] == ["--max-model-len", "32768"]
    assert report["benchmarks"]["speed"]["prompt_tokens_per_second"] == 2.0
    assert "wrote" in capsys.readouterr().err


def test_benchmark_missing_deps_one_install_hint(monkeypatch) -> None:
    monkeypatch.setitem(CONTROL["check_benchmark_deps"].__globals__, "benchmark_missing_deps", lambda *_: ["lm-eval"])

    with pytest.raises(SystemExit, match="pip install lm-eval"):
        CONTROL["check_benchmark_deps"]()


def test_benchmark_builtin_prompt_and_task_sets(monkeypatch) -> None:
    args = argparse.Namespace(prompt_corpus="wikitext2", prompt_limit=1, prompt_min_chars=0, prompt_max_chars=12000, tasks="gsm8k")
    monkeypatch.setitem(CONTROL["resolve_benchmark_prompts"].__globals__, "load_prompt_corpus", lambda *args: ["corpus text"])

    prompt_source, prompts = CONTROL["resolve_benchmark_prompts"](args)
    task_source, tasks = CONTROL["resolve_benchmark_tasks"](args)

    assert prompt_source == "wikitext2"
    assert prompts == ["corpus text"]
    assert task_source == "gsm8k"
    assert tasks == ["gsm8k"]
