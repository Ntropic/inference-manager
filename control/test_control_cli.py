from __future__ import annotations

import argparse
import json
import math
import runpy
from pathlib import Path

import pytest
import yaml


CONTROL = runpy.run_path(str(Path(__file__).resolve().parent.parent / "vllm-control"))


def test_completion_lists_local_model_names(tmp_path, monkeypatch, capsys) -> None:
    (tmp_path / "models.yaml").write_text("models:\n  model:a: {}\n  model:b: {}\n", encoding="utf-8")
    monkeypatch.setitem(CONTROL["print_model_names"].__globals__, "ROOT", tmp_path)

    assert CONTROL["main"](["__complete-models"]) == 0
    assert capsys.readouterr().out == "model:a\nmodel:b\n"


def test_load_command_sends_temporary_backend_overrides(capsys, monkeypatch) -> None:
    requests = []

    def fake_request(method, path, payload=None):
        requests.append((method, path, payload))
        if path == "/control/jobs/job1":
            return {"id": "job1", "status": "complete"}
        return {"id": "job1", "status": "starting"}

    monkeypatch.setitem(CONTROL["cmd_load"].__globals__, "request", fake_request)
    monkeypatch.setitem(CONTROL["cmd_load"].__globals__, "ensure_runtime_service", lambda: None)
    assert CONTROL["main"](
        [
            "load", "qwen3.6:35b", "--no-stream", "--interval", "1",
            "--max-model-len", "32768", "--max-num-seqs", "1", "--enforce-eager",
            "--attention-backend", "TRITON_ATTN", "--moe-backend", "marlin",
            "--kv-cache-dtype", "turboquant_k8v4", "--kv-cache-layout", "HND",
            "--speculative-config", '{"method":"mtp","num_speculative_tokens":0}',
            "--parallel", "1", "--metrics",
        ]
    ) == 0
    assert requests == [
        (
            "POST",
            "/control/models/load-async",
            {
                "name": "qwen3.6:35b",
                "extra_args": {
                    "max-model-len": "32768", "max-num-seqs": "1", "enforce-eager": True,
                    "attention-backend": "TRITON_ATTN", "moe-backend": "marlin",
                    "kv-cache-dtype": "turboquant_k8v4", "kv-cache-layout": "HND",
                    "speculative-config": '{"method":"mtp","num_speculative_tokens":0}',
                    "parallel": "1", "metrics": True,
                },
            },
        ),
        ("GET", "/control/jobs/job1", None),
    ]
    assert '"status": "complete"' in capsys.readouterr().out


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
                "backend_defaults": {"vllm": {"args": {"kv-cache-dtype": "fp8_e4m3", "max-num-seqs": 8}}},
                "models": {
                    "a": {"backend": "vllm", "load_target": "org/base", "args": {"max-model-len": 2048}},
                    "b": {"backend": "vllm", "load_target": "org/base", "args": {"max-model-len": 4096, "max-num-seqs": 2}},
                },
            }
        ),
        encoding="utf-8",
    )

    record = CONTROL["load_benchmark_record"]("a")

    assert record["args"]["kv-cache-dtype"] == "fp8_e4m3"
    assert record["args"]["max-num-seqs"] == 8
    assert record["source_model"] == "org/base"


def test_benchmark_tokenizer_uses_pruned_load_target(tmp_path, monkeypatch) -> None:
    monkeypatch.setitem(CONTROL["benchmark_tokenizer_ref"].__globals__, "ROOT", tmp_path)

    tokenizer = CONTROL["benchmark_tokenizer_ref"](
        {
            "source_model": "org/base",
            "load_target": "/models/pruned/pruned",
        }
    )

    assert tokenizer == "/models/pruned/pruned"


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


def test_clean_json_numbers_replaces_non_finite_values() -> None:
    payload = {"a": math.nan, "b": [math.inf, -math.inf, 1.5], "c": (math.nan,), "d": True}

    assert CONTROL["clean_json_numbers"](payload) == {"a": 0, "b": [0, 0, 1.5], "c": [0], "d": True}


def test_clean_lm_eval_payload_uses_actual_token_logprobs_only() -> None:
    payload = {"echo": True, "logprobs": 1, "temperature": math.nan}

    assert CONTROL["clean_lm_eval_payload"](payload) == {"echo": True, "logprobs": 0, "temperature": 0}


def test_report_json_handles_lm_eval_metadata() -> None:
    output = CONTROL["report_json"]({"value": math.nan, "callable": lambda: None})

    assert '"value": 0' in output
    assert '"callable":' in output


def test_fill_chat_reasoning_content_uses_reasoning_when_content_is_null() -> None:
    output = {"choices": [{"message": {"content": None, "reasoning": "answer"}}]}

    assert CONTROL["fill_chat_reasoning_content"](output)[0]["choices"][0]["message"]["content"] == "answer"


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
        concurrent=3,
        task_limit=None,
        skip_speed=False,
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
    assert report["params"]["concurrent"] == 3
    assert report["params"]["task_token_policy"] == {"task1": {"max_tokens": 4, "source": "harness default", "ceiling": 4}}
    assert report["benchmarks"]["speed"]["prompt_tokens_per_second"] == 2.0
    assert "wrote" in capsys.readouterr().err


def test_benchmark_keeps_speed_result_when_quality_fails(tmp_path, monkeypatch) -> None:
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
        concurrent=1,
        task_limit=None,
        skip_speed=False,
        skip_quality=False,
        output=output,
        load_interval=1,
        load_args=[],
    )

    monkeypatch.setitem(CONTROL["cmd_benchmark"].__globals__, "check_benchmark_deps", lambda *args: None)
    monkeypatch.setitem(CONTROL["cmd_benchmark"].__globals__, "load_prompt_corpus", lambda *args: ["some corpus text"])
    monkeypatch.setitem(
        CONTROL["cmd_benchmark"].__globals__,
        "load_benchmark_record",
        lambda *_: {"name": "a", "source_model": "org/a", "load_target": "org/a"},
    )
    monkeypatch.setitem(CONTROL["cmd_benchmark"].__globals__, "load_benchmark_model", lambda *args: None)
    monkeypatch.setitem(
        CONTROL["cmd_benchmark"].__globals__,
        "run_completion_benchmark",
        lambda *args: {
            "status": "ok",
            "totals": {"requests": 1},
            "latency_seconds": {"mean": 0.1, "max": 0.1},
            "prompt_tokens_per_second": 10.0,
        },
    )
    monkeypatch.setitem(
        CONTROL["cmd_benchmark"].__globals__,
        "run_lm_eval",
        lambda *args: (_ for _ in ()).throw(RuntimeError("nan response")),
    )

    assert CONTROL["cmd_benchmark"](args) == 1
    report = json.loads(output.read_text(encoding="utf-8"))

    assert report["model"]["status"] == "ok"
    assert report["benchmarks"]["speed"]["status"] == "ok"
    assert report["benchmarks"]["quality"]["status"] == "error"
    assert "nan response" in report["benchmarks"]["quality"]["error"]


def test_lm_eval_family_uses_chat_template_and_cache(tmp_path, monkeypatch) -> None:
    calls = []

    class LocalCompletionsAPI:
        def _create_payload(self):
            return {}

    class LocalChatCompletion:
        def _create_payload(self):
            return {"max_tokens": 2048}

        @staticmethod
        def parse_generations(outputs, **kwargs):
            return outputs

    openai_completions = argparse.Namespace(LocalCompletionsAPI=LocalCompletionsAPI, LocalChatCompletion=LocalChatCompletion)

    def simple_evaluate(**kwargs):
        kwargs["payload"] = LocalChatCompletion()._create_payload()
        calls.append(kwargs)
        return {"results": {}}

    evaluator = argparse.Namespace(simple_evaluate=simple_evaluate)

    def fake_import(name):
        return evaluator if name == "lm_eval.evaluator" else openai_completions

    monkeypatch.setitem(CONTROL["run_lm_eval"].__globals__, "ROOT", tmp_path)
    monkeypatch.setitem(CONTROL["run_lm_eval"].__globals__, "BENCHMARK_FILES_DIR", tmp_path / "benchmark-files")
    monkeypatch.setitem(CONTROL["run_lm_eval"].__globals__["importlib"].__dict__, "import_module", fake_import)
    monkeypatch.setitem(CONTROL["run_lm_eval"].__globals__, "read_control_url", lambda: "http://control")

    CONTROL["run_lm_eval"](
        "qwen3.6:27b",
        "Qwen/Qwen3.6-27B",
        ["mmlu_pro", "aime25"],
        5,
        None,
        4,
        "qwen3_5",
        {
            "benchmark": {
                "apply_chat_template": True,
                "fewshot_as_multiturn": False,
                "gen_kwargs": {"top_k": 20},
            }
        },
    )

    assert [call["tasks"] for call in calls] == [["mmlu_pro"], ["aime25"]]
    assert calls[0]["apply_chat_template"] is True
    assert calls[0]["fewshot_as_multiturn"] is False
    assert calls[0]["model"] == "local-chat-completions"
    assert "base_url=http://control/v1/chat/completions" in calls[0]["model_args"]
    assert "num_concurrent=4" in calls[0]["model_args"]
    assert calls[0]["gen_kwargs"]["top_k"] == 20
    assert "max_gen_toks" not in calls[0]["gen_kwargs"]
    assert calls[0]["payload"]["max_tokens"] == 2048
    assert calls[1]["payload"]["max_tokens"] == 2048
    assert calls[0]["use_cache"].endswith("qwen3.6:27b-qwen3_5.sqlite")


def test_lm_eval_max_new_tokens_is_optional_ceiling(tmp_path, monkeypatch) -> None:
    calls = []

    class LocalCompletionsAPI:
        def _create_payload(self):
            return {"max_tokens": 32768}

    openai_completions = argparse.Namespace(LocalCompletionsAPI=LocalCompletionsAPI, LocalChatCompletion=LocalCompletionsAPI)

    def simple_evaluate(**kwargs):
        kwargs["payload"] = LocalCompletionsAPI()._create_payload()
        calls.append(kwargs)
        return {"results": {}}

    evaluator = argparse.Namespace(simple_evaluate=simple_evaluate)
    monkeypatch.setitem(CONTROL["run_lm_eval"].__globals__, "ROOT", tmp_path)
    monkeypatch.setitem(CONTROL["run_lm_eval"].__globals__, "BENCHMARK_FILES_DIR", tmp_path / "benchmark-files")
    monkeypatch.setitem(CONTROL["run_lm_eval"].__globals__["importlib"].__dict__, "import_module", lambda name: evaluator if name == "lm_eval.evaluator" else openai_completions)
    monkeypatch.setitem(CONTROL["run_lm_eval"].__globals__, "read_control_url", lambda: "http://control")

    CONTROL["run_lm_eval"]("model", "tok", ["aime25", "ifeval"], None, 2048, 1, "plain", {})

    assert [call["payload"]["max_tokens"] for call in calls] == [2048, 2048]


def test_lm_eval_omits_max_gen_toks_for_harness_default(tmp_path, monkeypatch) -> None:
    calls = []

    class LocalCompletionsAPI:
        def _create_payload(self):
            return {"max_tokens": 32768}

    openai_completions = argparse.Namespace(LocalCompletionsAPI=LocalCompletionsAPI, LocalChatCompletion=LocalCompletionsAPI)
    evaluator = argparse.Namespace(simple_evaluate=lambda **kwargs: calls.append(kwargs) or {"results": {}})
    monkeypatch.setitem(CONTROL["run_lm_eval"].__globals__, "ROOT", tmp_path)
    monkeypatch.setitem(CONTROL["run_lm_eval"].__globals__, "BENCHMARK_FILES_DIR", tmp_path / "benchmark-files")
    monkeypatch.setitem(CONTROL["run_lm_eval"].__globals__["importlib"].__dict__, "import_module", lambda name: evaluator if name == "lm_eval.evaluator" else openai_completions)
    monkeypatch.setitem(CONTROL["run_lm_eval"].__globals__, "read_control_url", lambda: "http://control")

    CONTROL["run_lm_eval"]("model", "tok", ["gsm8k"], None, None, 1, "plain", {})

    assert "max_gen_toks" not in calls[0]["model_args"]


def test_lm_eval_skips_gated_dataset_task(tmp_path, monkeypatch) -> None:
    calls = []

    class LocalCompletionsAPI:
        def _create_payload(self):
            return {"max_tokens": 32768}

    openai_completions = argparse.Namespace(LocalCompletionsAPI=LocalCompletionsAPI, LocalChatCompletion=LocalCompletionsAPI)

    def simple_evaluate(**kwargs):
        task = kwargs["tasks"][0]
        calls.append(task)
        if task == "gpqa_diamond_zeroshot":
            raise RuntimeError(
                "DatasetNotFoundError: Dataset 'Idavidrein/gpqa' is a gated dataset on the Hub. "
                "Visit the dataset page at https://huggingface.co/datasets/Idavidrein/gpqa to ask for access."
            )
        return {"results": {task: {"acc": 1.0}}}

    evaluator = argparse.Namespace(simple_evaluate=simple_evaluate)
    monkeypatch.setitem(CONTROL["run_lm_eval"].__globals__, "ROOT", tmp_path)
    monkeypatch.setitem(CONTROL["run_lm_eval"].__globals__, "BENCHMARK_FILES_DIR", tmp_path / "benchmark-files")
    monkeypatch.setitem(CONTROL["run_lm_eval"].__globals__["importlib"].__dict__, "import_module", lambda name: evaluator if name == "lm_eval.evaluator" else openai_completions)
    monkeypatch.setitem(CONTROL["run_lm_eval"].__globals__, "read_control_url", lambda: "http://control")

    result = CONTROL["run_lm_eval"](
        "model",
        "tok",
        ["mmlu_pro", "gpqa_diamond_zeroshot", "ifeval"],
        None,
        None,
        1,
        "plain",
        {},
    )

    assert calls == ["mmlu_pro", "gpqa_diamond_zeroshot", "ifeval"]
    assert result["results"]["mmlu_pro"]["acc"] == 1.0
    assert result["results"]["ifeval"]["acc"] == 1.0
    assert result["skipped_tasks"][0]["task"] == "gpqa_diamond_zeroshot"
    assert result["skipped_tasks"][0]["access_url"] == "https://huggingface.co/datasets/Idavidrein/gpqa"


def test_model_family_detected_from_cached_config(tmp_path, monkeypatch) -> None:
    snapshot = tmp_path / "hf-cache" / "models--org--model" / "snapshots" / "abc"
    family_dir = tmp_path / "model-families"
    snapshot.mkdir(parents=True)
    family_dir.mkdir()
    (snapshot / "config.json").write_text(
        '{"model_type":"qwen3_5","architectures":["Qwen3_5ForConditionalGeneration"]}',
        encoding="utf-8",
    )
    (family_dir / "qwen3_5.yaml").write_text("benchmark:\n  apply_chat_template: true\n", encoding="utf-8")
    monkeypatch.setitem(CONTROL["load_model_family"].__globals__, "ROOT", tmp_path)
    monkeypatch.setitem(CONTROL["load_model_family"].__globals__, "MODEL_FAMILIES_DIR", family_dir)

    family_id, family = CONTROL["load_model_family"]({"cache_paths": ["models--org--model"]})

    assert family_id == "qwen3_5"
    assert family["benchmark"]["apply_chat_template"] is True


def test_benchmark_missing_deps_one_install_hint(monkeypatch) -> None:
    monkeypatch.setitem(CONTROL["check_benchmark_deps"].__globals__, "ensure_benchmark_uv_env", lambda *_: None)
    monkeypatch.setitem(CONTROL["check_benchmark_deps"].__globals__, "ensure_benchmark_data", lambda: None)
    monkeypatch.setitem(CONTROL["check_benchmark_deps"].__globals__, "benchmark_missing_deps", lambda *_: ["lm-eval"])

    with pytest.raises(SystemExit, match="uv pip install lm-eval"):
        CONTROL["check_benchmark_deps"]()


def test_benchmark_uv_env_reexecs_when_not_inside_env(tmp_path, monkeypatch) -> None:
    calls = []
    python = tmp_path / "benchmark-files" / "venv-benchmark" / "bin" / "python"

    def fake_exists(self):
        return self == python

    class Completed:
        returncode = 0

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        if command[0] == str(python):
            return type("Reexec", (), {"returncode": 7})()
        return Completed()

    monkeypatch.setitem(CONTROL["ensure_benchmark_uv_env"].__globals__, "BENCHMARK_VENV", tmp_path / "benchmark-files" / "venv-benchmark")
    monkeypatch.setattr(CONTROL["shutil"], "which", lambda name: "/usr/bin/uv" if name == "uv" else None)
    monkeypatch.setattr(CONTROL["Path"], "exists", fake_exists)
    monkeypatch.setattr(CONTROL["subprocess"], "run", fake_run)
    monkeypatch.setattr(CONTROL["sys"], "argv", ["vllm-control", "benchmark", "model-a"])
    monkeypatch.delenv("VLLM_CONTROL_BENCHMARK_VENV", raising=False)

    with pytest.raises(SystemExit) as exc:
        CONTROL["ensure_benchmark_uv_env"](skip_quality=True)

    assert exc.value.code == 7
    assert calls[0][0][:4] == ["/usr/bin/uv", "pip", "install", "--python"]
    assert calls[0][0][-3:] == ["pyyaml", "requests", "datasets"]
    assert calls[1][0] == [str(python), str(Path(__file__).resolve().parent.parent / "vllm-control"), "benchmark", "model-a"]
    assert calls[1][1]["env"]["VLLM_CONTROL_BENCHMARK_VENV"] == "1"


def test_benchmark_uv_env_creates_missing_venv(tmp_path, monkeypatch) -> None:
    calls = []

    class Completed:
        returncode = 0

    def fake_run(command, **kwargs):
        calls.append(command)
        if command[0].endswith("python"):
            return type("Reexec", (), {"returncode": 0})()
        return Completed()

    monkeypatch.setitem(CONTROL["ensure_benchmark_uv_env"].__globals__, "BENCHMARK_VENV", tmp_path / "benchmark-files" / "venv-benchmark")
    monkeypatch.setattr(CONTROL["shutil"], "which", lambda name: "/usr/bin/uv" if name == "uv" else None)
    monkeypatch.setattr(CONTROL["subprocess"], "run", fake_run)
    monkeypatch.setattr(CONTROL["sys"], "argv", ["vllm-control", "benchmark", "model-a"])
    monkeypatch.delenv("VLLM_CONTROL_BENCHMARK_VENV", raising=False)

    with pytest.raises(SystemExit):
        CONTROL["ensure_benchmark_uv_env"](skip_quality=True)

    assert calls[0][:3] == ["/usr/bin/uv", "venv", "--python"]
    assert calls[1][:4] == ["/usr/bin/uv", "pip", "install", "--python"]


def test_eval_install_only_installs_tool_env(tmp_path, monkeypatch) -> None:
    calls = []
    python = tmp_path / "benchmark-files" / "venv-livecodebench" / "bin" / "python"

    def fake_ensure(venv, packages, description):
        calls.append((venv, packages, description))
        return python

    monkeypatch.setitem(CONTROL["cmd_eval"].__globals__, "ensure_uv_env", fake_ensure)
    args = argparse.Namespace(
        tool="livecodebench",
        models=[],
        install_only=True,
        load_arg=None,
        tool_args=[],
    )

    assert CONTROL["cmd_eval"](args) == 0
    assert calls == [
        (
            CONTROL["EVAL_TOOLS"]["livecodebench"]["venv"],
            CONTROL["EVAL_TOOLS"]["livecodebench"]["packages"],
            "livecodebench",
        )
    ]


def test_eval_livecodebench_loads_and_runs_harness(tmp_path, monkeypatch) -> None:
    calls = []
    python = tmp_path / "python"

    class Completed:
        returncode = 0

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return Completed()

    monkeypatch.setitem(CONTROL["cmd_eval"].__globals__, "ensure_uv_env", lambda *args: python)
    monkeypatch.setitem(CONTROL["run_eval_model"].__globals__, "load_benchmark_model", lambda *args: calls.append(("load", args)))
    monkeypatch.setitem(CONTROL["run_eval_model"].__globals__, "EVAL_OUTPUT_DIR", tmp_path / "eval-results")
    monkeypatch.setattr(CONTROL["subprocess"], "run", fake_run)
    args = argparse.Namespace(
        tool="livecodebench",
        models=["model-a"],
        install_only=False,
        load_interval=2,
        load_arg=["--max-model-len", "32768"],
        tool_args=["--", "--continue_existing"],
        harness_model="harness-a",
        scenario="codegeneration",
        release_version="release_v6",
    )

    assert CONTROL["cmd_eval"](args) == 0
    assert calls[0] == ("load", ("model-a", 2, ["--max-model-len", "32768"]))
    command = calls[1][0]
    assert command[:5] == [str(python), "-m", "lcb_runner.runner.main", "--model", "harness-a"]
    assert "--continue_existing" in command
    assert calls[1][1]["env"]["OPENAI_API_BASE"].endswith("/v1")
    assert calls[1][1]["env"]["VLLM_CONTROL_MODEL"] == "model-a"


def test_eval_terminal_bench_uses_tb_binary(tmp_path, monkeypatch) -> None:
    calls = []
    bindir = tmp_path / "bin"
    bindir.mkdir()
    python = bindir / "python"
    tb = bindir / "tb"
    tb.write_text("", encoding="utf-8")

    class Completed:
        returncode = 3

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return Completed()

    monkeypatch.setitem(CONTROL["cmd_eval"].__globals__, "ensure_uv_env", lambda *args: python)
    monkeypatch.setitem(CONTROL["run_eval_model"].__globals__, "load_benchmark_model", lambda *args: None)
    monkeypatch.setitem(CONTROL["run_eval_model"].__globals__, "EVAL_OUTPUT_DIR", tmp_path / "eval-results")
    monkeypatch.setattr(CONTROL["subprocess"], "run", fake_run)
    args = argparse.Namespace(
        tool="terminal-bench",
        models=["model-a"],
        install_only=False,
        load_interval=1,
        load_arg=None,
        tool_args=["--task-id", "example"],
        harness_model=None,
        agent="terminus",
        dataset_name="terminal-bench-core",
        dataset_version="0.1.1",
        n_concurrent=2,
    )

    assert CONTROL["cmd_eval"](args) == 3
    command = calls[0][0]
    assert command[:6] == [str(tb), "run", "--agent", "terminus", "--model", "model-a"]
    assert "--task-id" in command


def test_eval_requires_model_unless_install_only(monkeypatch) -> None:
    monkeypatch.setitem(CONTROL["cmd_eval"].__globals__, "ensure_uv_env", lambda *args: Path("/tmp/python"))
    args = argparse.Namespace(tool="terminal-bench", models=[], install_only=False, load_arg=None, tool_args=[])

    with pytest.raises(SystemExit, match="requires at least one model"):
        CONTROL["cmd_eval"](args)


def test_benchmark_builtin_prompt_and_task_sets(monkeypatch) -> None:
    args = argparse.Namespace(prompt_corpus="wikitext2", prompt_limit=1, prompt_min_chars=0, prompt_max_chars=12000, tasks="gsm8k")
    monkeypatch.setitem(CONTROL["resolve_benchmark_prompts"].__globals__, "load_prompt_corpus", lambda *args: ["corpus text"])

    prompt_source, prompts = CONTROL["resolve_benchmark_prompts"](args)
    task_source, tasks = CONTROL["resolve_benchmark_tasks"](args)

    assert prompt_source == "wikitext2"
    assert prompts == ["corpus text"]
    assert task_source == "gsm8k"
    assert tasks == ["gsm8k"]


def test_benchmark_task_preset_expands() -> None:
    task_source, tasks = CONTROL["resolve_benchmark_tasks"](argparse.Namespace(tasks="smoke"))

    assert task_source == "smoke"
    assert tasks == ["mmlu_pro", "ifeval"]


def test_benchmark_defaults_use_models_mount() -> None:
    root = Path("/models/benchmarks")
    assert CONTROL["BENCHMARK_FILES_DIR"] == root / "benchmark-files"
    assert CONTROL["BENCHMARK_OUTPUT_DIR"] == root / "benchmark-results"
    assert CONTROL["EVAL_OUTPUT_DIR"] == root / "benchmark-files" / "eval-results"
