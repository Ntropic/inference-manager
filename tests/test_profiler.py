from __future__ import annotations

import runpy
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from inference_manager.backends.vllm import profiling as vllm_profiling

PROFILER = runpy.run_path(
    str(Path(__file__).resolve().parent.parent / "inference_manager" / "cli" / "profile.py")
)




class TtyCapture:
    def __init__(self) -> None:
        self.output = ""

    def write(self, text: str) -> int:
        self.output += text
        return len(text)

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return True


def test_configured_model_record_uses_shared_config_dir(tmp_path, monkeypatch) -> None:
    config_dir = tmp_path / ".inference-manager"
    config_dir.mkdir()
    (config_dir / "models.yaml").write_text(
        "backend_defaults:\n  vllm:\n    args:\n      max-num-seqs: 4\n"
        "models:\n  example:\n    backend: vllm\n    load_target: org/example\n",
        encoding="utf-8",
    )
    monkeypatch.setitem(
        PROFILER["configured_model_record"].__globals__, "CONFIG_DIR", config_dir
    )

    assert PROFILER["configured_model_record"]("example")["args"] == {"max-num-seqs": 4}


def test_configured_model_record_resolves_speculative_variant(
    tmp_path, monkeypatch
) -> None:
    config_dir = tmp_path / ".inference-manager"
    config_dir.mkdir()
    (config_dir / "models.yaml").write_text(
        "backend_defaults:\n  vllm:\n    args:\n      max-num-seqs: 4\n"
        "models:\n  example:\n    backend: vllm\n    load_target: org/example\n"
        "    variants:\n      mtp3:\n        args:\n"
        "          speculative-config:\n            method: mtp\n"
        "            num_speculative_tokens: 3\n",
        encoding="utf-8",
    )
    monkeypatch.setitem(
        PROFILER["configured_model_record"].__globals__, "CONFIG_DIR", config_dir
    )

    record = PROFILER["configured_model_record"]("example@mtp3")

    assert record["args"]["max-num-seqs"] == 4
    assert record["args"]["speculative-config"] == {
        "method": "mtp",
        "num_speculative_tokens": 3,
    }


def test_live_progress_is_rewritten_in_place() -> None:
    globals_ = PROFILER["print_progress"].__globals__
    original_stderr = sys.stderr
    original_width = globals_["ACTIVE_PROGRESS_WIDTH"]
    capture = TtyCapture()
    sys.stderr = capture
    globals_["ACTIVE_PROGRESS_WIDTH"] = 0
    try:
        PROFILER["print_progress"]("progress: 1/10")
        PROFILER["print_progress"]("progress: 2/10")
        PROFILER["clear_progress_line"]()
    finally:
        sys.stderr = original_stderr
        globals_["ACTIVE_PROGRESS_WIDTH"] = original_width

    assert "\n" not in capture.output
    assert capture.output.startswith("\rprogress: 1/10\rprogress: 2/10")
    assert capture.output.endswith("\r")


def test_progress_message_includes_counts_and_eta() -> None:
    assert (
        PROFILER["progress_message"](
            completed=3,
            total=10,
            succeeded=2,
            failed=1,
            skipped=0,
            started_at=100.0,
            model="qwen3.6:27b",
            now=160.0,
        )
        == "progress qwen3.6:27b: [######--------------] 3/10 ok=2 failed=1 skipped=0 eta=2m20s elapsed=1m00s"
    )


def test_progress_message_uses_unknown_eta_before_first_case() -> None:
    assert (
        PROFILER["progress_message"](
            completed=0,
            total=10,
            succeeded=0,
            failed=0,
            skipped=0,
            started_at=100.0,
            now=105.0,
        )
        == "progress: [--------------------] 0/10 ok=0 failed=0 skipped=0 eta=-- elapsed=5s"
    )


def test_load_matrix_builds_cartesian_product_in_argument_order() -> None:
    cases = PROFILER["build_load_cases"](
        {
            "attention-backend": ["FLASHINFER", "TRITON_ATTN"],
            "moe-backend": ["flashinfer_b12x", "marlin"],
            "speculative-config": [
                '{"method":"mtp","num_speculative_tokens":0}',
                '{"method":"mtp","num_speculative_tokens":1}',
            ],
        }
    )

    assert cases == [
        {
            "attention-backend": "FLASHINFER",
            "moe-backend": "flashinfer_b12x",
            "speculative-config": '{"method":"mtp","num_speculative_tokens":0}',
        },
        {
            "attention-backend": "FLASHINFER",
            "moe-backend": "flashinfer_b12x",
            "speculative-config": '{"method":"mtp","num_speculative_tokens":1}',
        },
        {
            "attention-backend": "FLASHINFER",
            "moe-backend": "marlin",
            "speculative-config": '{"method":"mtp","num_speculative_tokens":0}',
        },
        {
            "attention-backend": "FLASHINFER",
            "moe-backend": "marlin",
            "speculative-config": '{"method":"mtp","num_speculative_tokens":1}',
        },
        {
            "attention-backend": "TRITON_ATTN",
            "moe-backend": "flashinfer_b12x",
            "speculative-config": '{"method":"mtp","num_speculative_tokens":0}',
        },
        {
            "attention-backend": "TRITON_ATTN",
            "moe-backend": "flashinfer_b12x",
            "speculative-config": '{"method":"mtp","num_speculative_tokens":1}',
        },
        {
            "attention-backend": "TRITON_ATTN",
            "moe-backend": "marlin",
            "speculative-config": '{"method":"mtp","num_speculative_tokens":0}',
        },
        {
            "attention-backend": "TRITON_ATTN",
            "moe-backend": "marlin",
            "speculative-config": '{"method":"mtp","num_speculative_tokens":1}',
        },
    ]


def test_empty_load_matrix_runs_one_default_case() -> None:
    assert PROFILER["build_load_cases"]({}) == [{}]


def test_mtp_skip_key_ignores_only_speculative_token_count() -> None:
    first = {
        "attention-backend": "FLASHINFER",
        "moe-backend": "flashinfer_b12x",
        "speculative-config": '{"method":"mtp","num_speculative_tokens":0,"moe_backend":"triton"}',
    }
    second = dict(
        first,
        **{
            "speculative-config": '{"method":"mtp","num_speculative_tokens":2,"moe_backend":"triton"}'
        },
    )
    different_drafter = dict(
        second,
        **{
            "speculative-config": '{"method":"mtp","num_speculative_tokens":2,"moe_backend":"flashinfer_cutlass"}'
        },
    )

    assert vllm_profiling.mtp_skip_key(first) == vllm_profiling.mtp_skip_key(second)
    assert vllm_profiling.mtp_skip_key(second) != vllm_profiling.mtp_skip_key(
        different_drafter
    )


def test_native_profile_metadata_and_failure_pruning_preserve_variants():
    record = {"args": {"speculative-config": {"num_speculative_tokens": 2}}}
    assert vllm_profiling.profile_metadata(record, {})["mtp_tokens"] == 2
    changed = {"speculative-config.num_speculative_tokens": "4"}
    current = {"args": {"kv-cache-dtype": "fp8", "kv-cache-layout": "HND"}}
    metadata = vllm_profiling.profile_metadata(record, changed, current)
    assert metadata["mtp_tokens"] == 4
    assert metadata["kv_cache_dtype"] == "fp8"
    assert metadata["kv_cache_layout"] == "HND"
    failed = {"speculative-config.num_speculative_tokens": "0", "moe-backend": "one"}
    candidate = {**failed, **changed}
    assert "earlier load failure" in vllm_profiling.profile_skip_reason(
        candidate, [failed]
    )
    assert vllm_profiling.profile_skip_reason(failed, [failed]) is None
    assert (
        vllm_profiling.profile_skip_reason(
            {**candidate, "moe-backend": "two"}, [failed]
        )
        is None
    )


def test_custom_backend_keeps_opaque_arguments_and_generic_columns(monkeypatch):
    globals_ = PROFILER["case_metadata"].__globals__
    monkeypatch.setitem(globals_["BACKENDS"], "custom", SimpleNamespace())
    load_args = {"speculative-config": '{"num_speculative_tokens":4}'}
    metadata = PROFILER["case_metadata"]({"backend": "custom"}, load_args)
    assert metadata == {
        "backend": "custom",
        "speculative_config": load_args["speculative-config"],
    }
    result = PROFILER["failed_result"]("custom-case", "custom-model", metadata=metadata)
    default = PROFILER["render_results_table"]([result], measures=[])
    assert default.startswith("| case |")
    explicit = PROFILER["render_results_table"](
        [result], measures=[], row_options=list(load_args)
    )
    assert explicit.startswith("| speculative-config | status |")
    assert "MTP" not in explicit


@pytest.mark.parametrize("backend, expected_cases", [("custom", 2), ("vllm", 1)])
def test_profile_failure_pruning_only_runs_when_plugin_provides_it(
    monkeypatch, backend, expected_cases
):
    run_profile_main(monkeypatch, None, main_result("load_failed"))
    globals_ = PROFILER["main"].__globals__
    monkeypatch.setitem(
        globals_, "configured_model_record", lambda _: {"backend": backend}
    )
    if backend == "custom":
        monkeypatch.setitem(globals_["BACKENDS"], backend, SimpleNamespace())
    attempted = []

    def fail_case(_args, _base_url, load_args, *_other, **_kwargs):
        attempted.append(load_args)
        return PROFILER["failed_result"]("case", "model", reason="load failed")

    monkeypatch.setitem(globals_, "run_case", fail_case)
    assert (
        PROFILER["main"](
            [
                "model",
                "--no-save",
                "--speculative-config.num_speculative_tokens",
                "0",
                "1",
            ]
        )
        == 1
    )
    assert len(attempted) == expected_cases


def test_free_load_matrix_parses_all_loader_options() -> None:
    parser = PROFILER["build_parser"]()
    args = PROFILER["parse_profiler_args"](
        parser,
        [
            "model",
            "--attention-backend",
            "FLASHINFER",
            "TRITON_ATTN",
            "--speculative-config",
            '{"method":"mtp","num_speculative_tokens":0}',
            '{"method":"mtp","num_speculative_tokens":2}',
            "--gpu-memory-utilization",
            "0.80",
            "0.90",
        ],
    )

    assert args.load_matrix == {
        "attention-backend": ["FLASHINFER", "TRITON_ATTN"],
        "speculative-config": [
            '{"method":"mtp","num_speculative_tokens":0}',
            '{"method":"mtp","num_speculative_tokens":2}',
        ],
        "gpu-memory-utilization": ["0.80", "0.90"],
    }


def test_nested_load_matrix_parses_dotted_backend_option() -> None:
    args = PROFILER["parse_profiler_args"](
        PROFILER["build_parser"](),
        [
            "model@dflash2",
            "--speculative-config.num_speculative_tokens",
            "5",
            "8",
            "12",
        ],
    )
    assert args.load_matrix == {
        "speculative-config.num_speculative_tokens": ["5", "8", "12"]
    }


def test_stop_on_failure_is_explicit_and_keeps_matrix_order() -> None:
    args = PROFILER["parse_profiler_args"](
        PROFILER["build_parser"](),
        [
            "model",
            "--stop-on-failure",
            "gpu-memory-utilization",
            "--speculative-config.num_speculative_tokens",
            "4",
            "5",
            "--gpu-memory-utilization",
            "0.92",
            "0.93",
        ],
    )

    assert args.stop_on_failure == ["gpu-memory-utilization"]
    assert list(args.load_matrix) == [
        "speculative-config.num_speculative_tokens",
        "gpu-memory-utilization",
    ]


@pytest.mark.parametrize("result", [{"runs_ok": 3}, None])
def test_request_profiling_dispatches_by_plugin_capability(monkeypatch, result) -> None:
    seen = {}

    def profile_requests(**kwargs):
        seen.update(kwargs)
        return result

    globals_ = PROFILER["run_request_mode"].__globals__
    monkeypatch.setitem(
        globals_["BACKENDS"],
        "custom",
        SimpleNamespace(profile_requests=profile_requests),
    )
    monkeypatch.setitem(
        globals_, "ENV", {"INFERENCE_MANAGER_PUBLIC_API_KEY": "test-key"}
    )
    arguments = (
        "http://control",
        "model",
        "custom",
        "case",
        "tg",
        3,
        512,
        128,
        0.5,
        0,
        4,
        "metrics-model",
        "/models/tokenizer",
    )
    if result is None:
        with pytest.raises(TypeError, match="invalid profiler results"):
            PROFILER["run_request_mode"](*arguments)
    else:
        assert PROFILER["run_request_mode"](*arguments) is result
    assert seen == {
        "base_url": "http://control",
        "model": "model",
        "tokenizer": "/models/tokenizer",
        "mode": "tg",
        "runs": 3,
        "pp_tokens": 512,
        "tg_tokens": 128,
        "temperature": 0.5,
        "concurrent": 4,
        "headers": {"Authorization": "Bearer test-key"},
    }


def test_request_profiling_keeps_generic_metrics_fallback(monkeypatch) -> None:
    globals_ = PROFILER["run_request_mode"].__globals__
    samples = iter(
        [
            {},
            {
                "prefill_tokens": 16,
                "prefill_seconds": 2,
                "decode_tokens": 6,
                "decode_seconds": 1,
            },
        ]
    )
    monkeypatch.setitem(
        globals_["BACKENDS"],
        "custom",
        SimpleNamespace(metrics=lambda *_: next(samples)),
    )
    monkeypatch.setitem(globals_, "get_text", lambda *_: "native metrics")
    monkeypatch.setitem(
        globals_,
        "send_completion",
        lambda *_, **__: ({"usage": {"prompt_tokens": 8, "completion_tokens": 3}}, 0.1),
    )

    result = PROFILER["run_request_mode"](
        "http://control", "model", "custom", "case", "tg", 2, 8, 3, None
    )

    assert result["runs_ok"] == 2
    assert result["prompt_tokens"] == 16
    assert result["generation_tokens"] == 6
    assert result["phases"]["pp_tps"] == 8
    assert result["phases"]["tg_tps"] == 6


def test_native_vllm_benchmark_metrics(monkeypatch) -> None:
    seen = {"calls": 0}

    def fake_run(arguments):
        seen["calls"] += 1
        seen["arguments"] = arguments
        return {
            "duration": 2,
            "completed": 4,
            "failed": 0,
            "total_input_tokens": 2048,
            "total_output_tokens": 512,
            "output_throughput": 256,
            "start_times": [0, 0, 0, 0],
            "ttfts": [1, 1, 1, 1],
            "latencies": [2, 2, 2, 2],
            "output_lens": [128, 128, 128, 128],
            "spec_decode_num_drafts": 100,
            "spec_decode_draft_tokens": 800,
            "spec_decode_accepted_tokens": 175,
            "spec_decode_acceptance_rate": 21.875,
            "spec_decode_acceptance_length": 2.75,
            "spec_decode_per_position_acceptance_rates": [0.8, 0.5],
        }

    monkeypatch.setattr(vllm_profiling, "run_native_vllm_bench", fake_run)

    result = vllm_profiling.profile_requests(
        base_url="http://control",
        model="model",
        tokenizer="/models/tokenizer",
        mode="tg",
        runs=4,
        pp_tokens=512,
        tg_tokens=128,
        temperature=None,
        concurrent=4,
        headers={"Authorization": "Bearer test-key"},
    )

    assert result["phases"]["tg_tps"] == 508
    assert result["phases"]["decode_seconds"] == 4
    assert result["speculative"]["avg_accepted"] == 1.75
    assert result["speculative"]["mean_accept_len"] == 2.75
    assert seen["calls"] == 4
    assert seen["arguments"][:2] == ["--backend", "openai"]
    assert "--temperature" not in seen["arguments"]
    assert seen["arguments"][-2:] == [
        "--header",
        "Authorization=Bearer test-key",
    ]


def test_native_vllm_benchmark_repeats_and_reports_sample_deviation(
    monkeypatch,
) -> None:
    calls = []

    def fake_trial(*args):
        calls.append(args)
        sample = len(calls)
        return {
            "duration": 1,
            "completed": 4,
            "failed": 0,
            "total_input_tokens": 100 * sample,
            "total_output_tokens": 128,
            "output_throughput": 10 * sample,
            "start_times": [0, 0, 0, 0],
            "ttfts": [0, 0, 0, 0],
            "latencies": [12.4 / sample] * 4,
            "output_lens": [32, 32, 32, 32],
            "spec_decode_num_drafts": 10,
            "spec_decode_draft_tokens": 80,
            "spec_decode_accepted_tokens": sample,
            "spec_decode_acceptance_rate": sample / 80 * 100,
            "spec_decode_acceptance_length": 1 + sample / 10,
        }

    monkeypatch.setattr(vllm_profiling, "run_vllm_bench_serve_once", fake_trial)

    result = vllm_profiling.profile_requests(
        base_url="http://control",
        model="model",
        tokenizer="/models/tokenizer",
        mode="tg",
        runs=8,
        pp_tokens=512,
        tg_tokens=128,
        temperature=None,
        concurrent=4,
        headers={},
    )

    assert len(calls) == 8
    assert result["runs_ok"] == 8
    assert result["phases"]["tg_tps"] == 45
    assert result["phases"]["tg_tps_std"] == pytest.approx(24.494897)
    assert result["speculative"]["avg_accepted"] == 0.45
    assert result["speculative"]["avg_accepted_std"] == pytest.approx(0.244949)


def test_measurements_parse_separately_from_load_matrix() -> None:
    args = PROFILER["parse_profiler_args"](
        PROFILER["build_parser"](),
        [
            "model",
            "--measure",
            "kv-gib",
            "kv-tokens",
            "--pp",
            "512",
            "2048",
            "--tg",
            "128",
            "--concurrent",
            "1",
            "4",
            "--measure-by",
            "gpu-memory-utilization=kv-gib,kv-tokens",
            "--gpu-memory-utilization",
            "0.92",
            "0.93",
        ],
    )

    assert args.format == "markdown"
    assert args.measure == ["kv-gib", "kv-tokens"]
    assert args.pp_tokens == [512, 2048]
    assert args.tg_tokens == [128]
    assert args.concurrent == [1, 4]
    assert args.load_matrix == {"gpu-memory-utilization": ["0.92", "0.93"]}
    assert args.measure_by == {"gpu-memory-utilization": ["kv-gib", "kv-tokens"]}
    assert PROFILER["measurements_for_case"](
        args, {"gpu-memory-utilization": "0.92"}
    ) == {"kv-gib", "kv-tokens", "pp", "tg"}
    assert PROFILER["measurements_for_case"](
        args, {"gpu-memory-utilization": "0.93"}
    ) == {"kv-gib", "kv-tokens"}


@pytest.mark.parametrize(
    "backend, option",
    [("vllm", "max-num-seqs"), ("llama.cpp", "parallel"), ("custom", "slots")],
)
def test_concurrency_launch_capacity_uses_normal_matrix_overrides(
    monkeypatch, backend, option
) -> None:
    globals_ = PROFILER["parse_profiler_args"].__globals__
    if backend == "custom":
        monkeypatch.setitem(
            globals_["BACKENDS"],
            backend,
            SimpleNamespace(PROFILE_CONCURRENCY_ARG=option),
        )
    record = {"backend": backend, "args": {option: 4}}
    monkeypatch.setitem(globals_, "configured_model_record", lambda _model: record)
    commands = []
    monkeypatch.setitem(
        globals_,
        "run_streamed_command",
        lambda command, *_args, **_kwargs: commands.append(command),
    )
    for concurrent, explicit, expected in (
        ([], [], None),
        (["1"], [], ["1"]),
        (["1", "4", "8", "16"], [], ["16"]),
        (["16", "4", "1"], [], ["16"]),
        (["1", "16"], ["2", "32"], ["2", "32"]),
    ):
        argv = ["model", "--gpu-memory-utilization", "0.90", "0.95"]
        if concurrent:
            argv += ["--concurrent", *concurrent]
        if explicit:
            argv += [f"--{option}", *explicit]
        args = PROFILER["parse_profiler_args"](PROFILER["build_parser"](), argv)
        assert args.load_matrix.get(option) == expected
        assert args.concurrent == [int(value) for value in concurrent or ["1"]]
        cases = PROFILER["build_load_cases"](args.load_matrix)
        assert len(cases) == 2 * len(expected or [None])
        commands.clear()
        for case in cases:
            PROFILER["load_model"]("model", case)
        for case, command in zip(cases, commands, strict=True):
            if expected is None:
                assert f"--{option}" not in command
            else:
                assert command[command.index(f"--{option}") + 1] == case[option]
                assert f"{option}-{case[option]}" in PROFILER["case_slug"](case)
    assert record["args"] == {option: 4}


def test_explicit_stop_options_prune_without_reordering_dimensions() -> None:
    matrix = {
        "attention-backend": ["FLASHINFER", "TRITON_ATTN"],
        "gpu-memory-utilization": ["0.92", "0.93", "0.94"],
        "speculative-config": ["mtp3", "mtp4"],
    }
    stop_options = ["gpu-memory-utilization"]
    cases = PROFILER["build_load_cases"](matrix)
    failed = [
        {
            "attention-backend": "FLASHINFER",
            "speculative-config": "mtp3",
            "gpu-memory-utilization": "0.93",
        }
    ]

    assert list(cases[0]) == list(matrix)
    assert PROFILER["higher_failed_branch"](
        {
            "attention-backend": "FLASHINFER",
            "speculative-config": "mtp3",
            "gpu-memory-utilization": "0.94",
        },
        failed,
        matrix,
        stop_options,
    )
    assert not PROFILER["higher_failed_branch"](
        {
            "attention-backend": "FLASHINFER",
            "speculative-config": "mtp4",
            "gpu-memory-utilization": "0.92",
        },
        failed,
        matrix,
        stop_options,
    )


def test_wait_for_control_includes_http_error_body() -> None:
    class FakeResponse:
        status_code = 400
        url = "http://control/control/models"
        text = """{"error": "'name'"}"""

        def raise_for_status(self):
            raise PROFILER["requests"].HTTPError(
                "400 Client Error: Bad Request for url: http://control/control/models",
                response=self,
            )

    globals_ = PROFILER["wait_for_control"].__globals__
    original_get = globals_["requests"].get
    calls = 0

    def fake_get(*args, **kwargs):
        nonlocal calls
        calls += 1
        return FakeResponse()

    globals_["requests"].get = fake_get
    try:
        with pytest.raises(RuntimeError) as exc_info:
            PROFILER["wait_for_control"]("http://control", 120)
    finally:
        globals_["requests"].get = original_get

    assert calls == 1
    assert """response: {"error": "'name'"}""" in str(exc_info.value)


@pytest.mark.parametrize("temperature", [None, 0.5])
def test_profile_completion_preserves_request_defaults(monkeypatch, temperature) -> None:
    seen = {}
    globals_ = PROFILER["send_completion"].__globals__
    monkeypatch.setitem(globals_, "ENV", {"INFERENCE_MANAGER_PUBLIC_API_KEY": "inherited"})
    selected = {"INFERENCE_MANAGER_PUBLIC_API_KEY": "secret"}
    response = PROFILER["requests"].Response()
    response.status_code = 200
    response._content = b'{"usage": {"completion_tokens": 2}}'
    monkeypatch.setattr(PROFILER["requests"], "request",
                        lambda method, url, **kwargs: seen.update(method=method, url=url, **kwargs) or response)
    payload, elapsed = PROFILER["send_completion"]("http://control", "model", "prompt", 8, temperature, env=selected)
    assert payload["usage"]["completion_tokens"] == 2 and elapsed >= 0
    body = {"model": "model", "prompt": "prompt", "max_tokens": 8}
    if temperature is not None:
        body["temperature"] = temperature
    assert seen == {"method": "POST", "url": "http://control/v1/completions",
                    "headers": {"Authorization": "Bearer secret"}, "timeout": 600, "json": body}
    response._content = b'[]'
    with pytest.raises(RuntimeError, match="non-object"):
        PROFILER["send_completion"]("http://control", "model", "prompt", 8, temperature, env=selected)


def test_phase_metrics_use_canonical_plugin_counter_deltas() -> None:
    before = {
        "prefill_tokens": 100,
        "prefill_seconds": 2,
        "generation_tokens": 20,
        "completed_requests": 4,
        "decode_tokens": 16,
        "decode_seconds": 1,
    }
    after = {
        "prefill_tokens": 700,
        "prefill_seconds": 4,
        "generation_tokens": 50,
        "completed_requests": 7,
        "decode_tokens": 43,
        "decode_seconds": 4,
    }

    metrics = PROFILER["phase_metrics"](before, after)

    assert metrics["prefill_tokens"] == 600
    assert metrics["pp_tps"] == 300
    assert metrics["decode_tokens"] == 27
    assert metrics["tg_tps"] == 9


def test_backend_metrics_delegates_without_prefix_guessing(monkeypatch) -> None:
    plugin = SimpleNamespace(metrics=lambda text, model: {f"{model}:{text}": 1})
    monkeypatch.setitem(PROFILER["BACKENDS"], "custom", plugin)

    assert PROFILER["backend_metrics"]("custom", "opaque", "model") == {
        "model:opaque": 1
    }


def test_speculative_metrics_use_canonical_plugin_counter_deltas() -> None:
    before = {
        "drafts": 2,
        "draft_tokens": 4,
        "accepted_tokens": 2,
        "accepted_per_position": {0: 2, 1: 1},
    }
    after = {
        "drafts": 5,
        "draft_tokens": 10,
        "accepted_tokens": 5,
        "accepted_per_position": {0: 5, 1: 3},
    }

    metrics = PROFILER["speculative_metrics"](before, after, 3)

    assert metrics["drafts"] == 3
    assert metrics["draft_tokens"] == 6
    assert metrics["accepted"] == 3
    assert metrics["accept_rate"] == 0.5
    assert metrics["avg_accepted"] == 1.0
    assert metrics["pos0_rate"] == 1.0
    assert metrics["pos1_rate"] == pytest.approx(2 / 3)


def test_failed_result_preserves_backend_and_reason() -> None:
    result = PROFILER['failed_result']('case', 'qwen3.6:35b', reason='backend unsupported', metadata={'backend': 'vllm', 'attention_backend': 'TRITON_ATTN', 'moe_backend': 'marlin', 'mtp_tokens': 2})

    assert result["status"] == "load_failed"
    assert result["attention_backend"] == "TRITON_ATTN"
    assert result["moe_backend"] == "marlin"
    assert result["mtp_moe_backend"] == ""
    assert result["failure_reason"] == "backend unsupported"


def test_failure_reason_extracts_job_error() -> None:
    output = 'loading\n{\n  "status": "failed",\n  "error": "backend unsupported"\n}\n'

    assert PROFILER["failure_reason"](output) == "backend unsupported"


def test_failure_reason_prefers_load_error_over_memory_summary() -> None:
    output = """\
load failed: engine core initialization failed
GPU memory stats:
Present components:
  other/system: 0.00 GiB
"""

    assert PROFILER["failure_reason"](output) == "engine core initialization failed"


def test_exception_excerpt_extracts_backend_exception_once() -> None:
    output = """\
load failed: engine core initialization failed
backend exception:
Traceback (most recent call last):
  File "/opt/vllm/foo.py", line 10, in load
ValueError: backend unsupported
GPU memory: 2.00 GiB used / 32.00 GiB total
Try a lower --vram-budget.
"""

    assert (
        PROFILER["exception_excerpt"](output)
        == """\
Traceback (most recent call last):
  File "/opt/vllm/foo.py", line 10, in load
ValueError: backend unsupported"""
    )


def test_exception_excerpt_stops_at_indented_memory_summary() -> None:
    output = """\
backend exception:
  (EngineCore pid=42) ValueError: backend unsupported
  GPU memory: 2.00 GiB used / 32.00 GiB total
  Try a lower --vram-budget.
"""

    assert PROFILER["exception_excerpt"](output) == (
        "(EngineCore pid=42) ValueError: backend unsupported"
    )


def test_grouped_exceptions_deduplicates_identical_failures() -> None:
    results = [
        PROFILER['failed_result']('case-a', 'model', reason='generic', exception='ValueError: unsupported', metadata={'backend': 'vllm', 'attention_backend': 'FLASHINFER', 'moe_backend': 'cutlass', 'mtp_tokens': 1}),
        PROFILER['failed_result']('case-b', 'model', reason='generic', exception='ValueError: unsupported', metadata={'backend': 'vllm', 'attention_backend': 'TRITON_ATTN', 'moe_backend': 'cutlass', 'mtp_tokens': 1}),
    ]

    groups = PROFILER["grouped_exceptions"](results)

    assert groups == [
        {
            "exception": "ValueError: unsupported",
            "cases": "case-a, case-b",
            "case_count": "2",
        }
    ]


def test_render_results_table_is_clean_and_complete() -> None:
    failed = PROFILER['failed_result']('failed-case', 'model', reason='generic', exception='Traceback\nValueError: unsupported', metadata={'backend': 'vllm', 'attention_backend': 'FLASHINFER', 'moe_backend': 'marlin', 'mtp_tokens': 2, 'mtp_moe_backend': 'triton'})
    table = PROFILER["render_results_table"]([failed])

    assert "FLASHINFER" in table
    assert "marlin" in table
    assert "triton" in table
    assert "load_failed" in table
    assert "Traceback" not in table
    assert "unsupported" not in table


def test_render_results_table_hides_per_position_acceptance() -> None:
    result = PROFILER['failed_result']('case', 'model', reason='', metadata={'backend': 'vllm', 'attention_backend': 'FLASHINFER', 'moe_backend': 'flashinfer_b12x', 'mtp_tokens': 3, 'mtp_moe_backend': 'triton'})
    result.update(
        {
            "status": "ok",
            "drafts": 100,
            "accept_rate": 0.75,
            "avg_accepted": 2.25,
            "pos0_rate": 0.90,
            "pos1_rate": 0.60,
            "pos2_rate": 0.30,
        }
    )

    table = PROFILER["render_results_table"]([result])

    assert "accept" in table
    assert "2.25" in table
    assert "acc1" not in table
    assert "acc2" not in table
    assert "90.0%" not in table


def test_skipped_results_are_hidden_from_table_and_tsv(tmp_path: Path) -> None:
    failed = PROFILER['failed_result']('failed', 'model', reason='unsupported', metadata={'backend': 'vllm', 'attention_backend': 'FLASHINFER', 'moe_backend': 'flashinfer_b12x', 'mtp_tokens': 0})
    skipped = PROFILER['skipped_result']('skipped', 'model', reason='skipped after failure', metadata={'attention_backend': 'FLASHINFER', 'moe_backend': 'flashinfer_b12x', 'mtp_tokens': 1, 'mtp_moe_backend': 'triton'})
    results_path = tmp_path / "results.tsv"

    table = PROFILER["render_results_table"]([failed, skipped])
    PROFILER["write_results"](results_path, [failed, skipped])
    tsv = results_path.read_text(encoding="utf-8")

    assert "failed" in table
    assert "skipped" not in table
    assert "failed" in tsv
    assert "skipped" not in tsv


def test_resume_results_loads_completed_rows_and_can_retry_failures(
    tmp_path: Path,
) -> None:
    ok = PROFILER['failed_result']('ok-case', 'model', reason='', metadata={'backend': 'vllm', 'attention_backend': 'FLASHINFER', 'moe_backend': 'flashinfer_b12x', 'mtp_tokens': 0})
    ok["status"] = "ok"
    failed = PROFILER['failed_result']('failed-case', 'model', reason='unsupported', metadata={'backend': 'vllm', 'attention_backend': 'FLASHINFER', 'moe_backend': 'flashinfer_b12x', 'mtp_tokens': 1})
    skipped = PROFILER['skipped_result']('skipped-case', 'model', reason='skipped after failure', metadata={'attention_backend': 'FLASHINFER', 'moe_backend': 'flashinfer_b12x', 'mtp_tokens': 2})
    results_path = tmp_path / "results.tsv"
    PROFILER["write_results"](results_path, [ok, failed, skipped])

    resumed, by_case = PROFILER["resume_results"](results_path)
    retry_resumed, retry_by_case = PROFILER["resume_results"](
        results_path,
        retry_failed=True,
    )

    assert [result["case"] for result in resumed] == ["ok-case", "failed-case"]
    assert set(by_case) == {"ok-case", "failed-case"}
    assert [result["case"] for result in retry_resumed] == ["ok-case"]
    assert set(retry_by_case) == {"ok-case"}


def test_render_results_table_labels_configured_token_counts() -> None:
    result = PROFILER['failed_result']('case', 'model', reason='', metadata={'backend': 'vllm', 'attention_backend': 'FLASHINFER', 'moe_backend': 'flashinfer_b12x', 'mtp_tokens': 0})

    table = PROFILER["render_results_table"](
        [result],
        pp_tokens=512,
        tg_tokens=128,
    )

    assert "pp512-c1" in table
    assert "tg128-c1" in table
    assert "pp tok/s" not in table
    assert "tg tok/s" not in table


def test_render_results_table_uses_measurement_columns_and_failure_dashes() -> None:
    result = PROFILER['failed_result']('case', 'model', reason='boom', metadata={'backend': 'vllm', 'attention_backend': 'FLASHINFER', 'moe_backend': 'flashinfer_b12x', 'mtp_tokens': 3})
    table = PROFILER["render_results_table"](
        [result],
        pp_tokens=[512, 2048],
        tg_tokens=[128],
        measures=["kv-gib", "acceptance"],
        concurrencies=[1, 4],
    )

    assert table.startswith("| attention |")
    assert "pp512-c1" in table
    assert "pp2048-c4" in table
    assert "tg128-c4" in table
    assert "boom" not in table
    assert "load_failed | - | - | - | - | - | - | - | -" in table

    tsv = PROFILER["render_results_table"]([result], table_format="tsv", measures=[])
    assert tsv.startswith("attention\tmoe\t")


def test_concurrent_throughput_cell_shows_total_and_each() -> None:
    result = PROFILER['failed_result']('case', 'model', reason='', metadata={'backend': 'vllm', 'attention_backend': 'FLASHINFER', 'moe_backend': 'flashinfer_b12x', 'mtp_tokens': 3})
    result.update(
        {
            "status": "ok",
            "pp512_c4_tps": 104.4,
            "pp512_c4_tps_total": 411.7,
            "drafts": 100,
            "accepted_tokens": 168,
        }
    )
    table = PROFILER["render_results_table"](
        [result],
        pp_tokens=[512],
        tg_tokens=[],
        measures=["acceptance"],
        concurrencies=[4],
    )

    assert "104.4 (26.1×4)" in table
    assert "avg accepted" in table
    assert "1.68" in table


def test_explicit_row_options_hide_inherited_backend_settings() -> None:
    result = PROFILER['failed_result']('case', 'model', reason='', metadata={'backend': 'vllm', 'attention_backend': 'FLASHINFER', 'moe_backend': 'flashinfer_b12x', 'mtp_tokens': 3})
    result.update(
        {
            "status": "ok",
            "gpu_memory_utilization": "0.94",
            "speculative_config": '{"method":"mtp","num_speculative_tokens":3}',
        }
    )
    table = PROFILER["render_results_table"](
        [result],
        measures=[],
        row_options=["speculative-config", "gpu-memory-utilization"],
    )

    assert table.startswith("| MTP | GPU util | status |")
    assert "| 3 | 0.94 | ok |" in table
    assert "attention" not in table
    assert "moe" not in table
    assert "speculative_config" not in table


def test_render_results_table_hides_kv_layout_column() -> None:
    result = PROFILER['failed_result']('case', 'model', reason='', metadata={'backend': 'vllm', 'attention_backend': 'FLASHINFER', 'moe_backend': 'flashinfer_b12x', 'mtp_tokens': 0, 'kv_cache_dtype': 'fp8_e4m3', 'kv_cache_layout': 'HND'})

    table = PROFILER["render_results_table"]([result])

    assert "kv" in table
    assert "fp8_e4m3" in table
    assert "kv layout" not in table
    assert "HND" not in table


def test_load_model_omits_moe_backend_when_unset() -> None:
    globals_ = PROFILER["load_model"].__globals__
    original_run = globals_["run_streamed_command"]
    captured: dict[str, object] = {}

    def fake_run(command, timeout, stream_output=False):
        captured["command"] = command
        captured["timeout"] = timeout
        captured["stream_output"] = stream_output
        return PROFILER["subprocess"].CompletedProcess(command, 0, "")

    globals_["run_streamed_command"] = fake_run
    try:
        PROFILER["load_model"](
            "qwen3.6:27b",
            {
                "attention-backend": "FLASHINFER",
                "speculative-config": '{"method":"mtp","num_speculative_tokens":1}',
            },
        )
    finally:
        globals_["run_streamed_command"] = original_run

    command = captured["command"]
    assert "--attention-backend" in command
    assert "--speculative-config" in command
    assert "--moe-backend" not in command


def test_running_model_uses_selected_model_only_for_ready_backend() -> None:
    assert (
        PROFILER["running_model"](
            {
                "active_model": None,
                "selected_model": "model",
                "backend_status": "ready",
            }
        )
        == "model"
    )
    assert (
        PROFILER["running_model"](
            {
                "active_model": None,
                "selected_model": "model",
                "backend_status": "stopped",
            }
        )
        is None
    )


def test_current_backend_uses_launch_identity_not_metric_prefix(monkeypatch) -> None:
    monkeypatch.setitem(PROFILER["BACKENDS"], "custom", SimpleNamespace())
    monkeypatch.setitem(
        PROFILER["current_backend"].__globals__,
        "configured_model_record",
        lambda model: {"backend": "custom"},
    )

    assert (
        PROFILER["current_backend"](
            {
                "backend_launch_status": {"backend": "custom"},
                "record": {"backend": "vllm"},
            },
            "model",
        )
        == "custom"
    )
    assert PROFILER["current_backend"]({}, "model") == "custom"




@pytest.mark.parametrize(("visibility", "expected"), [
    ("GPU-second", (0.0, 16.0)), ("GPU-first", (30.0, 32.0)),
    ("GPU-first,GPU-second", (None, None)), ("", (None, None)),
    ("GPU-missing", (None, None)),
])
def test_live_gpu_memory_uses_the_launched_assignment(monkeypatch, visibility, expected) -> None:
    globals_ = PROFILER["live_gpu_memory_gib"].__globals__
    devices = [
        {"uuid": "GPU-first", "used_gib": 30.0, "total_gib": 32.0},
        {"uuid": "GPU-second", "used_gib": 0.0, "total_gib": 16.0},
    ]
    monkeypatch.setitem(globals_, "gpu_memory_snapshot", lambda: {"devices": devices})
    current = {"backend_launch_status": {"device_env": {"CUDA_VISIBLE_DEVICES": visibility}}}
    assert PROFILER["live_gpu_memory_gib"](current) == expected
    monkeypatch.setitem(globals_, "gpu_memory_snapshot", dict)
    assert PROFILER["live_gpu_memory_gib"](current) == (None, None)


def test_run_case_skips_failed_load_logs_when_requested(tmp_path: Path) -> None:
    completed = PROFILER["subprocess"].CompletedProcess(
        args=["inference-manager"],
        returncode=1,
        stdout="Traceback\nValueError: secret backend failure\n",
    )

    globals_ = PROFILER["run_case"].__globals__
    original_load_model = globals_["load_model"]
    globals_["load_model"] = lambda *args, **kwargs: completed
    try:
        result = PROFILER["run_case"](
            SimpleNamespace(
                model="model",
                load_timeout=1,
                no_save=True,
                pp_tokens=512,
                tg_tokens=128,
                runs=1,
                temperature=0,
            ),
            "http://control",
            {
                "attention-backend": "FLASHINFER",
                "moe-backend": "flashinfer_b12x",
                "speculative-config": '{"method":"mtp","num_speculative_tokens":0}',
            },
        )
    finally:
        globals_["load_model"] = original_load_model

    case_dir = (
        tmp_path
        / "defaults__attention-backend-FLASHINFER__moe-backend-flashinfer_b12x__speculative-config-_method_mtp_num_speculative_tokens_0_"
    )
    assert result["status"] == "load_failed"
    assert result["failure_reason"] == "ValueError: secret backend failure"
    assert result["exception"] == ""
    assert not case_dir.exists()
    assert not (case_dir / "load.log").exists()
    assert not (case_dir / "exception.txt").exists()


def test_run_case_skips_successful_load_log_when_requested(tmp_path: Path) -> None:
    completed = PROFILER["subprocess"].CompletedProcess(
        args=["inference-manager"],
        returncode=0,
        stdout="secret successful load log\n",
    )

    globals_ = PROFILER["run_case"].__globals__
    originals = {
        "load_model": globals_["load_model"],
        "get_json": globals_["get_json"],
        "get_text": globals_["get_text"],
        "run_request_mode": globals_["run_request_mode"],
        "backend_metrics": globals_["backend_metrics"],
        "live_gpu_memory_gib": globals_["live_gpu_memory_gib"],
    }
    requests = []
    globals_["load_model"] = lambda *args, **kwargs: completed
    globals_["get_json"] = lambda *args, **kwargs: {
        "record": {
            "name": "served-model",
            "backend": "vllm",
            "args": {"kv-cache-dtype": "fp8_e4m3", "kv-cache-layout": "HND"},
        },
        "backend_launch_status": {"backend": "vllm"},
    }
    globals_["get_text"] = lambda *args, **kwargs: ""
    globals_["backend_metrics"] = lambda *args, **kwargs: {}
    globals_["live_gpu_memory_gib"] = lambda _current: (30.0, 32.0)

    def fake_request_mode(_base_url, model, *_args, **_kwargs):
        requests.append((model, _args))
        return {
            "runs_ok": 1,
            "wall_seconds": 0.1,
            "prompt_tokens": 8,
            "generation_tokens": 2,
            "errors": [],
            "phases": {
                "prefill_tokens": 8,
                "prefill_seconds": 0.1,
                "pp_tps": 80,
                "decode_tokens": 2,
                "decode_seconds": 0.1,
                "tg_tps": 20,
            },
            "speculative": {
                "drafts": 0,
                "draft_tokens": 0,
                "accepted": 0,
                "accept_rate": 0,
                "avg_accepted": 0,
                "mean_accept_len": 0,
            },
        }

    globals_["run_request_mode"] = fake_request_mode
    try:
        result = PROFILER["run_case"](
            SimpleNamespace(
                model="model",
                load_timeout=1,
                no_save=True,
                pp_tokens=8,
                tg_tokens=2,
                runs=1,
                temperature=0,
                concurrent=[1, 4],
                measure=["gpu-gib"],
                measure_by={"gpu-memory-utilization": ["gpu-gib"]},
                load_matrix={"gpu-memory-utilization": ["0.90", "0.91"]},
            ),
            "http://control",
            {
                "attention-backend": "FLASHINFER",
                "moe-backend": "flashinfer_b12x",
                "speculative-config": '{"method":"mtp","num_speculative_tokens":0}',
                "gpu-memory-utilization": "0.91",
            },
        )
    finally:
        globals_.update(originals)

    case_dir = (
        tmp_path
        / "defaults__attention-backend-FLASHINFER__moe-backend-flashinfer_b12x__speculative-config-_method_mtp_num_speculative_tokens_0_"
    )
    assert result["status"] == "ok"
    assert result["kv_cache_dtype"] == "fp8_e4m3"
    assert result["kv_cache_layout"] == "HND"
    assert result["gpu_used_gib"] == 30.0
    assert not result.get("pp8_c1_tps")
    assert not result.get("tg2_c1_tps")
    assert len(requests) == 1
    assert requests[0][0] == "model"
    assert requests[0][1][2:6] == ("tg", 1, 8, 2)
    assert requests[0][1][8] == 4
    assert not case_dir.exists()
    assert not (case_dir / "load.log").exists()


def test_model_name_is_in_default_directory_and_result_filenames(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setitem(
        PROFILER["default_output_dir"].__globals__, "PROFILE_ROOT", tmp_path
    )
    slug = PROFILER["model_slug"]("qwen3.6:35b")
    paths = PROFILER["result_paths"](tmp_path, "qwen3.6:35b")

    assert slug == "qwen3.6_35b"
    assert PROFILER["default_output_dir"]("qwen3.6:35b").name.endswith("-qwen3.6_35b")
    assert PROFILER["default_output_dir"]("qwen3.6:35b").parent == tmp_path
    assert paths == {
        "results": tmp_path / "qwen3.6_35b-results.tsv",
        "table": tmp_path / "qwen3.6_35b-table.md",
        "exceptions": tmp_path / "qwen3.6_35b-exceptions.tsv",
    }


def test_split_leading_models_stops_at_first_option() -> None:
    assert PROFILER["split_leading_models"](
        ["qwen3.6:27b", "qwen3.6:27b-pruned", "--runs", "1"]
    ) == (["qwen3.6:27b", "qwen3.6:27b-pruned"], ["--runs", "1"])


@pytest.mark.parametrize("argv", [["--help"], ["-h"], ["first", "second", "--help"]])
def test_profiler_help_does_not_acquire_lock(monkeypatch, capsys, argv) -> None:
    def reject_lock():
        raise AssertionError("help must not acquire the profiler lock")

    monkeypatch.setitem(PROFILER["main"].__globals__, "profiler_lock", reject_lock)

    with pytest.raises(SystemExit) as exc:
        PROFILER["main"](argv, prog="inference-manager profile")

    assert exc.value.code == 0
    assert "inference-manager profile" in capsys.readouterr().out


def test_profiler_lock_rejects_overlap(tmp_path: Path) -> None:
    lock_path = tmp_path / "profile.lock"

    with PROFILER["profiler_lock"](lock_path):  # noqa: SIM117
        with pytest.raises(SystemExit, match="another profiler is already running"):
            with PROFILER["profiler_lock"](lock_path):
                pass


def test_profiler_lock_windows_uses_nonblocking_byte_lock(
    tmp_path, monkeypatch
) -> None:
    lock_path = tmp_path / "profile.lock"
    calls = []

    def locking(fd, mode, size):
        assert lock_path.read_bytes()
        calls.append((fd, mode, size))
        if len(calls) > 1:
            raise PermissionError(13, "locked")

    globals_ = PROFILER["profiler_lock"].__wrapped__.__globals__
    monkeypatch.setitem(globals_, "os", SimpleNamespace(name="nt", getpid=lambda: 1234))
    monkeypatch.setitem(
        sys.modules, "msvcrt", SimpleNamespace(LK_NBLCK=2, locking=locking)
    )

    with (
        PROFILER["profiler_lock"](lock_path),
        pytest.raises(SystemExit, match="PID 1234"),
        PROFILER["profiler_lock"](lock_path),
    ):
        pass

    assert [(mode, size) for _, mode, size in calls] == [(2, 1), (2, 1)]


def run_profile_main(
    monkeypatch,
    active_model: str | None,
    case_result: dict | BaseException,
    restore_returncode: int = 0,
) -> tuple[list[tuple], list[str]]:
    globals_ = PROFILER["main"].__globals__
    calls: list[tuple] = []
    logs: list[str] = []

    def fake_run_case(*_args, **_kwargs):
        if isinstance(case_result, BaseException):
            raise case_result
        return case_result

    def fake_load(model, load_args=None, timeout=1200, stream_output=False):
        calls.append(("load", model, load_args, timeout, stream_output))
        return PROFILER["subprocess"].CompletedProcess(
            ["inference-manager", "load", model],
            restore_returncode,
            "restore failed" if restore_returncode else "",
        )

    def fake_unload(timeout=1200, stream_output=False):
        calls.append(("unload", timeout, stream_output))
        return PROFILER["subprocess"].CompletedProcess(
            ["inference-manager", "unload"],
            restore_returncode,
            "restore failed" if restore_returncode else "",
        )

    monkeypatch.setitem(globals_, "read_control_url", lambda _env: "http://control")
    monkeypatch.setitem(globals_, "wait_for_service", lambda *_args: None)
    monkeypatch.setitem(
        globals_,
        "get_json",
        lambda *_args: {"active_model": active_model},
    )
    monkeypatch.setitem(globals_, "run_case", fake_run_case)
    monkeypatch.setitem(globals_, "load_model", fake_load)
    monkeypatch.setitem(globals_, "unload_model", fake_unload)
    monkeypatch.setitem(globals_, "print_progress", lambda *_args: None)
    monkeypatch.setitem(globals_, "clear_progress_line", lambda: None)
    monkeypatch.setitem(globals_, "log", logs.append)
    monkeypatch.setitem(globals_, "profiler_lock", nullcontext)
    return calls, logs


def main_result(status: str) -> dict:
    result = PROFILER['failed_result']('defaults', 'profiled', reason='failed' if status != 'ok' else '', metadata={'backend': 'vllm', 'attention_backend': '', 'moe_backend': '', 'mtp_tokens': 0})
    result["status"] = status
    return result


def test_main_restores_previous_model_after_success(monkeypatch, tmp_path) -> None:
    calls, _logs = run_profile_main(monkeypatch, "previous", main_result("ok"))
    monkeypatch.setitem(PROFILER["main"].__globals__, "PROFILE_ROOT", tmp_path)

    assert PROFILER["main"](["profiled", "--no-save"]) == 0
    assert calls == [("load", "previous", None, 1200, True)]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("status", ["load_failed", "request_failed"])
def test_main_restores_previous_model_after_failed_case(monkeypatch, status) -> None:
    calls, _logs = run_profile_main(
        monkeypatch,
        "previous",
        main_result(status),
    )

    assert PROFILER["main"](["profiled", "--no-save"]) == 1
    assert calls == [("load", "previous", None, 1200, True)]


def test_main_restores_unloaded_state(monkeypatch) -> None:
    calls, _logs = run_profile_main(monkeypatch, None, main_result("ok"))

    assert PROFILER["main"](["profiled", "--no-save"]) == 0
    assert calls == [("unload", 1200, True)]


def test_main_restores_previous_model_after_keyboard_interrupt(monkeypatch) -> None:
    calls, _logs = run_profile_main(monkeypatch, "previous", KeyboardInterrupt())

    with pytest.raises(KeyboardInterrupt):
        PROFILER["main"](["profiled", "--no-save"])

    assert calls == [("load", "previous", None, 1200, True)]


def test_restoration_failure_does_not_hide_keyboard_interrupt(monkeypatch) -> None:
    calls, logs = run_profile_main(
        monkeypatch,
        "previous",
        KeyboardInterrupt(),
        restore_returncode=1,
    )

    with pytest.raises(KeyboardInterrupt):
        PROFILER["main"](["profiled", "--no-save"])

    assert calls == [("load", "previous", None, 1200, True)]
    assert any("profiler restoration failed" in message for message in logs)


@pytest.mark.parametrize("resume", [False, True])
def test_profile_checkpoints_replace_partial_rows_once(tmp_path, monkeypatch, resume) -> None:
    output = tmp_path / "profile results"
    output.mkdir()
    artifacts = PROFILER["result_paths"](output, "profiled", "tsv")
    previous = {**main_result("ok"), "case": "existing"}
    if resume:
        PROFILER["write_results"](artifacts["results"], [previous])
    run_profile_main(monkeypatch, None, main_result("ok"))

    def run_case(_args, _url, _load_args, *, checkpoint, existing):
        assert existing is None
        partial = main_result("running")
        for tokens in (1, 2):
            partial["prompt_tokens"] = tokens
            checkpoint(partial)
            rows = PROFILER["read_results"](artifacts["results"])
            assert [row["case"] for row in rows] == (["existing"] if resume else []) + ["defaults"]
            assert rows[-1]["status"] == "running"
            assert rows[-1]["prompt_tokens"] == str(tokens)
        return {**partial, "status": "ok", "failure_reason": ""}

    monkeypatch.setitem(PROFILER["main"].__globals__, "run_case", run_case)
    args = ["profiled", "--output", str(output), "--format", "tsv"]
    assert PROFILER["main"]([*args, *(["--resume"] if resume else [])]) == 0
    rows = PROFILER["read_results"](artifacts["results"])
    assert [row["case"] for row in rows] == (["existing"] if resume else []) + ["defaults"]
    assert all(row["status"] == "ok" for row in rows)
    assert len(artifacts["table"].read_text().splitlines()) == len(rows) + 1
    assert len(artifacts["exceptions"].read_text().splitlines()) == 1


def test_native_vllm_benchmark_uses_selected_runtime_and_stdin(monkeypatch, tmp_path):
    import json
    from inference_manager import config, registry

    monkeypatch.setattr(config, 'find_config_dir', lambda: tmp_path)
    monkeypatch.setattr(config, 'config_environment', lambda _: {})
    monkeypatch.setattr(config, 'huggingface_cache_dir', lambda *_: tmp_path)
    class FakeRegistry:
        def __init__(self, *_): pass
        def get_model(self, selector):
            assert selector == 'model@variant'
            return {'name': selector}
        def resolve_configuration(self, record):
            return {'paths': {'runtime': str(tmp_path / 'runtime')}, 'environment': {'TEST': 'value'}}
    monkeypatch.setattr(registry, 'Registry', FakeRegistry)
    def run(command, **kwargs):
        assert command[0] == str(tmp_path / 'runtime/bin/python')
        assert json.loads(kwargs['input']) == ['--model', 'model@variant', '--header', 'Authorization=secret']
        assert 'secret' not in str(command)
        assert kwargs['env']['TEST'] == 'value'
        return SimpleNamespace(returncode=0, stdout='{"completed": 1}', stderr='')
    monkeypatch.setattr(vllm_profiling.subprocess, 'run', run)
    assert vllm_profiling.run_native_vllm_bench(['--model', 'model@variant', '--header', 'Authorization=secret']) == {'completed': 1}
