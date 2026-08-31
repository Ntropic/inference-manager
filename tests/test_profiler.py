from __future__ import annotations

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


PROFILER = runpy.run_path(
    str(Path(__file__).resolve().parent.parent / "llm_control" / "cli" / "profile.py")
)


def metric_line(name: str, value: float, **labels: str) -> str:
    rendered = ",".join(f'{key}="{label}"' for key, label in labels.items())
    return f"{name}{{{rendered}}} {value}\n"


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
    config_dir = tmp_path / ".llm-control"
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

    assert PROFILER["mtp_skip_key"](first) == PROFILER["mtp_skip_key"](second)
    assert PROFILER["mtp_skip_key"](second) != PROFILER["mtp_skip_key"](
        different_drafter
    )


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


def test_automatic_stop_options_are_last_and_prune_only_their_branch() -> None:
    matrix = {
        "attention-backend": ["FLASHINFER", "TRITON_ATTN"],
        "gpu-memory-utilization": ["0.92", "0.93", "0.94"],
        "speculative-config": ["mtp3", "mtp4"],
    }
    stop_options = [
        option for option in PROFILER["STOP_ON_FAILURE_OPTIONS"] if option in matrix
    ]
    cases = PROFILER["build_load_cases"](matrix, stop_options)
    failed = [
        {
            "attention-backend": "FLASHINFER",
            "speculative-config": "mtp3",
            "gpu-memory-utilization": "0.93",
        }
    ]

    assert list(cases[0]) == [
        "attention-backend",
        "speculative-config",
        "gpu-memory-utilization",
    ]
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


def test_request_headers_uses_public_api_key(monkeypatch) -> None:
    globals_ = PROFILER["request_headers"].__globals__
    monkeypatch.setitem(globals_, "ENV", {"LLM_CONTROL_PUBLIC_API_KEY": "secret"})

    assert PROFILER["request_headers"]() == {"Authorization": "Bearer secret"}


def test_phase_metrics_use_prefill_and_decode_histogram_deltas() -> None:
    model = "qwen3.6:35b"
    before = "".join(
        [
            metric_line(
                "vllm:request_prefill_kv_computed_tokens_sum", 100, model_name=model
            ),
            metric_line("vllm:request_prefill_time_seconds_sum", 2, model_name=model),
            metric_line("vllm:generation_tokens_total", 20, model_name=model),
            metric_line("vllm:request_decode_time_seconds_count", 4, model_name=model),
            metric_line("vllm:request_decode_time_seconds_sum", 1, model_name=model),
        ]
    )
    after = "".join(
        [
            metric_line(
                "vllm:request_prefill_kv_computed_tokens_sum", 700, model_name=model
            ),
            metric_line("vllm:request_prefill_time_seconds_sum", 4, model_name=model),
            metric_line("vllm:generation_tokens_total", 50, model_name=model),
            metric_line("vllm:request_decode_time_seconds_count", 7, model_name=model),
            metric_line("vllm:request_decode_time_seconds_sum", 4, model_name=model),
        ]
    )

    metrics = PROFILER["phase_metrics"](before, after, model)

    assert metrics["prefill_tokens"] == 600
    assert metrics["pp_tps"] == 300
    assert metrics["decode_tokens"] == 27
    assert metrics["tg_tps"] == 9


def test_phase_metrics_support_llamacpp_counters() -> None:
    before = "\n".join(
        [
            "llamacpp:prompt_tokens_total 100",
            "llamacpp:prompt_seconds_total 2",
            "llamacpp:tokens_predicted_total 20",
            "llamacpp:tokens_predicted_seconds_total 1",
        ]
    )
    after = "\n".join(
        [
            "llamacpp:prompt_tokens_total 700",
            "llamacpp:prompt_seconds_total 4",
            "llamacpp:tokens_predicted_total 50",
            "llamacpp:tokens_predicted_seconds_total 4",
        ]
    )

    metrics = PROFILER["phase_metrics"](before, after, "model")

    assert metrics["pp_tps"] == 300
    assert metrics["decode_tokens"] == 30
    assert metrics["tg_tps"] == 10


def test_speculative_metrics_support_llamacpp_counters() -> None:
    before = "llamacpp:spec_decode_num_drafts_total 2\nllamacpp:spec_decode_num_draft_tokens_total 4\nllamacpp:spec_decode_num_accepted_tokens_total 2\n"
    after = "llamacpp:spec_decode_num_drafts_total 5\nllamacpp:spec_decode_num_draft_tokens_total 10\nllamacpp:spec_decode_num_accepted_tokens_total 5\n"

    metrics = PROFILER["speculative_metrics"](before, after, "model", 3)

    assert metrics["drafts"] == 3
    assert metrics["draft_tokens"] == 6
    assert metrics["accepted"] == 3
    assert metrics["accept_rate"] == 0.5
    assert metrics["avg_accepted"] == 1.0


def test_failed_result_preserves_backend_and_reason() -> None:
    result = PROFILER["failed_result"](
        "case",
        "qwen3.6:35b",
        "TRITON_ATTN",
        "marlin",
        2,
        "backend unsupported",
    )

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
        PROFILER["failed_result"](
            "case-a",
            "model",
            "FLASHINFER",
            "cutlass",
            1,
            "generic",
            "ValueError: unsupported",
        ),
        PROFILER["failed_result"](
            "case-b",
            "model",
            "TRITON_ATTN",
            "cutlass",
            1,
            "generic",
            "ValueError: unsupported",
        ),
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
    failed = PROFILER["failed_result"](
        "failed-case",
        "model",
        "FLASHINFER",
        "marlin",
        2,
        "generic",
        "Traceback\nValueError: unsupported",
        "triton",
    )
    table = PROFILER["render_results_table"]([failed])

    assert "FLASHINFER" in table
    assert "marlin" in table
    assert "triton" in table
    assert "load_failed" in table
    assert "Traceback" not in table
    assert "unsupported" not in table


def test_render_results_table_hides_per_position_acceptance() -> None:
    result = PROFILER["failed_result"](
        "case",
        "model",
        "FLASHINFER",
        "flashinfer_b12x",
        3,
        "",
        mtp_moe_backend="triton",
    )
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
    failed = PROFILER["failed_result"](
        "failed",
        "model",
        "FLASHINFER",
        "flashinfer_b12x",
        0,
        "unsupported",
    )
    skipped = PROFILER["skipped_result"](
        "skipped",
        "model",
        "FLASHINFER",
        "flashinfer_b12x",
        1,
        "skipped after failure",
        mtp_moe_backend="triton",
    )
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
    ok = PROFILER["failed_result"](
        "ok-case",
        "model",
        "FLASHINFER",
        "flashinfer_b12x",
        0,
        "",
    )
    ok["status"] = "ok"
    failed = PROFILER["failed_result"](
        "failed-case",
        "model",
        "FLASHINFER",
        "flashinfer_b12x",
        1,
        "unsupported",
    )
    skipped = PROFILER["skipped_result"](
        "skipped-case",
        "model",
        "FLASHINFER",
        "flashinfer_b12x",
        2,
        "skipped after failure",
    )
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
    result = PROFILER["failed_result"](
        "case",
        "model",
        "FLASHINFER",
        "flashinfer_b12x",
        0,
        "",
    )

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
    result = PROFILER["failed_result"](
        "case",
        "model",
        "FLASHINFER",
        "flashinfer_b12x",
        3,
        "boom",
    )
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
    result = PROFILER["failed_result"](
        "case", "model", "FLASHINFER", "flashinfer_b12x", 3, ""
    )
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

    assert "411.7 (104.4×4)" in table
    assert "avg accepted" in table
    assert "1.68" in table


def test_explicit_row_options_hide_inherited_backend_settings() -> None:
    result = PROFILER["failed_result"](
        "case", "model", "FLASHINFER", "flashinfer_b12x", 3, ""
    )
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
    result = PROFILER["failed_result"](
        "case",
        "model",
        "FLASHINFER",
        "flashinfer_b12x",
        0,
        "",
        kv_cache_dtype="fp8_e4m3",
        kv_cache_layout="HND",
    )

    table = PROFILER["render_results_table"]([result])

    assert "kv" in table
    assert "fp8_e4m3" in table
    assert "kv layout" not in table
    assert "HND" not in table


def test_result_table_row_exposes_status_cell() -> None:
    result = PROFILER["failed_result"](
        "case",
        "model",
        "FLASHINFER",
        "flashinfer_b12x",
        0,
        "",
    )
    result.update(
        {
            "status": "ok",
            "pp_tps": 7000,
            "tg_tps": 120.5,
            "accept_rate": 0.812,
        }
    )

    assert (
        PROFILER["result_table_row"](result)[PROFILER["RESULT_TABLE_STATUS_INDEX"]]
        == "ok"
    )


def test_result_table_row_shows_no_mtp_moe_for_mtp_zero() -> None:
    result = PROFILER["failed_result"](
        "case",
        "model",
        "FLASHINFER",
        "flashinfer_b12x",
        0,
        "",
        mtp_moe_backend="triton",
    )

    row = PROFILER["result_table_row"](result)

    assert row[2] == "-"


def test_result_table_row_failure_status_excludes_error_details() -> None:
    result = PROFILER["failed_result"](
        "case",
        "model",
        "FLASHINFER",
        "flashinfer_b12x",
        0,
        "secret backend failure",
    )

    row = PROFILER["result_table_row"](result)
    assert row[PROFILER["RESULT_TABLE_STATUS_INDEX"]] == "load_failed"
    assert "secret backend failure" not in row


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


def test_live_gpu_memory_gib_reads_current_nvidia_memory(monkeypatch) -> None:
    globals_ = PROFILER["live_gpu_memory_gib"].__globals__
    monkeypatch.setattr(
        globals_["subprocess"],
        "check_output",
        lambda *args, **kwargs: "30720, 32607\n",
    )

    assert PROFILER["live_gpu_memory_gib"]() == (30.0, 32607 / 1024)


def test_run_case_skips_failed_load_logs_when_requested(tmp_path: Path) -> None:
    completed = PROFILER["subprocess"].CompletedProcess(
        args=["llm-control"],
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
            tmp_path,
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
        args=["llm-control"],
        returncode=0,
        stdout="secret successful load log\n",
    )

    globals_ = PROFILER["run_case"].__globals__
    originals = {
        "load_model": globals_["load_model"],
        "get_json": globals_["get_json"],
        "get_text": globals_["get_text"],
        "send_completion": globals_["send_completion"],
    }
    globals_["load_model"] = lambda *args, **kwargs: completed
    globals_["get_json"] = lambda *args, **kwargs: {
        "record": {
            "args": {"kv-cache-dtype": "fp8_e4m3", "kv-cache-layout": "HND"},
        },
        "backend_launch_status": {},
    }
    globals_["get_text"] = lambda *args, **kwargs: ""
    globals_["send_completion"] = lambda *args, **kwargs: (
        {"usage": {"prompt_tokens": 1, "completion_tokens": 1}},
        0.1,
    )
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
            ),
            "http://control",
            {
                "attention-backend": "FLASHINFER",
                "moe-backend": "flashinfer_b12x",
                "speculative-config": '{"method":"mtp","num_speculative_tokens":0}',
            },
            tmp_path,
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


def test_no_save_does_not_write_result_artifacts(tmp_path: Path) -> None:
    artifacts = PROFILER["result_paths"](tmp_path, "model")
    result = PROFILER["failed_result"](
        "case",
        "model",
        "FLASHINFER",
        "flashinfer_b12x",
        0,
        "backend unsupported",
    )

    assert result["failure_reason"] == "backend unsupported"
    assert not artifacts["results"].exists()
    assert not artifacts["table"].exists()
    assert not artifacts["exceptions"].exists()
    assert list(tmp_path.iterdir()) == []


def test_split_leading_models_stops_at_first_option() -> None:
    assert PROFILER["split_leading_models"](
        ["qwen3.6:27b", "qwen3.6:27b-pruned", "--runs", "1"]
    ) == (["qwen3.6:27b", "qwen3.6:27b-pruned"], ["--runs", "1"])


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
            ["llm-control", "load", model],
            restore_returncode,
            "restore failed" if restore_returncode else "",
        )

    def fake_unload(timeout=1200, stream_output=False):
        calls.append(("unload", timeout, stream_output))
        return PROFILER["subprocess"].CompletedProcess(
            ["llm-control", "unload"],
            restore_returncode,
            "restore failed" if restore_returncode else "",
        )

    monkeypatch.setitem(globals_, "control_url", lambda: "http://control")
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
    monkeypatch.setitem(globals_, "print_results", lambda *_args: None)
    monkeypatch.setitem(globals_, "log", logs.append)
    return calls, logs


def main_result(status: str) -> dict:
    result = PROFILER["failed_result"](
        "defaults",
        "profiled",
        "",
        None,
        0,
        "failed" if status != "ok" else "",
    )
    result["status"] = status
    return result


def test_main_restores_previous_model_after_success(monkeypatch) -> None:
    calls, _logs = run_profile_main(monkeypatch, "previous", main_result("ok"))

    assert PROFILER["main"](["profiled", "--no-save"]) == 0
    assert calls == [("load", "previous", None, 1200, True)]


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
