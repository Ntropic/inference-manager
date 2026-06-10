from __future__ import annotations

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


PROFILER = runpy.run_path(str(Path(__file__).resolve().parent.parent / "vllm-profiler"))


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
    assert PROFILER["progress_message"](
        completed=3,
        total=10,
        succeeded=2,
        failed=1,
        skipped=0,
        started_at=100.0,
        model="qwen3.6:27b",
        now=160.0,
    ) == "progress qwen3.6:27b: [######--------------] 3/10 ok=2 failed=1 skipped=0 eta=2m20s elapsed=1m00s"


def test_progress_message_uses_unknown_eta_before_first_case() -> None:
    assert PROFILER["progress_message"](
        completed=0,
        total=10,
        succeeded=0,
        failed=0,
        skipped=0,
        started_at=100.0,
        now=105.0,
    ) == "progress: [--------------------] 0/10 ok=0 failed=0 skipped=0 eta=-- elapsed=5s"


def test_backend_matrix_contains_thirty_cases() -> None:
    cases = PROFILER["build_cases"](
        ["FLASHINFER", "TRITON_ATTN"],
        [
            "flashinfer_trtllm",
            "flashinfer_cutedsl",
            "flashinfer_cutlass",
            "cutlass",
            "marlin",
        ],
        [None],
        [0, 1, 2],
    )

    assert len(cases) == 30
    assert cases[0] == ("FLASHINFER", "flashinfer_trtllm", None, 0, None, None)
    assert cases[-1] == ("TRITON_ATTN", "marlin", None, 2, None, None)


def test_backend_matrix_varies_tokens_then_mtp_moe_then_target_moe_then_attention() -> None:
    cases = PROFILER["build_cases"](
        ["FLASHINFER", "TRITON_ATTN"],
        ["flashinfer_b12x", "marlin"],
        ["flashinfer_cutlass", "triton"],
        [0, 1, 2],
    )

    assert cases[:5] == [
        ("FLASHINFER", "flashinfer_b12x", None, 0, None, None),
        ("FLASHINFER", "flashinfer_b12x", "flashinfer_cutlass", 1, None, None),
        ("FLASHINFER", "flashinfer_b12x", "flashinfer_cutlass", 2, None, None),
        ("FLASHINFER", "flashinfer_b12x", "triton", 1, None, None),
        ("FLASHINFER", "flashinfer_b12x", "triton", 2, None, None),
    ]
    assert cases[5][1] == "marlin"
    assert cases[10][0] == "TRITON_ATTN"
    assert len(cases) == 20


def test_mtp_zero_baseline_is_not_duplicated_per_drafter_backend() -> None:
    cases = PROFILER["build_cases"](
        ["FLASHINFER"],
        ["flashinfer_b12x"],
        ["flashinfer_cutlass", "triton", "flashinfer_trtllm"],
        [0],
    )

    assert cases == [("FLASHINFER", "flashinfer_b12x", None, 0, None, None)]


def test_backend_matrix_allows_no_moe_backend_for_dense_models() -> None:
    cases = PROFILER["build_cases_with_kv"](
        ["FLASHINFER", "TRITON_ATTN"],
        [None],
        [None],
        [0, 1],
        [None],
        [None],
    )

    assert cases == [
        ("FLASHINFER", None, None, 0, None, None),
        ("FLASHINFER", None, None, 1, None, None),
        ("TRITON_ATTN", None, None, 0, None, None),
        ("TRITON_ATTN", None, None, 1, None, None),
    ]


def test_config_is_moe_detects_moe_and_dense_configs() -> None:
    assert PROFILER["config_is_moe"](
        {
            "text_config": {
                "model_type": "qwen3_5_moe_text",
                "num_experts": 256,
            }
        }
    )
    assert not PROFILER["config_is_moe"](
        {
            "text_config": {
                "model_type": "qwen3_5_text",
                "intermediate_size": 17408,
            }
        }
    )


def test_dense_model_rejects_moe_backend_flags() -> None:
    parser = PROFILER["build_parser"]()
    args = SimpleNamespace(
        model="dense",
        moe_backends=["flashinfer_b12x"],
        mtp_moe_backends=None,
        case=None,
        mtp_tokens=[0, 1],
    )

    with pytest.raises(SystemExit):
        PROFILER["validate_backend_matrix_for_model"](
            parser,
            PROFILER["DENSE_MODEL"],
            args,
        )


def test_moe_model_requires_mtp_moe_backend_when_mtp_is_enabled() -> None:
    parser = PROFILER["build_parser"]()
    args = SimpleNamespace(
        model="moe",
        moe_backends=["flashinfer_b12x"],
        mtp_moe_backends=None,
        case=None,
        mtp_tokens=[0, 1],
    )

    with pytest.raises(SystemExit):
        PROFILER["validate_backend_matrix_for_model"](
            parser,
            PROFILER["MOE_MODEL"],
            args,
        )


def test_backend_matrix_expands_kv_cache_dimensions() -> None:
    cases = PROFILER["build_cases_with_kv"](
        ["FLASHINFER"],
        ["flashinfer_b12x"],
        ["triton"],
        [0, 1],
        ["fp8_e4m3", "turboquant_k8v4"],
        ["HND"],
    )

    assert cases == [
        ("FLASHINFER", "flashinfer_b12x", None, 0, "fp8_e4m3", "HND"),
        ("FLASHINFER", "flashinfer_b12x", "triton", 1, "fp8_e4m3", "HND"),
        ("FLASHINFER", "flashinfer_b12x", None, 0, "turboquant_k8v4", "HND"),
        ("FLASHINFER", "flashinfer_b12x", "triton", 1, "turboquant_k8v4", "HND"),
    ]


def test_explicit_cases_preserve_order_and_remove_duplicates() -> None:
    cases = PROFILER["explicit_cases"](
        [
            ["FLASHINFER", "flashinfer_b12x", "0"],
            ["FLASHINFER", "flashinfer_b12x", "1"],
            ["FLASHINFER", "flashinfer_b12x", "0"],
        ]
    )

    assert cases == [
        ("FLASHINFER", "flashinfer_b12x", 0),
        ("FLASHINFER", "flashinfer_b12x", 1),
    ]


def test_explicit_cases_expand_across_mtp_moe_backends() -> None:
    cases = PROFILER["expand_explicit_cases"](
        [
            ("FLASHINFER", "flashinfer_b12x", 0),
            ("FLASHINFER", "flashinfer_b12x", 1),
        ],
        ["flashinfer_cutlass", "triton"],
    )

    assert cases == [
        ("FLASHINFER", "flashinfer_b12x", None, 0, None, None),
        ("FLASHINFER", "flashinfer_b12x", "flashinfer_cutlass", 1, None, None),
        ("FLASHINFER", "flashinfer_b12x", "triton", 1, None, None),
    ]


def test_phase_metrics_use_prefill_and_decode_histogram_deltas() -> None:
    model = "qwen3.6:35b"
    before = "".join(
        [
            metric_line(
                "vllm:request_prefill_kv_computed_tokens_sum",
                100,
                model_name=model,
                engine_index="0",
            ),
            metric_line(
                "vllm:request_prefill_time_seconds_sum",
                2,
                model_name=model,
                engine_index="0",
            ),
            metric_line(
                "vllm:generation_tokens_total",
                20,
                model_name=model,
                engine_index="0",
            ),
            metric_line(
                "vllm:request_decode_time_seconds_count",
                4,
                model_name=model,
                engine_index="0",
            ),
            metric_line(
                "vllm:request_decode_time_seconds_sum",
                1,
                model_name=model,
                engine_index="0",
            ),
        ]
    )
    after = "".join(
        [
            metric_line(
                "vllm:request_prefill_kv_computed_tokens_sum",
                700,
                model_name=model,
                engine_index="0",
            ),
            metric_line(
                "vllm:request_prefill_time_seconds_sum",
                4,
                model_name=model,
                engine_index="0",
            ),
            metric_line(
                "vllm:generation_tokens_total",
                50,
                model_name=model,
                engine_index="0",
            ),
            metric_line(
                "vllm:request_decode_time_seconds_count",
                7,
                model_name=model,
                engine_index="0",
            ),
            metric_line(
                "vllm:request_decode_time_seconds_sum",
                4,
                model_name=model,
                engine_index="0",
            ),
        ]
    )

    metrics = PROFILER["phase_metrics"](before, after, model)

    assert metrics["prefill_tokens"] == 600
    assert metrics["pp_tps"] == 300
    assert metrics["decode_tokens"] == 27
    assert metrics["tg_tps"] == 9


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


def test_skip_keys_skip_larger_mtp_for_same_backend_prefix() -> None:
    skip_keys = PROFILER["skip_keys_for_failed_case"](
        "FLASHINFER",
        "flashinfer_b12x",
        "triton",
        1,
        None,
        None,
    )

    assert PROFILER["should_skip_case"](
        skip_keys,
        "FLASHINFER",
        "flashinfer_b12x",
        "triton",
        2,
        None,
        None,
    )
    assert not PROFILER["should_skip_case"](
        skip_keys,
        "FLASHINFER",
        "flashinfer_b12x",
        "flashinfer_cutlass",
        2,
        None,
        None,
    )


def test_mtp_zero_failure_skips_mtp_cases_for_same_target_backend() -> None:
    skip_keys = PROFILER["skip_keys_for_failed_case"](
        "FLASHINFER",
        "flashinfer_b12x",
        None,
        0,
        None,
        None,
    )

    assert PROFILER["should_skip_case"](
        skip_keys,
        "FLASHINFER",
        "flashinfer_b12x",
        "triton",
        1,
        None,
        None,
    )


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

    assert PROFILER["exception_excerpt"](output) == """\
Traceback (most recent call last):
  File "/opt/vllm/foo.py", line 10, in load
ValueError: backend unsupported"""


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
            "case-a", "model", "FLASHINFER", "cutlass", 1, "generic", "ValueError: unsupported"
        ),
        PROFILER["failed_result"](
            "case-b", "model", "TRITON_ATTN", "cutlass", 1, "generic", "ValueError: unsupported"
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


def test_render_results_table_includes_per_position_acceptance() -> None:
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
            "accept_rate": 0.75,
            "pos0_rate": 0.90,
            "pos1_rate": 0.60,
            "pos2_rate": 0.30,
        }
    )

    table = PROFILER["render_results_table"]([result])

    assert "accept" in table
    assert "acc1" in table
    assert "acc2" in table
    assert "acc3" in table
    assert "75.0%" in table
    assert "90.0%" in table
    assert "60.0%" in table
    assert "30.0%" in table


def test_render_results_table_scales_acceptance_columns_to_max_mtp() -> None:
    mtp2 = PROFILER["failed_result"](
        "mtp2",
        "model",
        "FLASHINFER",
        "flashinfer_b12x",
        2,
        "",
        mtp_moe_backend="triton",
    )
    mtp2.update(
        {
            "status": "ok",
            "pos0_rate": 0.90,
            "pos1_rate": 0.60,
        }
    )
    mtp4 = PROFILER["failed_result"](
        "mtp4",
        "model",
        "FLASHINFER",
        "flashinfer_b12x",
        4,
        "",
        mtp_moe_backend="triton",
    )
    mtp4.update(
        {
            "status": "ok",
            "pos0_rate": 0.91,
            "pos1_rate": 0.61,
            "pos2_rate": 0.31,
            "pos3_rate": 0.11,
        }
    )

    table = PROFILER["render_results_table"]([mtp2, mtp4])

    assert "acc4" in table
    mtp2_line = next(line for line in table.splitlines() if "mtp2" not in line and "90.0%" in line)
    assert "60.0%" in mtp2_line
    assert "  -      -  " in mtp2_line
    assert "11.0%" in table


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


def test_resume_results_loads_completed_rows_and_can_retry_failures(tmp_path: Path) -> None:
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

    assert "pp512 tok/s" in table
    assert "tg128 tok/s" in table
    assert "pp tok/s" not in table
    assert "tg tok/s" not in table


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

    assert PROFILER["result_table_row"](result)[PROFILER["RESULT_TABLE_STATUS_INDEX"]] == "ok"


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


def test_prompts_are_case_independent_for_acceptance_comparison() -> None:
    first = PROFILER["make_prompt"]("tg", "FLASHINFER__flashinfer_b12x__mtp2", 1, 512)
    second = PROFILER["make_prompt"]("tg", "TRITON_ATTN__flashinfer_cutlass__mtp2", 1, 512)

    assert first == second
    assert "FLASHINFER" not in first
    assert "TRITON_ATTN" not in first


def test_request_mode_stops_after_first_failed_run(tmp_path: Path) -> None:
    calls = 0

    def fail_completion(*args: object, **kwargs: object) -> object:
        nonlocal calls
        calls += 1
        raise RuntimeError("request failed")

    globals_ = PROFILER["run_request_mode"].__globals__
    original_get_text = globals_["get_text"]
    original_send_completion = globals_["send_completion"]
    globals_["get_text"] = lambda *args, **kwargs: ""
    globals_["send_completion"] = fail_completion
    try:
        result = PROFILER["run_request_mode"](
            "http://control",
            "model",
            "case",
            "tg",
            3,
            512,
            128,
            0,
            tmp_path,
        )
    finally:
        globals_["get_text"] = original_get_text
        globals_["send_completion"] = original_send_completion

    assert calls == 1
    assert result["runs_ok"] == 0
    assert result["errors"] == ["RuntimeError: request failed"]


def test_request_mode_skips_error_log_when_requested(tmp_path: Path) -> None:
    def fail_completion(*args: object, **kwargs: object) -> object:
        raise RuntimeError("secret request failure")

    globals_ = PROFILER["run_request_mode"].__globals__
    original_get_text = globals_["get_text"]
    original_send_completion = globals_["send_completion"]
    globals_["get_text"] = lambda *args, **kwargs: ""
    globals_["send_completion"] = fail_completion
    try:
        result = PROFILER["run_request_mode"](
            "http://control",
            "model",
            "case",
            "tg",
            3,
            512,
            128,
            0,
            tmp_path,
            no_log_output=True,
        )
    finally:
        globals_["get_text"] = original_get_text
        globals_["send_completion"] = original_send_completion

    assert result["runs_ok"] == 0
    assert result["errors"] == [PROFILER["LOG_OUTPUT_DISABLED"]]
    assert not (tmp_path / "tg").exists()
    assert not (tmp_path / "tg" / "run-1.error.txt").exists()


def test_load_model_omits_moe_backend_when_unset() -> None:
    globals_ = PROFILER["load_model"].__globals__
    original_run = globals_["subprocess"].run
    captured: dict[str, object] = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        return PROFILER["subprocess"].CompletedProcess(command, 0, "")

    globals_["subprocess"].run = fake_run
    try:
        PROFILER["load_model"](
            "qwen3.6:27b",
            attention_backend="FLASHINFER",
            moe_backend=None,
            mtp_tokens=1,
        )
    finally:
        globals_["subprocess"].run = original_run

    command = captured["command"]
    assert "--attention-backend" in command
    assert "--speculative-tokens" in command
    assert "--moe-backend" not in command


def test_run_case_skips_failed_load_logs_when_requested(tmp_path: Path) -> None:
    completed = PROFILER["subprocess"].CompletedProcess(
        args=["vllm-control"],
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
                no_log_output=True,
                pp_tokens=512,
                tg_tokens=128,
                runs=1,
                temperature=0,
            ),
            "http://control",
            "FLASHINFER",
            "flashinfer_b12x",
            None,
            0,
            None,
            None,
            tmp_path,
        )
    finally:
        globals_["load_model"] = original_load_model

    case_dir = tmp_path / "FLASHINFER__flashinfer_b12x__mtp0"
    assert result["status"] == "load_failed"
    assert result["failure_reason"] == PROFILER["LOG_OUTPUT_DISABLED"]
    assert result["exception"] == ""
    assert not case_dir.exists()
    assert not (case_dir / "load.log").exists()
    assert not (case_dir / "exception.txt").exists()


def test_run_case_skips_successful_load_log_when_requested(tmp_path: Path) -> None:
    completed = PROFILER["subprocess"].CompletedProcess(
        args=["vllm-control"],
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
            "kv_cache_dtype": "fp8_e4m3",
            "kv_cache_layout": "HND",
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
                no_log_output=True,
                pp_tokens=8,
                tg_tokens=2,
                runs=1,
                temperature=0,
            ),
            "http://control",
            "FLASHINFER",
            "flashinfer_b12x",
            None,
            0,
            None,
            None,
            tmp_path,
        )
    finally:
        globals_.update(originals)

    case_dir = tmp_path / "FLASHINFER__flashinfer_b12x__mtp0"
    assert result["status"] == "ok"
    assert result["kv_cache_dtype"] == "fp8_e4m3"
    assert result["kv_cache_layout"] == "HND"
    assert not case_dir.exists()
    assert not (case_dir / "load.log").exists()


def test_model_alias_is_in_default_directory_and_result_filenames(
    tmp_path: Path,
) -> None:
    slug = PROFILER["model_alias_slug"]("qwen3.6:35b")
    paths = PROFILER["result_paths"](tmp_path, "qwen3.6:35b")

    assert slug == "qwen3.6_35b"
    assert PROFILER["default_output_dir"]("qwen3.6:35b").name.endswith(
        "-qwen3.6_35b"
    )
    assert paths == {
        "results": tmp_path / "qwen3.6_35b-results.tsv",
        "table": tmp_path / "qwen3.6_35b-table.txt",
        "exceptions": tmp_path / "qwen3.6_35b-exceptions.tsv",
    }


def test_no_log_output_writes_only_results_and_table(tmp_path: Path) -> None:
    artifacts = PROFILER["result_paths"](tmp_path, "model")
    result = PROFILER["failed_result"](
        "case",
        "model",
        "FLASHINFER",
        "flashinfer_b12x",
        0,
        PROFILER["LOG_OUTPUT_DISABLED"],
    )

    PROFILER["write_results"](artifacts["results"], [result])
    PROFILER["write_results_table"](artifacts["table"], [result])

    assert artifacts["results"].exists()
    assert artifacts["table"].exists()
    assert not artifacts["exceptions"].exists()
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "model-results.tsv",
        "model-table.txt",
    ]
