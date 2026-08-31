#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures as futures
import csv
import itertools
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import requests
import yaml

from llm_control.config import config_environment, find_config_dir, resolve_path
from llm_control.schemas import merge_backend_defaults


ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = find_config_dir()
ENV = config_environment(CONFIG_DIR)
PROFILE_ROOT = resolve_path(
    CONFIG_DIR,
    ENV.get("LLM_CONTROL_PROFILE_ROOT", "profiles"),
)
LABEL_RE = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)="((?:\\.|[^"])*)"')
RESULT_FIELDS = [
    "case",
    "model",
    "attention_backend",
    "moe_backend",
    "mtp_moe_backend",
    "mtp_tokens",
    "kv_cache_dtype",
    "kv_cache_layout",
    "status",
    "failure_reason",
    "exception",
    "pp_runs_ok",
    "tg_runs_ok",
    "pp_computed_tokens",
    "pp_seconds",
    "pp_tps",
    "tg_decode_tokens",
    "tg_seconds",
    "tg_tps",
    "pp_wall_seconds",
    "tg_wall_seconds",
    "prompt_tokens",
    "generation_tokens",
    "weights_gib",
    "kv_gib",
    "kv_tokens",
    "cuda_graph_gib",
    "gpu_used_gib",
    "gpu_total_gib",
    "drafts",
    "draft_tokens",
    "accepted_tokens",
    "accept_rate",
    "avg_accepted",
    "mean_accept_len",
]
RESULT_TABLE_STATUS_INDEX = 5
ACTIVE_PROGRESS_WIDTH = 0
ACTIVE_PROGRESS_MESSAGE = ""
RESULT_LOAD_OPTIONS = {
    "attention-backend": "attention_backend",
    "moe-backend": "moe_backend",
    "kv-cache-dtype": "kv_cache_dtype",
    "kv-cache-layout": "kv_cache_layout",
}
MEASURE_FIELDS = {
    "kv-gib": ("kv_gib", "KV GiB"),
    "kv-tokens": ("kv_tokens", "KV tokens"),
    "weights-gib": ("weights_gib", "weights GiB"),
    "cuda-graph-gib": ("cuda_graph_gib", "graph GiB"),
    "gpu-gib": ("gpu_used_gib", "GPU GiB used/total"),
    "acceptance": ("avg_accepted", "avg accepted"),
}
DEFAULT_MEASURES = list(MEASURE_FIELDS)
STOP_ON_FAILURE_OPTIONS = ("speculative-config", "gpu-memory-utilization")


def log(message: str) -> None:
    clear_progress_line()
    print(f"[{time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)
    redraw_progress_line()


def clear_progress_line() -> None:
    global ACTIVE_PROGRESS_WIDTH
    if ACTIVE_PROGRESS_WIDTH <= 0:
        return
    print(
        "\r" + " " * ACTIVE_PROGRESS_WIDTH + "\r", file=sys.stderr, end="", flush=True
    )
    ACTIVE_PROGRESS_WIDTH = 0


def print_progress(message: str) -> None:
    global ACTIVE_PROGRESS_MESSAGE
    ACTIVE_PROGRESS_MESSAGE = message
    redraw_progress_line()


def redraw_progress_line() -> None:
    global ACTIVE_PROGRESS_WIDTH
    if not ACTIVE_PROGRESS_MESSAGE:
        return
    message = ACTIVE_PROGRESS_MESSAGE
    padded = message.ljust(ACTIVE_PROGRESS_WIDTH)
    print("\r" + padded, file=sys.stderr, end="", flush=True)
    ACTIVE_PROGRESS_WIDTH = len(padded)


def format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    minutes, sec = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{sec:02d}s"
    return f"{sec}s"


def progress_bar(completed: int, total: int, width: int = 20) -> str:
    if total <= 0:
        return "[" + "-" * width + "]"
    filled = round(width * completed / total)
    filled = max(0, min(width, filled))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def progress_message(
    completed: int,
    total: int,
    succeeded: int,
    failed: int,
    skipped: int,
    started_at: float,
    model: str = "",
    now: float | None = None,
) -> str:
    now = time.monotonic() if now is None else now
    elapsed = max(0.0, now - started_at)
    remaining = max(0, total - completed)
    eta = "--"
    if completed > 0:
        eta = format_duration((elapsed / completed) * remaining)
    prefix = f"progress {model}:" if model else "progress:"
    return (
        f"{prefix} {progress_bar(completed, total)} "
        f"{completed}/{total} ok={succeeded} failed={failed} skipped={skipped} "
        f"eta={eta} elapsed={format_duration(elapsed)}"
    )


def request_headers() -> dict[str, str]:
    token = ENV.get("LLM_CONTROL_PUBLIC_API_KEY")
    return {"Authorization": f"Bearer {token}"} if token else {}


def control_url() -> str:
    return (
        f"http://{ENV.get('LLM_CONTROL_HOST', '127.0.0.1')}:"
        f"{ENV.get('LLM_CONTROL_PORT', '8000')}"
    )


def configured_model_record(model: str) -> dict[str, Any]:
    models_path = CONFIG_DIR / "models.yaml"
    if not models_path.exists():
        return {}
    data = yaml.safe_load(models_path.read_text(encoding="utf-8")) or {}
    backend_defaults = data.get("backend_defaults") if isinstance(data, dict) else {}
    models = data.get("models") if isinstance(data, dict) else {}
    model_record = models.get(model) if isinstance(models, dict) else {}
    record = dict(model_record) if isinstance(model_record, dict) else {}
    backend = record.get("backend")
    defaults = (
        backend_defaults.get(backend, {}) if isinstance(backend_defaults, dict) else {}
    )
    return merge_backend_defaults(defaults, record)


def wait_for_control(base_url: str, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    last_error = "control endpoint did not respond"
    while time.monotonic() < deadline:
        try:
            response = requests.get(
                base_url + "/control/models",
                headers=request_headers(),
                timeout=2,
            )
            if response.status_code < 400:
                return
            last_error = response_error_message(response)
            if 400 <= response.status_code < 500:
                raise RuntimeError(
                    f"control endpoint rejected readiness check: {last_error}"
                )
        except requests.RequestException as exc:
            last_error = str(exc)
        time.sleep(1)
    raise RuntimeError(
        f"control endpoint is unavailable after {timeout:.0f}s: {last_error}"
    )


def response_error_message(response: requests.Response) -> str:
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        message = str(exc)
    else:
        message = f"HTTP {response.status_code} response from {response.url}"
    body = response.text.strip()
    if body:
        message = f"{message}; response: {body[:1000]}"
    return message


def backend_status_summary() -> str:
    path = resolve_path(
        CONFIG_DIR,
        ENV.get("LLM_CONTROL_STATUS_FILE", "state/backend-status.json"),
    )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ""
    if not isinstance(payload, dict):
        return ""

    parts = []
    for key in (
        "state",
        "stage",
        "load_target",
        "fatal_error",
        "root_cause_log",
        "last_log",
    ):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(f"{key}={value.strip()[:300]}")
    gpu = payload.get("gpu_memory")
    if (
        isinstance(gpu, dict)
        and gpu.get("used_gib") is not None
        and gpu.get("total_gib") is not None
    ):
        parts.append(
            f"gpu={float(gpu['used_gib']):.2f}/{float(gpu['total_gib']):.2f} GiB"
        )
    if not parts:
        return ""
    return "backend status: " + "; ".join(parts)


def wait_for_service(base_url: str, timeout: float, verbose: bool = True) -> None:
    if verbose:
        log("using existing control service")
    try:
        wait_for_control(base_url, timeout)
    except RuntimeError as exc:
        status = backend_status_summary()
        if status:
            raise RuntimeError(f"{exc}; {status}") from exc
        raise


def get_json(base_url: str, path: str) -> dict[str, Any]:
    response = requests.get(base_url + path, headers=request_headers(), timeout=10)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise RuntimeError(f"{path} returned a non-object response")
    return payload


def get_text(base_url: str, path: str) -> str:
    response = requests.get(base_url + path, headers=request_headers(), timeout=10)
    response.raise_for_status()
    return response.text


def normalize_label_value(value: str) -> str:
    try:
        return json.loads(f'"{value}"')
    except json.JSONDecodeError:
        return value


def metric_value(
    text: str, metric: str, model: str | None = None, **required_labels: str
) -> float:
    total = 0.0
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        name = line.split("{", 1)[0].split(None, 1)[0]
        if name != metric:
            continue
        labels: dict[str, str] = {}
        if "{" in line:
            label_text = line.split("{", 1)[1].split("}", 1)[0]
            labels = {
                key: normalize_label_value(value)
                for key, value in LABEL_RE.findall(label_text)
            }
        if model is not None and labels.get("model_name", model) != model:
            continue
        if any(labels.get(key) != value for key, value in required_labels.items()):
            continue
        try:
            total += float(line.rsplit(None, 1)[1])
        except (IndexError, ValueError):
            continue
    return total


def metric_delta(
    before: str,
    after: str,
    metric: str,
    model: str | None = None,
    **required_labels: str,
) -> float:
    return metric_value(after, metric, model, **required_labels) - metric_value(
        before, metric, model, **required_labels
    )


def phase_metrics(before: str, after: str, model: str) -> dict[str, float]:
    if "llamacpp:prompt_tokens_total" in before + after:
        prefill_tokens = metric_delta(
            before, after, "llamacpp:prompt_tokens_total", model
        )
        prefill_seconds = metric_delta(
            before, after, "llamacpp:prompt_seconds_total", model
        )
        generation_tokens = metric_delta(
            before, after, "llamacpp:tokens_predicted_total", model
        )
        decode_seconds = metric_delta(
            before, after, "llamacpp:tokens_predicted_seconds_total", model
        )
        return {
            "prefill_tokens": prefill_tokens,
            "prefill_seconds": prefill_seconds,
            "pp_tps": prefill_tokens / prefill_seconds if prefill_seconds > 0 else 0.0,
            "generation_tokens": generation_tokens,
            "completed_requests": 0.0,
            "decode_tokens": generation_tokens,
            "decode_seconds": decode_seconds,
            "tg_tps": generation_tokens / decode_seconds if decode_seconds > 0 else 0.0,
        }
    prefill_tokens = metric_delta(
        before,
        after,
        "vllm:request_prefill_kv_computed_tokens_sum",
        model,
    )
    prefill_seconds = metric_delta(
        before,
        after,
        "vllm:request_prefill_time_seconds_sum",
        model,
    )
    generation_tokens = metric_delta(
        before,
        after,
        "vllm:generation_tokens_total",
        model,
    )
    completed_requests = metric_delta(
        before,
        after,
        "vllm:request_decode_time_seconds_count",
        model,
    )
    decode_seconds = metric_delta(
        before,
        after,
        "vllm:request_decode_time_seconds_sum",
        model,
    )
    decode_tokens = max(0.0, generation_tokens - completed_requests)
    return {
        "prefill_tokens": prefill_tokens,
        "prefill_seconds": prefill_seconds,
        "pp_tps": prefill_tokens / prefill_seconds if prefill_seconds > 0 else 0.0,
        "generation_tokens": generation_tokens,
        "completed_requests": completed_requests,
        "decode_tokens": decode_tokens,
        "decode_seconds": decode_seconds,
        "tg_tps": decode_tokens / decode_seconds if decode_seconds > 0 else 0.0,
    }


def metric_label_values(
    text: str, metric: str, label: str, model: str | None = None
) -> set[str]:
    values: set[str] = set()
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        name = line.split("{", 1)[0].split(None, 1)[0]
        if name != metric or "{" not in line:
            continue
        label_text = line.split("{", 1)[1].split("}", 1)[0]
        labels = {
            key: normalize_label_value(value)
            for key, value in LABEL_RE.findall(label_text)
        }
        if model is not None and labels.get("model_name", model) != model:
            continue
        if label in labels:
            values.add(labels[label])
    return values


def speculative_metrics(
    before: str,
    after: str,
    model: str,
    mtp_tokens: int = 0,
) -> dict[str, float]:
    prefix = (
        "llamacpp"
        if "llamacpp:spec_decode_num_drafts_total" in before + after
        else "vllm"
    )
    drafts = metric_delta(
        before, after, f"{prefix}:spec_decode_num_drafts_total", model
    )
    draft_tokens = metric_delta(
        before,
        after,
        f"{prefix}:spec_decode_num_draft_tokens_total",
        model,
    )
    accepted = metric_delta(
        before,
        after,
        f"{prefix}:spec_decode_num_accepted_tokens_total",
        model,
    )

    def position_rate(position: int) -> float:
        position_accepted = metric_delta(
            before,
            after,
            f"{prefix}:spec_decode_num_accepted_tokens_per_pos_total",
            model,
            position=str(position),
        )
        return position_accepted / drafts if drafts > 0 else 0.0

    metric = f"{prefix}:spec_decode_num_accepted_tokens_per_pos_total"
    observed_positions: set[int] = set()
    for value in metric_label_values(before + "\n" + after, metric, "position", model):
        try:
            observed_positions.add(int(value))
        except ValueError:
            continue
    position_count = max(
        [mtp_tokens, *(position + 1 for position in observed_positions)], default=0
    )
    position_rates = {
        f"pos{position}_rate": position_rate(position)
        for position in range(position_count)
    }

    return {
        "drafts": drafts,
        "draft_tokens": draft_tokens,
        "accepted": accepted,
        "accept_rate": accepted / draft_tokens if draft_tokens > 0 else 0.0,
        "avg_accepted": accepted / drafts if drafts > 0 else 0.0,
        "mean_accept_len": 1 + accepted / drafts if drafts > 0 else 0.0,
        **position_rates,
    }


def make_prompt(mode: str, case_name: str, run: int, target_tokens: int) -> str:
    _ = case_name
    if mode == "pp":
        body = " ".join(["benchmark"] * max(1, target_tokens - 8))
        return f"nonce-{mode}-{run}\n{body}\nSummarize the context in one sentence."
    return (
        f"nonce-{mode}-{run}\n"
        "Write a long dense technical explanation of speculative decoding, "
        "GPU memory pressure, KV cache layout, CUDA graph capture, and "
        "decode throughput. Continue until the token limit."
    )


def send_completion(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
) -> tuple[dict[str, Any], float]:
    started = time.perf_counter()
    response = requests.post(
        base_url + "/v1/completions",
        headers=request_headers(),
        json={
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
        },
        timeout=600,
    )
    elapsed = time.perf_counter() - started
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise RuntimeError("completion endpoint returned a non-object response")
    return payload, elapsed


def run_request_mode(
    base_url: str,
    model: str,
    case_name: str,
    mode: str,
    runs: int,
    pp_tokens: int,
    tg_tokens: int,
    temperature: float,
    mtp_tokens: int = 0,
    concurrent: int = 1,
) -> dict[str, Any]:
    before = get_text(base_url, "/metrics")
    runs_ok = 0
    wall_seconds = 0.0
    prompt_tokens = 0
    generation_tokens = 0
    errors: list[str] = []
    max_tokens = 1 if mode == "pp" else tg_tokens

    def run_once(run: int) -> tuple[dict[str, Any], float]:
        prompt = make_prompt(mode, case_name, run, pp_tokens)
        return send_completion(base_url, model, prompt, max_tokens, temperature)

    started = time.perf_counter()
    with futures.ThreadPoolExecutor(max_workers=concurrent) as executor:
        submitted = [executor.submit(run_once, run) for run in range(1, runs + 1)]
        for future in submitted:
            try:
                payload, _elapsed = future.result()
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{type(exc).__name__}: {exc}")
                continue
            runs_ok += 1
            usage = (
                payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
            )
            prompt_tokens += int(usage.get("prompt_tokens") or 0)
            generation_tokens += int(usage.get("completion_tokens") or 0)
    wall_seconds = time.perf_counter() - started
    after = get_text(base_url, "/metrics")
    return {
        "runs_ok": runs_ok,
        "wall_seconds": wall_seconds,
        "prompt_tokens": prompt_tokens,
        "generation_tokens": generation_tokens,
        "errors": errors,
        "phases": phase_metrics(before, after, model),
        "speculative": speculative_metrics(before, after, model, mtp_tokens),
    }


def case_slug(
    load_args: dict[str, str] | None = None,
) -> str:
    raw = "defaults"
    for option, value in (load_args or {}).items():
        raw += f"__{option}-{value}"
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", raw)


def build_load_cases(
    load_matrix: dict[str, list[str]],
    last_options: list[str] | None = None,
) -> list[dict[str, str]]:
    if not load_matrix:
        return [{}]
    last = [option for option in (last_options or []) if option in load_matrix]
    options = [option for option in load_matrix if option not in last] + last
    values = [load_matrix[option] for option in options]
    return [
        dict(zip(options, combination, strict=True))
        for combination in itertools.product(*values)
    ]


def higher_failed_branch(
    candidate: dict[str, str],
    failed_cases: list[dict[str, str]],
    load_matrix: dict[str, list[str]],
    stop_options: list[str],
) -> bool:
    for failed in failed_cases:
        for option in stop_options:
            if any(
                candidate.get(other) != failed.get(other)
                for other in load_matrix
                if other != option
            ):
                continue
            values = load_matrix[option]
            if values.index(candidate[option]) > values.index(failed[option]):
                return True
    return False


def failure_reason(text: str) -> str:
    for key in ("error", "message", "fatal_error"):
        matches = re.findall(rf'"{key}"\s*:\s*("(?:\\.|[^"])*")', text)
        if matches:
            try:
                return str(json.loads(matches[-1])).replace("\n", " ")
            except json.JSONDecodeError:
                pass
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in reversed(lines):
        if line.startswith("load failed:"):
            return line.removeprefix("load failed:").strip()[:500]
    for line in reversed(lines):
        if "ValueError:" in line or "RuntimeError:" in line:
            return line[:500]
    return lines[-1][:500] if lines else "load failed"


def exception_excerpt(text: str) -> str:
    marker = "backend exception:\n"
    if marker in text:
        excerpt = text.rsplit(marker, 1)[1]
        excerpt = re.split(
            r"\n\s*(?:GPU memory:|Try a lower |GPU memory stats:)",
            excerpt,
            maxsplit=1,
        )[0]
        return excerpt.strip()
    return ""


def trim_lines(text: str, limit: int = 40) -> str:
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    if len(lines) <= limit:
        return "\n".join(lines)
    omitted = len(lines) - limit
    return "\n".join([*lines[:limit], f"... {omitted} more line(s) omitted"])


def load_failure_report(text: str) -> str:
    reason = failure_reason(text)
    lines = [f"load failed: {reason}"]
    exception = exception_excerpt(text)
    if exception:
        lines.append("backend exception:")
        lines.append(trim_lines(exception))
    elif "backend status:" in text:
        status = text.rsplit("backend status:", 1)[1].strip()
        if status:
            lines.append("backend status: " + trim_lines(status, limit=8))
    return "\n".join(lines)


def log_load_failure(text: str) -> None:
    report = load_failure_report(text)
    first, *rest = report.splitlines()
    log(first)
    if rest:
        clear_progress_line()
        print("\n".join(rest), file=sys.stderr, flush=True)
        redraw_progress_line()


def run_streamed_command(
    command: list[str],
    timeout: float,
    stream_output: bool = False,
) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
        check=False,
    )
    if stream_output and completed.stdout:
        clear_progress_line()
        print(completed.stdout, file=sys.stderr, end="", flush=True)
        redraw_progress_line()
    return completed


def load_model(
    model: str,
    load_args: dict[str, str] | None = None,
    timeout: float = 1200,
    stream_output: bool = False,
) -> subprocess.CompletedProcess[str]:
    command = [str(ROOT / "llm-control"), "load", model, "--interval", "1"]
    for option, value in (load_args or {}).items():
        command.extend([f"--{canonical_load_option(option)}", str(value)])
    return run_streamed_command(command, timeout, stream_output=stream_output)


def unload_model(
    timeout: float = 1200,
    stream_output: bool = False,
) -> subprocess.CompletedProcess[str]:
    return run_streamed_command(
        [str(ROOT / "llm-control"), "unload"],
        timeout,
        stream_output=stream_output,
    )


def restore_active_model(model: str | None, timeout: float) -> None:
    if model is None:
        log("restoring unloaded state")
        completed = unload_model(timeout, stream_output=True)
        target = "unloaded state"
    else:
        log(f"restoring previously active model {model}")
        completed = load_model(model, timeout=timeout, stream_output=True)
        target = f"model {model}"
    if completed.returncode:
        reason = (
            failure_reason(completed.stdout) or f"exit status {completed.returncode}"
        )
        raise RuntimeError(f"failed to restore {target}: {reason}")


def running_model(current: dict[str, Any]) -> str | None:
    model = current.get("loaded_model") or current.get("active_model")
    if not model and current.get("backend_status") == "ready":
        model = current.get("selected_model")
    return str(model) if model else None


def memory_values(current: dict[str, Any]) -> dict[str, float]:
    launch = current.get("backend_launch_status")
    launch = launch if isinstance(launch, dict) else {}
    memory = launch.get("memory_profile")
    memory = memory if isinstance(memory, dict) else {}
    gpu = launch.get("gpu_memory")
    gpu = gpu if isinstance(gpu, dict) else {}

    def number(value: Any) -> float:
        return float(value) if isinstance(value, (int, float)) else 0.0

    gpu_used_gib = number(gpu.get("used_gib"))
    if launch.get("backend") == "llama.cpp" and launch.get("pid"):
        try:
            output = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,used_gpu_memory",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=5,
            )
            pid = str(launch["pid"])
            gpu_used_gib = sum(
                float(memory.strip()) / 1024
                for process, memory in (
                    line.split(",", 1) for line in output.splitlines() if "," in line
                )
                if process.strip() == pid
            )
        except (OSError, subprocess.SubprocessError, ValueError):
            pass

    return {
        "weights_gib": number(memory.get("weights_gib")),
        "kv_gib": number(
            memory.get("allocated_kv_cache_gib") or memory.get("available_kv_cache_gib")
        ),
        "cuda_graph_gib": number(memory.get("cuda_graph_gib")),
        "gpu_used_gib": gpu_used_gib,
    }


def live_gpu_memory_gib() -> tuple[float, float]:
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=5,
    )
    used, total = map(float, output.splitlines()[0].split(","))
    return used / 1024, total / 1024


def current_record_value(current: dict[str, Any], key: str) -> str:
    record = current.get("record")
    if not isinstance(record, dict):
        return ""
    value = (record.get("args") or {}).get(key)
    return str(value) if value else ""


def speculative_tokens(value: Any) -> int:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return 0
    if not isinstance(value, dict):
        return 0
    return non_negative_int(str(value.get("num_speculative_tokens", 0)))


def failed_result(
    case_name: str,
    model: str,
    attention_backend: str,
    moe_backend: str | None,
    mtp_tokens: int,
    reason: str,
    exception: str = "",
    mtp_moe_backend: str = "",
    kv_cache_dtype: str = "",
    kv_cache_layout: str = "",
) -> dict[str, Any]:
    result = {field: 0 for field in RESULT_FIELDS}
    result.update(
        {
            "case": case_name,
            "model": model,
            "attention_backend": attention_backend,
            "moe_backend": moe_backend or "",
            "mtp_tokens": mtp_tokens,
            "mtp_moe_backend": mtp_moe_backend,
            "kv_cache_dtype": kv_cache_dtype,
            "kv_cache_layout": kv_cache_layout,
            "status": "load_failed",
            "failure_reason": reason,
            "exception": exception,
        }
    )
    return result


def skipped_result(
    case_name: str,
    model: str,
    attention_backend: str,
    moe_backend: str | None,
    mtp_tokens: int,
    reason: str,
    mtp_moe_backend: str = "",
    kv_cache_dtype: str = "",
    kv_cache_layout: str = "",
) -> dict[str, Any]:
    result = failed_result(
        case_name,
        model,
        attention_backend,
        moe_backend,
        mtp_tokens,
        reason,
        mtp_moe_backend=mtp_moe_backend,
        kv_cache_dtype=kv_cache_dtype,
        kv_cache_layout=kv_cache_layout,
    )
    result["status"] = "skipped"
    return result


def run_case(
    args: argparse.Namespace,
    base_url: str,
    load_args: dict[str, str],
    output_root: Path,
    checkpoint=None,
    existing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    name = case_slug(load_args)
    log(f"profiling {name}: {load_args or 'model defaults'}")
    configured_spec = (configured_model_record(args.model).get("args") or {}).get(
        "speculative-config"
    )
    mtp_tokens = speculative_tokens(
        load_args.get("speculative-config", configured_spec)
    )
    try:
        loaded = load_model(
            args.model,
            load_args,
            args.load_timeout,
        )
    except subprocess.TimeoutExpired as exc:
        output = (exc.stdout or "") + f"\nload timed out after {args.load_timeout:.0f}s"
        log_load_failure(output)
        result = failed_result(
            name,
            args.model,
            load_args.get("attention-backend", ""),
            load_args.get("moe-backend"),
            mtp_tokens,
            failure_reason(output),
            exception_excerpt(output),
            "",
            load_args.get("kv-cache-dtype", ""),
            load_args.get("kv-cache-layout", ""),
        )
        result.update(
            {result_key_for_load_option(key): value for key, value in load_args.items()}
        )
        return result

    if loaded.returncode != 0:
        exception = exception_excerpt(loaded.stdout)
        log_load_failure(loaded.stdout)
        result = failed_result(
            name,
            args.model,
            load_args.get("attention-backend", ""),
            load_args.get("moe-backend"),
            mtp_tokens,
            failure_reason(loaded.stdout),
            exception,
            "",
            load_args.get("kv-cache-dtype", ""),
            load_args.get("kv-cache-layout", ""),
        )
        result.update(
            {result_key_for_load_option(key): value for key, value in load_args.items()}
        )
        return result

    pp_tokens = args.pp_tokens if isinstance(args.pp_tokens, list) else [args.pp_tokens]
    tg_tokens = args.tg_tokens if isinstance(args.tg_tokens, list) else [args.tg_tokens]
    configured_concurrency = getattr(args, "concurrent", 1)
    concurrencies = (
        configured_concurrency
        if isinstance(configured_concurrency, list)
        else [configured_concurrency]
    )
    current = get_json(base_url, "/control/models/current")
    memory = memory_values(current)
    memory["gpu_used_gib"] = ""
    result = {
        "case": name,
        "model": args.model,
        "attention_backend": load_args.get("attention-backend", ""),
        "moe_backend": load_args.get("moe-backend", ""),
        "mtp_tokens": mtp_tokens,
        "mtp_moe_backend": "",
        "kv_cache_dtype": current_record_value(current, "kv-cache-dtype")
        or load_args.get("kv-cache-dtype", ""),
        "kv_cache_layout": current_record_value(current, "kv-cache-layout")
        or load_args.get("kv-cache-layout", ""),
        "status": "running",
        "failure_reason": "",
        "exception": "",
        **{
            field: 0
            for field in RESULT_FIELDS
            if field
            not in {
                "case",
                "model",
                "attention_backend",
                "moe_backend",
                "mtp_moe_backend",
                "mtp_tokens",
                "kv_cache_dtype",
                "kv_cache_layout",
                "status",
                "failure_reason",
                "exception",
            }
        },
        **memory,
        "kv_tokens": 0,
        **{result_key_for_load_option(key): value for key, value in load_args.items()},
    }
    if existing:
        result.update(existing)
        result["status"] = "running"
        result["failure_reason"] = ""
        result["exception"] = ""
        result["gpu_used_gib"] = ""
    if not result.get("drafts"):
        result["avg_accepted"] = ""
    try:
        metrics = get_text(base_url, "/metrics")
        result["kv_tokens"] = max(
            map(
                int,
                metric_label_values(
                    metrics,
                    "vllm:cache_config_info",
                    "kv_cache_size_tokens",
                    args.model,
                ),
            ),
            default=0,
        )
    except Exception:
        pass
    if checkpoint:
        checkpoint(result)

    default_pp_tokens = pp_tokens[0] if pp_tokens else 512
    if pp_tokens or tg_tokens:
        try:
            warmup_prompt = make_prompt("tg", name, 0, default_pp_tokens)
            send_completion(
                base_url,
                args.model,
                warmup_prompt,
                min(64, tg_tokens[0] if tg_tokens else 1),
                args.temperature,
            )
        except Exception:
            pass

    failures: list[str] = []
    partial = False
    measured_any = False
    first_pp = first_tg = True
    for mode, sizes in (("pp", pp_tokens), ("tg", tg_tokens)):
        for tokens in sizes:
            for concurrent in concurrencies:
                field = f"{mode}{tokens}_c{concurrent}_tps"
                if result.get(field) not in (None, ""):
                    continue
                result[field] = ""
                runs = max(args.runs, concurrent)
                try:
                    measured = run_request_mode(
                        base_url,
                        args.model,
                        name,
                        mode,
                        runs,
                        tokens if mode == "pp" else default_pp_tokens,
                        tokens if mode == "tg" else tg_tokens[0],
                        args.temperature,
                        mtp_tokens,
                        concurrent,
                    )
                except Exception as exc:  # noqa: BLE001
                    failures.append(f"{type(exc).__name__}: {exc}")
                    if checkpoint:
                        checkpoint(result)
                    continue
                phases = measured["phases"]
                runs_ok = measured["runs_ok"]
                failures.extend(measured["errors"])
                if runs_ok:
                    measured_any = True
                    result[field] = phases[f"{mode}_tps"]
                    result[f"{field}_total"] = (
                        phases["prefill_tokens" if mode == "pp" else "decode_tokens"]
                        / measured["wall_seconds"]
                        if measured["wall_seconds"] > 0
                        else 0
                    )
                    result[f"{mode}_runs_ok"] += runs_ok
                    result["prompt_tokens"] += measured["prompt_tokens"]
                    result["generation_tokens"] += measured["generation_tokens"]
                    if mode == "pp" and first_pp:
                        result.update(
                            pp_computed_tokens=phases["prefill_tokens"],
                            pp_seconds=phases["prefill_seconds"],
                            pp_tps=phases["pp_tps"],
                            pp_wall_seconds=measured["wall_seconds"],
                        )
                        first_pp = False
                    elif mode == "tg" and first_tg:
                        spec = measured["speculative"]
                        result.update(
                            tg_decode_tokens=phases["decode_tokens"],
                            tg_seconds=phases["decode_seconds"],
                            tg_tps=phases["tg_tps"],
                            tg_wall_seconds=measured["wall_seconds"],
                            drafts=spec["drafts"],
                            draft_tokens=spec["draft_tokens"],
                            accepted_tokens=spec["accepted"],
                            accept_rate=spec["accept_rate"],
                            avg_accepted=spec["avg_accepted"],
                            mean_accept_len=spec["mean_accept_len"],
                        )
                        result.update(
                            {
                                key: value
                                for key, value in spec.items()
                                if re.fullmatch(r"pos\d+_rate", key)
                            }
                        )
                        first_tg = False
                if runs_ok != runs:
                    partial = partial or runs_ok > 0
                if checkpoint:
                    checkpoint(result)
    result["failure_reason"] = failures[-1] if failures else ""
    try:
        result["gpu_used_gib"], result["gpu_total_gib"] = live_gpu_memory_gib()
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        result["gpu_used_gib"] = ""
    if failures:
        result["status"] = "partial" if partial or measured_any else "request_failed"
    else:
        result["status"] = "ok"
    return result


def result_position_fields(results: list[dict[str, Any]]) -> list[str]:
    fields = set(RESULT_FIELDS)
    for result in results:
        fields.update(str(key) for key in result.keys())
    positions: set[int] = set()
    for field in fields:
        match = re.fullmatch(r"pos(\d+)_rate", field)
        if match:
            positions.add(int(match.group(1)))
    max_mtp_tokens = max(
        (int(result.get("mtp_tokens") or 0) for result in results), default=0
    )
    positions.update(range(max_mtp_tokens))
    return [f"pos{position}_rate" for position in sorted(positions)]


def result_extra_fields(
    results: list[dict[str, Any]],
    include_measurements: bool = False,
) -> list[str]:
    fields: list[str] = []
    for result in results:
        for key in result:
            field = str(key)
            measurement = field in {
                value[0] for value in MEASURE_FIELDS.values()
            } or re.fullmatch(r"(?:pp|tg)\d+_c\d+_tps(?:_total)?", field)
            if field in RESULT_FIELDS or re.fullmatch(r"pos\d+_rate", field):
                continue
            if measurement and not include_measurements:
                continue
            if field not in fields:
                fields.append(field)
    return fields


def write_results(path: Path, results: list[dict[str, Any]]) -> None:
    results = [result for result in results if result.get("status") != "skipped"]
    fieldnames = [
        *RESULT_FIELDS,
        *result_extra_fields(results, include_measurements=True),
        *[
            field
            for field in result_position_fields(results)
            if field not in RESULT_FIELDS
        ],
    ]
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(results)


def read_results(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as input_file:
        reader = csv.DictReader(input_file, delimiter="\t")
        results: list[dict[str, Any]] = []
        for row in reader:
            result = {field: row.get(field, "") for field in RESULT_FIELDS}
            for key, value in row.items():
                if key and key not in result:
                    result[key] = value
            if result.get("case"):
                results.append(result)
        return results


def result_is_resumable(result: dict[str, Any], retry_failed: bool = False) -> bool:
    status = str(result.get("status") or "").strip()
    if status == "ok":
        return True
    if status == "skipped":
        return False
    if status == "running":
        return False
    return bool(status) and not retry_failed


def resume_results(
    path: Path,
    retry_failed: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    results = [
        result
        for result in read_results(path)
        if result_is_resumable(result, retry_failed)
    ]
    return results, {str(result["case"]): result for result in results}


def normalized_exception(result: dict[str, Any]) -> str:
    exception = str(result.get("exception") or "").strip()
    return exception or str(result.get("failure_reason") or result["status"]).strip()


def grouped_exceptions(results: list[dict[str, Any]]) -> list[dict[str, str]]:
    grouped: dict[str, list[str]] = {}
    for result in results:
        if result["status"] == "ok":
            continue
        grouped.setdefault(normalized_exception(result), []).append(str(result["case"]))
    return [
        {
            "exception": exception,
            "cases": ", ".join(cases),
            "case_count": str(len(cases)),
        }
        for exception, cases in grouped.items()
    ]


def write_exceptions(path: Path, results: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=["case_count", "cases", "exception"],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(grouped_exceptions(results))


def result_table_row(
    result: dict[str, Any],
    accept_positions: int = 3,
    extra_fields: list[str] | None = None,
) -> list[str]:
    mtp_tokens = int(result.get("mtp_tokens") or 0)
    mtp_moe_backend = "-" if mtp_tokens == 0 else str(result["mtp_moe_backend"] or "-")
    row = [
        str(result["attention_backend"]),
        str(result["moe_backend"]),
        mtp_moe_backend,
        str(mtp_tokens),
        str(result["kv_cache_dtype"] or "-"),
        str(result["status"]),
        *[str(result.get(field) or "-") for field in extra_fields or []],
        f"{float(result['pp_tps']):.2f}" if result.get("pp_tps") else "-",
        f"{float(result['tg_tps']):.2f}" if result.get("tg_tps") else "-",
        f"{100 * float(result['accept_rate']):.1f}%"
        if result.get("accept_rate")
        else "-",
    ]
    for position in range(accept_positions):
        if position >= mtp_tokens:
            row.append("-")
        else:
            row.append(f"{100 * float(result.get(f'pos{position}_rate') or 0):.1f}%")
    row.append(f"{float(result['gpu_used_gib']):.2f}")
    return row


def measurement_columns(
    measures: list[str] | None,
    pp_tokens: int | list[int] | None,
    tg_tokens: int | list[int] | None,
    concurrencies: int | list[int] = 1,
) -> list[tuple[str, str, str]]:
    pp = [pp_tokens] if isinstance(pp_tokens, int) else list(pp_tokens or [])
    tg = [tg_tokens] if isinstance(tg_tokens, int) else list(tg_tokens or [])
    concurrent = [concurrencies] if isinstance(concurrencies, int) else concurrencies
    columns = [(*MEASURE_FIELDS[measure], measure) for measure in (measures or [])]
    columns.extend(
        (f"pp{tokens}_c{count}_tps", f"pp{tokens}-c{count}", "throughput")
        for tokens in pp
        for count in concurrent
    )
    columns.extend(
        (f"tg{tokens}_c{count}_tps", f"tg{tokens}-c{count}", "throughput")
        for tokens in tg
        for count in concurrent
    )
    return columns


def format_measurement(result: dict[str, Any], field: str, kind: str) -> str:
    value = result.get(field)
    if kind == "acceptance" and (value in (None, "") or not float(value)):
        drafts = float(result.get("drafts") or 0)
        if drafts:
            value = float(result.get("accepted_tokens") or 0) / drafts
    if value in (None, "") or (
        not float(value) and result.get("status") not in {"ok", "partial", "running"}
    ):
        return "-"
    if kind == "acceptance":
        return f"{float(value):.2f}"
    if kind == "kv-tokens":
        return str(int(float(value))) if float(value) else "-"
    if kind == "gpu-gib":
        total = float(result.get("gpu_total_gib") or 0)
        return f"{float(value):.2f}/{total:.2f}" if total else f"{float(value):.2f}"
    if kind == "throughput":
        match = re.fullmatch(r"(?:pp|tg)\d+_c(\d+)_tps", field)
        concurrent = int(match.group(1)) if match else 1
        each = float(value)
        if concurrent > 1:
            total = float(result.get(f"{field}_total") or each * concurrent)
            return f"{total:.1f} ({each:.1f}×{concurrent})"
        return f"{each:.1f}"
    return f"{float(value):.2f}" if float(value) else "-"


def row_column(option: str) -> tuple[str, str]:
    if option == "speculative-config":
        return "mtp_tokens", "MTP"
    if option == "gpu-memory-utilization":
        return "gpu_memory_utilization", "GPU util"
    return result_key_for_load_option(option), option


def render_results_table(
    results: list[dict[str, Any]],
    pp_tokens: int | list[int] | None = None,
    tg_tokens: int | list[int] | None = None,
    measures: list[str] | None = None,
    concurrencies: int | list[int] = 1,
    table_format: str = "markdown",
    row_options: list[str] | None = None,
) -> str:
    results = [result for result in results if result.get("status") != "skipped"]
    extra_fields = result_extra_fields(results)
    columns = measurement_columns(
        measures if measures is not None else ["acceptance", "gpu-gib"],
        pp_tokens,
        tg_tokens,
        concurrencies,
    )
    configured_columns = (
        [row_column(option) for option in row_options]
        if row_options is not None
        else [
            ("attention_backend", "attention"),
            ("moe_backend", "moe"),
            ("mtp_moe_backend", "mtp moe"),
            ("mtp_tokens", "mtp"),
            ("kv_cache_dtype", "kv"),
            *[(field, field) for field in extra_fields],
        ]
    )
    headers = [
        *[label for _, label in configured_columns],
        "status",
        *[label for _, label, _ in columns],
    ]
    rows = []
    for result in results:
        row = [
            *[str(result.get(field) or "-") for field, _ in configured_columns],
            str(result.get("status") or "-"),
            *[format_measurement(result, field, kind) for field, _, kind in columns],
        ]
        rows.append(row)
    if table_format == "tsv":
        return "\n".join("\t".join(row) for row in [headers, *rows]) + "\n"
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend(
        "| " + " | ".join(value.replace("|", "\\|") for value in row) + " |"
        for row in rows
    )
    return "\n".join(lines) + "\n"


def write_results_table(
    path: Path,
    results: list[dict[str, Any]],
    pp_tokens: int | None = None,
    tg_tokens: int | list[int] | None = None,
    measures: list[str] | None = None,
    concurrencies: int | list[int] = 1,
    table_format: str = "markdown",
    row_options: list[str] | None = None,
) -> None:
    path.write_text(
        render_results_table(
            results,
            pp_tokens,
            tg_tokens,
            measures,
            concurrencies,
            table_format,
            row_options,
        ),
        encoding="utf-8",
    )


def print_results(
    results: list[dict[str, Any]],
    pp_tokens: int | None = None,
    tg_tokens: int | list[int] | None = None,
    measures: list[str] | None = None,
    concurrencies: int | list[int] = 1,
    table_format: str = "markdown",
    row_options: list[str] | None = None,
) -> None:
    print(
        render_results_table(
            results,
            pp_tokens,
            tg_tokens,
            measures,
            concurrencies,
            table_format,
            row_options,
        ),
        end="",
    )


def model_slug(model: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", model).strip("._-")
    return slug or "model"


def default_output_dir(model: str) -> Path:
    name = f"{time.strftime('%Y%m%d-%H%M%S')}-{model_slug(model)}"
    return PROFILE_ROOT / name


def result_paths(
    output_root: Path,
    model: str,
    table_format: str = "markdown",
) -> dict[str, Path]:
    prefix = model_slug(model)
    return {
        "results": output_root / f"{prefix}-results.tsv",
        "table": output_root
        / f"{prefix}-table.{'md' if table_format == 'markdown' else 'tsv'}",
        "exceptions": output_root / f"{prefix}-exceptions.tsv",
    }


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be at least 0")
    return parsed


def canonical_load_option(raw_option: str) -> str:
    return raw_option.strip().lstrip("-")


def result_key_for_load_option(option: str) -> str:
    canonical = canonical_load_option(option)
    return RESULT_LOAD_OPTIONS.get(canonical, canonical.replace("-", "_"))


def parse_load_matrix_args(
    parser: argparse.ArgumentParser,
    tokens: list[str],
) -> dict[str, list[str]]:
    load_matrix: dict[str, list[str]] = {}
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if not token.startswith("--"):
            parser.error(f"unexpected matrix value without an option: {token}")
        raw_option, separator, first_value = token[2:].partition("=")
        option = canonical_load_option(raw_option)
        values: list[str] = [first_value] if separator else []
        index += 1
        while index < len(tokens) and not tokens[index].startswith("--"):
            values.append(tokens[index])
            index += 1
        if not values:
            parser.error(f"--{raw_option} needs at least one matrix value")
        load_matrix.setdefault(option, []).extend(values)
    return load_matrix


def parse_profiler_args(
    parser: argparse.ArgumentParser,
    argv: list[str] | None = None,
) -> argparse.Namespace:
    args, load_matrix_tokens = parser.parse_known_args(argv)
    if args.measure is None and args.pp_tokens is None and args.tg_tokens is None:
        args.measure = list(DEFAULT_MEASURES)
        args.pp_tokens = [512]
        args.tg_tokens = [128]
    else:
        args.measure = args.measure or []
        args.pp_tokens = args.pp_tokens or []
        args.tg_tokens = args.tg_tokens or []
    args.load_matrix = parse_load_matrix_args(parser, load_matrix_tokens)
    return args


def split_leading_models(argv: list[str]) -> tuple[list[str], list[str]]:
    models: list[str] = []
    for token in argv:
        if token.startswith("-"):
            break
        models.append(token)
    return models, argv[len(models) :]


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Profile a model across llm-control load argument combinations",
        epilog=(
            "Any unknown llm-control load option becomes a matrix dimension. "
            "For example: --attention-backend FLASHINFER TRITON_ATTN "
            "--kv-cache-dtype fp8_e4m3. Higher speculative-config and "
            "gpu-memory-utilization values are pruned after a branch failure."
        ),
    )
    parser.add_argument(
        "model",
        metavar="model [model ...]",
        help="configured model name, for example qwen3.8:27b",
    )
    parser.add_argument(
        "--pp",
        "--pp-tokens",
        dest="pp_tokens",
        type=positive_int,
        nargs="+",
        default=None,
        help="prompt-prefill token measurements",
    )
    parser.add_argument(
        "--tg",
        "--tg-tokens",
        dest="tg_tokens",
        type=positive_int,
        nargs="+",
        default=None,
        help="generated-token measurements",
    )
    parser.add_argument(
        "--runs", type=positive_int, default=3, help="runs per matrix case"
    )
    parser.add_argument(
        "--concurrent",
        type=positive_int,
        nargs="+",
        default=[1],
        help="parallel-request measurements",
    )
    parser.add_argument(
        "--measure",
        nargs="+",
        choices=tuple(MEASURE_FIELDS),
        default=None,
        help="non-throughput columns",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "tsv"),
        default="markdown",
        help="human-readable table format",
    )
    parser.add_argument(
        "--temperature", type=float, default=0, help="sampling temperature"
    )
    parser.add_argument(
        "--load-timeout", type=float, default=1200, help="model-load timeout in seconds"
    )
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=120,
        help="backend startup timeout in seconds",
    )
    parser.add_argument("--output", type=Path, help="result directory")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Read the existing results TSV in --output and run only missing cases",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="With --resume, rerun failed cases instead of treating them as complete",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not write profile artifacts; print the summary and failure diagnostics only",
    )
    return parser


def mtp_tokens_for_load_args(load_args: dict[str, str]) -> int:
    return speculative_tokens(load_args.get("speculative-config"))


def mtp_skip_key(load_args: dict[str, str]) -> tuple[tuple[str, str], ...]:
    key_args = dict(load_args)
    try:
        speculative = json.loads(key_args.get("speculative-config", "{}"))
    except json.JSONDecodeError:
        speculative = {}
    if isinstance(speculative, dict):
        speculative.pop("num_speculative_tokens", None)
        key_args["speculative-config"] = json.dumps(speculative, sort_keys=True)
    return tuple(sorted(key_args.items()))


def skipped_load_result(
    name: str,
    model: str,
    load_args: dict[str, str],
    reason: str,
) -> dict[str, Any]:
    mtp_tokens = mtp_tokens_for_load_args(load_args)
    result = skipped_result(
        name,
        model,
        load_args.get("attention-backend", ""),
        load_args.get("moe-backend"),
        mtp_tokens,
        reason,
        mtp_moe_backend="",
        kv_cache_dtype=load_args.get("kv-cache-dtype", ""),
        kv_cache_layout=load_args.get("kv-cache-layout", ""),
    )
    result.update(
        {result_key_for_load_option(key): value for key, value in load_args.items()}
    )
    return result


def main(argv: list[str] | None = None, prog: str | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    leading_models, rest = split_leading_models(raw_argv)
    if len(leading_models) > 1:
        exit_code = 0
        for model in leading_models:
            exit_code |= main([model, *rest], prog=prog)
        return exit_code

    parser = build_parser(prog)
    args = parse_profiler_args(parser, raw_argv)
    stop_options = [
        option for option in STOP_ON_FAILURE_OPTIONS if option in args.load_matrix
    ]
    selected_cases = build_load_cases(args.load_matrix, stop_options)
    output_root = (args.output or default_output_dir(args.model)).resolve()
    save_artifacts = not args.no_save
    if args.no_save and args.output:
        parser.error("--no-save cannot be combined with --output")
    if args.no_save and args.resume:
        parser.error("--no-save cannot be combined with --resume")
    if save_artifacts:
        output_root.mkdir(parents=True, exist_ok=True)
    artifacts = result_paths(output_root, args.model, args.format)
    base_url = control_url()
    if args.retry_failed and not args.resume:
        parser.error("--retry-failed requires --resume")
    if args.resume:
        saved_results = read_results(artifacts["results"])
        results, resumed_by_case = resume_results(
            artifacts["results"],
            retry_failed=args.retry_failed,
        )
        partial_by_case = {
            str(result["case"]): result
            for result in saved_results
            if result.get("status") == "running"
        }
    else:
        results = []
        resumed_by_case: dict[str, dict[str, Any]] = {}
        partial_by_case: dict[str, dict[str, Any]] = {}
    original_active: str | None = None
    original_state_captured = False
    restore_error: str | None = None
    exit_code = 0
    total_cases = len(selected_cases)
    progress_started_at = time.monotonic()
    failed_mtp_skip_keys: set[tuple[tuple[str, str], ...]] = set()
    failed_stop_cases: list[dict[str, str]] = []
    skipped_count = 0
    succeeded_count = 0
    failed_count = 0

    settings = vars(args).copy()
    settings["output"] = str(output_root)
    if save_artifacts:
        (output_root / "settings.json").write_text(
            json.dumps(settings, indent=2, default=str) + "\n",
            encoding="utf-8",
        )

    try:
        wait_for_service(base_url, args.startup_timeout)
        original_active = running_model(get_json(base_url, "/control/models/current"))
        original_state_captured = True
        log(f"running {total_cases} backend combinations")
        for case_index, load_args in enumerate(selected_cases, start=1):
            name = case_slug(load_args)
            mtp_tokens = mtp_tokens_for_load_args(load_args)
            print_progress(
                progress_message(
                    case_index - 1,
                    total_cases,
                    succeeded_count,
                    failed_count,
                    skipped_count,
                    progress_started_at,
                    args.model,
                )
            )
            resumed = resumed_by_case.get(name)
            if resumed is not None:
                if resumed["status"] == "ok":
                    succeeded_count += 1
                else:
                    failed_count += 1
                    if resumed["status"] == "load_failed":
                        failed_mtp_skip_keys.add(mtp_skip_key(load_args))
                print_progress(
                    progress_message(
                        case_index,
                        total_cases,
                        succeeded_count,
                        failed_count,
                        skipped_count,
                        progress_started_at,
                        args.model,
                    )
                )
                if resumed["status"] != "ok":
                    exit_code = 1
                continue
            if higher_failed_branch(
                load_args,
                failed_stop_cases,
                args.load_matrix,
                stop_options,
            ):
                skipped_count += 1
                continue
            if mtp_tokens > 0 and mtp_skip_key(load_args) in failed_mtp_skip_keys:
                result = skipped_load_result(
                    name,
                    args.model,
                    load_args,
                    "skipped after earlier load failure for this MTP backend prefix",
                )
                skipped_count += 1
            else:
                try:

                    def checkpoint(partial_result):
                        if not save_artifacts:
                            return
                        staged = [*results, dict(partial_result)]
                        write_results(artifacts["results"], staged)
                        write_results_table(
                            artifacts["table"],
                            staged,
                            args.pp_tokens,
                            args.tg_tokens,
                            args.measure,
                            args.concurrent,
                            args.format,
                            list(args.load_matrix),
                        )
                        write_exceptions(artifacts["exceptions"], staged)

                    result = run_case(
                        args,
                        base_url,
                        load_args,
                        output_root,
                        checkpoint=checkpoint,
                        existing=partial_by_case.get(name),
                    )
                except Exception as exc:  # noqa: BLE001
                    reason = f"{type(exc).__name__}: {exc}"
                    result = failed_result(
                        name,
                        args.model,
                        load_args.get("attention-backend", ""),
                        load_args.get("moe-backend"),
                        mtp_tokens,
                        reason,
                        mtp_moe_backend="",
                        kv_cache_dtype=load_args.get("kv-cache-dtype", ""),
                        kv_cache_layout=load_args.get("kv-cache-layout", ""),
                    )
                    result.update(
                        {
                            result_key_for_load_option(key): value
                            for key, value in load_args.items()
                        }
                    )
                if result["status"] == "load_failed":
                    failed_mtp_skip_keys.add(mtp_skip_key(load_args))
                results.append(result)
                if save_artifacts:
                    write_results(artifacts["results"], results)
                    write_results_table(
                        artifacts["table"],
                        results,
                        args.pp_tokens,
                        args.tg_tokens,
                        args.measure,
                        args.concurrent,
                        args.format,
                        list(args.load_matrix),
                    )
                    write_exceptions(artifacts["exceptions"], results)
                log(f"status: {result_table_row(result)[RESULT_TABLE_STATUS_INDEX]}")
            if result["status"] == "ok":
                succeeded_count += 1
            elif result["status"] != "skipped":
                failed_count += 1
            print_progress(
                progress_message(
                    case_index,
                    total_cases,
                    succeeded_count,
                    failed_count,
                    skipped_count,
                    progress_started_at,
                    args.model,
                )
            )
            if result["status"] not in ("ok", "skipped"):
                exit_code = 1
                if stop_options:
                    failed_stop_cases.append(load_args)
    finally:
        if original_state_captured:
            try:
                restore_active_model(original_active, args.load_timeout)
            except Exception as exc:  # noqa: BLE001
                restore_error = (
                    f"profiler restoration failed: {type(exc).__name__}: {exc}"
                )
                log(restore_error)

    if restore_error:
        exit_code = 1

    clear_progress_line()
    if results:
        print_results(
            results,
            args.pp_tokens,
            args.tg_tokens,
            args.measure,
            args.concurrent,
            args.format,
            list(args.load_matrix),
        )
        failures = sum(result["status"] != "ok" for result in results)
        if failures and save_artifacts:
            print(f"\n{failures} failed case(s); details: {artifacts['exceptions']}")
        if save_artifacts:
            print(f"table: {artifacts['table']}")
    if save_artifacts:
        print(f"\nresults: {output_root}")
    return exit_code


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"profiler failed: {exc}") from exc
