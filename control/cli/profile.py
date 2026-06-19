#!/usr/bin/env python3
from __future__ import annotations

import argparse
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


ROOT = Path(__file__).resolve().parents[2]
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
    "cuda_graph_gib",
    "gpu_used_gib",
    "drafts",
    "draft_tokens",
    "accepted_tokens",
    "accept_rate",
    "mean_accept_len",
]
RESULT_TABLE_STATUS_INDEX = 5
MOE_MODEL = "moe"
DENSE_MODEL = "dense"
UNKNOWN_MODEL = "unknown"
ACTIVE_PROGRESS_WIDTH = 0
ACTIVE_PROGRESS_MESSAGE = ""
LOAD_MATRIX_ALIASES = {
    "attention-backends": "attention-backend",
    "moe-backends": "moe-backend",
    "mtp-tokens": "speculative-tokens",
    "mtp-moe-backends": "mtp-moe-backend",
    "kv-cache-dtypes": "kv-cache-dtype",
    "kv-cache-layouts": "kv-cache-layout",
}
RESULT_LOAD_OPTIONS = {
    "attention-backend": "attention_backend",
    "moe-backend": "moe_backend",
    "mtp-moe-backend": "mtp_moe_backend",
    "speculative-tokens": "mtp_tokens",
    "kv-cache-dtype": "kv_cache_dtype",
    "kv-cache-layout": "kv_cache_layout",
}


def log(message: str) -> None:
    clear_progress_line()
    print(f"[{time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)
    redraw_progress_line()


def clear_progress_line() -> None:
    global ACTIVE_PROGRESS_WIDTH
    if ACTIVE_PROGRESS_WIDTH <= 0:
        return
    print("\r" + " " * ACTIVE_PROGRESS_WIDTH + "\r", file=sys.stderr, end="", flush=True)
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


def read_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.lstrip().startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key] = value
    return values


def control_url() -> str:
    env = read_env(ROOT / ".env")
    return f"http://{env.get('CONTROL_HOST', '127.0.0.1')}:{env.get('CONTROL_PORT', '8000')}"


def hf_cache_root() -> Path:
    env = read_env(ROOT / ".env")
    return (ROOT / env.get("HF_CACHE_DIR", "./hf-cache")).resolve()


def configured_model_record(model: str) -> dict[str, Any]:
    models_path = ROOT / "models.yaml"
    if not models_path.exists():
        return {}
    data = yaml.safe_load(models_path.read_text(encoding="utf-8")) or {}
    defaults = data.get("defaults") if isinstance(data, dict) else {}
    models = data.get("models") if isinstance(data, dict) else {}
    model_record = models.get(model) if isinstance(models, dict) else {}
    record = {}
    if isinstance(defaults, dict):
        record.update(defaults)
    if isinstance(model_record, dict):
        record.update(model_record)
    return record if isinstance(record, dict) else {}


def config_paths_for_record(record: dict[str, Any]) -> list[Path]:
    cache_root = hf_cache_root()
    paths: list[Path] = []
    for rel_path in record.get("cache_paths") or []:
        repo_dir = cache_root / rel_path
        paths.extend(sorted(repo_dir.glob("snapshots/*/config.json")))
    return paths


def config_is_moe(config: dict[str, Any]) -> bool:
    candidates = [config]
    text_config = config.get("text_config")
    if isinstance(text_config, dict):
        candidates.append(text_config)
    for candidate in candidates:
        if any(candidate.get(key) is not None for key in ("num_experts", "moe_intermediate_size", "n_routed_experts")):
            return True
        model_type = str(candidate.get("model_type") or "").lower()
        if "moe" in model_type:
            return True
        architectures = candidate.get("architectures") or []
        if any("moe" in str(architecture).lower() for architecture in architectures):
            return True
    return False


def classify_model(model: str) -> str:
    record = configured_model_record(model)
    for config_path in config_paths_for_record(record):
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        return MOE_MODEL if config_is_moe(config) else DENSE_MODEL
    return UNKNOWN_MODEL


def wait_for_control(base_url: str, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    last_error = "control endpoint did not respond"
    while time.monotonic() < deadline:
        try:
            response = requests.get(base_url + "/control/models", timeout=2)
            if response.status_code < 400:
                return
            last_error = response_error_message(response)
            if 400 <= response.status_code < 500:
                raise RuntimeError(f"control endpoint rejected readiness check: {last_error}")
        except requests.RequestException as exc:
            last_error = str(exc)
        time.sleep(1)
    raise RuntimeError(f"control endpoint is unavailable after {timeout:.0f}s: {last_error}")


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
    path = ROOT / "run" / "backend-status.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ""
    if not isinstance(payload, dict):
        return ""

    parts = []
    for key in ("state", "stage", "load_target", "fatal_error", "root_cause_log", "last_log"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(f"{key}={value.strip()[:300]}")
    gpu = payload.get("gpu_memory")
    if isinstance(gpu, dict) and gpu.get("used_gib") is not None and gpu.get("total_gib") is not None:
        parts.append(f"gpu={float(gpu['used_gib']):.2f}/{float(gpu['total_gib']):.2f} GiB")
    if not parts:
        return ""
    return "backend status: " + "; ".join(parts)


def start_compose(base_url: str, timeout: float, verbose: bool = True) -> None:
    image = read_env(ROOT / ".env").get(
        "VLLM_IMAGE",
        "localhost/vllm-openai:local",
    )
    if image.startswith("localhost/"):
        exists = subprocess.run(
            ["podman", "image", "exists", image],
            cwd=ROOT,
            check=False,
        )
        if exists.returncode != 0:
            raise RuntimeError(
                f"configured local image is missing: {image}; "
                "build it from the sibling vLLM source repository first"
            )
    if verbose:
        log("starting Compose services")
    subprocess.run(
        ["podman-compose", "up", "-d"],
        cwd=ROOT,
        check=True,
        stdout=None if verbose else subprocess.DEVNULL,
        stderr=None if verbose else subprocess.DEVNULL,
    )
    try:
        wait_for_control(base_url, timeout)
    except RuntimeError as exc:
        status = backend_status_summary()
        if status:
            raise RuntimeError(f"{exc}; {status}") from exc
        raise


def get_json(base_url: str, path: str) -> dict[str, Any]:
    response = requests.get(base_url + path, timeout=10)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise RuntimeError(f"{path} returned a non-object response")
    return payload


def get_text(base_url: str, path: str) -> str:
    response = requests.get(base_url + path, timeout=10)
    response.raise_for_status()
    return response.text


def normalize_label_value(value: str) -> str:
    try:
        return json.loads(f'"{value}"')
    except json.JSONDecodeError:
        return value


def metric_value(text: str, metric: str, model: str | None = None, **required_labels: str) -> float:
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


def metric_label_values(text: str, metric: str, label: str, model: str | None = None) -> set[str]:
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
    drafts = metric_delta(before, after, "vllm:spec_decode_num_drafts_total", model)
    draft_tokens = metric_delta(
        before,
        after,
        "vllm:spec_decode_num_draft_tokens_total",
        model,
    )
    accepted = metric_delta(
        before,
        after,
        "vllm:spec_decode_num_accepted_tokens_total",
        model,
    )

    def position_rate(position: int) -> float:
        position_accepted = metric_delta(
            before,
            after,
            "vllm:spec_decode_num_accepted_tokens_per_pos_total",
            model,
            position=str(position),
        )
        return position_accepted / drafts if drafts > 0 else 0.0

    metric = "vllm:spec_decode_num_accepted_tokens_per_pos_total"
    observed_positions: set[int] = set()
    for value in metric_label_values(before + "\n" + after, metric, "position", model):
        try:
            observed_positions.add(int(value))
        except ValueError:
            continue
    position_count = max([mtp_tokens, *(position + 1 for position in observed_positions)], default=0)
    position_rates = {
        f"pos{position}_rate": position_rate(position)
        for position in range(position_count)
    }

    return {
        "drafts": drafts,
        "draft_tokens": draft_tokens,
        "accepted": accepted,
        "accept_rate": accepted / draft_tokens if draft_tokens > 0 else 0.0,
        "mean_accept_len": 1 + accepted / drafts if drafts > 0 else 0.0,
        **position_rates,
    }


def make_prompt(mode: str, case_name: str, run: int, target_tokens: int) -> str:
    _ = case_name
    if mode == "pp":
        body = " ".join(["benchmark"] * max(1, target_tokens - 8))
        return (
            f"nonce-{mode}-{run}\n"
            f"{body}\n"
            "Summarize the context in one sentence."
        )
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
) -> dict[str, Any]:
    before = get_text(base_url, "/metrics")
    runs_ok = 0
    wall_seconds = 0.0
    prompt_tokens = 0
    generation_tokens = 0
    errors: list[str] = []
    max_tokens = 1 if mode == "pp" else tg_tokens
    for run in range(1, runs + 1):
        prompt = make_prompt(mode, case_name, run, pp_tokens)
        try:
            payload, elapsed = send_completion(
                base_url,
                model,
                prompt,
                max_tokens,
                temperature,
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{type(exc).__name__}: {exc}")
            break
        runs_ok += 1
        wall_seconds += elapsed
        usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
        prompt_tokens += int(usage.get("prompt_tokens") or 0)
        generation_tokens += int(usage.get("completion_tokens") or 0)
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
) -> list[dict[str, str]]:
    if not load_matrix:
        return [{}]
    options = list(load_matrix)
    values = [load_matrix[option] for option in options]
    return [
        dict(zip(options, combination, strict=True))
        for combination in itertools.product(*values)
    ]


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
    command = [str(ROOT / "vllm-control"), "load", model, "--interval", "1"]
    for option, value in (load_args or {}).items():
        command.extend([f"--{canonical_load_option(option)}", str(value)])
    return run_streamed_command(command, timeout, stream_output=stream_output)


def memory_values(current: dict[str, Any]) -> dict[str, float]:
    launch = current.get("backend_launch_status")
    launch = launch if isinstance(launch, dict) else {}
    memory = launch.get("memory_profile")
    memory = memory if isinstance(memory, dict) else {}
    gpu = launch.get("gpu_memory")
    gpu = gpu if isinstance(gpu, dict) else {}

    def number(value: Any) -> float:
        return float(value) if isinstance(value, (int, float)) else 0.0

    return {
        "weights_gib": number(memory.get("weights_gib")),
        "kv_gib": number(
            memory.get("allocated_kv_cache_gib")
            or memory.get("available_kv_cache_gib")
        ),
        "cuda_graph_gib": number(memory.get("cuda_graph_gib")),
        "gpu_used_gib": number(gpu.get("used_gib")),
    }


def current_record_value(current: dict[str, Any], key: str) -> str:
    record = current.get("record")
    if not isinstance(record, dict):
        return ""
    value = record.get(key)
    return str(value) if value else ""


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


def skip_keys_for_failed_case(
    attention_backend: str,
    moe_backend: str | None,
    mtp_moe_backend: str | None,
    mtp_tokens: int,
    kv_cache_dtype: str | None,
    kv_cache_layout: str | None,
) -> set[tuple[str, str | None, str | None, str | None, str | None]]:
    key = (attention_backend, moe_backend, mtp_moe_backend, kv_cache_dtype, kv_cache_layout)
    keys = {key}
    if mtp_tokens == 0:
        keys.add((attention_backend, moe_backend, None, kv_cache_dtype, kv_cache_layout))
    return keys


def should_skip_case(
    skip_keys: set[tuple[str, str | None, str | None, str | None, str | None]],
    attention_backend: str,
    moe_backend: str | None,
    mtp_moe_backend: str | None,
    mtp_tokens: int,
    kv_cache_dtype: str | None,
    kv_cache_layout: str | None,
) -> bool:
    exact = (attention_backend, moe_backend, mtp_moe_backend, kv_cache_dtype, kv_cache_layout)
    target = (attention_backend, moe_backend, None, kv_cache_dtype, kv_cache_layout)
    return exact in skip_keys or (mtp_tokens > 0 and target in skip_keys)


def run_case(
    args: argparse.Namespace,
    base_url: str,
    load_args: dict[str, str],
    output_root: Path,
) -> dict[str, Any]:
    name = case_slug(load_args)
    log(f"profiling {name}: {load_args or 'model defaults'}")
    mtp_tokens = non_negative_int(load_args.get("speculative-tokens", "0"))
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
            load_args.get("mtp-moe-backend", ""),
            load_args.get("kv-cache-dtype", ""),
            load_args.get("kv-cache-layout", ""),
        )
        result.update(
            {
                result_key_for_load_option(key): value
                for key, value in load_args.items()
            }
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
            load_args.get("mtp-moe-backend", ""),
            load_args.get("kv-cache-dtype", ""),
            load_args.get("kv-cache-layout", ""),
        )
        result.update(
            {
                result_key_for_load_option(key): value
                for key, value in load_args.items()
            }
        )
        return result

    current = get_json(base_url, "/control/models/current")
    effective_kv_cache_dtype = current_record_value(current, "kv_cache_dtype")
    effective_kv_cache_layout = current_record_value(current, "kv_cache_layout")
    try:
        warmup_prompt = make_prompt("tg", name, 0, args.pp_tokens)
        send_completion(
            base_url,
            args.model,
            warmup_prompt,
            min(64, args.tg_tokens),
            args.temperature,
        )
    except Exception:
        pass
    pp = run_request_mode(
        base_url,
        args.model,
        name,
        "pp",
        args.runs,
        args.pp_tokens,
        args.tg_tokens,
        args.temperature,
        mtp_tokens,
    )
    tg = run_request_mode(
        base_url,
        args.model,
        name,
        "tg",
        args.runs,
        args.pp_tokens,
        args.tg_tokens,
        args.temperature,
        mtp_tokens,
    )
    memory = memory_values(current)
    spec = tg["speculative"]
    status = "ok"
    if pp["runs_ok"] == 0 or tg["runs_ok"] == 0:
        status = "request_failed"
    elif pp["runs_ok"] != args.runs or tg["runs_ok"] != args.runs:
        status = "partial"
    errors = [*pp["errors"], *tg["errors"]]
    return {
        "case": name,
        "model": args.model,
        "attention_backend": load_args.get("attention-backend", ""),
        "moe_backend": load_args.get("moe-backend", ""),
        "mtp_tokens": mtp_tokens,
        "mtp_moe_backend": load_args.get("mtp-moe-backend", ""),
        "kv_cache_dtype": effective_kv_cache_dtype or load_args.get("kv-cache-dtype", ""),
        "kv_cache_layout": effective_kv_cache_layout or load_args.get("kv-cache-layout", ""),
        "status": status,
        "failure_reason": errors[-1] if errors else "",
        "exception": "",
        "pp_runs_ok": pp["runs_ok"],
        "tg_runs_ok": tg["runs_ok"],
        "pp_computed_tokens": pp["phases"]["prefill_tokens"],
        "pp_seconds": pp["phases"]["prefill_seconds"],
        "pp_tps": pp["phases"]["pp_tps"],
        "tg_decode_tokens": tg["phases"]["decode_tokens"],
        "tg_seconds": tg["phases"]["decode_seconds"],
        "tg_tps": tg["phases"]["tg_tps"],
        "pp_wall_seconds": pp["wall_seconds"],
        "tg_wall_seconds": tg["wall_seconds"],
        "prompt_tokens": pp["prompt_tokens"] + tg["prompt_tokens"],
        "generation_tokens": pp["generation_tokens"] + tg["generation_tokens"],
        **memory,
        "drafts": spec["drafts"],
        "draft_tokens": spec["draft_tokens"],
        "accepted_tokens": spec["accepted"],
        "accept_rate": spec["accept_rate"],
        "mean_accept_len": spec["mean_accept_len"],
        **{
            result_key_for_load_option(key): value
            for key, value in load_args.items()
        },
        **{
            key: value
            for key, value in spec.items()
            if re.fullmatch(r"pos\d+_rate", key)
        },
    }


def result_position_fields(results: list[dict[str, Any]]) -> list[str]:
    fields = set(RESULT_FIELDS)
    for result in results:
        fields.update(str(key) for key in result.keys())
    positions: set[int] = set()
    for field in fields:
        match = re.fullmatch(r"pos(\d+)_rate", field)
        if match:
            positions.add(int(match.group(1)))
    max_mtp_tokens = max((int(result.get("mtp_tokens") or 0) for result in results), default=0)
    positions.update(range(max_mtp_tokens))
    return [f"pos{position}_rate" for position in sorted(positions)]


def result_extra_fields(results: list[dict[str, Any]]) -> list[str]:
    fields: list[str] = []
    for result in results:
        for key in result:
            field = str(key)
            if field in RESULT_FIELDS or re.fullmatch(r"pos\d+_rate", field):
                continue
            if field not in fields:
                fields.append(field)
    return fields


def write_results(path: Path, results: list[dict[str, Any]]) -> None:
    results = [result for result in results if result.get("status") != "skipped"]
    fieldnames = [
        *RESULT_FIELDS,
        *result_extra_fields(results),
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
        f"{float(result['pp_tps']):.2f}",
        f"{float(result['tg_tps']):.2f}",
        f"{100 * float(result['accept_rate']):.1f}%",
    ]
    for position in range(accept_positions):
        if position >= mtp_tokens:
            row.append("-")
        else:
            row.append(f"{100 * float(result.get(f'pos{position}_rate') or 0):.1f}%")
    row.append(f"{float(result['gpu_used_gib']):.2f}")
    return row


def render_results_table(
    results: list[dict[str, Any]],
    pp_tokens: int | None = None,
    tg_tokens: int | None = None,
) -> str:
    results = [result for result in results if result.get("status") != "skipped"]
    pp_label = f"pp{pp_tokens} tok/s" if pp_tokens is not None else "pp tok/s"
    tg_label = f"tg{tg_tokens} tok/s" if tg_tokens is not None else "tg tok/s"
    accept_positions = max((int(result.get("mtp_tokens") or 0) for result in results), default=0)
    extra_fields = result_extra_fields(results)
    headers = [
        "attention",
        "moe",
        "mtp moe",
        "mtp",
        "kv",
        "status",
        *extra_fields,
        pp_label,
        tg_label,
        "accept",
        *[f"acc{position + 1}" for position in range(accept_positions)],
        "GPU GiB",
    ]
    rows = [
        result_table_row(result, accept_positions, extra_fields)
        for result in results
    ]
    widths = [
        max(len(headers[index]), *(len(row[index]) for row in rows))
        for index in range(len(headers))
    ]
    lines = [
        "  ".join(
            headers[index].ljust(widths[index]) for index in range(len(headers))
        ),
        "  ".join("-" * widths[index] for index in range(len(headers))),
    ]
    for row in rows:
        lines.append(
            "  ".join(row[index].ljust(widths[index]) for index in range(len(headers)))
        )
    return "\n".join(lines) + "\n"


def write_results_table(
    path: Path,
    results: list[dict[str, Any]],
    pp_tokens: int | None = None,
    tg_tokens: int | None = None,
) -> None:
    path.write_text(
        render_results_table(results, pp_tokens, tg_tokens),
        encoding="utf-8",
    )


def print_results(
    results: list[dict[str, Any]],
    pp_tokens: int | None = None,
    tg_tokens: int | None = None,
) -> None:
    print(render_results_table(results, pp_tokens, tg_tokens), end="")


def model_slug(model: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", model).strip("._-")
    return slug or "model"


def default_output_dir(model: str) -> Path:
    name = f"{time.strftime('%Y%m%d-%H%M%S')}-{model_slug(model)}"
    return ROOT / "profiles" / name


def result_paths(output_root: Path, model: str) -> dict[str, Path]:
    prefix = model_slug(model)
    return {
        "results": output_root / f"{prefix}-results.tsv",
        "table": output_root / f"{prefix}-table.txt",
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


def explicit_cases(values: list[list[str]] | None) -> list[tuple[str, str, int]]:
    cases: list[tuple[str, str, int]] = []
    for attention_backend, moe_backend, mtp_value in values or []:
        try:
            mtp_tokens = non_negative_int(mtp_value)
        except (ValueError, argparse.ArgumentTypeError) as exc:
            raise argparse.ArgumentTypeError(
                f"invalid MTP token count in --case {attention_backend} "
                f"{moe_backend} {mtp_value}: {exc}"
            ) from exc
        case = (attention_backend, moe_backend, mtp_tokens)
        if case not in cases:
            cases.append(case)
    return cases


def explicit_load_cases(values: list[list[str]] | None) -> list[dict[str, str]]:
    return [
        {
            "attention-backend": attention_backend,
            "moe-backend": moe_backend,
            "speculative-tokens": str(mtp_tokens),
        }
        for attention_backend, moe_backend, mtp_tokens in explicit_cases(values)
    ]


def expand_explicit_cases(
    cases: list[tuple[str, str, int]],
    mtp_moe_backends: list[str | None],
) -> list[tuple[str, str, str | None, int, str | None, str | None]]:
    expanded: list[tuple[str, str, str | None, int, str | None, str | None]] = []
    for attention_backend, moe_backend, mtp_tokens in cases:
        if mtp_tokens == 0:
            expanded.append((attention_backend, moe_backend, None, 0, None, None))
            continue
        for mtp_moe_backend in mtp_moe_backends:
            expanded.append(
                (
                    attention_backend,
                    moe_backend,
                    mtp_moe_backend,
                    mtp_tokens,
                    None,
                    None,
                )
            )
    return expanded


def canonical_load_option(raw_option: str) -> str:
    option = raw_option.strip().lstrip("-").replace("_", "-")
    return LOAD_MATRIX_ALIASES.get(option, option)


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
    args.load_matrix = parse_load_matrix_args(parser, load_matrix_tokens)
    return args


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Profile a model across vllm-control load argument combinations",
        epilog=(
            "Any unknown vllm-control load option becomes a matrix dimension. "
            "For example: --attention-backend FLASHINFER TRITON_ATTN "
            "--kv-cache-dtype fp8_e4m3."
        ),
    )
    parser.add_argument("model", help="Configured model name, for example qwen3.6:35b")
    parser.add_argument(
        "--case",
        nargs=3,
        action="append",
        metavar=("ATTENTION", "MOE", "MTP"),
        help="Run one explicit backend combination; may be repeated",
    )
    parser.add_argument("--pp-tokens", type=positive_int, default=512)
    parser.add_argument("--tg-tokens", type=positive_int, default=128)
    parser.add_argument("--runs", type=positive_int, default=3)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--load-timeout", type=float, default=1200)
    parser.add_argument("--startup-timeout", type=float, default=120)
    parser.add_argument("--output", type=Path)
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
    return non_negative_int(load_args.get("speculative-tokens", "0"))


def mtp_skip_key(load_args: dict[str, str]) -> tuple[tuple[str, str], ...]:
    return tuple(
        sorted(
            (key, value)
            for key, value in load_args.items()
            if key != "speculative-tokens"
        )
    )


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
        mtp_moe_backend=load_args.get("mtp-moe-backend", ""),
        kv_cache_dtype=load_args.get("kv-cache-dtype", ""),
        kv_cache_layout=load_args.get("kv-cache-layout", ""),
    )
    result.update(
        {
            result_key_for_load_option(key): value
            for key, value in load_args.items()
        }
    )
    return result


def main(argv: list[str] | None = None, prog: str | None = None) -> int:
    parser = build_parser(prog)
    args = parse_profiler_args(parser, argv)
    explicit = explicit_load_cases(args.case)
    if explicit:
        conflicts = sorted(set().union(*(case.keys() for case in explicit)) & args.load_matrix.keys())
        if conflicts:
            rendered = ", ".join(f"--{option}" for option in conflicts)
            parser.error(f"--case already defines {rendered}")
        matrix_cases = build_load_cases(args.load_matrix)
        selected_cases = [
            {**case, **matrix_case}
            for case in explicit
            for matrix_case in matrix_cases
        ]
    else:
        selected_cases = build_load_cases(args.load_matrix)
    output_root = (args.output or default_output_dir(args.model)).resolve()
    save_artifacts = not args.no_save
    if args.no_save and args.output:
        parser.error("--no-save cannot be combined with --output")
    if args.no_save and args.resume:
        parser.error("--no-save cannot be combined with --resume")
    if save_artifacts:
        output_root.mkdir(parents=True, exist_ok=True)
    artifacts = result_paths(output_root, args.model)
    base_url = control_url()
    if args.retry_failed and not args.resume:
        parser.error("--retry-failed requires --resume")
    if args.resume:
        results, resumed_by_case = resume_results(
            artifacts["results"],
            retry_failed=args.retry_failed,
        )
    else:
        results = []
        resumed_by_case: dict[str, dict[str, Any]] = {}
    original_active: str | None = None
    exit_code = 0
    total_cases = len(selected_cases)
    progress_started_at = time.monotonic()
    failed_mtp_skip_keys: set[tuple[tuple[str, str], ...]] = set()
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
        start_compose(base_url, args.startup_timeout)
        original_active = get_json(base_url, "/control/models/current").get("active_model")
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
                    result = run_case(args, base_url, load_args, output_root)
                except Exception as exc:  # noqa: BLE001
                    reason = f"{type(exc).__name__}: {exc}"
                    result = failed_result(
                        name,
                        args.model,
                        load_args.get("attention-backend", ""),
                        load_args.get("moe-backend"),
                        mtp_tokens,
                        reason,
                        mtp_moe_backend=load_args.get("mtp-moe-backend", ""),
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
    finally:
        pass

    clear_progress_line()
    if results:
        print_results(results, args.pp_tokens, args.tg_tokens)
        failures = sum(result["status"] != "ok" for result in results)
        if failures and save_artifacts:
            print(
                f"\n{failures} failed case(s); details: "
                f"{artifacts['exceptions']}"
            )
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
