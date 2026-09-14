#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures as futures
import csv
import errno
import itertools
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TextIO

import requests

from inference_manager.backends import load_backends
from inference_manager.config import (
    config_environment,
    config_path,
    find_config_dir,
    resolve_path,
)
from inference_manager.registry import RegistryError
from inference_manager.cli.context import (
    local_registry, manager_command, public_headers, public_request, read_control_url, send_completion,
)
from inference_manager.gpu import gpu_memory_snapshot, selected_gpu_snapshot

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = find_config_dir()
ENV = config_environment(CONFIG_DIR)
PROFILE_ROOT = resolve_path(
    CONFIG_DIR,
    ENV.get("INFERENCE_MANAGER_PROFILE_ROOT", "profiles"),
)
PROFILE_LOCK = resolve_path(
    CONFIG_DIR,
    ENV.get("INFERENCE_MANAGER_STATE_FILE", "state/control-state.json"),
).with_name("profile.lock")
BACKENDS = load_backends()
RESULT_FIELDS = [
    "case",
    "model",
    "backend",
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
    "avg_accepted_std",
    "mean_accept_len",
]
ACTIVE_PROGRESS_WIDTH = 0
ACTIVE_PROGRESS_MESSAGE = ""
MEASURE_FIELDS = {
    "kv-gib": ("kv_gib", "KV GiB"),
    "kv-tokens": ("kv_tokens", "KV tokens"),
    "weights-gib": ("weights_gib", "weights GiB"),
    "cuda-graph-gib": ("cuda_graph_gib", "graph GiB"),
    "gpu-gib": ("gpu_used_gib", "GPU GiB used/total"),
    "acceptance": ("avg_accepted", "avg accepted"),
}
DEFAULT_MEASURES = list(MEASURE_FIELDS)
MEASUREMENT_SELECTORS = (*MEASURE_FIELDS, "pp", "tg")


# audit: purpose=benchmark.run; effects=filesystem; role=internal
@contextmanager
def profiler_lock(path: Path | None = None) -> Iterator[TextIO]:
    path = path or PROFILE_LOCK
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.open("a+", encoding="utf-8")
    try:
        try:
            if os.name == "nt":
                import msvcrt

                if path.stat().st_size == 0:
                    lock.write("\0")
                    lock.flush()
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            try:
                lock.seek(0)
                owner = lock.read().strip()
            except OSError:
                owner = ""
            detail = f" (PID {owner})" if owner else ""
            raise SystemExit(f"another profiler is already running{detail}") from None
        lock.seek(0)
        lock.truncate()
        lock.write(str(os.getpid()))
        lock.flush()
        yield lock
    finally:
        lock.close()


# audit: purpose=ui.format; effects=state,terminal; role=internal
def log(message: str) -> None:
    clear_progress_line()
    print(f"[{time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)
    redraw_progress_line()


# audit: purpose=ui.format; effects=state,terminal; role=internal
def clear_progress_line() -> None:
    global ACTIVE_PROGRESS_WIDTH
    if ACTIVE_PROGRESS_WIDTH <= 0:
        return
    print(
        "\r" + " " * ACTIVE_PROGRESS_WIDTH + "\r", file=sys.stderr, end="", flush=True
    )
    ACTIVE_PROGRESS_WIDTH = 0


# audit: purpose=ui.format; effects=state,terminal; role=internal
def print_progress(message: str) -> None:
    global ACTIVE_PROGRESS_MESSAGE
    ACTIVE_PROGRESS_MESSAGE = message
    redraw_progress_line()


# audit: purpose=ui.format; effects=state,terminal; role=internal
def redraw_progress_line() -> None:
    global ACTIVE_PROGRESS_WIDTH
    if not ACTIVE_PROGRESS_MESSAGE:
        return
    message = ACTIVE_PROGRESS_MESSAGE
    padded = message.ljust(ACTIVE_PROGRESS_WIDTH)
    print("\r" + padded, file=sys.stderr, end="", flush=True)
    ACTIVE_PROGRESS_WIDTH = len(padded)


# audit: purpose=ui.format; effects=pure; role=internal
def format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    minutes, sec = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{sec:02d}s"
    return f"{sec}s"


# audit: purpose=ui.format; effects=pure; role=internal
def progress_bar(completed: int, total: int, width: int = 20) -> str:
    if total <= 0:
        return "[" + "-" * width + "]"
    filled = round(width * completed / total)
    filled = max(0, min(width, filled))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


# audit: purpose=ui.format; effects=pure; role=internal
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


# audit: purpose=model.resolve; effects=filesystem,unknown; role=internal
def configured_model_record(model: str) -> dict[str, Any]:
    if not config_path(CONFIG_DIR).exists():
        return {}
    try:
        return local_registry(CONFIG_DIR, backends=BACKENDS).get_model(model)
    except RegistryError:
        return {}


# audit: purpose=lifecycle.ready,time.wait; effects=network; role=internal
def wait_for_control(base_url: str, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    last_error = "control endpoint did not respond"
    while time.monotonic() < deadline:
        try:
            response = requests.get(
                base_url + "/control/models",
                headers=public_headers(ENV),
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


# audit: purpose=errors.handle; effects=network; role=internal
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


# audit: purpose=state.read,ui.format; effects=filesystem; role=internal
def backend_status_summary() -> str:
    path = resolve_path(
        CONFIG_DIR,
        ENV.get("INFERENCE_MANAGER_STATUS_FILE", "state/backend-status.json"),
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


# audit: purpose=lifecycle.ready; effects=filesystem,network,state,terminal; role=internal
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


# audit: purpose=http.request; effects=network; role=internal
def get_json(base_url: str, path: str) -> dict[str, Any]:
    payload = public_request("GET", path, base_url=base_url, env=ENV, timeout=10).json()
    if not isinstance(payload, dict):
        raise RuntimeError(f"{path} returned a non-object response")
    return payload


# audit: purpose=http.request; effects=network; role=internal
def get_text(base_url: str, path: str) -> str:
    return public_request("GET", path, base_url=base_url, env=ENV, timeout=10).text


# audit: purpose=metrics.parse; effects=unknown; role=adapter
def backend_metrics(backend: str, text: str, model: str) -> dict[str, Any]:
    plugin = BACKENDS.get(backend)
    hook = getattr(plugin, "metrics", None) if plugin else None
    if not hook:
        raise RuntimeError(f"backend {backend!r} does not provide profiler metrics")
    values = hook(text, model)
    if not isinstance(values, dict):
        raise TypeError(f"backend {backend!r} returned invalid profiler metrics")
    return values


# audit: purpose=metrics.aggregate; effects=pure; role=internal
def metric_delta(before: dict[str, Any], after: dict[str, Any], key: str) -> float:
    return float(after.get(key) or 0) - float(before.get(key) or 0)


# audit: purpose=metrics.aggregate; effects=pure; role=internal
def phase_metrics(before: dict[str, Any], after: dict[str, Any]) -> dict[str, float]:
    prefill_tokens = metric_delta(before, after, "prefill_tokens")
    prefill_seconds = metric_delta(before, after, "prefill_seconds")
    generation_tokens = metric_delta(before, after, "generation_tokens")
    completed_requests = metric_delta(before, after, "completed_requests")
    decode_tokens = metric_delta(before, after, "decode_tokens")
    decode_seconds = metric_delta(before, after, "decode_seconds")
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


# audit: purpose=metrics.aggregate; effects=pure; role=internal
def speculative_metrics(
    before: dict[str, Any],
    after: dict[str, Any],
    mtp_tokens: int = 0,
) -> dict[str, float]:
    drafts = metric_delta(before, after, "drafts")
    draft_tokens = metric_delta(before, after, "draft_tokens")
    accepted = metric_delta(before, after, "accepted_tokens")
    before_positions = before.get("accepted_per_position") or {}
    after_positions = after.get("accepted_per_position") or {}

    # audit: purpose=metrics.aggregate; effects=pure; role=internal
    def position_rate(position: int) -> float:
        position_accepted = float(
            after_positions.get(position, after_positions.get(str(position), 0)) or 0
        ) - float(
            before_positions.get(position, before_positions.get(str(position), 0)) or 0
        )
        return position_accepted / drafts if drafts > 0 else 0.0

    observed_positions = set()
    for value in {*before_positions, *after_positions}:
        try:
            observed_positions.add(int(value))
        except (TypeError, ValueError):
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


# audit: purpose=request.prepare; effects=pure; role=internal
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


# audit: purpose=config.validate; effects=pure; role=internal
def require_throughput_backend(backend: str | None) -> None:
    plugin = BACKENDS.get(backend)
    if getattr(plugin, "profile_requests", None) is None and (
        not getattr(plugin, "MODEL_REQUIRED", True)
        or not getattr(plugin, "OPENAI_API", True)
    ):
        raise SystemExit(
            f"backend {backend!r} does not support token throughput profiling"
        )


# audit: purpose=benchmark.run; effects=network,unknown; role=internal
def run_request_mode(
    base_url: str,
    model: str,
    backend: str,
    case_name: str,
    mode: str,
    runs: int,
    pp_tokens: int,
    tg_tokens: int,
    temperature: float | None,
    mtp_tokens: int = 0,
    concurrent: int = 1,
    metrics_model: str | None = None,
    tokenizer: str | None = None,
) -> dict[str, Any]:
    require_throughput_backend(backend)
    profile_requests = getattr(BACKENDS.get(backend), "profile_requests", None)
    if profile_requests is not None:
        result = profile_requests(
            base_url=base_url,
            model=model,
            tokenizer=tokenizer or metrics_model or model,
            mode=mode,
            runs=runs,
            pp_tokens=pp_tokens,
            tg_tokens=tg_tokens,
            temperature=temperature,
            concurrent=concurrent,
            headers=public_headers(ENV),
        )
        if not isinstance(result, dict):
            raise TypeError(f"backend {backend!r} returned invalid profiler results")
        return result
    metrics_model = metrics_model or model
    before = backend_metrics(backend, get_text(base_url, "/metrics"), metrics_model)
    runs_ok = 0
    wall_seconds = 0.0
    prompt_tokens = 0
    generation_tokens = 0
    errors: list[str] = []
    max_tokens = 1 if mode == "pp" else tg_tokens

    # audit: purpose=http.request; effects=network; role=callback
    def run_once(run: int) -> tuple[dict[str, Any], float]:
        prompt = make_prompt(mode, case_name, run, pp_tokens)
        return send_completion(base_url, model, prompt, max_tokens, temperature, env=ENV)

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
    after = backend_metrics(backend, get_text(base_url, "/metrics"), metrics_model)
    return {
        "runs_ok": runs_ok,
        "wall_seconds": wall_seconds,
        "prompt_tokens": prompt_tokens,
        "generation_tokens": generation_tokens,
        "errors": errors,
        "phases": phase_metrics(before, after),
        "speculative": speculative_metrics(before, after, mtp_tokens),
    }


# audit: purpose=data.transform; effects=pure; role=internal
def case_slug(
    load_args: dict[str, str] | None = None,
) -> str:
    raw = "defaults"
    for option, value in (load_args or {}).items():
        raw += f"__{option}-{value}"
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", raw)


# audit: purpose=config.resolve; effects=pure; role=internal
def build_load_cases(load_matrix: dict[str, list[str]]) -> list[dict[str, str]]:
    if not load_matrix:
        return [{}]
    options = list(load_matrix)
    values = [load_matrix[option] for option in options]
    return [
        dict(zip(options, combination, strict=True))
        for combination in itertools.product(*values)
    ]


# audit: purpose=config.resolve; effects=pure; role=internal
def measurements_for_case(
    args: argparse.Namespace, load_args: dict[str, str]
) -> set[str]:
    selected = set(getattr(args, "measure", []))
    if getattr(args, "pp_tokens", []):
        selected.add("pp")
    if getattr(args, "tg_tokens", []):
        selected.add("tg")
    for option, scoped in getattr(args, "measure_by", {}).items():
        if load_args.get(option) != args.load_matrix[option][0]:
            selected.intersection_update(scoped)
    return selected


# audit: purpose=benchmark.evaluate; effects=pure; role=internal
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


# audit: purpose=errors.handle; effects=pure; role=internal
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


# audit: purpose=errors.handle; effects=pure; role=internal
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


# audit: purpose=ui.format; effects=pure; role=internal
def trim_lines(text: str, limit: int = 40) -> str:
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    if len(lines) <= limit:
        return "\n".join(lines)
    omitted = len(lines) - limit
    return "\n".join([*lines[:limit], f"... {omitted} more line(s) omitted"])


# audit: purpose=errors.handle,ui.format; effects=pure; role=internal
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


# audit: purpose=errors.handle,ui.format; effects=state,terminal; role=internal
def log_load_failure(text: str) -> None:
    report = load_failure_report(text)
    first, *rest = report.splitlines()
    log(first)
    if rest:
        clear_progress_line()
        print("\n".join(rest), file=sys.stderr, flush=True)
        redraw_progress_line()


# audit: purpose=process.launch; effects=process,state,terminal; role=internal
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


# audit: purpose=lifecycle.manage; effects=process,state,terminal; role=internal
def load_model(
    model: str,
    load_args: dict[str, str] | None = None,
    timeout: float = 1200,
    stream_output: bool = False,
) -> subprocess.CompletedProcess[str]:
    command = manager_command("load", model, "--interval", "1")
    for option, value in (load_args or {}).items():
        command.extend([f"--{canonical_load_option(option)}", str(value)])
    return run_streamed_command(command, timeout, stream_output=stream_output)


# audit: purpose=lifecycle.manage; effects=process,state,terminal; role=internal
def unload_model(
    timeout: float = 1200,
    stream_output: bool = False,
) -> subprocess.CompletedProcess[str]:
    return run_streamed_command(
        manager_command("unload"),
        timeout,
        stream_output=stream_output,
    )


# audit: purpose=lifecycle.manage; effects=process,state,terminal; role=internal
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


# audit: purpose=model.resolve; effects=pure; role=internal
def running_model(current: dict[str, Any]) -> str | None:
    model = current.get("loaded_model") or current.get("active_model")
    if not model and current.get("backend_status") == "ready":
        model = current.get("selected_model")
    return str(model) if model else None


# audit: purpose=model.resolve; effects=filesystem,unknown; role=internal
def current_backend(current: dict[str, Any], model: str) -> str:
    launch = current.get("backend_launch_status")
    record = current.get("record")
    backend = (launch.get("backend") if isinstance(launch, dict) else None) or (
        record.get("backend") if isinstance(record, dict) else None
    )
    if not backend:
        backend = configured_model_record(model).get("backend")
    if backend not in BACKENDS:
        raise RuntimeError(f"cannot determine profiler backend for {model}")
    return str(backend)


# audit: purpose=data.transform; effects=pure; role=internal
def memory_values(current: dict[str, Any]) -> dict[str, float]:
    launch = current.get("backend_launch_status")
    launch = launch if isinstance(launch, dict) else {}
    memory = launch.get("memory_profile")
    memory = memory if isinstance(memory, dict) else {}
    # audit: purpose=data.transform; effects=pure; role=internal
    def number(value: Any) -> float:
        return float(value) if isinstance(value, (int, float)) else 0.0

    return {
        "weights_gib": number(memory.get("weights_gib")),
        "kv_gib": number(
            memory.get("allocated_kv_cache_gib") or memory.get("available_kv_cache_gib")
        ),
        "cuda_graph_gib": number(memory.get("cuda_graph_gib")),
    }


# audit: purpose=memory.measure; effects=process; role=internal
def live_gpu_memory_gib(current: dict[str, Any]) -> tuple[float | None, float | None]:
    launch = current.get("backend_launch_status") or {}
    snapshot = selected_gpu_snapshot(gpu_memory_snapshot(), launch.get("device_env") or {})
    return snapshot.get("used_gib"), snapshot.get("total_gib")


# audit: purpose=errors.handle; effects=pure; role=internal
def failed_result(
    case_name: str, model: str, reason: str = "", exception: str = "",
    *, metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    result = {field: 0 for field in RESULT_FIELDS}
    result.update(dict.fromkeys(
        ("attention_backend", "moe_backend", "mtp_moe_backend", "kv_cache_dtype", "kv_cache_layout"), ""
    ))
    return {
        **result, "case": case_name, "model": model, "status": "load_failed",
        "failure_reason": reason, "exception": exception, **(metadata or {}),
    }


# audit: purpose=errors.handle; effects=pure; role=internal
def skipped_result(case_name: str, model: str, reason: str = "", *, metadata=None) -> dict[str, Any]:
    return {**failed_result(case_name, model, reason, metadata=metadata), "status": "skipped"}


# audit: purpose=config.resolve; effects=unknown; role=adapter
def case_metadata(
    record: dict[str, Any],
    load_args: dict[str, str],
    current_record: dict[str, Any] | None = None,
) -> dict[str, Any]:
    hook = getattr(BACKENDS.get(record.get("backend")), "profile_metadata", None)
    metadata = hook(record, load_args, current_record) if hook else {}
    return {
        **metadata,
        **{result_key_for_load_option(key): value for key, value in load_args.items()},
        "backend": record.get("backend", ""),
    }


# audit: purpose=benchmark.run; effects=filesystem,network,process,state,terminal,unknown; role=internal
def run_case(
    args: argparse.Namespace,
    base_url: str,
    load_args: dict[str, str],
    checkpoint=None,
    existing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    name = case_slug(load_args)
    log(f"profiling {name}: {load_args or 'model defaults'}")
    configured = configured_model_record(args.model)
    measurements = measurements_for_case(args, load_args)
    if {"pp", "tg"} & measurements:
        require_throughput_backend(configured.get("backend"))
    metadata = case_metadata(configured, load_args)
    try:
        loaded = load_model(
            args.model,
            load_args,
            args.load_timeout,
        )
    except subprocess.TimeoutExpired as exc:
        output = (exc.stdout or "") + f"\nload timed out after {args.load_timeout:.0f}s"
        log_load_failure(output)
        return failed_result(
            name,
            args.model,
            reason=failure_reason(output),
            exception=exception_excerpt(output),
            metadata=metadata,
        )

    if loaded.returncode != 0:
        exception = exception_excerpt(loaded.stdout)
        log_load_failure(loaded.stdout)
        return failed_result(
            name,
            args.model,
            reason=failure_reason(loaded.stdout),
            exception=exception,
            metadata=metadata,
        )

    configured_pp_tokens = (
        args.pp_tokens if isinstance(args.pp_tokens, list) else [args.pp_tokens]
    )
    configured_tg_tokens = (
        args.tg_tokens if isinstance(args.tg_tokens, list) else [args.tg_tokens]
    )
    pp_tokens = configured_pp_tokens if "pp" in measurements else []
    tg_tokens = configured_tg_tokens if "tg" in measurements else []
    configured_concurrency = getattr(args, "concurrent", 1)
    concurrencies = (
        configured_concurrency
        if isinstance(configured_concurrency, list)
        else [configured_concurrency]
    )
    current = get_json(base_url, "/control/models/current")
    backend = current_backend(current, args.model)
    if pp_tokens or tg_tokens:
        require_throughput_backend(backend)
    current_record = current.get("record")
    metrics_model = (
        str(current_record.get("name"))
        if isinstance(current_record, dict) and current_record.get("name")
        else args.model
    )
    tokenizer = args.model
    if isinstance(current_record, dict):
        record_args = current_record.get("args") or {}
        tokenizer = str(
            record_args.get("tokenizer")
            or current_record.get("load_target")
            or current_record.get("source_model")
            or args.model
        )
    memory = memory_values(current)
    memory["gpu_used_gib"] = ""
    metadata = case_metadata(
        {**configured, "backend": backend}, load_args, current_record
    )
    mtp_tokens = int(metadata.get("mtp_tokens") or 0)
    result = {
        **failed_result(name, args.model, metadata=metadata),
        **memory,
        "status": "running",
        "kv_tokens": 0,
    }
    if existing:
        result.update(existing)
        result["status"] = "running"
        result["failure_reason"] = ""
        result["exception"] = ""
        result["gpu_used_gib"] = ""
    for measure, (field, _) in MEASURE_FIELDS.items():
        if measure not in measurements:
            result[field] = ""
    if not result.get("drafts"):
        result["avg_accepted"] = ""
    if "kv-tokens" in measurements:
        try:
            metrics = backend_metrics(
                backend, get_text(base_url, "/metrics"), metrics_model
            )
            result["kv_tokens"] = int(metrics.get("kv_cache_tokens") or 0)
        except Exception:
            pass
    if checkpoint:
        checkpoint(result)

    default_pp_tokens = configured_pp_tokens[0] if configured_pp_tokens else 512
    default_tg_tokens = configured_tg_tokens[0] if configured_tg_tokens else 128
    if getattr(BACKENDS.get(backend), "profile_requests", None) is None and (
        pp_tokens or tg_tokens
    ):
        try:
            warmup_prompt = make_prompt("tg", name, 0, default_pp_tokens)
            send_completion(
                base_url,
                args.model,
                warmup_prompt,
                min(64, tg_tokens[0] if tg_tokens else 1),
                args.temperature,
                env=ENV,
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
                runs = args.runs
                try:
                    measured = run_request_mode(
                        base_url,
                        args.model,
                        backend,
                        name,
                        mode,
                        runs,
                        tokens if mode == "pp" else default_pp_tokens,
                        tokens if mode == "tg" else default_tg_tokens,
                        args.temperature,
                        mtp_tokens,
                        concurrent,
                        metrics_model,
                        tokenizer,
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
                    result[f"{field}_std"] = phases.get(f"{mode}_tps_std", 0)
                    result[f"{field}_total"] = result[field]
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
                        )
                        if "acceptance" in measurements:
                            result.update(
                                drafts=spec["drafts"],
                                draft_tokens=spec["draft_tokens"],
                                accepted_tokens=spec["accepted"],
                                accept_rate=spec["accept_rate"],
                                avg_accepted=spec["avg_accepted"],
                                avg_accepted_std=spec.get("avg_accepted_std", 0),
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
    if "gpu-gib" in measurements and not measured_any:
        try:
            probe = run_request_mode(
                base_url,
                args.model,
                backend,
                name,
                "tg",
                1,
                default_pp_tokens,
                default_tg_tokens,
                args.temperature,
                mtp_tokens,
                max(concurrencies),
                metrics_model,
                tokenizer,
            )
            failures.extend(probe["errors"])
            measured_any = bool(probe["runs_ok"])
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{type(exc).__name__}: {exc}")
    result["failure_reason"] = failures[-1] if failures else ""
    if "gpu-gib" in measurements:
        try:
            result["gpu_used_gib"], result["gpu_total_gib"] = live_gpu_memory_gib(current)
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            result["gpu_used_gib"] = ""
    if failures:
        result["status"] = "partial" if partial or measured_any else "request_failed"
    else:
        result["status"] = "ok"
    return result


# audit: purpose=data.transform; effects=pure; role=internal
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


# audit: purpose=data.transform; effects=pure; role=internal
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
            } or re.fullmatch(r"(?:pp|tg)\d+_c\d+_tps(?:_total|_std)?", field)
            if field in RESULT_FIELDS or re.fullmatch(r"pos\d+_rate", field):
                continue
            if measurement and not include_measurements:
                continue
            if field not in fields:
                fields.append(field)
    return fields


# audit: purpose=state.write; effects=filesystem; role=internal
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


# audit: purpose=state.read; effects=filesystem; role=internal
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


# audit: purpose=benchmark.evaluate; effects=pure; role=internal
def result_is_resumable(result: dict[str, Any], retry_failed: bool = False) -> bool:
    status = str(result.get("status") or "").strip()
    if status == "ok":
        return True
    if status == "skipped":
        return False
    if status == "running":
        return False
    return bool(status) and not retry_failed


# audit: purpose=state.read; effects=filesystem; role=internal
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


# audit: purpose=errors.handle; effects=pure; role=internal
def normalized_exception(result: dict[str, Any]) -> str:
    exception = str(result.get("exception") or "").strip()
    return exception or str(result.get("failure_reason") or result["status"]).strip()


# audit: purpose=metrics.aggregate; effects=pure; role=internal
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


# audit: purpose=state.write; effects=filesystem; role=internal
def write_exceptions(path: Path, results: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=["case_count", "cases", "exception"],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(grouped_exceptions(results))


# audit: purpose=ui.format; effects=pure; role=internal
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


# audit: purpose=ui.format; effects=pure; role=internal
def format_measurement(result: dict[str, Any], field: str, kind: str) -> str:
    value = result.get(field)
    if kind == "acceptance" and (value in (None, "") or not float(value)):
        drafts = float(result.get("drafts") or 0)
        if drafts:
            value = float(result.get("accepted_tokens") or 0) / drafts
        else:
            return "-"
    if value in (None, "") or (
        not float(value) and result.get("status") not in {"ok", "partial", "running"}
    ):
        return "-"
    if kind == "acceptance":
        deviation = result.get(f"{field}_std")
        return (
            f"{float(value):.2f}±{float(deviation):.2f}"
            if deviation not in (None, "")
            else f"{float(value):.2f}"
        )
    if kind == "kv-tokens":
        return str(int(float(value))) if float(value) else "-"
    if kind == "gpu-gib":
        total = float(result.get("gpu_total_gib") or 0)
        return f"{float(value):.2f}/{total:.2f}" if total else f"{float(value):.2f}"
    if kind == "throughput":
        match = re.fullmatch(r"(?:pp|tg)\d+_c(\d+)_tps", field)
        concurrent = int(match.group(1)) if match else 1
        total = float(value)
        deviation = result.get(f"{field}_std")
        displayed = (
            f"{total:.1f}±{float(deviation):.1f}"
            if deviation not in (None, "")
            else f"{total:.1f}"
        )
        if concurrent > 1:
            return f"{displayed} ({total / concurrent:.1f}×{concurrent})"
        return displayed
    return f"{float(value):.2f}" if float(value) else "-"


# audit: purpose=ui.format; effects=pure; role=internal
def row_column(option: str, backend: str | None = None) -> tuple[str, str]:
    columns = getattr(BACKENDS.get(backend), "PROFILE_COLUMNS", {})
    return columns.get(option, (result_key_for_load_option(option), option))


# audit: purpose=ui.format; effects=pure; role=internal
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
    backend_names = {result.get("backend") for result in results}
    backend = next(iter(backend_names)) if len(backend_names) == 1 else None
    default_columns = getattr(
        BACKENDS.get(backend), "PROFILE_DEFAULT_COLUMNS", (("case", "case"),)
    )
    configured_columns = (
        [row_column(option, backend) for option in row_options]
        if row_options is not None
        else [*default_columns, *[(field, field) for field in extra_fields]]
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


# audit: purpose=data.transform; effects=pure; role=internal
def model_slug(model: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", model).strip("._-")
    return slug or "model"


# audit: purpose=path.resolve; effects=pure; role=internal
def default_output_dir(model: str) -> Path:
    name = f"{time.strftime('%Y%m%d-%H%M%S')}-{model_slug(model)}"
    return PROFILE_ROOT / name


# audit: purpose=path.resolve; effects=pure; role=internal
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


# audit: purpose=cli.parse; effects=pure; role=callback
def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


# audit: purpose=cli.parse; effects=pure; role=internal
def canonical_load_option(raw_option: str) -> str:
    return raw_option.strip().lstrip("-")


# audit: purpose=data.transform; effects=pure; role=internal
def result_key_for_load_option(option: str) -> str:
    canonical = canonical_load_option(option)
    return canonical.replace("-", "_")


# audit: purpose=cli.parse; effects=terminal; role=internal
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


# audit: purpose=cli.parse; effects=terminal; role=internal
def parse_measure_by(
    parser: argparse.ArgumentParser,
    entries: list[str],
    load_matrix: dict[str, list[str]],
) -> dict[str, list[str]]:
    scopes: dict[str, list[str]] = {}
    for entry in entries:
        raw_option, separator, raw_measures = entry.partition("=")
        option = canonical_load_option(raw_option)
        if not separator or not raw_measures:
            parser.error("--measure-by expects OPTION=MEASURE[,MEASURE...]")
        if option not in load_matrix:
            parser.error(f"--measure-by option is not a matrix dimension: {option}")
        measures = raw_measures.split(",")
        unknown = [value for value in measures if value not in MEASUREMENT_SELECTORS]
        if unknown:
            parser.error("unknown --measure-by measurement: " + ", ".join(unknown))
        scopes.setdefault(option, []).extend(
            measure for measure in measures if measure not in scopes.get(option, [])
        )
    return scopes


# audit: purpose=cli.parse; effects=filesystem,terminal,unknown; role=internal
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
    if args.concurrent is not None:
        backend = configured_model_record(args.model).get("backend")
        capacity_option = getattr(
            BACKENDS.get(backend), "PROFILE_CONCURRENCY_ARG", None
        )
        if capacity_option:
            args.load_matrix.setdefault(capacity_option, [str(max(args.concurrent))])
    args.concurrent = args.concurrent or [1]
    args.measure_by = parse_measure_by(parser, args.measure_by, args.load_matrix)
    return args


# audit: purpose=cli.parse; effects=pure; role=internal
def split_leading_models(argv: list[str]) -> tuple[list[str], list[str]]:
    models: list[str] = []
    for token in argv:
        if token.startswith("-"):
            break
        models.append(token)
    return models, argv[len(models) :]


# audit: purpose=cli.parse; effects=pure; role=shared-helper
def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Profile a model across inference-manager load argument combinations",
        epilog=(
            "Any unknown inference-manager load option becomes a matrix dimension. "
            "Pass each native option followed by its candidate values. "
            "Matrix dimensions run in command-line order."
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
        "--runs",
        type=positive_int,
        default=3,
        help="independent native benchmark trials per PP/TG measurement",
    )
    parser.add_argument(
        "--concurrent",
        type=positive_int,
        nargs="+",
        default=None,
        help=(
            "parallel-request measurements; sets the backend launch capacity to "
            "the largest value unless explicitly overridden"
        ),
    )
    parser.add_argument(
        "--measure",
        nargs="+",
        choices=tuple(MEASURE_FIELDS),
        default=None,
        help="non-throughput columns",
    )
    parser.add_argument(
        "--measure-by",
        action="append",
        default=[],
        metavar="OPTION=MEASURE[,MEASURE...]",
        help="vary only these measurements beyond a matrix dimension's first value",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "tsv"),
        default="markdown",
        help="human-readable table format",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="sampling temperature override; otherwise use model request defaults",
    )
    parser.add_argument(
        "--stop-on-failure",
        nargs="+",
        default=[],
        metavar="OPTION",
        help="skip higher values only for explicitly named matrix dimensions",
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


# audit: purpose=errors.handle; effects=filesystem,unknown; role=internal
def skipped_load_result(
    name: str,
    model: str,
    load_args: dict[str, str],
    reason: str,
) -> dict[str, Any]:
    return skipped_result(
        name,
        model,
        reason=reason,
        metadata=case_metadata(configured_model_record(model), load_args),
    )


# audit: purpose=benchmark.run; effects=filesystem,network,process,state,terminal,unknown; role=internal
def _main(argv: list[str] | None = None, prog: str | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    leading_models, rest = split_leading_models(raw_argv)
    if len(leading_models) > 1:
        exit_code = 0
        for model in leading_models:
            exit_code |= _main([model, *rest], prog=prog)
        return exit_code

    parser = build_parser(prog)
    args = parse_profiler_args(parser, raw_argv)
    stop_options = [canonical_load_option(option) for option in args.stop_on_failure]
    unknown_stop_options = [
        option for option in stop_options if option not in args.load_matrix
    ]
    if unknown_stop_options:
        parser.error(
            "--stop-on-failure options must be matrix dimensions: "
            + ", ".join(unknown_stop_options)
        )
    selected_cases = build_load_cases(args.load_matrix)
    output_root = (args.output or default_output_dir(args.model)).resolve()
    save_artifacts = not args.no_save
    if args.no_save and args.output:
        parser.error("--no-save cannot be combined with --output")
    if args.no_save and args.resume:
        parser.error("--no-save cannot be combined with --resume")
    if save_artifacts:
        output_root.mkdir(parents=True, exist_ok=True)
    artifacts = result_paths(output_root, args.model, args.format)
    base_url = read_control_url(ENV)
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
    configured = configured_model_record(args.model)
    skip_reason = getattr(
        BACKENDS.get(configured.get("backend")), "profile_skip_reason", None
    )
    for result in results:
        result.setdefault("backend", configured.get("backend", ""))
    failed_load_cases: list[dict[str, str]] = []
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

    table_options = dict(
        pp_tokens=args.pp_tokens, tg_tokens=args.tg_tokens,
        measures=args.measure, concurrencies=args.concurrent,
        table_format=args.format, row_options=list(args.load_matrix),
    )

    # audit: purpose=state.write; effects=filesystem; role=internal
    def save_results(rows):
        if save_artifacts:
            write_results(artifacts["results"], rows)
            artifacts["table"].write_text(render_results_table(rows, **table_options), encoding="utf-8")
            write_exceptions(artifacts["exceptions"], rows)

    # audit: purpose=state.write; effects=filesystem; role=callback
    def checkpoint(partial_result):
        save_results([*results, dict(partial_result)])

    try:
        wait_for_service(base_url, args.startup_timeout)
        original_active = running_model(get_json(base_url, "/control/models/current"))
        original_state_captured = True
        log(f"running {total_cases} backend combinations")
        for case_index, load_args in enumerate(selected_cases, start=1):
            name = case_slug(load_args)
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
                        failed_load_cases.append(load_args)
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
            reason = skip_reason(load_args, failed_load_cases) if skip_reason else None
            if reason:
                result = skipped_load_result(
                    name,
                    args.model,
                    load_args,
                    reason,
                )
                skipped_count += 1
            else:
                try:
                    result = run_case(
                        args,
                        base_url,
                        load_args,
                        checkpoint=checkpoint,
                        existing=partial_by_case.get(name),
                    )
                except Exception as exc:  # noqa: BLE001
                    reason = f"{type(exc).__name__}: {exc}"
                    result = failed_result(
                        name,
                        args.model,
                        reason=reason,
                        metadata=case_metadata(configured, load_args),
                    )
                if result["status"] == "load_failed":
                    failed_load_cases.append(load_args)
                results.append(result)
                save_results(results)
                log(f"status: {result['status']}")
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
        print(render_results_table(results, **table_options), end="")
        failures = sum(result["status"] != "ok" for result in results)
        if failures and save_artifacts:
            print(f"\n{failures} failed case(s); details: {artifacts['exceptions']}")
        if save_artifacts:
            print(f"table: {artifacts['table']}")
    if save_artifacts:
        print(f"\nresults: {output_root}")
    return exit_code


# audit: purpose=cli.dispatch,benchmark.run; effects=filesystem,network,process,state,terminal,unknown; role=entrypoint
def main(argv: list[str] | None = None, prog: str | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    options = argv[: argv.index("--")] if "--" in argv else argv
    if "-h" in options or "--help" in options:
        return _main(argv, prog)
    with profiler_lock():
        return _main(argv, prog)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"profiler failed: {exc}") from exc
