from __future__ import annotations

import argparse
from collections import deque
import json
import math
import os
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import requests
import yaml

from llm_control import __version__
from llm_control.cli import benchmark as benchmark_cli
from llm_control.cli.context import (
    CONFIG_DIR,
    ENV,
    LOG_DIR,
    ROOT,
    RUNTIME_VENV,
    STATUS_FILE,
    expected_runtime_versions,
    huggingface_token,
    public_headers,
    read_control_url,
    runtime_versions,
)
from llm_control.config import (
    config_environment,
    install_config_dir,
    read_env,
    resolve_path,
)
from llm_control.schemas import (
    merge_backend_defaults,
    normalize_backend_defaults,
    normalize_model_payload,
)


def request(method: str, path: str, payload: dict | None = None) -> dict:
    response = requests.request(
        method,
        read_control_url() + path,
        json=payload,
        headers=public_headers(),
        timeout=300,
    )
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        detail = response.text.strip() or str(exc)
        raise SystemExit(f"request failed: {detail}") from exc
    return response.json()


def print_table(rows: list[list[str]]) -> None:
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    for row in rows:
        print("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)))


def cmd_ls(_: argparse.Namespace) -> int:
    payload = request("GET", "/control/models")
    rows = [["", "SELECTED", "LOADED", "NAME", "BACKEND", "MAX LEN", "CACHE"]]
    default_model = payload.get("default_model")
    selected_model = payload.get("selected_model")
    loaded_model = payload.get("loaded_model")
    for record in payload.get("models", []):
        cache = record.get("cache") or {}
        cache_gib = cache.get("bytes", 0) / (1024**3)
        if not cache.get("exists"):
            cache_text = "missing"
        elif cache.get("complete"):
            cache_text = f"ok {cache_gib:.1f}G"
        elif not cache.get("incomplete_files"):
            cache_text = f"invalid manifest {cache_gib:.1f}G"
        else:
            cache_text = f"partial {cache_gib:.1f}G/{cache.get('incomplete_files', 0)}"
        args = record.get("args") or {}
        max_len = args.get("max-model-len") or args.get("ctx-size") or ""
        rows.append(
            [
                "*" if default_model == record["name"] else "",
                "yes" if selected_model == record["name"] else "",
                "yes" if loaded_model == record["name"] else "",
                record["name"],
                record["backend"],
                str(max_len),
                cache_text,
            ]
        )
    print_table(rows)
    return 0


def cmd_current(_: argparse.Namespace) -> int:
    print(json.dumps(request("GET", "/control/models/current"), indent=2))
    return 0


GPU_KV_USAGE_METRIC = "vllm:kv_cache_usage_perc"
CPU_KV_OCCUPANCY_METRIC = "vllm:kv_offload_cpu_cache_occupancy_perc"
CPU_KV_BUSY_METRIC = "vllm:kv_offload_cpu_cache_usage_perc"
CPU_KV_READ_METRIC = "vllm:kv_offload_cpu_cache_read_usage_perc"
CPU_KV_WRITE_METRIC = "vllm:kv_offload_cpu_cache_write_usage_perc"


def read_backend_metrics() -> str:
    try:
        response = requests.get(read_control_url() + "/metrics", timeout=5)
        response.raise_for_status()
        return response.text
    except requests.RequestException:
        return ""


def prometheus_value(text: str, name: str, *, total: bool = False) -> float | None:
    values = []
    for raw_line in text.splitlines():
        fields = raw_line.strip().rsplit(None, 1)
        if len(fields) != 2 or fields[0].split("{", 1)[0] != name:
            continue
        try:
            value = float(fields[1])
        except ValueError:
            continue
        if math.isfinite(value):
            values.append(value)
    if not values:
        return None
    return sum(values) if total else max(values)


def _float(value: object) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def format_info(payload: dict, metrics: str) -> list[str]:
    from llm_control.cli.profile import metric_label_values

    launch = payload.get("backend_launch_status") or {}
    record = payload.get("record") or {}
    memory = launch.get("memory_profile") or {}
    args = (
        launch.get("args")
        if isinstance(launch.get("args"), dict)
        else record.get("args") or {}
    )
    model = payload.get("active_model") or payload.get("selected_model") or "none"
    backend = str(payload.get("backend_status") or "unknown")
    state = launch.get("state")
    if state and state != backend:
        backend += f" ({state})"
    lines = [f"Model: {model}", f"Backend: {backend}"]

    gpu_total = _float(
        memory.get("allocated_kv_cache_gib") or memory.get("available_kv_cache_gib")
    )
    gpu_tokens = max(
        (
            int(value)
            for value in metric_label_values(
                metrics, "vllm:cache_config_info", "kv_cache_size_tokens"
            )
            if value.isdigit()
        ),
        default=None,
    )
    gpu_usage = prometheus_value(metrics, GPU_KV_USAGE_METRIC)
    if gpu_total is not None and gpu_usage is not None:
        gpu_line = (
            f"GPU KV cache: {gpu_total * gpu_usage:.2f}/{gpu_total:.2f} GiB "
            f"occupied ({gpu_usage * 100:.1f}%)"
        )
    elif gpu_total is not None:
        gpu_line = (
            f"GPU KV cache: {gpu_total:.2f} GiB total (live occupancy unavailable)"
        )
    elif gpu_usage is not None:
        gpu_line = f"GPU KV cache: {gpu_usage * 100:.1f}% occupied (total unavailable)"
    else:
        gpu_line = "GPU KV cache: unavailable"
    if gpu_tokens is not None:
        gpu_line += f"; capacity {gpu_tokens:,} tokens"
    lines.append(gpu_line)

    cpu_total = _float(args.get("kv-offloading-size"))
    if not cpu_total or cpu_total <= 0:
        lines.append("CPU KV offload: disabled")
        return lines
    cpu_tokens = (
        round(gpu_tokens * cpu_total / gpu_total)
        if gpu_tokens is not None and gpu_total is not None and gpu_total > 0
        else None
    )
    cpu_usage = prometheus_value(metrics, CPU_KV_OCCUPANCY_METRIC)
    if cpu_usage is None:
        cpu_line = f"CPU KV offload: {cpu_total:.2f} GiB configured (live occupancy unavailable)"
    else:
        cpu_line = (
            f"CPU KV offload: {cpu_total * cpu_usage:.2f}/{cpu_total:.2f} GiB "
            f"occupied ({cpu_usage * 100:.1f}%)"
        )
    if cpu_tokens is not None:
        cpu_line += f"; capacity ~{cpu_tokens:,} tokens"
    lines.append(cpu_line)

    busy = prometheus_value(metrics, CPU_KV_BUSY_METRIC)
    read = prometheus_value(metrics, CPU_KV_READ_METRIC)
    write = prometheus_value(metrics, CPU_KV_WRITE_METRIC)
    if busy is not None:
        detail = f"{cpu_total * busy:.2f} GiB pinned ({busy * 100:.1f}%"
        if read is not None and write is not None:
            detail += f"; read {read * 100:.1f}%, write {write * 100:.1f}%"
        lines.append(f"CPU transfer pressure: {detail})")

    loaded = prometheus_value(metrics, "vllm:kv_offload_load_bytes_total", total=True)
    stored = prometheus_value(metrics, "vllm:kv_offload_store_bytes_total", total=True)
    if loaded is not None or stored is not None:
        lines.append(
            f"KV transferred: {human_bytes(stored or 0)} GPU→CPU, "
            f"{human_bytes(loaded or 0)} CPU→GPU"
        )
    return lines


def cmd_info(_: argparse.Namespace) -> int:
    payload = request("GET", "/control/models/current")
    print("\n".join(format_info(payload, read_backend_metrics())))
    return 0


MONITOR_RE = re.compile(
    r"INFO \S+ (?P<time>\d\d:\d\d:\d\d).*"
    r"Avg prompt throughput: [\d.]+ tokens/s, "
    r"Avg generation throughput: (?P<generation>[\d.]+) tokens/s, "
    r"Running: (?P<active>\d+) reqs, Waiting: (?P<queued>\d+) reqs, "
    r"(?:Deferred: \d+ reqs, )?"
    r"GPU KV cache usage: (?P<kv>[\d.]+)%, "
    r"Prefix cache hit rate: [\d.]+%"
)

KERNEL_RELEVANT_RE = re.compile(
    r"NVRM:|\bXid\b|\bAER:|\bpcieport\b|fallen off|GPU fault", re.IGNORECASE
)
KERNEL_FAILURE_RE = re.compile(
    r"\bXid\b|fallen off|GPU fault|heartbeat timed out|GPU_IS_LOST", re.IGNORECASE
)
SERVICE_FAILURE_RE = re.compile(
    r"EngineCore encountered a fatal error|EngineDeadError|backend exited with code|"
    r"Ninja build failed|GPU has fallen off",
    re.IGNORECASE,
)
KERNEL_NUMBER_RE = re.compile(r"(?<![A-Za-z_])(?:0x[0-9a-fA-F]+|-?\d+)(?![A-Za-z_])")


def monitor_prefill_sample(metrics: str) -> float:
    from llm_control.cli.profile import metric_value

    return metric_value(
        metrics,
        "vllm:prompt_tokens_by_source_total",
        source="local_compute",
    )


def monitor_prefill_delta(previous: float | None, current: float) -> float | None:
    if previous is None:
        return None
    return current - previous if current >= previous else current


def format_monitor_line(
    line: str,
    cpu_kv_usage: float | None = None,
    prefill_tokens: float | None = None,
) -> str | None:
    match = MONITOR_RE.search(line)
    if not match:
        return None
    values = match.groupdict()
    cpu_kv = f"{cpu_kv_usage * 100:8.1f}" if cpu_kv_usage is not None else f"{'-':>8}"
    prefill = f"{int(prefill_tokens):>10}" if prefill_tokens is not None else f"{'-':>10}"
    return (
        f"{values['time']:<8} │ {prefill} │ "
        f"{float(values['generation']):16.1f} │ {values['active']:>6} │ "
        f"{values['queued']:>6} │ {float(values['kv']):8.1f} │ "
        f"{cpu_kv}"
    )


def cmd_monitor(_: argparse.Namespace) -> int:
    print(
        f"{'TIME':<8} │ {'PREFILL':>10} │ "
        f"{'GENERATION tok/s':>16} │ "
        f"{'ACTIVE':>6} │ {'QUEUED':>6} │ {'GPU KV %':>8} │ {'CPU KV %':>8}",
        flush=True,
    )
    process = subprocess.Popen(
        [
            "journalctl",
            "--user",
            "-u",
            "llm-control.service",
            "-f",
            "-n",
            "0",
            "-o",
            "cat",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    previous_prefill = None
    try:
        assert process.stdout is not None
        for line in process.stdout:
            if not MONITOR_RE.search(line):
                continue
            metrics = read_backend_metrics()
            cpu_kv_usage = prometheus_value(metrics, CPU_KV_OCCUPANCY_METRIC)
            current_prefill = monitor_prefill_sample(metrics)
            prefill = monitor_prefill_delta(previous_prefill, current_prefill)
            previous_prefill = current_prefill
            if formatted := format_monitor_line(line, cpu_kv_usage, prefill):
                print(formatted, flush=True)
    except KeyboardInterrupt:
        return 0
    finally:
        process.terminate()
        process.wait()
    return process.returncode


def _event_time(value: str | None = None) -> float:
    if value:
        parsed = datetime.fromisoformat(value)
        return (parsed if parsed.tzinfo else parsed.astimezone()).timestamp()
    try:
        status = json.loads(STATUS_FILE.read_text(encoding="utf-8"))
        return float(status["updated_at"])
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return time.time()


def _kernel_events(output: str) -> list[tuple[float, str]]:
    events = []
    for line in output.splitlines():
        try:
            record = json.loads(line)
            message = str(record["MESSAGE"])
            timestamp = int(record["__REALTIME_TIMESTAMP"]) / 1_000_000
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            continue
        if KERNEL_RELEVANT_RE.search(message):
            events.append((timestamp, message))
    failures = [
        timestamp for timestamp, message in events if KERNEL_FAILURE_RE.search(message)
    ]
    if failures:
        start, end = min(failures) - 2, max(failures) + 2
        events = [event for event in events if start <= event[0] <= end]
    return events


def _journal_event(line: str) -> tuple[float, str] | None:
    try:
        record = json.loads(line)
        return int(record["__REALTIME_TIMESTAMP"]) / 1_000_000, str(record["MESSAGE"])
    except (ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None


def _compact_numbers(values: list[str]) -> str:
    unique = list(dict.fromkeys(values))
    if len(unique) == 1:
        return unique[0]
    if all(re.fullmatch(r"-?\d+", value) for value in unique):
        numbers = sorted({int(value) for value in unique})
        if numbers == list(range(numbers[0], numbers[-1] + 1)):
            return f"{{{numbers[0]}..{numbers[-1]}}}"
    if len(unique) <= 8:
        return "{" + ",".join(unique) + "}"
    return "{" + ",".join(unique[:3]) + f",...,{unique[-1]}; {len(unique)} values}}"


def compact_kernel_events(events: list[tuple[float, str]]) -> list[str]:
    groups: dict[str, dict[str, object]] = {}
    marker = "\0"
    for timestamp, message in events:
        numbers = KERNEL_NUMBER_RE.findall(message)
        template = KERNEL_NUMBER_RE.sub(marker, message)
        group = groups.setdefault(
            template,
            {"start": timestamp, "end": timestamp, "count": 0, "numbers": []},
        )
        group["end"] = timestamp
        group["count"] = int(group["count"]) + 1
        columns = group["numbers"]
        assert isinstance(columns, list)
        while len(columns) < len(numbers):
            columns.append([])
        for column, value in zip(columns, numbers):
            column.append(value)

    lines = []
    for template, group in groups.items():
        columns = group["numbers"]
        assert isinstance(columns, list)
        replacements = iter(_compact_numbers(column) for column in columns)
        message = template
        for replacement in replacements:
            message = message.replace(marker, replacement, 1)
        start = (
            datetime.fromtimestamp(float(group["start"]))
            .astimezone()
            .isoformat(timespec="microseconds")
        )
        end = (
            datetime.fromtimestamp(float(group["end"]))
            .astimezone()
            .isoformat(timespec="microseconds")
        )
        span = start if start == end else f"{start} .. {end}"
        lines.append(f"{span}  x{group['count']}  {message}")
    return lines


def _run_privileged_journal(arguments: list[str]) -> str:
    command = ["/usr/bin/journalctl", *arguments]
    attempts = 1
    if os.geteuid() != 0:
        command = ["su", "--shell", "/bin/sh", "--command", shlex.join(command), "root"]
        attempts = 3
    for attempt in range(attempts):
        completed = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            text=True,
            check=False,
        )
        if completed.returncode == 0:
            return completed.stdout
        if attempt + 1 < attempts:
            print(
                f"authentication failed; retrying ({attempt + 2}/{attempts})",
                flush=True,
            )
    raise SystemExit(
        "kernel log collection failed; administrator authentication was not completed"
    )


def cmd_crash_logs(args: argparse.Namespace) -> int:
    center = _event_time(args.at)
    since = (
        datetime.fromtimestamp(center - args.before)
        .astimezone()
        .isoformat(timespec="seconds")
    )
    until = (
        datetime.fromtimestamp(center + args.after)
        .astimezone()
        .isoformat(timespec="seconds")
    )
    raw = _run_privileged_journal(
        [
            "-k",
            "-b",
            str(args.boot),
            "--since",
            since,
            "--until",
            until,
            "-o",
            "json",
            "--no-pager",
        ]
    )
    events = _kernel_events(raw)
    if not events:
        raise SystemExit(
            "no relevant NVIDIA/PCIe kernel events found in the selected window"
        )
    output = args.output or LOG_DIR / "crash-logs" / f"kernel-{int(center)}.log"
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = compact_kernel_events(events)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(output)
    return 0


def _read_crash_journal(
    stream: object,
    events: deque[tuple[float, str]],
    failure: threading.Event,
    crash_time: list[float],
    keep_seconds: float,
) -> None:
    for line in stream:
        event = _journal_event(line)
        if not event:
            continue
        events.append(event)
        cutoff = event[0] - keep_seconds
        while events and events[0][0] < cutoff:
            events.popleft()
        if not failure.is_set() and SERVICE_FAILURE_RE.search(event[1]):
            crash_time.append(event[0])
            failure.set()


def _privileged_kernel_window(start: float, end: float) -> list[tuple[float, str]]:
    since = (
        datetime.fromtimestamp(start).astimezone().isoformat(timespec="microseconds")
    )
    until = datetime.fromtimestamp(end).astimezone().isoformat(timespec="microseconds")
    raw = _run_privileged_journal(
        [
            "-k",
            "--since",
            since,
            "--until",
            until,
            "-o",
            "json",
            "--no-pager",
        ]
    )
    return [
        event
        for line in raw.splitlines()
        if (event := _journal_event(line)) and KERNEL_RELEVANT_RE.search(event[1])
    ]


def cmd_crash_watch(args: argparse.Namespace) -> int:
    if args.before < 0 or args.after < 0:
        raise SystemExit("--before and --after must be non-negative")
    process = subprocess.Popen(
        [
            "journalctl",
            "--user",
            "-u",
            "llm-control.service",
            "-f",
            "-n",
            "0",
            "-o",
            "json",
        ],
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    assert process.stdout is not None
    events: deque[tuple[float, str]] = deque(maxlen=50_000)
    failure = threading.Event()
    crash_time: list[float] = []
    reader = threading.Thread(
        target=_read_crash_journal,
        args=(
            process.stdout,
            events,
            failure,
            crash_time,
            args.before + args.after + 5,
        ),
        daemon=True,
    )
    reader.start()
    print(
        f"watching llm-control; retaining {args.before:g}s before and "
        f"{args.after:g}s after a crash (Ctrl-C to stop)",
        flush=True,
    )
    try:
        while not failure.wait(0.25):
            if process.poll() is not None:
                raise SystemExit("llm-control journal follower stopped unexpectedly")
        center = crash_time[0]
        remaining = center + args.after - time.time()
        if remaining > 0:
            time.sleep(remaining)
    except KeyboardInterrupt:
        return 0
    finally:
        process.terminate()
        process.wait()
        reader.join(timeout=1)

    start, end = center - args.before, center + args.after
    service_events = [event for event in events if start <= event[0] <= end]
    output = args.output or LOG_DIR / "crash-logs" / f"crash-{int(center)}.log"
    output.parent.mkdir(parents=True, exist_ok=True)
    sections = [
        f"crash_time={datetime.fromtimestamp(center).astimezone().isoformat(timespec='microseconds')}",
        f"window_seconds=-{args.before:g},+{args.after:g}",
        "",
        "[llm-control.service]",
        *compact_kernel_events(service_events),
        "",
        "[kernel]",
        "pending administrator authentication",
    ]
    output.write_text("\n".join(sections) + "\n", encoding="utf-8")

    print(
        "crash detected; authenticate an administrator to add kernel logs", flush=True
    )
    try:
        kernel_events = _privileged_kernel_window(start, end)
    except SystemExit as error:
        sections[-1] = str(error)
        output.write_text("\n".join(sections) + "\n", encoding="utf-8")
        print(f"partial crash log saved: {output}", flush=True)
        raise
    sections[-1:] = compact_kernel_events(kernel_events) or [
        "no relevant NVIDIA/PCIe events"
    ]
    output.write_text("\n".join(sections) + "\n", encoding="utf-8")
    print(output)
    return 0


def cmd_completion(args: argparse.Namespace) -> int:
    print(
        (ROOT / "completions" / f"llm-control.{args.shell}").read_text(
            encoding="utf-8"
        ),
        end="",
    )
    return 0


def prompt_yes_no(prompt: str, *, default: bool = True) -> bool:
    suffix = " [Y/n] " if default else " [y/N] "
    while True:
        answer = input(prompt + suffix).strip().lower()
        if not answer:
            return default
        if answer in {"y", "yes"}:
            return True
        if answer in {"n", "no"}:
            return False
        print("enter y or n", file=sys.stderr)


def write_env_key(path: Path, key: str, value: str) -> None:
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    replacement = f"{key}={value}"
    for index, line in enumerate(lines):
        if line.removeprefix("export ").partition("=")[0].strip() == key:
            lines[index] = replacement
            break
    else:
        lines.extend(([""] if lines else []) + [replacement])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.chmod(0o600)


INSTALL_REQUIRED_SETTINGS = (
    "LLM_CONTROL_HOST",
    "LLM_CONTROL_PORT",
    "LLM_CONTROL_BACKEND_PORT",
    "LLM_CONTROL_HF_CACHE_DIR",
    "LLM_CONTROL_STATUS_FILE",
    "LLM_CONTROL_CC",
    "LLM_CONTROL_CXX",
    "LLM_CONTROL_LLAMA_CPP_REPOSITORY",
    "LLM_CONTROL_LLAMA_CPP_REF",
    "LLM_CONTROL_LLAMA_CPP_COMMIT",
    "LLM_CONTROL_LLAMA_CPP_CUDA_HOME",
)


def validate_install_env(config_dir: Path) -> dict[str, str]:
    env_file = config_dir / ".env"
    if not env_file.exists():
        example = config_dir / ".env.example"
        if not example.exists():
            example = ROOT / ".llm-control" / ".env.example"
        shutil.copy2(example, env_file)
    env_file.chmod(0o600)
    while True:
        selected = config_environment(config_dir)
        missing = [name for name in INSTALL_REQUIRED_SETTINGS if not selected.get(name)]
        invalid_ports = [
            name
            for name in ("LLM_CONTROL_PORT", "LLM_CONTROL_BACKEND_PORT")
            if selected.get(name) and not selected[name].isdigit()
        ]
        commit = selected.get("LLM_CONTROL_LLAMA_CPP_COMMIT", "")
        if commit and not re.fullmatch(r"[0-9a-fA-F]{40}", commit):
            missing.append("LLM_CONTROL_LLAMA_CPP_COMMIT (must be 40 hex characters)")
        for name in ("LLM_CONTROL_CC", "LLM_CONTROL_CXX"):
            value = selected.get(name)
            if value and not os.access(resolve_path(config_dir, value), os.X_OK):
                missing.append(f"{name} (must be executable)")
        if not missing and not invalid_ports:
            return selected
        print(
            "invalid runtime settings: " + ", ".join([*missing, *invalid_ports]),
            file=sys.stderr,
        )
        if not prompt_yes_no("Open .env in your editor?", default=True):
            raise SystemExit("install aborted: runtime settings incomplete")
        run_editor(env_file)


def local_bin_configured(
    bashrc: Path | None = None,
    environ: dict[str, str] | None = None,
) -> bool:
    local_bin = str(Path.home() / ".local" / "bin")
    path = (
        (os.environ if environ is None else environ).get("PATH", "").split(os.pathsep)
    )
    if local_bin in [str(Path(item).expanduser()) for item in path if item]:
        return True
    bashrc = bashrc or Path.home() / ".bashrc"
    if not bashrc.is_file():
        return False
    return any(
        not line.lstrip().startswith("#") and "PATH" in line and ".local/bin" in line
        for line in bashrc.read_text(encoding="utf-8").splitlines()
    )


def select_install_actions() -> set[str]:
    try:
        import questionary
    except ModuleNotFoundError as exc:
        raise SystemExit("installer UI missing; rerun ./llm-control install") from exc

    # ponytail: Questionary 2.1.1 has no public checkbox-symbol option.
    questionary.prompts.common.INDICATOR_UNSELECTED = "[ ]"
    questionary.prompts.common.INDICATOR_SELECTED = "[x]"

    versions = runtime_versions() or {}
    vllm_marker = (RUNTIME_VENV / ".vllm-install").is_file()
    serving = [
        f"vLLM {versions['vllm']}"
        if versions.get("vllm") not in {None, "missing"}
        else "",
        f"Torch {versions['torch']}"
        if versions.get("torch") not in {None, "missing"}
        else "",
        (
            f"FlashInfer {versions['flashinfer-python']}"
            if versions.get("flashinfer-python") not in {None, "missing"}
            else ""
        ),
    ]
    serving = [item for item in serving if item]
    if serving:
        vllm_status = ("installed: " if vllm_marker else "detected: ") + ", ".join(
            serving
        )
    else:
        vllm_status = "incomplete" if vllm_marker else "not installed"

    llama_prefix = ROOT / "run" / "backends" / "llama.cpp"
    llama_marker = read_env(llama_prefix / ".install")
    llama_installed = (llama_prefix / "bin" / "llama-server").is_file() and bool(
        llama_marker
    )
    if llama_installed:
        commit = llama_marker.get("commit", "")
        llama_status = (
            f"installed: {llama_marker.get('ref', commit[:12])} ({commit[:7]})"
        )
    else:
        llama_status = "incomplete" if llama_marker else "not installed"

    command = Path.home() / ".local" / "bin" / "llm-control"
    link_installed = (
        command.is_symlink() and command.resolve() == (ROOT / "llm-control").resolve()
    )
    link_conflict = command.exists() and not command.is_symlink()
    bashrc = Path.home() / ".bashrc"
    bashrc_text = bashrc.read_text(encoding="utf-8") if bashrc.is_file() else ""
    completion_installed = "llm-control completion bash" in bashrc_text
    service_installed = (
        Path.home() / ".config" / "systemd" / "user" / "llm-control.service"
    ).is_file()

    choices = [
        questionary.Choice(f"vLLM backend — {vllm_status}", "vllm"),
        questionary.Choice(
            f"llama.cpp backend — {llama_status}",
            "llama.cpp",
        ),
        questionary.Choice(
            "~/.local/bin/llm-control — "
            + (
                "conflict"
                if link_conflict
                else "installed"
                if link_installed
                else "not installed"
            ),
            "link",
        ),
    ]
    if not local_bin_configured():
        choices.append(
            questionary.Choice(
                "Add ~/.local/bin to PATH — not configured",
                "path",
            )
        )
    choices.extend(
        [
            questionary.Choice(
                f"Bash completion — {'installed' if completion_installed else 'not installed'}",
                "completion",
            ),
            questionary.Choice(
                f"systemd user service — {'installed' if service_installed else 'not installed'}",
                "service",
            ),
        ]
    )
    selected = questionary.checkbox(
        "Select install actions",
        choices=choices,
        instruction="(Up/Down move, Space toggle, Enter accept)",
        validate=lambda values: bool({"vllm", "llama.cpp"} & set(values))
        or "Select at least one backend.",
    ).ask()
    if selected is None:
        raise SystemExit("install aborted")
    return set(selected)


def install_command_link() -> Path:
    target = Path.home() / ".local" / "bin" / "llm-control"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not target.is_symlink():
        raise SystemExit(f"refusing to replace non-symlink: {target}")
    target.unlink(missing_ok=True)
    target.symlink_to(ROOT / "llm-control")
    return target


BASHRC_START = "# llm-control installer: start"
BASHRC_END = "# llm-control installer: end"


def configure_bashrc(
    path: Path | None = None,
    *,
    add_path: bool = True,
    completion: bool = True,
) -> None:
    path = path or Path.home() / ".bashrc"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    pattern = re.compile(
        rf"\n?{re.escape(BASHRC_START)}.*?{re.escape(BASHRC_END)}\n?", re.DOTALL
    )
    if match := pattern.search(text):
        add_path = add_path or ".local/bin" in match.group()
        completion = completion or "llm-control completion bash" in match.group()
    block = [BASHRC_START]
    if add_path:
        block.append(
            'case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) '
            'export PATH="$HOME/.local/bin:$PATH" ;; esac'
        )
    if completion:
        block.append("source <(llm-control completion bash)")
    block.append(BASHRC_END)
    text = pattern.sub("\n", text).rstrip() + "\n\n" + "\n".join(block) + "\n"
    path.write_text(text.lstrip("\n"), encoding="utf-8")


def systemd_quote(value: str | Path) -> str:
    return str(value).replace("\\", "\\\\").replace('"', '\\"')


def render_systemd_service(config_dir: Path, env: dict[str, str]) -> str:
    python = ROOT / ".venv" / "bin" / "python"
    status = resolve_path(config_dir, env["LLM_CONTROL_STATUS_FILE"])
    cache = resolve_path(config_dir, env["LLM_CONTROL_HF_CACHE_DIR"])
    cuda = resolve_path(
        config_dir,
        env.get(
            "LLM_CONTROL_CUDA_HOME",
            ROOT
            / ".venv"
            / "lib"
            / "python3.12"
            / "site-packages"
            / "nvidia"
            / "cu13",
        ),
    )
    cc = (
        resolve_path(config_dir, env["LLM_CONTROL_CC"])
        if env.get("LLM_CONTROL_CC")
        else shutil.which("gcc") or "/usr/bin/gcc"
    )
    cxx = (
        resolve_path(config_dir, env["LLM_CONTROL_CXX"])
        if env.get("LLM_CONTROL_CXX")
        else shutil.which("g++") or "/usr/bin/g++"
    )
    values = {
        "root": ROOT,
        "python": python,
        "config_dir": config_dir,
        "status_file": status,
        "hf_cache_dir": cache,
        "cuda_home": cuda,
        "cc": cc,
        "cxx": cxx,
    }
    template = (ROOT / "systemd" / "llm-control.service").read_text(encoding="utf-8")
    return template.format(
        **{key: systemd_quote(value) for key, value in values.items()}
    )


def install_user_service(config_dir: Path, env: dict[str, str]) -> Path:
    target = Path.home() / ".config" / "systemd" / "user" / "llm-control.service"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        target.unlink()
    target.write_text(render_systemd_service(config_dir, env), encoding="utf-8")
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
    subprocess.run(["systemctl", "--user", "enable", "llm-control.service"], check=True)
    subprocess.run(
        ["systemctl", "--user", "restart", "llm-control.service"], check=True
    )
    return target


def cmd_install(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="llm-control install",
        description="Interactively install pinned backends and local integrations.",
    )
    parser.add_argument(
        "--rebuild", action="store_true", help="rebuild selected backends"
    )
    args = parser.parse_args(argv)
    if not sys.stdin.isatty():
        parser.error("interactive terminal required")

    config_dir = install_config_dir()
    env = validate_install_env(config_dir)
    while True:
        try:
            validate_models_file(config_dir / "models.yaml")
            break
        except (OSError, ValueError, yaml.YAMLError) as exc:
            print(f"invalid models.yaml: {exc}", file=sys.stderr)
            if not prompt_yes_no("Open models.yaml in your editor?"):
                raise SystemExit("install aborted: invalid model config") from exc
            run_editor(config_dir / "models.yaml")
    actions = select_install_actions()
    child_env = {**os.environ, "LLM_CONTROL_CONFIG_DIR": str(config_dir)}
    for backend in (item for item in ("vllm", "llama.cpp") if item in actions):
        command = [
            str(ROOT / ("install-vllm" if backend == "vllm" else "install-llama-cpp"))
        ]
        if args.rebuild:
            command.append("--rebuild")
        completed = subprocess.run(command, env=child_env, check=False)
        if completed.returncode:
            return completed.returncode

    env_file = config_dir / ".env"
    if not read_env(env_file).get("LLM_CONTROL_BACKEND_API_KEY"):
        write_env_key(
            env_file, "LLM_CONTROL_BACKEND_API_KEY", secrets.token_urlsafe(32)
        )
    env = config_environment(config_dir)
    if env.get("LLM_CONTROL_HOST") not in {
        "127.0.0.1",
        "localhost",
        "::1",
    } and not env.get("LLM_CONTROL_PUBLIC_API_KEY"):
        print(
            "warning: public bind is not loopback and no public API key is set",
            file=sys.stderr,
        )

    if "link" in actions:
        print(f"installed {install_command_link()}")
    if {"path", "completion"} & actions:
        configure_bashrc(add_path="path" in actions, completion="completion" in actions)
        print("updated ~/.bashrc")
    if "service" in actions:
        print(f"installed {install_user_service(config_dir, env)}")
    return 0


def _subparser_choices(
    parser: argparse.ArgumentParser,
) -> dict[str, argparse.ArgumentParser]:
    action = next(
        (
            item
            for item in parser._actions
            if isinstance(item, argparse._SubParsersAction)
        ),
        None,
    )
    return action.choices if action else {}


def completion_candidates(words: list[str]) -> list[str]:
    parser = build_parser()
    commands = _subparser_choices(parser)
    current = words[-1] if words else ""
    if not words or words[0] not in commands:
        candidates = {
            *commands,
            *(option for action in parser._actions for option in action.option_strings),
        }
        return sorted(name for name in candidates if name.startswith(current))

    command = words[0]
    selected = commands[command]
    remaining = words[1:]
    if command == "profile":
        from llm_control.cli import profile

        selected = profile.build_parser(prog="llm-control profile")
    elif command == "eval":
        tools = _subparser_choices(selected)
        tool = remaining[0] if remaining else ""
        if tool not in tools:
            return sorted(name for name in tools if name.startswith(tool))
        selected, remaining = tools[tool], remaining[1:]

    current = remaining[-1] if remaining else ""
    actions = selected._actions
    options = sorted({option for action in actions for option in action.option_strings})
    if current.startswith("-"):
        return [option for option in options if option.startswith(current)]

    if len(remaining) > 1 and remaining[-2].startswith("-"):
        previous = remaining[-2].split("=", 1)[0]
        action = next(
            (item for item in actions if previous in item.option_strings), None
        )
        if action and action.nargs != 0:
            return [
                str(value)
                for value in (action.choices or ())
                if str(value).startswith(current)
            ]

    positionals = [
        action
        for action in actions
        if not action.option_strings and action.dest != "help"
    ]
    used = sum(1 for token in remaining[:-1] if token and not token.startswith("-"))
    if positionals:
        action = positionals[min(used, len(positionals) - 1)]
        if action.choices:
            return [
                str(value) for value in action.choices if str(value).startswith(current)
            ]
        if action.dest in {"model", "models", "name", "names"}:
            data = (
                yaml.safe_load((CONFIG_DIR / "models.yaml").read_text(encoding="utf-8"))
                or {}
            )
            return sorted(
                name for name in (data.get("models") or {}) if name.startswith(current)
            )
    return []


def print_completions(words: list[str]) -> int:
    print("\n".join(completion_candidates(words)))
    return 0


def cmd_unload(args: argparse.Namespace) -> int:
    payload = request("POST", "/control/models/unload")
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0
    launch = payload.get("backend_launch_status") or {}
    previous = launch.get("load_target") or "(none)"
    print(f"unloaded backend; previous target: {previous}")
    return 0


def validate_models_file(path: Path) -> None:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError("top level must be a YAML mapping")
    unknown = set(data) - {"default_model", "backend_defaults", "models"}
    if unknown:
        raise ValueError(f"unknown top-level keys: {', '.join(sorted(unknown))}")
    defaults = normalize_backend_defaults(data.get("backend_defaults"))
    models = data.get("models") or {}
    if not isinstance(models, dict):
        raise ValueError("models must be a YAML mapping")
    targets: dict[str, str] = {}
    for name, record in models.items():
        if not isinstance(name, str) or not isinstance(record, dict):
            raise ValueError("each model must have a string name and mapping value")
        backend = record.get("backend")
        normalized = normalize_model_payload(
            merge_backend_defaults(defaults.get(backend, {}), {**record, "name": name})
        )
        target = normalized["load_target"]
        if target in targets:
            raise ValueError(
                f"models '{targets[target]}' and '{name}' share load_target '{target}'"
            )
        targets[target] = name
    default = data.get("default_model")
    if default is not None and default not in models:
        raise ValueError(f"default_model '{default}' is not in models")


def run_editor(path: Path) -> None:
    editor = ENV.get("VISUAL") or ENV.get("EDITOR")
    if not editor:
        raise SystemExit("set $VISUAL or $EDITOR before running llm-control edit")
    completed = subprocess.run([*shlex.split(editor), str(path)], check=False)
    if completed.returncode:
        raise RuntimeError(f"editor exited with status {completed.returncode}")


def cmd_edit(_: argparse.Namespace) -> int:
    path = CONFIG_DIR / "models.yaml"
    original = path.read_bytes()
    backup = path.with_suffix(path.suffix + ".bak")
    shutil.copy2(path, backup)
    while True:
        try:
            run_editor(path)
            validate_models_file(path)
        except (OSError, RuntimeError, ValueError, yaml.YAMLError) as exc:
            print(f"invalid models.yaml: {exc}", file=sys.stderr)
            if not sys.stdin.isatty():
                path.write_bytes(original)
                raise SystemExit(
                    "noninteractive edit failed; original restored"
                ) from exc
            choice = ""
            while choice not in {"r", "redo", "v", "revert", "a", "abort"}:
                choice = (
                    input("[r]edo invalid edit, re[v]ert then reopen, or [a]bort: ")
                    .strip()
                    .lower()
                )
            if choice in {"a", "abort"}:
                path.write_bytes(original)
                print("aborted; original restored")
                return 1
            if choice in {"v", "revert"}:
                path.write_bytes(original)
            continue
        print(f"validated {path} (backup: {backup})")
        return 0


def cmd_load(args: argparse.Namespace) -> int:
    payload = {"name": args.name}
    if getattr(args, "load_args", None):
        payload["extra_args"] = parse_forwarded_args(args.load_args)
    if args.sanitize_kernel and not args.sanitize_cuda:
        raise SystemExit("--sanitize-kernel requires --sanitize-cuda")
    watcher = None
    diagnostics = args.debug_cuda or args.sanitize_cuda
    if args.debug_cuda:
        payload["debug_cuda"] = True
    if args.sanitize_cuda:
        payload["sanitize_cuda"] = True
        if args.sanitize_kernel:
            payload["sanitize_kernels"] = args.sanitize_kernel
    try:
        job = request("POST", "/control/models/load-async", payload)
        result = (
            wait_load_job(job, args.interval)
            if args.no_stream or diagnostics
            else print_load_progress(job, args.interval, args.json)
        )
        if diagnostics and result == 0:
            watcher_command = [sys.executable, str(ROOT / "llm-control"), "crash-watch"]
            watcher = subprocess.Popen(watcher_command)
            time.sleep(0.25)
            print(
                "diagnostic load active; waiting for a crash (Ctrl-C to stop)",
                flush=True,
            )
            watcher_result = watcher.wait()
            return result or watcher_result
        return result
    except KeyboardInterrupt:
        return 130
    finally:
        if watcher and watcher.poll() is None:
            watcher.terminate()
            watcher.wait()


def parse_forwarded_args(tokens: list[str]) -> dict[str, object]:
    parsed: dict[str, object] = {}
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if not token.startswith("--"):
            raise SystemExit(f"backend argument must start with --: {token}")
        flag, separator, inline_value = token.partition("=")
        value: object = inline_value if separator else True
        if (
            not separator
            and index + 1 < len(tokens)
            and not tokens[index + 1].startswith("--")
        ):
            index += 1
            value = tokens[index]
        key = flag.removeprefix("--")
        previous = parsed.get(key)
        parsed[key] = (
            [*previous, value]
            if isinstance(previous, list)
            else [previous, value]
            if previous is not None
            else value
        )
        index += 1
    return parsed


def human_bytes(value: float) -> str:
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    size = float(value)
    for unit in units:
        if abs(size) < 1024 or unit == units[-1]:
            return f"{size:.1f}{unit}"
        size /= 1024
    return f"{size:.1f}TiB"


def human_time(seconds: float) -> str:
    if seconds == float("inf"):
        return "?:??"
    if seconds <= 0:
        return "0:00"
    seconds = int(seconds)
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:d}:{seconds:02d}"


def concise_message(message: str) -> str:
    if (
        "Failed to establish a new connection" in message
        or "Connection refused" in message
    ):
        return "backend process is starting"
    if message.startswith("backend not ready:"):
        return "backend process is starting"
    if message.startswith("HTTPConnectionPool("):
        return "backend process is starting"
    if message == "weights loaded":
        return "profiling memory"
    if message == "memory profiling complete":
        return "allocating KV cache"
    if message == "CUDA graphs captured":
        return "starting API server"
    return message or "working"


def format_multiline_error(message: str) -> str:
    lines = [line.strip() for line in message.splitlines() if line.strip()]
    if not lines:
        return "load failed"
    return "\n".join([f"load failed: {lines[0]}", *[f"  {line}" for line in lines[1:]]])


def latest_runtime_oom(since: float | None = None) -> str:
    command = [
        "journalctl",
        "--user",
        "-u",
        "llm-control.service",
        "-n",
        "80",
        "--no-pager",
    ]
    if isinstance(since, (int, float)):
        command.extend(
            ["--since", time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(since))]
        )
    try:
        output = subprocess.check_output(
            command,
            text=True,
            timeout=2,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    oom_lines = [
        line
        for line in output.splitlines()
        if "oom-kill" in line or "OOM killer" in line
    ]
    if not oom_lines:
        return ""
    lines = [
        line
        for line in output.splitlines()
        if "oom-kill" in line or "OOM killer" in line or "memory peak" in line
    ]
    return "\n".join(lines[-2:])


def wait_load_job(job: dict, interval: float) -> int:
    while True:
        current = request("GET", f"/control/jobs/{job['id']}")
        if current.get("status") in {"complete", "failed"}:
            print(json.dumps(current, indent=2))
            return 0 if current.get("status") == "complete" else 1
        time.sleep(interval)


def runtime_service_failure() -> str:
    try:
        output = subprocess.check_output(
            [
                "systemctl",
                "--user",
                "show",
                "llm-control",
                "-p",
                "ActiveState",
                "-p",
                "Result",
                "-p",
                "MemoryPeak",
                "-p",
                "MemorySwapPeak",
            ],
            text=True,
            timeout=2,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    props = dict(line.split("=", 1) for line in output.splitlines() if "=" in line)
    if props.get("ActiveState") != "failed":
        return ""
    result = props.get("Result") or "failed"
    lines = [f"llm-control.service failed with result '{result}'"]
    for key, label in (("MemoryPeak", "memory peak"), ("MemorySwapPeak", "swap peak")):
        try:
            value = int(props.get(key) or "0")
        except ValueError:
            value = 0
        if value:
            lines.append(f"{label}: {human_bytes(value)}")
    oom = latest_runtime_oom()
    if oom:
        lines.append("systemd:\n" + oom)
    return "\n".join(lines)


def load_failure_message(job: dict, fallback: str) -> str:
    message = str(job.get("message") or fallback)
    launch = (
        job.get("backend_launch_status")
        if isinstance(job.get("backend_launch_status"), dict)
        else {}
    )
    if "backend emitted an error" not in message and "last backend log" in message:
        return message
    details = []
    if "backend emitted an error" in message:
        last_log = launch.get("root_cause_log") or launch.get("last_log")
        if isinstance(last_log, str) and last_log:
            details.append(f"last backend log: {last_log}")
        error_excerpt = launch.get("error_excerpt") or launch.get(
            "previous_error_excerpt"
        )
        if isinstance(error_excerpt, str) and error_excerpt.strip():
            details.append("backend exception:\n" + error_excerpt.strip())
    started_at = launch.get("started_at")
    if isinstance(started_at, (int, float)):
        oom = latest_runtime_oom(started_at)
        if oom:
            details.append("systemd:\n" + oom)
    if not details:
        return message
    return "\n".join([message, *details])


def format_gpu_snapshot(gpu: dict) -> str:
    used = gpu.get("used_gib")
    total = gpu.get("total_gib")
    free = gpu.get("free_gib")
    if used is None or total is None:
        return "unavailable"
    text = f"{used:.2f}/{total:.2f} GiB used"
    if free is not None:
        text += f", {free:.2f} GiB free"
    return text


def format_kv_cache_profile(memory: dict) -> str:
    parts = []
    allocated = memory.get("allocated_kv_cache_gib")
    needed = memory.get("needed_kv_cache_gib")
    available = memory.get("available_kv_cache_gib") if allocated is None else None
    estimated_max_len = memory.get("estimated_max_model_len")
    if allocated is not None:
        parts.append(f"trying {allocated:.2f} GiB")
    if needed is not None:
        parts.append(f"needed {needed:.2f} GiB")
    if available is not None:
        parts.append(f"available {available:.2f} GiB")
    if estimated_max_len is not None:
        parts.append(f"max len {estimated_max_len}")
    return ", ".join(parts)


def gib_percent(value: float, total: float | None) -> str:
    if not total or total <= 0:
        return f"{value:.2f} GiB"
    return f"{value:.2f} GiB ({100 * value / total:.1f}%)"


def dim_line(text: str, enabled: bool) -> str:
    return f"\033[2m{text}\033[0m" if enabled else text


def memory_breakdown_lines(
    gpu: dict,
    memory: dict,
    baseline_gpu: dict | None = None,
    *,
    dim_attempted: bool = False,
) -> list[str]:
    total = gpu.get("total_gib")
    used = gpu.get("used_gib")
    if not isinstance(total, (int, float)) or not isinstance(used, (int, float)):
        return []

    baseline_used = None
    if isinstance(baseline_gpu, dict) and isinstance(
        baseline_gpu.get("used_gib"), (int, float)
    ):
        baseline_used = float(baseline_gpu["used_gib"])
    weights = memory.get("weights_gib")
    kv_cache = memory.get("allocated_kv_cache_gib") or memory.get(
        "available_kv_cache_gib"
    )
    needed_kv = memory.get("needed_kv_cache_gib")
    cuda_graph = memory.get("cuda_graph_gib")
    cuda_graph_estimated = memory.get("cuda_graph_estimated_gib")
    torch_peak = memory.get("torch_peak_gib")
    non_torch = memory.get("non_torch_gib")
    failed_allocation = memory.get("failed_allocation_gib")
    failed_allocation_kind = memory.get("failed_allocation_kind")
    process_at_oom = memory.get("process_memory_at_oom_gib")
    pytorch_allocated = memory.get("pytorch_allocated_gib")
    pytorch_reserved = memory.get("pytorch_reserved_gib")
    kv_padding_layers = memory.get("kv_cache_padding_layers")
    kv_padding_percent = memory.get("kv_cache_padding_waste_percent")
    present_components = [
        ("model weights", weights),
        ("KV cache", kv_cache),
        ("CUDA graph pool", cuda_graph),
        ("peak activation/workspace", torch_peak),
        ("runtime/non-torch", non_torch),
    ]
    known_vllm = sum(
        float(value)
        for _, value in present_components
        if isinstance(value, (int, float))
    )
    unclassified_pytorch = None
    if isinstance(pytorch_allocated, (int, float)):
        unclassified_pytorch = max(0.0, float(pytorch_allocated) - known_vllm)
    process_non_pytorch = None
    if isinstance(process_at_oom, (int, float)):
        process_known = (
            float(pytorch_allocated)
            if isinstance(pytorch_allocated, (int, float))
            else 0.0
        )
        process_known += (
            float(pytorch_reserved)
            if isinstance(pytorch_reserved, (int, float))
            else 0.0
        )
        process_non_pytorch = max(0.0, float(process_at_oom) - process_known)
    outside_process = None
    if isinstance(process_at_oom, (int, float)):
        outside_process = max(0.0, float(used) - float(process_at_oom))
    fallback_other = max(0.0, float(used) - known_vllm)
    free = max(0.0, float(total) - float(used))

    present_details = []
    if isinstance(unclassified_pytorch, (int, float)):
        present_details.append(
            (
                "unclassified PyTorch",
                float(unclassified_pytorch),
                "draft/spec decode, warmup/profile tensors, partial KV, activations",
            )
        )
    if isinstance(pytorch_reserved, (int, float)):
        present_details.append(
            ("PyTorch reserved", float(pytorch_reserved), "allocator reserve at OOM")
        )
    if isinstance(process_non_pytorch, (int, float)):
        present_details.append(
            ("process non-PyTorch", float(process_non_pytorch), None)
        )
    if isinstance(outside_process, (int, float)):
        present_details.append(("outside process/system", float(outside_process), None))
    if (
        unclassified_pytorch is None
        and process_non_pytorch is None
        and outside_process is None
    ):
        present_details.append(
            (
                "other/system",
                fallback_other,
                "driver, NCCL/pipes, allocator slack, untracked",
            )
        )

    attempted_lines = []
    if not isinstance(cuda_graph, (int, float)) and isinstance(
        cuda_graph_estimated, (int, float)
    ):
        attempted_lines.append(
            f"  CUDA graph pool estimate: {gib_percent(float(cuda_graph_estimated), float(total))}"
        )
    if isinstance(needed_kv, (int, float)):
        attempted_lines.append(
            f"  KV needed for requested context: {gib_percent(float(needed_kv), float(total))}"
        )
    if isinstance(needed_kv, (int, float)) and isinstance(kv_cache, (int, float)):
        shortfall = float(needed_kv) - float(kv_cache)
        if shortfall > 0:
            attempted_lines.append(
                f"  remaining KV shortfall: {gib_percent(shortfall, float(total))}"
            )
    if isinstance(failed_allocation, (int, float)):
        label = (
            f"failed {failed_allocation_kind}"
            if isinstance(failed_allocation_kind, str)
            else "failed allocation request"
        )
        attempted_lines.append(
            f"  {label}: {gib_percent(float(failed_allocation), float(total))}"
        )
    if isinstance(kv_padding_layers, int) and isinstance(
        kv_padding_percent, (int, float)
    ):
        attempted_lines.append(
            f"  KV padding overhead: {kv_padding_layers} layers, up to {kv_padding_percent:.2f}% of KV cache"
        )

    lines = [
        "GPU memory stats:",
        f"  used: {gib_percent(float(used), float(total))}",
        f"  free: {gib_percent(free, float(total))}",
        "Present components:",
    ]
    if baseline_used is not None:
        lines.insert(
            2, f"  baseline after cleanup: {gib_percent(baseline_used, float(total))}"
        )
        lines.insert(
            3,
            f"  added by this load: {gib_percent(max(0.0, float(used) - baseline_used), float(total))}",
        )
    for label, value in present_components:
        if isinstance(value, (int, float)):
            lines.append(f"  {label}: {gib_percent(float(value), float(total))}")
    for label, value, note in present_details:
        line = f"  {label}: {gib_percent(float(value), float(total))}"
        if note:
            line += f" ({note})"
        lines.append(line)
    if attempted_lines:
        lines.append(dim_line("Attempted but not resident:", dim_attempted))
        lines.extend(dim_line(line, dim_attempted) for line in attempted_lines)
    return lines


def print_memory_breakdown(launch: dict) -> None:
    if not isinstance(launch, dict):
        return
    gpu = launch.get("gpu_memory") if isinstance(launch.get("gpu_memory"), dict) else {}
    memory = (
        launch.get("memory_profile")
        if isinstance(launch.get("memory_profile"), dict)
        else {}
    )
    baseline = (
        launch.get("baseline_gpu_memory")
        if isinstance(launch.get("baseline_gpu_memory"), dict)
        else {}
    )
    lines = memory_breakdown_lines(
        gpu, memory, baseline, dim_attempted=sys.stdout.isatty()
    )
    if lines:
        print("\n".join(lines), flush=True)


def print_pre_load_status(job: dict) -> None:
    pre_load = job.get("pre_load") if isinstance(job.get("pre_load"), dict) else {}
    if not pre_load:
        return
    active = pre_load.get("active_model") or "(none)"
    backend_status = pre_load.get("backend_status") or "unknown"
    launch = (
        pre_load.get("backend_launch_status")
        if isinstance(pre_load.get("backend_launch_status"), dict)
        else {}
    )
    stage = launch.get("stage") or "unknown"
    launch_target = launch.get("load_target")
    active_target = pre_load.get("active_load_target")
    if launch_target and active_target and launch_target != active_target:
        target = f"{launch_target} (not active; active target {active_target})"
    else:
        target = launch_target or active_target or "(none)"
    gpu = (
        pre_load.get("gpu_memory")
        if isinstance(pre_load.get("gpu_memory"), dict)
        else {}
    )
    print(
        f"before load: active {active}; backend {backend_status}/{stage}; "
        f"target {target}; gpu {format_gpu_snapshot(gpu)}",
        flush=True,
    )


def print_load_progress(job: dict, interval: float, print_json: bool) -> int:
    spinner = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
    tick = 0
    is_tty = sys.stdout.isatty()
    last_len = 0
    last_printed_line = ""
    last_forced_print = 0.0
    started_at = time.time()
    print(
        f"load job {job['id']} started for {job['model']} -> {job['load_target']}",
        flush=True,
    )
    print_pre_load_status(job)

    while True:
        if job.get("status") not in {"complete", "failed"}:
            job = request("GET", f"/control/jobs/{job['id']}")
        elapsed = human_time(time.time() - started_at)
        message = concise_message(str(job.get("message") or "working"))
        launch = job.get("backend_launch_status") or {}
        gpu = {}
        if isinstance(launch, dict):
            stage = launch.get("stage")
            if job.get("status") != "failed" and isinstance(stage, str) and stage:
                message = concise_message(stage)
            restart_count = int(launch.get("restart_count", 0) or 0)
            gpu = (
                launch.get("gpu_memory")
                if isinstance(launch.get("gpu_memory"), dict)
                else {}
            )
            memory = (
                launch.get("memory_profile")
                if isinstance(launch.get("memory_profile"), dict)
                else {}
            )
        else:
            restart_count = 0
            memory = {}
        glyph = (
            "✓"
            if job["status"] == "complete"
            else "✗"
            if job["status"] == "failed"
            else spinner[tick % len(spinner)]
        )
        restart_text = f" | restarts {restart_count}" if restart_count else ""
        gpu_text = ""
        if gpu:
            gpu_text = f" | gpu {format_gpu_snapshot(gpu)}"
            pre_load = (
                job.get("pre_load") if isinstance(job.get("pre_load"), dict) else {}
            )
            pre_gpu = (
                pre_load.get("gpu_memory")
                if isinstance(pre_load.get("gpu_memory"), dict)
                else {}
            )
            if pre_gpu.get("used_gib") is not None and gpu.get("used_gib") is not None:
                baseline_gpu = (
                    launch.get("baseline_gpu_memory")
                    if isinstance(launch.get("baseline_gpu_memory"), dict)
                    else {}
                )
                if baseline_gpu.get("used_gib") is None:
                    baseline_gpu = pre_gpu
                delta = float(gpu["used_gib"]) - float(baseline_gpu["used_gib"])
                gpu_text += f" ({delta:+.2f} GiB vs start)"
        kv_text = ""
        kv_profile = format_kv_cache_profile(memory)
        if kv_profile:
            kv_text = f" | kv cache {kv_profile}"
        stable_line = (
            f"load {job['model']} | {job['status']}: {message}"
            f"{restart_text}{gpu_text}{kv_text}"
        )
        line = f"{glyph} {stable_line} | elapsed {elapsed}"
        if is_tty:
            padding = " " * max(0, last_len - len(line))
            print(f"\r{line}{padding}", end="", flush=True)
            last_len = len(line)
        else:
            now = time.time()
            if stable_line != last_printed_line or now - last_forced_print >= 60:
                print(line, flush=True)
                last_printed_line = stable_line
                last_forced_print = now

        if job["status"] == "complete":
            if is_tty:
                print()
            names = ", ".join(
                job.get("backend_models") or job.get("served_names") or []
            )
            print(f"ready: {job['model']} ({names})", flush=True)
            print_memory_breakdown(job.get("backend_launch_status") or {})
            if print_json:
                print(json.dumps(job, indent=2))
            return 0
        if job["status"] == "failed":
            if is_tty:
                print()
            print(
                format_multiline_error(load_failure_message(job, message)), flush=True
            )
            print_memory_breakdown(job.get("backend_launch_status") or {})
            if print_json:
                print(json.dumps(job, indent=2))
            return 1
        service_failure = runtime_service_failure()
        if service_failure:
            if is_tty:
                print()
            print(format_multiline_error(service_failure), flush=True)
            print_memory_breakdown(job.get("backend_launch_status") or {})
            return 1
        tick += 1
        time.sleep(interval)


def print_job_progress(job: dict, prefix: str, interval: float) -> int:
    spinner = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
    tick = 0
    is_tty = sys.stdout.isatty()
    last_len = 0
    start_time: float | None = None
    start_bytes: int | None = None
    previous_time: float | None = None
    previous_bytes: int | None = None

    def progress_bar(done: int, total: int, width: int = 28) -> str:
        if total <= 0:
            if is_tty:
                return "\033[90m" + "─" * width + "\033[0m"
            return "[" + "." * width + "]"
        filled = max(0, min(width, int(width * done / total)))
        if is_tty:
            return (
                "\033[38;5;45m"
                + "━" * filled
                + "\033[90m"
                + "─" * (width - filled)
                + "\033[0m"
            )
        return "[" + "=" * filled + "-" * (width - filled) + "]"

    def render_line(
        job: dict, glyph: str, current_rate: float, average_rate: float, eta: float
    ) -> str:
        cache = job.get("cache") or {}
        current_bytes = int(cache.get("bytes", 0) or 0) + int(
            cache.get("incomplete_bytes", 0) or 0
        )
        total_bytes = int(cache.get("total_bytes", 0) or 0)
        display_bytes = (
            min(current_bytes, total_bytes) if total_bytes else current_bytes
        )
        if job.get("status") == "complete" and total_bytes:
            display_bytes = total_bytes
        percent = min(100.0, (100 * display_bytes / total_bytes)) if total_bytes else 0
        token = job.get("hf_token") or "unknown"
        if job.get("message") == "already downloaded":
            return (
                f"✓ {prefix} {job['model']} {progress_bar(display_bytes, total_bytes)} "
                f"{percent:5.1f}% {human_bytes(display_bytes)}/{human_bytes(total_bytes)} "
                f"token {token} already downloaded"
            )
        return (
            f"{glyph} {prefix} {job['model']} {progress_bar(display_bytes, total_bytes)} "
            f"{percent:5.1f}% {human_bytes(display_bytes)}/{human_bytes(total_bytes)} "
            f"token {token} now {human_bytes(current_rate)}/s avg {human_bytes(average_rate)}/s eta {human_time(eta)}"
        )

    while True:
        if job.get("status") not in {"complete", "failed"}:
            job = request("GET", f"/control/jobs/{job['id']}")
        cache = job.get("cache") or {}
        current_bytes = int(cache.get("bytes", 0) or 0) + int(
            cache.get("incomplete_bytes", 0) or 0
        )
        total_bytes = int(cache.get("total_bytes", 0) or 0)
        display_bytes = (
            min(current_bytes, total_bytes) if total_bytes else current_bytes
        )
        if job.get("status") == "complete" and total_bytes:
            display_bytes = total_bytes
        now = time.monotonic()
        if start_bytes is None:
            start_bytes = current_bytes
            start_time = now
        if previous_bytes is None:
            previous_bytes = current_bytes
            previous_time = now
        elapsed = max(now - (start_time or now), 0.001)
        delta_time = max(now - (previous_time or now), 0.001)
        current_rate = max(0, current_bytes - previous_bytes) / delta_time
        average_rate = max(0, current_bytes - start_bytes) / elapsed
        remaining = max(0, total_bytes - display_bytes)
        eta_rate = current_rate or average_rate
        eta = remaining / eta_rate if eta_rate > 0 and total_bytes else float("inf")
        glyph = spinner[tick % len(spinner)]
        line = render_line(job, glyph, current_rate, average_rate, eta)
        if is_tty:
            padding = " " * max(0, last_len - len(line))
            print(f"\r{line}{padding}", end="", flush=True)
            last_len = len(line)
        else:
            print(line, flush=True)
        if job["status"] == "complete":
            if is_tty:
                print()
            print(json.dumps(job, indent=2))
            return 0
        if job["status"] == "failed":
            if is_tty:
                print()
            print(json.dumps(job, indent=2))
            return 1
        previous_time = now
        previous_bytes = current_bytes
        tick += 1
        time.sleep(interval)


def cmd_pull(args: argparse.Namespace) -> int:
    exit_code = 0
    for name in args.names:
        job = request("POST", "/control/models/pull", {"name": name})
        result = print_job_progress(job, "pull", args.interval)
        if result:
            exit_code = result
            if not args.keep_going:
                return result
    return exit_code


def cmd_rm(args: argparse.Namespace) -> int:
    from llm_control.downloader import DownloadError, Downloader
    from llm_control.registry import Registry, RegistryError

    if not sys.stdin.isatty():
        raise SystemExit("llm-control rm requires an interactive terminal")
    current = request("GET", "/control/models/current")
    if args.name in {current.get("selected_model"), current.get("loaded_model")}:
        raise SystemExit(
            f"refusing to remove active model '{args.name}'; unload it first"
        )
    cache_root = resolve_path(
        CONFIG_DIR, ENV.get("LLM_CONTROL_HF_CACHE_DIR", "hf-cache")
    )
    state_path = resolve_path(
        CONFIG_DIR, ENV.get("LLM_CONTROL_STATE_FILE", "state/control-state.json")
    )
    registry = Registry(CONFIG_DIR / "models.yaml", cache_root, state_path)
    try:
        record = registry.get_model(args.name)
    except RegistryError as exc:
        raise SystemExit(str(exc)) from exc

    delete_cache = prompt_yes_no(
        f"Delete managed cache for '{args.name}'?", default=False
    )
    remove_entry = prompt_yes_no(
        f"Remove '{args.name}' from models.yaml?", default=False
    )
    failed = False
    if delete_cache:
        try:
            removed = Downloader(cache_root, huggingface_token()).purge(record)
            print(
                "removed cache: "
                + (", ".join(removed) if removed else "nothing managed")
            )
        except DownloadError as exc:
            print(f"cache purge failed: {exc}", file=sys.stderr)
            failed = True
    if remove_entry:
        try:
            registry.remove_model(args.name)
        except RegistryError as exc:
            print(str(exc), file=sys.stderr)
            failed = True
        else:
            print(f"removed '{args.name}' from models.yaml")
    return int(failed)


def cmd_cleanup(_: argparse.Namespace) -> int:
    from llm_control.registry import Registry, RegistryError

    errors = 0

    def report(level: str, message: str) -> None:
        nonlocal errors
        errors += level == "error"
        print(f"[{level}] {message}")

    try:
        validate_models_file(CONFIG_DIR / "models.yaml")
        report("ok", f"config valid: {CONFIG_DIR}")
    except (OSError, ValueError, yaml.YAMLError) as exc:
        report("error", f"config invalid: {exc}")
        return 1

    env_file = CONFIG_DIR / ".env"
    mode = env_file.stat().st_mode & 0o777 if env_file.exists() else None
    if not ENV.get("LLM_CONTROL_BACKEND_API_KEY"):
        report("error", "LLM_CONTROL_BACKEND_API_KEY is missing")
    elif mode != 0o600:
        report("error", f"{env_file} mode must be 0600")
    else:
        report("ok", "backend credential present in mode-0600 .env")
    if ENV.get("LLM_CONTROL_HOST", "127.0.0.1") not in {
        "127.0.0.1",
        "localhost",
        "::1",
    } and not ENV.get("LLM_CONTROL_PUBLIC_API_KEY"):
        report("warn", "non-loopback bind has no public API key")
    token = huggingface_token()
    if token or (
        token is None and (Path.home() / ".cache" / "huggingface" / "token").is_file()
    ):
        report("ok", "Hugging Face authentication available")
    else:
        report(
            "warn", "Hugging Face authentication not found; public models still work"
        )

    versions = runtime_versions()
    if versions is None:
        report("error", f"runtime missing: {RUNTIME_VENV}")
    else:
        mismatches = [
            f"{name}={versions.get(name)} (want {wanted})"
            for name, wanted in expected_runtime_versions().items()
            if wanted and versions.get(name) != wanted
        ]
        report(
            "error" if mismatches else "ok",
            "runtime pins " + (", ".join(mismatches) if mismatches else "match"),
        )

    if not (RUNTIME_VENV / ".vllm-install").is_file():
        report("warn", "vLLM runtime not installed")
    llama_root = ROOT / "run" / "backends" / "llama.cpp"
    llama_server = llama_root / "bin" / "llama-server"
    llama_marker = llama_root / ".install"
    if not llama_server.exists() and not llama_marker.exists():
        report("warn", "llama.cpp runtime not installed")
    elif not llama_server.is_file() or not os.access(llama_server, os.X_OK):
        report("error", f"llama.cpp server missing or not executable: {llama_server}")
    else:
        from llm_control.dependencies import project_setting

        expected_llama = "\n".join(
            (
                f"ref={ENV.get('LLM_CONTROL_LLAMA_CPP_REF', '')}",
                f"commit={ENV.get('LLM_CONTROL_LLAMA_CPP_COMMIT', '')}",
                f"cuda_architectures={project_setting('cuda-architecture')}",
                f"cuda_version={project_setting('llama-cpp-cuda-version')}",
            )
        )
        try:
            installed_llama = llama_marker.read_text(encoding="utf-8").strip()
        except OSError:
            installed_llama = ""
        report(
            "ok" if installed_llama == expected_llama else "error",
            "llama.cpp pin matches"
            if installed_llama == expected_llama
            else "llama.cpp pin mismatch",
        )

    unit = Path.home() / ".config" / "systemd" / "user" / "llm-control.service"
    report(
        "ok" if unit.is_file() else "warn",
        f"systemd unit: {unit}" + ("" if unit.is_file() else " (not installed)"),
    )
    service = subprocess.run(
        ["systemctl", "--user", "is-active", "--quiet", "llm-control.service"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    report(
        "ok" if service.returncode == 0 else "warn",
        "systemd user service active"
        if service.returncode == 0
        else "systemd user service inactive",
    )

    cache_root = resolve_path(
        CONFIG_DIR, ENV.get("LLM_CONTROL_HF_CACHE_DIR", "hf-cache")
    )
    state_path = resolve_path(
        CONFIG_DIR, ENV.get("LLM_CONTROL_STATE_FILE", "state/control-state.json")
    )
    for label, path in (
        ("managed cache", cache_root),
        ("runtime state", state_path.parent),
    ):
        existing = (
            path
            if path.exists()
            else next((parent for parent in path.parents if parent.exists()), None)
        )
        if (
            existing is None
            or not existing.is_dir()
            or not os.access(existing, os.W_OK)
        ):
            report("error", f"{label} path is not writable: {path}")
        else:
            report("ok", f"{label} path: {path}")
    registry = Registry(CONFIG_DIR / "models.yaml", cache_root, state_path)
    issues = registry.cache_issues()
    if not issues:
        report("ok", "model paths and manifests healthy")
    for issue in issues:
        report(
            "error" if issue.get("stale") else "warn",
            f"{issue['name']}: {issue['kind']} ({issue['action']})",
        )
    if sys.stdin.isatty():
        for issue in issues:
            if not issue.get("stale") or not prompt_yes_no(
                f"Remove stale YAML entry '{issue['name']}'?", default=False
            ):
                continue
            try:
                registry.remove_model(issue["name"])
                print(f"removed '{issue['name']}'")
            except RegistryError as exc:
                report("error", str(exc))
    return int(bool(errors))


def cmd_overhead(args: argparse.Namespace) -> int:
    payload = request("GET", "/control/overhead")
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0
    model = payload.get("active_model") or "(none)"
    overhead_gib = payload.get("overhead_gib")
    overhead_fraction = payload.get("overhead_fraction")
    complete = payload.get("complete")
    print(f"model: {model}")
    if overhead_gib is None or overhead_fraction is None:
        print("overhead: unavailable")
    else:
        print(
            f"overhead: {overhead_gib:.2f} GiB ({100 * overhead_fraction:.1f}% of GPU)"
        )
    components = payload.get("components_gib") or {}
    if components:

        def component_text(key: str) -> str:
            value = components.get(key)
            return "n/a" if value is None else f"{value:.2f} GiB"

        print(
            "components: "
            f"non-torch/runtime {component_text('non_torch_runtime')}, "
            f"peak activation {component_text('peak_activation')}, "
            f"CUDA graph {component_text('cuda_graph')}"
        )
    if payload.get("available_kv_cache_gib") is not None:
        print(f"available KV cache: {payload['available_kv_cache_gib']:.2f} GiB")
    if payload.get("allocated_kv_cache_gib") is not None:
        print(
            f"trying to allocate KV cache: {payload['allocated_kv_cache_gib']:.2f} GiB"
        )
    if payload.get("needed_kv_cache_gib") is not None:
        print(f"needed KV cache: {payload['needed_kv_cache_gib']:.2f} GiB")
    if payload.get("estimated_max_model_len") is not None:
        print(f"estimated max model length: {payload['estimated_max_model_len']}")
    print_memory_breakdown(payload.get("backend_launch_status") or {})
    if not complete:
        print(
            "note: memory profile is partial; overhead is the sum of known components only"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Supervise local vLLM and llama.cpp backends.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Command groups:
  Setup:                    install, completion
  Models:                   ls, current, edit, load, unload, pull, rm
  Monitoring/Diagnostics:  info, monitor, overhead, cleanup, crash-logs, crash-watch
  Profiling/Benchmarking:   profile, benchmark, eval""",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    subparsers.add_parser(
        "ls", help="list configured models and cache state"
    ).set_defaults(func=cmd_ls)
    subparsers.add_parser(
        "current", help="show selected and loaded model details"
    ).set_defaults(func=cmd_current)
    install = subparsers.add_parser(
        "install", help="interactively install backends and integrations"
    )
    install.add_argument(
        "--rebuild", action="store_true", help="rebuild selected backends"
    )
    subparsers.add_parser(
        "info", help="show live GPU and CPU KV-cache usage"
    ).set_defaults(func=cmd_info)
    subparsers.add_parser(
        "monitor", help="stream vLLM throughput and cache usage"
    ).set_defaults(func=cmd_monitor)
    crash_logs = subparsers.add_parser(
        "crash-logs", help="collect and compact privileged NVIDIA kernel logs"
    )
    crash_logs.add_argument(
        "--at", help="Failure time in ISO-8601 format; defaults to backend status time"
    )
    crash_logs.add_argument(
        "--before", type=float, default=180, help="Seconds before the failure time"
    )
    crash_logs.add_argument(
        "--after", type=float, default=30, help="Seconds after the failure time"
    )
    crash_logs.add_argument(
        "--boot", type=int, default=0, help="journal boot number; use -1 after reboot"
    )
    crash_logs.add_argument("--output", type=Path, help="write report to this path")
    crash_logs.set_defaults(func=cmd_crash_logs)
    crash_watch = subparsers.add_parser(
        "crash-watch", help="keep a bounded crash window and add privileged kernel logs"
    )
    crash_watch.add_argument(
        "--before", type=float, default=5, help="Seconds retained before the crash"
    )
    crash_watch.add_argument(
        "--after", type=float, default=3, help="Seconds retained after the crash"
    )
    crash_watch.add_argument("--output", type=Path, help="write report to this path")
    crash_watch.set_defaults(func=cmd_crash_watch)
    completion = subparsers.add_parser(
        "completion", help="print shell completion setup"
    )
    completion.add_argument("shell", choices=("bash",), help="shell syntax to print")
    completion.set_defaults(func=cmd_completion)
    unload = subparsers.add_parser(
        "unload", help="stop current backend and clear selection"
    )
    unload.add_argument("--json", action="store_true", help="print full JSON response")
    unload.set_defaults(func=cmd_unload)

    edit = subparsers.add_parser("edit", help="edit and validate models.yaml")
    edit.set_defaults(func=cmd_edit)

    load = subparsers.add_parser("load", help="select and load a configured model")
    load.add_argument("name", help="configured model name")
    load.add_argument(
        "--no-stream",
        action="store_true",
        help="Poll quietly and print the final load job JSON",
    )
    load.add_argument(
        "--interval",
        type=float,
        default=5.0,
        help="Progress polling interval in seconds",
    )
    load.add_argument(
        "--json",
        action="store_true",
        help="Print the final load job JSON after the concise status",
    )
    cuda_diagnostics = load.add_mutually_exclusive_group()
    cuda_diagnostics.add_argument(
        "--debug-cuda",
        action="store_true",
        help="Enable temporary CUDA diagnostics and capture the next crash",
    )
    cuda_diagnostics.add_argument(
        "--sanitize-cuda",
        action="store_true",
        help="Run under Compute Sanitizer memcheck and capture the next crash",
    )
    load.add_argument(
        "--sanitize-kernel",
        action="append",
        default=[],
        metavar="SUBSTRING",
        help="Check kernels containing SUBSTRING; use narrow names and repeat as needed",
    )
    load.set_defaults(func=cmd_load)

    pull = subparsers.add_parser("pull", help="download managed model cache content")
    pull.add_argument("names", nargs="+", help="configured model name(s)")
    pull.add_argument(
        "--interval",
        type=float,
        default=2.0,
        help="Progress polling interval in seconds",
    )
    pull.add_argument(
        "--keep-going",
        action="store_true",
        help="Continue pulling remaining models after a failure",
    )
    pull.set_defaults(func=cmd_pull)

    rm = subparsers.add_parser(
        "rm", help="optionally purge cache and remove YAML entry"
    )
    rm.add_argument("name", help="configured model name")
    rm.set_defaults(func=cmd_rm)

    overhead = subparsers.add_parser(
        "overhead", help="show measured backend memory overhead"
    )
    overhead.add_argument(
        "--json", action="store_true", help="print full JSON response"
    )
    overhead.set_defaults(func=cmd_overhead)

    subparsers.add_parser(
        "cleanup", help="check installation and remove stale model entries"
    ).set_defaults(func=cmd_cleanup)

    eval_parser = subparsers.add_parser(
        "eval", help="run external eval harnesses with pinned dependencies"
    )
    eval_subparsers = eval_parser.add_subparsers(dest="tool", required=True)

    livecodebench = eval_subparsers.add_parser(
        "livecodebench", help="run experimental LiveCodeBench"
    )
    livecodebench.add_argument("models", nargs="*", help="configured model name(s)")
    livecodebench.add_argument(
        "--install-only", action="store_true", help="install pinned harness only"
    )
    livecodebench.add_argument(
        "--load-interval", type=float, default=5.0, help="model-load poll interval"
    )
    livecodebench.add_argument(
        "--load-arg",
        action="append",
        help="Argument token forwarded to llm-control load; repeat per token",
    )
    livecodebench.add_argument(
        "--harness-model",
        help="Model name passed to LiveCodeBench instead of the llm-control model name",
    )
    livecodebench.add_argument(
        "--scenario", default="codegeneration", help="LiveCodeBench scenario"
    )
    livecodebench.add_argument(
        "--release-version", default="release_v6", help="dataset release"
    )
    livecodebench.add_argument(
        "tool_args",
        nargs=argparse.REMAINDER,
        help="arguments after -- passed to harness",
    )
    livecodebench.set_defaults(func=benchmark_cli.cmd_eval)

    terminal_bench = eval_subparsers.add_parser(
        "terminal-bench", help="run experimental Terminal-Bench"
    )
    terminal_bench.add_argument("models", nargs="*", help="configured model name(s)")
    terminal_bench.add_argument(
        "--install-only", action="store_true", help="install pinned harness only"
    )
    terminal_bench.add_argument(
        "--load-interval", type=float, default=5.0, help="model-load poll interval"
    )
    terminal_bench.add_argument(
        "--load-arg",
        action="append",
        help="Argument token forwarded to llm-control load; repeat per token",
    )
    terminal_bench.add_argument(
        "--harness-model",
        help="Model name passed to Terminal-Bench instead of the llm-control model name",
    )
    terminal_bench.add_argument(
        "--agent", default="terminus", help="Terminal-Bench agent"
    )
    terminal_bench.add_argument(
        "--dataset-name", default="terminal-bench-core", help="dataset name"
    )
    terminal_bench.add_argument(
        "--dataset-version", default="0.1.1", help="dataset version"
    )
    terminal_bench.add_argument(
        "--n-concurrent", type=int, default=1, help="parallel tasks"
    )
    terminal_bench.add_argument(
        "tool_args",
        nargs=argparse.REMAINDER,
        help="arguments after -- passed to harness",
    )
    terminal_bench.set_defaults(func=benchmark_cli.cmd_eval)

    profile = subparsers.add_parser(
        "profile", add_help=False, help="profile model/load-argument matrices"
    )
    profile.add_argument(
        "profile_args", nargs=argparse.REMAINDER, help="profile options and model names"
    )

    benchmark = subparsers.add_parser(
        "benchmark",
        help="run prompt-speed and lm-eval benchmarks",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=benchmark_cli.prompt_corpus_help()
        + "\n\nUnknown options are forwarded to `llm-control load`.",
    )
    benchmark.add_argument("models", nargs="+", help="configured model name(s)")
    benchmark.add_argument(
        "--prompt-corpus",
        default="wikitext2",
        choices=sorted(benchmark_cli.BENCHMARK_PROMPT_CORPORA),
        help="prompt corpus",
    )
    benchmark.add_argument(
        "--prompt-limit", type=int, default=32, help="Number of corpus texts to use"
    )
    benchmark.add_argument(
        "--prompt-min-chars",
        type=int,
        default=200,
        help="Skip corpus texts shorter than this",
    )
    benchmark.add_argument(
        "--prompt-max-chars",
        type=int,
        default=12000,
        help="Truncate corpus texts to this many chars; 0 disables",
    )
    benchmark.add_argument(
        "--tasks",
        default="smoke",
        metavar="TASKS",
        help=f"Comma-separated lm_eval task names or preset; common: {', '.join(benchmark_cli.BENCHMARK_TASK_EXAMPLES)}",
    )
    benchmark.add_argument(
        "--repetitions", type=int, default=3, help="speed samples per prompt"
    )
    benchmark.add_argument(
        "--max-new-tokens",
        type=int,
        help="Optional ceiling for each task's output budget",
    )
    benchmark.add_argument(
        "--task-limit", type=int, help="Limit examples per lm_eval task"
    )
    benchmark.add_argument(
        "--concurrent", type=int, default=1, help="Concurrent lm_eval API requests"
    )
    benchmark.add_argument(
        "--load-interval",
        type=float,
        default=5.0,
        help="Model-load progress polling interval in seconds",
    )
    benchmark.add_argument(
        "--skip-speed", action="store_true", help="Run lm_eval quality only"
    )
    benchmark.add_argument(
        "--skip-quality", action="store_true", help="Run prompt corpus benchmark only"
    )
    benchmark.add_argument(
        "--output",
        type=Path,
        help=f"Report file name or path; bare names go under {benchmark_cli.BENCHMARK_OUTPUT_DIR}",
    )
    benchmark.set_defaults(func=benchmark_cli.cmd_benchmark)

    return parser


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "__complete":
        return print_completions(argv[1:])
    if argv and argv[0] == "install":
        return cmd_install(argv[1:])
    if argv and argv[0] == "profile":
        from llm_control.cli import profile

        return profile.main(argv[1:], prog="llm-control profile")
    parser = build_parser()
    args, unknown = parser.parse_known_args(argv)
    if args.command in {"benchmark", "load"}:
        args.load_args = unknown
    elif unknown:
        parser.error("unrecognized arguments: " + " ".join(unknown))
    try:
        return args.func(args)
    except requests.RequestException as exc:
        raise SystemExit(f"request failed: {exc}") from exc


if __name__ == "__main__":
    raise SystemExit(main())
