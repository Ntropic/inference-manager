from __future__ import annotations

import argparse
import errno
from collections import deque
import json
import math
import os
import re
import secrets
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

import requests
import yaml

from inference_manager import __version__
from inference_manager.backends import load_backends
from inference_manager.cli import benchmark as benchmark_cli
from inference_manager.cli.context import (
    CONFIG_DIR,
    ENV,
    LOG_DIR,
    ROOT,
    STATUS_FILE,
    huggingface_token,
    public_request,
    local_registry,
)
from inference_manager.config import (
    backend_env_prefix,
    config_environment,
    config_path,
    gateway_ports,
    huggingface_cache_dir,
    install_config_dir,
    package_resource,
    read_env,
    resolve_path,
    write_env_values,
)


# audit: purpose=http.request; effects=network; role=adapter
def request(method: str, path: str, payload: dict | None = None, *, timeout: float = 300) -> dict:
    try:
        response = public_request(method, path, env=ENV, json=payload, timeout=timeout)
    except requests.HTTPError as exc:
        detail = exc.response.text.strip() if exc.response is not None else ""
        raise SystemExit(f"request failed: {detail or str(exc)}") from exc
    return response.json()


# audit: purpose=ui.format; effects=terminal; role=internal
def print_table(rows: list[list[str]]) -> None:
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    for row in rows:
        print("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)))


# audit: purpose=catalog.manage; effects=filesystem,network,terminal; role=entrypoint
def cmd_ls(_: argparse.Namespace) -> int:
    payload = request("GET", "/control/models")
    backends = load_backends()
    rows = [["", "SELECTED", "LOADED", "NAME", "BACKEND", "MAX LEN", "CACHE"]]
    default_model = payload.get("default_model")
    selected_model = payload.get("selected_model")
    loaded_model = payload.get("loaded_model")
    for record in payload.get("models", []):
        selector = record.get("selector") or record["name"]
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
        max_context_arg = getattr(backends.get(record["backend"]), "MAX_CONTEXT_ARG", None)
        max_len = args.get(max_context_arg) or ""
        rows.append(
            [
                "*" if default_model == selector else "",
                "yes" if selected_model == selector else "",
                "yes" if loaded_model == selector else "",
                selector,
                record["backend"],
                str(max_len),
                cache_text,
            ]
        )
    print_table(rows)
    return 0


# audit: purpose=state.observe; effects=network,terminal; role=entrypoint
def cmd_current(_: argparse.Namespace) -> int:
    print(json.dumps(request("GET", "/control/models/current"), indent=2))
    return 0


# audit: purpose=memory.profile,memory.budget; effects=network,terminal; role=entrypoint
def cmd_memory(args: argparse.Namespace) -> int:
    if args.recalibrate and args.names:
        raise SystemExit("use memory --recalibrate NAME without comparison names")
    print(
        json.dumps(
            request(
                "POST",
                "/control/memory/recalibrate" if args.recalibrate else "/control/memory",
                {"name": args.recalibrate} if args.recalibrate else {"names": args.names},
            ),
            indent=2,
        )
    )
    return 0


# audit: purpose=http.request; effects=network; role=internal
def read_backend_metrics(selector: str | None = None) -> str:
    try:
        path = f"/backends/{quote(selector, safe='')}/metrics" if selector else "/metrics"
        return public_request("GET", path, env=ENV, timeout=5).text
    except requests.RequestException:
        return ""


# audit: purpose=data.transform; effects=pure; role=internal
def _float(value: object) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


# audit: purpose=ui.format; effects=pure; role=internal
def readable_info(value, devices: list[dict]):
    names = {}
    for index, device in enumerate(devices):
        if device.get('uuid') and device.get('name'):
            name = device['name']
            if sum(other.get('name') == name for other in devices) > 1:
                name += f" (GPU {device.get('index', index)})"
            names[device['uuid']] = name

    # audit: purpose=ui.format; effects=pure; role=internal
    def readable(item):
        if isinstance(item, dict):
            return {names.get(key, key): readable(value) for key, value in item.items()
                    if key not in {'instance_id', 'request_id', 'identity'}}
        if isinstance(item, (list, tuple)):
            return [readable(value) for value in item]
        return names.get(item, item) if isinstance(item, str) else item

    return readable(value)


# audit: purpose=ui.format; effects=pure; role=shared-helper
def format_status(payload: dict) -> list[str]:
    residents = payload.get("residents", [])
    waiting = payload.get("waiting", [])
    running = payload.get("running", [])
    lines = [f"Selected: {payload.get('selected_model') or 'none'}",
             f"Residents: {len(residents)} | Running: {len(running)} | Queued: {len(waiting)}"]
    for resident in residents:
        calibration = resident.get("calibration", {})
        calibrated = (
            "complete" if calibration.get("complete")
            else f"{calibration.get('successful_operations', 0)}/{calibration.get('target_operations', 3)} operations"
        )
        if not calibration.get("complete"):
            calibrated += ", sampling" if calibration.get("sampling") else ", paused"
        allocations = dict(resident.get("current", {}).get("gpu_gib", ()))
        gpu = ", ".join(
            f"{device} ({allocations[device]:.2f} GiB)" if allocations.get(device) is not None
            else f"{device} (unknown)" for device in resident.get("gpu_ids", ())
        ) or "unknown"
        mode = f" ({resident['offload_mode']})" if resident.get("offload_mode") else ""
        lines.extend([
            f"{resident['model']} {resident['backend']}: {resident['state']}{mode}",
            f"  GPU: {gpu} | Running: {resident.get('active_requests', 0)} | Calibration: {calibrated}",
        ])
        if missing := calibration.get("missing_states"):
            lines.append("  Missing measurements: " + ", ".join(missing))
    for item in running:
        lines.append(f"Running: {item['name']} ({item['kind']})")
    for item in waiting:
        lines.append(f"Queued: {item['name']} ({item['kind']}): {item.get('reason') or 'waiting for resources'}")
    return lines


# audit: purpose=state.observe; effects=network,terminal; role=entrypoint
def cmd_info(args: argparse.Namespace) -> int:
    if getattr(args, 'watch', False) and any((getattr(args, 'current', False), getattr(args, 'memory', None) is not None, getattr(args, 'recalibrate', None), getattr(args, 'overhead', False))):
        raise SystemExit('--watch is only supported for the default status view')
    if getattr(args, 'current', False):
        return cmd_current(args)
    if getattr(args, 'memory', None) is not None or getattr(args, 'recalibrate', None):
        args.names = args.memory or []
        return cmd_memory(args)
    if getattr(args, 'overhead', False):
        return cmd_overhead(args)
    interval = getattr(args, "interval", 1.0)
    if not math.isfinite(interval) or interval <= 0:
        raise SystemExit("--interval must be a positive finite number")
    watch = getattr(args, "watch", False)
    try:
        while True:
            payload = request("GET", "/control/models/current", timeout=5)
            if watch and sys.stdout.isatty():
                print("\033[H\033[2J", end="")
            if getattr(args, "json", False):
                print(json.dumps(payload, indent=2), flush=True)
            else:
                record = payload.get('record') or {}
                launch = payload.get('backend_launch_status') or {}
                print(f"Model: {payload.get('selected_model') or 'none'}", flush=True)
                print(f"Loaded: {payload.get('loaded_model') or 'none'}", flush=True)
                print(f"Backend: {record.get('backend', 'unknown')} — engine {payload.get('backend_status', 'unknown')}", flush=True)
                devices = (launch.get('gpu_memory') or {}).get('devices', [])
                selected = (launch.get('gpu_memory') or {}).get('selected_uuids', [])
                names = [device['name'] for device in devices if device.get('name')
                         and (not selected or device.get('uuid') in selected)]
                if names:
                    print('GPU: ' + ', '.join(names), flush=True)
                backend = load_backends().get(record.get('backend'))
                if hook := getattr(backend, 'info', None):
                    print('\n'.join(hook(payload, read_backend_metrics(record.get('selector')))), flush=True)
            if not watch:
                return 0
            time.sleep(interval)
    except KeyboardInterrupt:
        return 0
    except requests.RequestException as exc:
        raise SystemExit(f"status request failed: {exc}") from exc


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


# audit: purpose=ui.format; effects=pure; role=internal
def format_monitor_line(
    values: dict,
    cpu_pin_usage: float | None = None,
) -> str | None:
    if not (float(values["prefill"]) or float(values["generation"])):
        return None
    cpu_pin = (
        f"{cpu_pin_usage * 100:12.1f}" if cpu_pin_usage is not None else f"{'-':>12}"
    )
    prefix_hit = (
        f"{float(values['prefix_hit']):12.1f}"
        if values.get('prefix_hit') is not None else f"{'-':>12}"
    )
    kv_usage = values.get("gpu_kv_usage")
    gpu_kv = f"{float(kv_usage):13.1f}" if kv_usage is not None else f"{'-':>13}"
    return (
        f"{values['time']:<8} │ {float(values['prefill']):13.1f} │ "
        f"{float(values['generation']):16.1f} │ {values['active']:>6} │ "
        f"{values['queued']:>6} │ {gpu_kv} │ "
        f"{prefix_hit} │ {cpu_pin}"
    )


# audit: purpose=ui.format; effects=pure; role=shared-helper
def format_basalt_monitor_line(metrics: dict) -> str | None:
    live = metrics.get("live") or {}
    slots = live.get("slots") or {}
    totals = metrics.get("totals") or {}
    prompt = totals.get("prompt")
    reused = totals.get("reused")
    return format_monitor_line({
        "time": f"{datetime.now():%H:%M:%S}",
        "prefill": (live.get("prefill_tok_s_mean") or 0) if live.get("state") == "reading" else 0,
        "generation": live.get("tok_s") or 0,
        "active": slots.get("active", 0),
        "queued": live.get("queued", 0),
        "prefix_hit": 100 * reused / prompt if prompt and reused is not None else None,
    })


# audit: purpose=process.observe; effects=filesystem,network,process,terminal,unknown; role=entrypoint
def cmd_monitor(_: argparse.Namespace) -> int:
    current = request("GET", "/control/models/current")
    record = current.get("record") or {}
    plugin = load_backends().get(record.get("backend"))
    basalt = record.get("backend") == "basalt"
    parse_line = getattr(plugin, "monitor_line", None)
    if not basalt and not parse_line:
        raise SystemExit("active backend does not provide streaming monitor metrics")
    print(
        f"{'TIME':<8} │ {'PREFILL tok/s':>13} │ "
        f"{'GENERATION tok/s':>16} │ "
        f"{'ACTIVE':>6} │ {'QUEUED':>6} │ {'GPU KV USED %':>13} │ "
        f"{'PREFIX HIT %':>12} │ {'CPU KV PIN %':>12}",
        flush=True,
    )
    if basalt:
        selector = record.get("selector") or record["name"]
        path = f"/backends/{quote(selector, safe='')}/metrics"
        try:
            while True:
                if row := format_basalt_monitor_line(request("GET", path, timeout=5)):
                    print(row, flush=True)
                time.sleep(10)
        except KeyboardInterrupt:
            return 0
    process = subprocess.Popen(
        [
            "journalctl",
            "--user",
            "-u",
            "inference-manager.service",
            "-f",
            "-n",
            "0",
            "-o",
            "cat",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout is not None
        for line in process.stdout:
            values = parse_line(line)
            if not values or not (values["prefill"] or values["generation"]):
                continue
            model = record.get("name") or current.get("active_model") or ""
            parse_metrics = getattr(plugin, "metrics", None)
            snapshot = (
                parse_metrics(read_backend_metrics(record.get('selector')), str(model))
                if parse_metrics
                else {}
            )
            cpu_pin_usage = _float(snapshot.get("cpu_kv_busy"))
            if formatted := format_monitor_line(values, cpu_pin_usage):
                print(formatted, flush=True)
    except KeyboardInterrupt:
        return 0
    finally:
        process.terminate()
        process.wait()
    return process.returncode


# audit: purpose=state.read; effects=filesystem; role=internal
def _event_time(value: str | None = None) -> float:
    if value:
        parsed = datetime.fromisoformat(value)
        return (parsed if parsed.tzinfo else parsed.astimezone()).timestamp()
    try:
        status = json.loads(STATUS_FILE.read_text(encoding="utf-8"))
        return float(status["updated_at"])
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return time.time()


# audit: purpose=metrics.parse; effects=pure; role=internal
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


# audit: purpose=metrics.parse; effects=pure; role=internal
def _journal_event(line: str) -> tuple[float, str] | None:
    try:
        record = json.loads(line)
        return int(record["__REALTIME_TIMESTAMP"]) / 1_000_000, str(record["MESSAGE"])
    except (ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None


# audit: purpose=ui.format; effects=pure; role=internal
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


# audit: purpose=ui.format,metrics.aggregate; effects=pure; role=internal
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


# audit: purpose=process.observe; effects=process,terminal; role=internal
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


# audit: purpose=process.observe,state.write; effects=filesystem,process,terminal; role=entrypoint
def cmd_logs(args: argparse.Namespace) -> int:
    if args.kernel:
        if args.follow:
            raise SystemExit('--follow is only supported for service logs')
        return cmd_crash_logs(args)
    if args.at or args.before != 180 or args.after != 30:
        raise SystemExit('--at, --before and --after require --kernel')
    command = ['journalctl', '--user', '-u', 'inference-manager.service', '-b', str(args.boot), '--no-pager']
    if args.follow:
        command.append('--follow')
    if args.output:
        with args.output.open('x', encoding='utf-8') as output:
            return subprocess.run(command, stdout=output).returncode
    return subprocess.run(command).returncode


# audit: purpose=process.observe; effects=filesystem,terminal; role=entrypoint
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


# audit: purpose=process.observe,metrics.parse; effects=state,unknown; role=callback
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


# audit: purpose=process.observe; effects=process,terminal; role=internal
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


# audit: purpose=process.observe,state.write; effects=filesystem,process,state,terminal; role=entrypoint
def cmd_crash_watch(args: argparse.Namespace) -> int:
    if args.before < 0 or args.after < 0:
        raise SystemExit("--before and --after must be non-negative")
    process = subprocess.Popen(
        [
            "journalctl",
            "--user",
            "-u",
            "inference-manager.service",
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
        f"watching inference-manager; retaining {args.before:g}s before and "
        f"{args.after:g}s after a crash (Ctrl-C to stop)",
        flush=True,
    )
    try:
        while not failure.wait(0.25):
            if process.poll() is not None:
                raise SystemExit("inference-manager journal follower stopped unexpectedly")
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
        "[inference-manager.service]",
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


# audit: purpose=cli.parse; effects=filesystem,terminal; role=entrypoint
def cmd_completion(args: argparse.Namespace) -> int:
    print(
        package_resource(f"completions/inference-manager.{args.shell}").read_text(
            encoding="utf-8"
        ),
        end="",
    )
    return 0


# audit: purpose=ui.prompt; effects=terminal; role=internal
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


# audit: purpose=config.write; effects=filesystem; role=internal
def write_env_key(path: Path, key: str, value: str) -> None:
    write_env_values(path, {key: value})


# audit: purpose=config.write,gpu.assign; effects=filesystem,network,process,terminal; role=internal
def configure_installation(config_dir, selected, env, args):
    """Choose public ports and a stable default GPU without changing existing choices."""
    from inference_manager.gpu import gpu_memory_snapshot
    from inference_manager.settings import normalize_policy

    updates = {}
    if args.manager_port is not None:
        updates["INFERENCE_MANAGER_PORT"] = str(args.manager_port)
    configured = {**env, **updates}
    ports = gateway_ports(configured, load_backends())
    candidate = ports["manager"] + 1
    host = configured.get("INFERENCE_MANAGER_HOST", "127.0.0.1")

    # audit: purpose=config.validate; effects=network; role=internal
    def available(port):
        family = socket.AF_INET6 if ":" in host else socket.AF_INET
        try:
            with socket.socket(family, socket.SOCK_STREAM) as probe:
                probe.bind((host, port))
            return True
        except OSError as exc:
            if exc.errno == errno.EADDRINUSE:
                return False
            raise ValueError(f"cannot check gateway ports on {host}: {exc}") from exc

    for name in selected:
        key = backend_env_prefix(name) + "_PORT"
        if configured.get(key) and args.port is None:
            continue
        if args.port is None:
            while candidate < 65536 and (candidate in ports.values() or not available(candidate)):
                candidate += 1
            if candidate > 65535:
                raise ValueError("no available backend gateway port")
        value = str(args.port) if args.port is not None else str(candidate)
        if args.interactive:
            value = input(f"{name} gateway port [{value}]: ").strip() or value
        changed = {**configured, key: value}
        ports = gateway_ports(changed, load_backends())
        if configured.get(key) != value and not available(int(value)):
            raise ValueError(f"{key}: port {value} is already in use")
        updates[key] = value
        configured = changed
        candidate = int(value) + 1
    devices = args.gpu
    if devices is None and "INFERENCE_MANAGER_GPU_IDS" not in configured:
        inventory = [gpu for gpu in gpu_memory_snapshot().get("devices", []) if gpu.get("assignable", True)]
        devices = [inventory[0]["uuid"]] if inventory else []
        if args.interactive and inventory:
            import questionary

            chosen = questionary.select(
                "Default GPU",
                choices=[questionary.Choice(f"{gpu['name']} ({gpu['uuid']})", gpu["uuid"]) for gpu in inventory]
                + [questionary.Choice("Backend default / CPU", "")],
            ).ask()
            if chosen is None:
                raise SystemExit("install aborted")
            devices = [chosen] if chosen else []
    if devices is not None:
        normalize_policy({"gpu_ids": devices})
        updates["INFERENCE_MANAGER_GPU_IDS"] = ",".join(devices)
    write_env_values(config_dir / ".env", updates)
    return config_environment(config_dir)


INSTALL_REQUIRED_SETTINGS = (
    "INFERENCE_MANAGER_HOST",
    "INFERENCE_MANAGER_PORT",
    "INFERENCE_MANAGER_BACKEND_PORT",
    "INFERENCE_MANAGER_STATUS_FILE",
)


# audit: purpose=config.validate; effects=filesystem,process,terminal,unknown; role=internal
def validate_install_env(
    config_dir: Path,
    backends: dict[str, object] | None = None,
) -> dict[str, str]:
    env_file = config_dir / ".env"
    if not env_file.exists():
        example = config_dir / ".env.example"
        if not example.exists():
            example = ROOT / ".inference-manager" / ".env.example"
        shutil.copy2(example, env_file)
    env_file.chmod(0o600)
    while True:
        selected = config_environment(config_dir)
        missing = [name for name in INSTALL_REQUIRED_SETTINGS if not selected.get(name)]
        invalid_ports = []
        try:
            gateway_ports(selected, backends or load_backends())
            legacy_port = selected.get("INFERENCE_MANAGER_BACKEND_PORT", "8001")
            if not legacy_port.isdigit() or not 1 <= int(legacy_port) <= 65535:
                raise ValueError("INFERENCE_MANAGER_BACKEND_PORT must be between 1 and 65535")
        except ValueError as exc:
            invalid_ports.append(str(exc))
        for backend in (backends or {}).values():
            validate = getattr(backend, "validate_install_env", None)
            if validate:
                missing.extend(validate(ROOT, config_dir, selected))
        if not missing and not invalid_ports:
            return selected
        print(
            "invalid runtime settings: " + ", ".join([*missing, *invalid_ports]),
            file=sys.stderr,
        )
        if not prompt_yes_no("Open .env in your editor?", default=True):
            raise SystemExit("install aborted: runtime settings incomplete")
        run_editor(env_file)


# audit: purpose=environment.resolve; effects=filesystem; role=internal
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


# audit: purpose=ui.prompt; effects=state; role=internal
def installer_ui():
    try:
        import questionary
    except ModuleNotFoundError as exc:
        raise SystemExit("installer UI missing; rerun ./inference-manager install") from exc

    # ponytail: Questionary 2.1.1 has no public checkbox-symbol option.
    questionary.prompts.common.INDICATOR_UNSELECTED = "[ ]"
    questionary.prompts.common.INDICATOR_SELECTED = "[x]"
    return questionary


# audit: purpose=ui.prompt; effects=filesystem,process,state,terminal,unknown; role=internal
def select_bundled_updates(defaults: set[str]) -> set[str]:
    questionary = installer_ui()

    selected = questionary.checkbox(
        "1/2 — Update bundled configuration (custom additions remain)",
        choices=[questionary.Choice(label, value, checked=value in defaults) for value, label in (
            ('backends', 'Backends — update bundled code, recipes and locks'),
            ('models', 'Models — update bundled names and defaults; keep custom names'),
            ('monkey_patches', 'Monkey patches — update bundled patches; keep custom patches'),
            ('backup', 'Keep a backup of replaced configuration files (optional)'),
        )],
        instruction="(Up/Down move, Space toggle, Enter accept)",
    ).ask()
    if selected is None:
        raise SystemExit("install cancelled before configuration updates")
    return set(selected)


# audit: purpose=cli.dispatch; effects=state; role=internal
def add_bundled_install_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--backup', action='store_true', help='keep configuration backups (default: off)')
    for name in ('backends', 'models', 'patches'):
        parser.add_argument(f'--copy-{name}', action=argparse.BooleanOptionalAction, default=True,
                            help=f'update bundled {name}, preserving custom additions (default: on)')


# audit: purpose=ui.prompt; effects=filesystem,process,state,terminal,unknown; role=internal
def select_install_actions(
    backends: dict[str, object] | None = None,
    config_dir: Path | None = None,
    env: dict[str, str] | None = None,
) -> set[str]:
    questionary = installer_ui()

    backends = load_backends() if backends is None else backends
    config_dir = CONFIG_DIR if config_dir is None else config_dir
    env = ENV if env is None else env

    command = Path.home() / ".local" / "bin" / "inference-manager"
    link_installed = (
        command.is_symlink() and command.resolve() == (ROOT / "inference-manager").resolve()
    )
    link_conflict = command.exists() and not command.is_symlink()
    bashrc = Path.home() / ".bashrc"
    bashrc_text = bashrc.read_text(encoding="utf-8") if bashrc.is_file() else ""
    completion_installed = any(command in bashrc_text for command in ("inference-manager completion bash", "inference-manager add-completions bash"))
    service_installed = (
        Path.home() / ".config" / "systemd" / "user" / "inference-manager.service"
    ).is_file()

    choices = [
        *(
            questionary.Choice(
                f"{backend.DISPLAY_NAME} backend — "
                f"{backend.install_status(ROOT, config_dir, env)}",
                name,
            )
            for name, backend in backends.items()
        ),
        questionary.Choice(
            "~/.local/bin/inference-manager — "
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
    if sys.platform != "linux" or not shutil.which("systemctl"):
        choices = [choice for choice in choices if choice.value != "service"]
    if sys.platform == "win32":
        choices = [choice for choice in choices if choice.value in backends]
    elif not (ROOT / "inference-manager").is_file():
        choices = [choice for choice in choices if choice.value != "link"]
    selected = questionary.checkbox(
        "2/2 — Select backend installations and integrations (optional)",
        choices=choices,
        instruction="(Up/Down move, Space toggle, Enter accept)",
    ).ask()
    if selected is None:
        raise SystemExit("install aborted")
    return set(selected)


# audit: purpose=runtime.install; effects=filesystem; role=internal
def install_command_link() -> Path:
    target = Path.home() / ".local" / "bin" / "inference-manager"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not target.is_symlink():
        raise SystemExit(f"refusing to replace non-symlink: {target}")
    target.unlink(missing_ok=True)
    target.symlink_to(ROOT / "inference-manager")
    return target


BASHRC_START = "# inference-manager installer: start"
BASHRC_END = "# inference-manager installer: end"
BASHRC_PATTERN = re.compile(
    r"^# (?P<command>inference-manager|llm-control) installer: start\n"
    r".*?^# (?P=command) installer: end(?:\n|$)", re.MULTILINE | re.DOTALL
)


# audit: purpose=config.write; effects=filesystem; role=internal
def configure_bashrc(
    path: Path | None = None,
    *,
    add_path: bool = True,
    completion: bool = True,
) -> None:
    path = path or Path.home() / ".bashrc"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    for match in BASHRC_PATTERN.finditer(text):
        add_path = add_path or ".local/bin" in match.group()
        completion = completion or any(command in match.group() for command in (
            "llm-control completion bash", "inference-manager completion bash",
            "inference-manager add-completions bash",
        ))
    block = [BASHRC_START]
    if add_path:
        block.append(
            'case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) '
            'export PATH="$HOME/.local/bin:$PATH" ;; esac'
        )
    if completion:
        block.append("source <(inference-manager add-completions bash)")
    block.append(BASHRC_END)
    text = BASHRC_PATTERN.sub("", text).rstrip() + "\n\n" + "\n".join(block) + "\n"
    path.write_text(text.lstrip("\n"), encoding="utf-8")


# audit: purpose=data.transform; effects=pure; role=internal
def systemd_quote(value: str | Path) -> str:
    return str(value).replace("\\", "\\\\").replace('"', '\\"')


# audit: purpose=config.resolve; effects=filesystem; role=internal
def render_systemd_service(config_dir: Path, env: dict[str, str]) -> str:
    python = Path(sys.executable)
    status = resolve_path(config_dir, env.get("INFERENCE_MANAGER_STATUS_FILE", "state/backend-status.json"))
    cache = huggingface_cache_dir(config_dir, env)
    cc = (
        resolve_path(config_dir, env["INFERENCE_MANAGER_CC"])
        if env.get("INFERENCE_MANAGER_CC")
        else shutil.which("gcc") or "/usr/bin/gcc"
    )
    cxx = (
        resolve_path(config_dir, env["INFERENCE_MANAGER_CXX"])
        if env.get("INFERENCE_MANAGER_CXX")
        else shutil.which("g++") or "/usr/bin/g++"
    )
    values = {
        "root": ROOT,
        "python": python,
        "config_dir": config_dir,
        "status_file": status,
        "hf_cache_dir": cache,
        "cc": cc,
        "cxx": cxx,
    }
    template = package_resource("systemd/inference-manager.service").read_text(encoding="utf-8")
    return template.format(
        **{key: systemd_quote(value) for key, value in values.items()}
    )


# audit: purpose=runtime.install; effects=filesystem,process; role=internal
def install_user_service(config_dir: Path, env: dict[str, str]) -> Path:
    target = user_service_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        target.unlink()
    target.write_text(render_systemd_service(config_dir, env), encoding="utf-8")
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
    subprocess.run(["systemctl", "--user", "enable", "inference-manager.service"], check=True)
    return target


# audit: purpose=path.resolve; effects=pure; role=internal
def user_service_path() -> Path:
    return Path.home() / ".config" / "systemd" / "user" / "inference-manager.service"


# audit: purpose=lifecycle.manage; effects=process; role=internal
def restart_user_service() -> None:
    subprocess.run(
        ["systemctl", "--user", "restart", "inference-manager.service"], check=True
    )


# audit: purpose=lifecycle.manage; effects=process,terminal; role=entrypoint
def cmd_reload(args: argparse.Namespace) -> int:
    if not args.yes:
        try:
            status = request('GET', '/control/status', timeout=5)
            idle = (
                isinstance(status, dict)
                and status.get('running') == []
                and status.get('waiting') == []
                and not any(resident.get('active_requests', 0) for resident in status.get('residents', []))
            )
            prompt = 'Restart the manager and interrupt running or queued requests? [y/N] '
        except (requests.RequestException, SystemExit, ValueError, TypeError, AttributeError):
            idle = False
            prompt = 'Request status unavailable. Restart the manager anyway? [y/N] '
        if not idle:
            if not sys.stdin.isatty():
                raise SystemExit('reload may interrupt requests; pass --yes to confirm')
            if input(prompt).strip().lower() not in ('y', 'yes'):
                return 0
    restart_user_service()
    return 0


# audit: purpose=runtime.install; effects=filesystem,process,terminal; role=entrypoint
def cmd_uninstall(_: argparse.Namespace) -> int:
    """Remove manager integrations; package managers own package removal."""
    service = user_service_path()
    if service.exists() or service.is_symlink():
        subprocess.run(
            ["systemctl", "--user", "disable", "--now", "inference-manager.service"],
            check=True,
        )
        service.unlink()
        subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
    command = Path.home() / ".local/bin/inference-manager"
    if command.is_symlink() and command.resolve() == (ROOT / "inference-manager").resolve():
        command.unlink()
    bashrc = Path.home() / ".bashrc"
    if bashrc.is_file():
        original = bashrc.read_text(encoding="utf-8")
        updated = BASHRC_PATTERN.sub("", original)
        if updated != original:
            bashrc.write_text(updated, encoding="utf-8")
    print("Removed manager integrations. Configuration, models and backend runtimes are preserved.")
    print("For a uv tool installation, remove the package with: uv tool uninstall inference-manager")
    return 0


# audit: purpose=runtime.install; effects=filesystem,network,process,state,terminal,unknown; role=entrypoint
def confirm_install_version(backend: str, versions: list[str], *, yes: bool = False) -> str:
    if yes:
        print(f"Installing {backend} {versions[0]} (--yes)")
        return versions[0]
    if not sys.stdin.isatty():
        raise SystemExit('install confirmation requires a terminal; use --yes to accept the newest compatible match')
    import questionary
    selected = questionary.select(
        f"Resolved compatible versions of {backend}. Choose one to install:",
        choices=[questionary.Choice(f"Install {backend} {version}", value=version) for version in versions]
        + [questionary.Choice('Cancel installation', value=False)],
        default=versions[0],
    ).ask()
    if not selected:
        raise SystemExit('install cancelled')
    return selected


# audit: purpose=runtime.install; effects=filesystem,network,process,terminal; role=entrypoint
def cmd_install(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="inference-manager install",
        description="Resolve compatible backends, then confirm a version (newest match by default).",
    )
    parser.add_argument(
        "--rebuild", action="store_true", help="rebuild selected backends"
    )
    parser.add_argument("backends", nargs="*", help="backend plugin names; omit for interactive selection")
    parser.add_argument("--version", help="exact version for one backend; overrides its saved pin for this install only")
    parser.add_argument("--yes", "-y", action="store_true", help="accept bundled updates and the newest compatible match without confirmation")
    add_bundled_install_options(parser)
    parser.add_argument("--manager-port", type=int)
    parser.add_argument("--port", type=int, help="gateway port for a single selected backend")
    parser.add_argument("--gpu", nargs="+", metavar="GPU_ID", help="stable GPU IDs for the default assignment")
    parser.add_argument("--no-python-env", action="store_true", help="opt out only when the backend explicitly supports native-only installation")
    parser.add_argument("--service", action="store_true", help="install or repair and start the user service; no backend reinstall unless named")
    args = parser.parse_args(argv)
    if args.version is not None:
        from packaging.version import InvalidVersion, Version
        if len(args.backends) != 1:
            parser.error("--version requires exactly one named backend")
        try:
            args.version = str(Version(args.version))
        except InvalidVersion:
            parser.error("--version requires an exact version, for example 0.29.0")
    args.interactive = not args.backends and not args.service
    if args.service and (sys.platform != "linux" or not shutil.which("systemctl")):
        parser.error("--service requires Linux with systemctl")
    if args.interactive and not sys.stdin.isatty():
        parser.error("interactive terminal required")

    components = {kind for kind, enabled in (
        ('backends', args.copy_backends), ('models', args.copy_models),
        ('monkey_patches', args.copy_patches),
    ) if enabled}
    if args.backup:
        components.add('backup')
    if sys.stdin.isatty() and not args.yes:
        components = select_bundled_updates(components)
    elif components and not args.yes:
        parser.error('bundled updates require confirmation; use --yes or disable all --copy-* options')
    keep_backup = 'backup' in components
    components.discard('backup')
    config_dir = install_config_dir(components=components, keep_backup=keep_backup)
    backends = load_backends(refresh=True)
    if unknown := set(args.backends) - backends.keys():
        parser.error("unknown backends: " + ", ".join(sorted(unknown)))
    if args.version is not None and not hasattr(backends[args.backends[0]], 'install_runtime'):
        parser.error("--version requires a managed backend with version resolution")
    env = validate_install_env(config_dir)
    while True:
        try:
            validate_models_file(config_path(config_dir))
            break
        except (OSError, ValueError, yaml.YAMLError) as exc:
            print(f"invalid configuration: {exc}", file=sys.stderr)
            if not prompt_yes_no(f"Open {config_path(config_dir).name} in your editor?"):
                raise SystemExit("install aborted: invalid model config") from exc
            run_editor(config_path(config_dir))
    actions = select_install_actions(backends, config_dir, env) if args.interactive else set(args.backends)
    if args.service:
        actions.add("service")
    selected_backends = {
        name: backend for name, backend in backends.items() if name in actions
    }
    if args.port is not None and len(selected_backends) != 1:
        parser.error("--port requires exactly one backend")
    if selected_backends or args.manager_port is not None or args.gpu is not None:
        env = configure_installation(config_dir, selected_backends, env, args)
    env = validate_install_env(config_dir, selected_backends)
    if args.version is not None:
        env = {**env, backend_env_prefix(args.backends[0]) + '_VERSION': args.version}
    for backend in selected_backends.values():
        if hasattr(backend, "install_runtime"):
            from inference_manager.runtime import install_backend

            result = install_backend(
                backend, config_dir, env,
                rebuild=args.rebuild, no_python_env=args.no_python_env,
                choose_version=lambda versions: confirm_install_version(backend.NAME, versions, yes=args.yes),
            )
            if version := result.get('version'):
                print(f"Installed {backend.NAME} {version}")
            write_env_values(config_dir / ".env", result.get("environment_updates", {}))
            env = config_environment(config_dir)
        else:
            confirm_install_version(backend.NAME, ['plugin recipe'], yes=args.yes)
            if result := backend.install(ROOT, config_dir, env, rebuild=args.rebuild):
                return result

    env_file = config_dir / ".env"
    if not read_env(env_file).get("INFERENCE_MANAGER_BACKEND_API_KEY"):
        write_env_key(
            env_file, "INFERENCE_MANAGER_BACKEND_API_KEY", secrets.token_urlsafe(32)
        )
    env = config_environment(config_dir)
    if env.get("INFERENCE_MANAGER_HOST", "127.0.0.1") not in {
        "127.0.0.1",
        "localhost",
        "::1",
    } and not env.get("INFERENCE_MANAGER_PUBLIC_API_KEY"):
        print(
            "warning: public bind is not loopback and no public API key is set",
            file=sys.stderr,
        )

    if "link" in actions:
        print(f"installed {install_command_link()}")
    if {"path", "completion"} & actions:
        configure_bashrc(
            add_path="path" in actions, completion="completion" in actions
        )
        print("updated ~/.bashrc")
    if "service" in actions:
        print(f"installed {install_user_service(config_dir, env)}")
        restart_user_service()
    return 0


# audit: purpose=cli.parse; effects=pure; role=internal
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


# audit: purpose=cli.parse; effects=filesystem; role=internal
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
        from inference_manager.cli import profile

        selected = profile.build_parser(prog="inference-manager profile")
    while tools := _subparser_choices(selected):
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
            data = local_registry(CONFIG_DIR, env=ENV).load()
            models = data.get("models") or {}
            selectors = [
                selector
                for name, record in models.items()
                for selector in (
                    name,
                    *(
                        f"{name}@{variant}"
                        for variant in (record.get("variants") or {})
                    ),
                    *([f"{name}@plain"] if record.get("default_variant") else []),
                )
            ]
            return sorted(name for name in selectors if name.startswith(current))
    return []


# audit: purpose=cli.parse; effects=filesystem,terminal; role=internal
def print_completions(words: list[str]) -> int:
    print("\n".join(completion_candidates(words)))
    return 0


# audit: purpose=lifecycle.manage; effects=network,terminal; role=entrypoint
def cmd_unload(args: argparse.Namespace) -> int:
    target = control_target(args)
    payload = request("POST", "/control/models/unload", target or None)
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0
    launch = payload.get("backend_launch_status") or {}
    previous = launch.get("load_target") or "(none)"
    print(f"unloaded backend; previous target: {previous}")
    return 0


# audit: purpose=request.prepare; effects=pure; role=internal
def control_target(args: argparse.Namespace) -> dict:
    name, instance_id = getattr(args, "name", None), getattr(args, "instance_id", None)
    if name and instance_id:
        raise SystemExit("provide a name or --instance-id, not both")
    return {"instance_id": instance_id} if instance_id else {"name": name} if name else {}


# audit: purpose=lifecycle.offload; effects=network,terminal; role=entrypoint
def cmd_offload(args: argparse.Namespace) -> int:
    target = control_target(args)
    if args.mode:
        target["mode"] = args.mode
    payload = request("POST", "/control/models/offload", target)
    print(json.dumps(payload, indent=2) if args.json else
          f"offloaded {payload['name']} using {payload['offload_mode']}")
    return 0


# audit: purpose=config.validate; effects=filesystem,unknown; role=internal
def validate_models_file(path: Path) -> None:
    from inference_manager.migration import validate_config

    validate_config(path, backends=load_backends())


# audit: purpose=config.write; effects=filesystem,process,terminal; role=internal
def run_editor(path: Path) -> None:
    editor = ENV.get("VISUAL") or ENV.get("EDITOR")
    if not editor:
        raise SystemExit("set $VISUAL or $EDITOR before running inference-manager edit")
    completed = subprocess.run([*shlex.split(editor), str(path)], check=False)
    if completed.returncode:
        raise RuntimeError(f"editor exited with status {completed.returncode}")


# audit: purpose=config.write; effects=filesystem,process,terminal,unknown; role=entrypoint
def cmd_edit(args: argparse.Namespace) -> int:
    registry_path = config_path(CONFIG_DIR)
    name = getattr(args, "name", None)
    path = local_registry(CONFIG_DIR, env=ENV).source_path(name) if name else registry_path
    original = path.read_bytes()
    backup = path.with_suffix(path.suffix + ".bak")
    if getattr(args, 'backup', False):
        shutil.copy2(path, backup)
    while True:
        try:
            run_editor(path)
            validate_models_file(registry_path)
        except (OSError, RuntimeError, ValueError, yaml.YAMLError) as exc:
            print(f"invalid configuration: {exc}", file=sys.stderr)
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
        print(f"validated {path}" + (f" (backup: {backup})" if getattr(args, 'backup', False) else ''))
        return 0


# audit: purpose=lifecycle.manage; effects=filesystem,network,process,state,terminal,unknown; role=entrypoint
def cmd_load(args: argparse.Namespace) -> int:
    payload = {"name": args.name}
    load_args = list(getattr(args, "load_args", None) or [])
    diagnostics = False
    plugin = backend_for_selector(args.name)
    if build_payload := getattr(plugin, "load_cli_payload", None):
        fields, diagnostics, load_args = build_payload(load_args)
        payload.update(fields)
    if load_args:
        payload["extra_args"] = parse_forwarded_args(load_args)
    try:
        job = request("POST", "/control/models/load-async", payload)
        result = (
            wait_load_job(job, args.interval)
            if args.no_stream or diagnostics
            else print_load_progress(job, args.interval, args.json)
        )
        if diagnostics and result == 0:
            print(
                "diagnostic load active; waiting for a crash (Ctrl-C to stop)",
                flush=True,
            )
            return cmd_crash_watch(argparse.Namespace(before=5, after=3, output=None))
        return result
    except KeyboardInterrupt:
        return 130


# audit: purpose=cli.parse; effects=pure; role=internal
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
        if value in ("true", "false"):
            value = value == "true"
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


# audit: purpose=model.resolve; effects=filesystem,unknown; role=internal
def backend_for_selector(name: str):
    backends = load_backends()
    models = local_registry(CONFIG_DIR, env=ENV, backends=backends).load()["models"]
    base = name.partition("@")[0]
    record = models.get(base)
    if not isinstance(record, dict) or record.get("backend") not in backends:
        raise SystemExit(f"unknown configured model: {name}")
    return backends[record["backend"]]


# audit: purpose=config.write; effects=filesystem,terminal,unknown; role=entrypoint
def cmd_migrate_config(args: argparse.Namespace) -> int:
    from inference_manager.migration import migrate_config

    result = migrate_config(CONFIG_DIR, keep_backup=getattr(args, 'backup', False))
    if result["migrated"]:
        print(f"migrated: {result['config']}" + (f" (backup: {result['backup']})" if result['backup'] else ''))
    else:
        print(f"already current: {result['config']}")
    return 0


# audit: purpose=lifecycle.manage,http.route; effects=filesystem,network,process,state,terminal,unknown; role=entrypoint
def cmd_serve(_: argparse.Namespace) -> int:
    from inference_manager.app import main as serve

    return serve()



# audit: purpose=runtime.install; effects=filesystem,network,process,terminal; role=entrypoint
def cmd_plugin(args: argparse.Namespace) -> int:
    from inference_manager.config import CONFIG_NAME, shipped_config_dir
    from inference_manager.plugins import install_github

    home = Path.home() / CONFIG_NAME
    target = home if home.exists() or home.is_symlink() else shipped_config_dir()
    update = args.update
    if not args.repository and not update:
        raise SystemExit('add-plugin requires a repository URL (or --update for all recorded plugins)')
    if not args.repository and args.ref is not None:
        raise SystemExit('--ref requires a repository URL')
    receipts = target / 'state/plugins'
    repositories = [args.repository] if args.repository else [
        f'https://github.com/{path.relative_to(receipts).with_suffix("").as_posix()}'
        for path in sorted(receipts.glob('*/*.json'))
    ]
    if not repositories:
        print(f'No recorded plugins in {target}.')
        return 0
    failures = 0
    for repository in repositories:
        try:
            result = install_github(repository, target, ref=args.ref, update=update, env=config_environment(target))
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            print(f'{repository}: {exc}', file=sys.stderr)
            failures += 1
            continue
        print(f"{repository}: {result['installed_files']} files written, {result['removed_files']} removed "
              f"in {result['config_dir']} (commit {result['commit']}).")
    if failures < len(repositories):
        print('Restart the manager to discover changes; install backend runtimes with inference-manager install BACKEND.')
    return int(bool(failures))


# audit: purpose=ui.format; effects=pure; role=internal
def human_bytes(value: float) -> str:
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    size = float(value)
    for unit in units:
        if abs(size) < 1024 or unit == units[-1]:
            return f"{size:.1f}{unit}"
        size /= 1024
    return f"{size:.1f}TiB"


# audit: purpose=ui.format; effects=pure; role=internal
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


# audit: purpose=ui.format; effects=pure; role=internal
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


# audit: purpose=errors.handle,ui.format; effects=pure; role=internal
def format_multiline_error(message: str) -> str:
    lines = [line.strip() for line in message.splitlines() if line.strip()]
    if not lines:
        return "load failed"
    return "\n".join([f"load failed: {lines[0]}", *[f"  {line}" for line in lines[1:]]])


# audit: purpose=process.observe; effects=process; role=internal
def latest_runtime_oom(since: float | None = None) -> str:
    command = [
        "journalctl",
        "--user",
        "-u",
        "inference-manager.service",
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


# audit: purpose=request.complete,time.wait; effects=network,terminal; role=internal
def wait_load_job(job: dict, interval: float) -> int:
    while True:
        current = request("GET", f"/control/jobs/{job['id']}")
        if current.get("status") in {"complete", "failed"}:
            print(json.dumps(current, indent=2))
            return 0 if current.get("status") == "complete" else 1
        time.sleep(interval)


# audit: purpose=process.observe,errors.handle; effects=process; role=internal
def runtime_service_failure() -> str:
    try:
        output = subprocess.check_output(
            [
                "systemctl",
                "--user",
                "show",
                "inference-manager",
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
    lines = [f"inference-manager.service failed with result '{result}'"]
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


# audit: purpose=errors.handle; effects=process; role=internal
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


# audit: purpose=ui.format; effects=pure; role=internal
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


# audit: purpose=ui.format; effects=pure; role=internal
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


# audit: purpose=ui.format; effects=pure; role=internal
def gib_percent(value: float, total: float | None) -> str:
    if not total or total <= 0:
        return f"{value:.2f} GiB"
    return f"{value:.2f} GiB ({100 * value / total:.1f}%)"


# audit: purpose=ui.format; effects=pure; role=internal
def dim_line(text: str, enabled: bool) -> str:
    return f"\033[2m{text}\033[0m" if enabled else text


# audit: purpose=ui.format; effects=pure; role=internal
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
    known_components = sum(
        float(value)
        for _, value in present_components
        if isinstance(value, (int, float))
    )
    unclassified_pytorch = None
    if isinstance(pytorch_allocated, (int, float)):
        unclassified_pytorch = max(0.0, float(pytorch_allocated) - known_components)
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
    fallback_other = max(0.0, float(used) - known_components)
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


# audit: purpose=ui.format; effects=terminal; role=internal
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


# audit: purpose=ui.format; effects=terminal; role=internal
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


# audit: purpose=request.complete,ui.format; effects=network,process,terminal; role=internal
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


# audit: purpose=request.complete,ui.format; effects=network,terminal; role=internal
def print_job_progress(job: dict, prefix: str, interval: float) -> int:
    spinner = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
    tick = 0
    is_tty = sys.stdout.isatty()
    last_len = 0
    start_time: float | None = None
    start_bytes: int | None = None
    previous_time: float | None = None
    previous_bytes: int | None = None

    # audit: purpose=ui.format; effects=pure; role=internal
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

    # audit: purpose=ui.format; effects=pure; role=internal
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


# audit: purpose=model.download; effects=network,terminal; role=entrypoint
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


# audit: purpose=model.download,catalog.manage; effects=filesystem,network,state,terminal,unknown; role=entrypoint
def cmd_rm(args: argparse.Namespace) -> int:
    from inference_manager.downloader import DownloadError, Downloader
    from inference_manager.registry import Registry, RegistryError

    if not sys.stdin.isatty():
        raise SystemExit("inference-manager rm requires an interactive terminal")
    current = request("GET", "/control/models/current")
    if args.name in {current.get("selected_model"), current.get("loaded_model")}:
        raise SystemExit(
            f"refusing to remove active model '{args.name}'; unload it first"
        )
    cache_root = huggingface_cache_dir(CONFIG_DIR, ENV)
    state_path = resolve_path(
        CONFIG_DIR, ENV.get("INFERENCE_MANAGER_STATE_FILE", "state/control-state.json")
    )
    registry = Registry(config_path(CONFIG_DIR), cache_root, state_path)
    try:
        record = registry.get_model(args.name)
    except RegistryError as exc:
        raise SystemExit(str(exc)) from exc

    delete_cache = prompt_yes_no(
        f"Delete managed cache for '{args.name}'?", default=False
    )
    remove_entry = prompt_yes_no(
        f"Remove '{args.name}' from the catalog?", default=False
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
            print(f"removed '{args.name}' from the catalog")
    return int(failed)



# audit: purpose=memory.profile,ui.format; effects=network,terminal; role=entrypoint
def cmd_overhead(args: argparse.Namespace) -> int:
    payload = request("GET", "/control/overhead")
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0
    print_overhead(payload)
    return 0


# audit: purpose=ui.format; effects=terminal; role=internal
def print_overhead(payload: dict) -> None:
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

        # audit: purpose=ui.format; effects=pure; role=internal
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


# audit: purpose=cli.parse; effects=filesystem; role=internal
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Supervise local inference backends.",
        usage='%(prog)s [-h] [--version] COMMAND ...',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    subparsers.add_parser("serve", help="run the manager in the foreground").set_defaults(func=cmd_serve)
    reload = subparsers.add_parser('reload', help='restart the manager service; interrupts active requests')
    reload.add_argument('--yes', '-y', action='store_true', help='confirm restart without prompting')
    reload.set_defaults(func=cmd_reload)
    plugin = subparsers.add_parser('add-plugin', help='install or update backend, patch and model bundles from GitHub')
    plugin.add_argument('repository', metavar='GITHUB_URL', nargs='?')
    plugin.add_argument('--update', action='store_true', help='update one repository or all recorded plugins')
    plugin.add_argument('--ref', help='branch, tag or commit; default: HEAD on install, saved ref on update')
    plugin.set_defaults(func=cmd_plugin)

    subparsers.add_parser(
        "ls", help="list configured models and cache state"
    ).set_defaults(func=cmd_ls)
    install = subparsers.add_parser(
        "install", help="interactively install backends and integrations"
    )
    install.add_argument(
        "--rebuild", action="store_true", help="rebuild selected backends"
    )
    install.add_argument("--service", action="store_true", help="install or repair and start the user service")
    install.add_argument("--version", help="exact version for one managed backend")
    install.add_argument("--yes", "-y", action="store_true", help="accept bundled updates and the newest compatible match without confirmation")
    add_bundled_install_options(install)
    subparsers.add_parser(
        "uninstall", help="stop and remove manager integrations; preserve configuration, models and runtimes"
    ).set_defaults(func=cmd_uninstall)
    info = subparsers.add_parser("info", help="show compact model, GPU and backend cache information")
    info.add_argument("--watch", action="store_true", help="refresh status until interrupted")
    info.add_argument("--interval", type=float, default=1.0, help="status refresh interval in seconds")
    info.add_argument("--json", action="store_true", help="print full status JSON")
    details = info.add_mutually_exclusive_group()
    details.add_argument('--current', action='store_true', help='show selected and loaded model details as JSON')
    details.add_argument('--memory', nargs='*', metavar='NAME', help='show memory and compare saved configuration footprints as JSON')
    details.add_argument('--recalibrate', metavar='NAME', help='reset learned memory profile; resident must be idle')
    details.add_argument('--overhead', action='store_true', help='show measured backend memory overhead')
    info.set_defaults(func=cmd_info)
    subparsers.add_parser(
        "monitor", help="stream backend throughput and cache usage"
    ).set_defaults(func=cmd_monitor)
    crash_logs = subparsers.add_parser(
        "logs", help="show service logs, or collect a kernel failure report"
    )
    crash_logs.add_argument('--kernel', action='store_true', help='collect privileged NVIDIA kernel failure report')
    crash_logs.add_argument('--follow', '-f', action='store_true', help='follow service logs')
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
    crash_logs.set_defaults(func=cmd_logs)
    completion = subparsers.add_parser(
        "add-completions", help="print shell completion setup for sourcing"
    )
    completion.add_argument("shell", choices=("bash",), help="shell syntax to print")
    completion.set_defaults(func=cmd_completion)
    unload = subparsers.add_parser(
        "unload", help="stop a named resident, or the selected resident"
    )
    unload.add_argument("name", nargs="?", help="configured model name")
    unload.add_argument("--instance-id", help="target an exact resident instance")
    unload.add_argument("--json", action="store_true", help="print full JSON response")
    unload.set_defaults(func=cmd_unload)

    offload = subparsers.add_parser("offload", help="release an idle resident using a configured mode")
    offload.add_argument("name", nargs="?", help="configured model name; defaults to selected resident")
    offload.add_argument("--instance-id", help="target an exact resident instance")
    offload.add_argument("--mode", help="configured backend offload mode; defaults to the first")
    offload.add_argument("--json", action="store_true", help="print full JSON response")
    offload.set_defaults(func=cmd_offload)

    edit = subparsers.add_parser("edit", help="edit manager settings or a model's source file")
    edit.add_argument("name", nargs="?", help="model whose declaring file to edit")
    edit.add_argument('--backup', action='store_true', help='keep a .bak copy (default: off)')
    edit.set_defaults(func=cmd_edit)
    migrate = subparsers.add_parser("migrate-config", help="update catalog and patch selections")
    migrate.add_argument('--backup', action='store_true', help='keep configuration backups (default: off)')
    migrate.set_defaults(func=cmd_migrate_config)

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
        help="Argument token forwarded to inference-manager load; repeat per token",
    )
    livecodebench.add_argument(
        "--harness-model",
        help="Model name passed to LiveCodeBench instead of the inference-manager model name",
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
        help="Argument token forwarded to inference-manager load; repeat per token",
    )
    terminal_bench.add_argument(
        "--harness-model",
        help="Model name passed to Terminal-Bench instead of the inference-manager model name",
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
        + "\n\nUnknown options are forwarded to `inference-manager load`.",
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

    groups = {
        'Models': ('load', 'unload', 'offload', 'pull', 'rm'),
        'Information and monitoring': ('ls', 'info', 'monitor', 'logs'),
        'Manager and setup': ('serve', 'reload', 'install', 'uninstall', 'edit', 'add-plugin', 'add-completions', 'migrate-config'),
        'Benchmarks and profiling': ('benchmark', 'profile', 'eval'),
    }
    choices = {action.dest: action for action in subparsers._choices_actions}
    for title, names in groups.items():
        parser.add_argument_group(title)._group_actions.extend(choices[name] for name in names)
    subparsers._choices_actions.clear()
    subparsers.help = argparse.SUPPRESS
    return parser


# audit: purpose=cli.dispatch; effects=filesystem,network,process,state,terminal,unknown; role=entrypoint
def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "__complete":
        return print_completions(argv[1:])
    if argv and argv[0] == "install":
        return cmd_install(argv[1:])
    if argv and argv[0] == "profile":
        from inference_manager.cli import profile

        return profile.main(argv[1:], prog="inference-manager profile")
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
