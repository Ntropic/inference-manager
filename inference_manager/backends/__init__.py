"""Backend plugin discovery and small shared helpers."""

from __future__ import annotations

import hashlib
import importlib
import json
import pkgutil
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType
from typing import Any

import requests

from ..config import find_config_dir, shipped_config_dir


# audit: purpose=path.resolve; effects=filesystem; role=shared-helper
def backend_directory() -> Path:
    """Select installed plugin sources; use shipped sources for first installation."""
    try:
        selected = find_config_dir()
    except FileNotFoundError:
        selected = shipped_config_dir()
    directory = selected / "backends"
    # Earlier installations stored only catalogs here; installation seeds their code.
    if not any(pkgutil.iter_modules([str(directory)])):
        directory = shipped_config_dir() / "backends"
    return directory


# Preserve the public Python namespace while loading implementation files from config.
__path__ = [str(backend_directory())]


class BackendPluginError(ValueError):
    pass


REQUIRED_HOOKS = (
    "build_command",
    "install_status",
)
OPTIONAL_HOOKS = (
    "install",
    "model_names",
    "busy",
    "apply_load_overrides",
    "validate_record",
    "validate_install_env",
    "prepare_launch",
    "prepare_environment",
    "prepare_request",
    "prepare_native_request",
    "list_workflows",
    "identity_files",
    "wrap_command",
    "parse_log",
    "error_excerpt_from_lines",
    "metrics",
    "info",
    "merge_variant",
    "monitor_line",
    "monitor_snapshot",
    "load_cli_payload",
    "doctor",
    "after_launch",
    "after_stop",
    "offload_modes",
    "offload",
    "resume_offload",
    "profile_requests",
    "profile_metadata",
    "profile_skip_reason",
    "classify_request",
    "submitted_job",
    "job_status",
    "legacy_offload_modes",
    "merge_record",
    "resolve_record_paths",
    "convert_record_patches",
    "migrate_environment",
    "migrate_assets",
    "relocate_config_assets",
    "resolve_environment",
    "runtime_project",
    "install_runtime",
    "verify_runtime",
    "activate_environment",
)

# audit: purpose=config.validate; effects=pure; role=internal
def _validate_plugin(plugin: ModuleType) -> None:
    source = plugin.__name__
    for name in ("NAME", "DISPLAY_NAME"):
        value = getattr(plugin, name, None)
        if not isinstance(value, str) or not value.strip():
            raise BackendPluginError(f"{source}: {name} must be a non-empty string")

    reserved = getattr(plugin, "RESERVED_ARGS", None)
    if not isinstance(reserved, frozenset) or any(
        not isinstance(name, str) or not name or name.startswith("--") or "_" in name
        for name in reserved
    ):
        raise BackendPluginError(
            f"{source}: RESERVED_ARGS must be a frozenset of native argument names"
        )

    for name in REQUIRED_HOOKS:
        if not callable(getattr(plugin, name, None)):
            raise BackendPluginError(f"{source}: missing required hook {name}()")
    for name in OPTIONAL_HOOKS:
        if hasattr(plugin, name) and not callable(getattr(plugin, name)):
            raise BackendPluginError(f"{source}: optional hook {name} must be callable")
    if hasattr(plugin, "install_runtime") != hasattr(plugin, "verify_runtime"):
        raise BackendPluginError(f"{source}: install_runtime() and verify_runtime() must be provided together")
    if not hasattr(plugin, "install_runtime") and not callable(getattr(plugin, "install", None)):
        raise BackendPluginError(f"{source}: missing required hook install() or install_runtime()/verify_runtime()")
    for name in ("MODEL_KEYS", "VARIANT_KEYS"):
        value = getattr(plugin, name, frozenset())
        if not isinstance(value, frozenset) or any(
            not isinstance(key, str) or not key for key in value
        ):
            raise BackendPluginError(
                f"{source}: {name} must be a frozenset of non-empty strings"
            )
    for name in ("OPENAI_API", "MODEL_REQUIRED", "REQUIRE_EXPLICIT_BUDGET", "NO_PYTHON_ENV"):
        if not isinstance(getattr(plugin, name, True), bool):
            raise BackendPluginError(f"{source}: {name} must be a boolean")
    for name in ("RUNTIME_PACKAGES", "RUNTIME_IMPORTS"):
        packages = getattr(plugin, name, ())
        if not isinstance(packages, tuple) or any(
            not isinstance(item, str) or not item for item in packages
        ):
            raise BackendPluginError(
                f"{source}: {name} must be a tuple of package names"
            )
    for name in ("PROFILE_CONCURRENCY_ARG", "MAX_CONTEXT_ARG", "PYTHON_VERSION"):
        if hasattr(plugin, name) and (
            not isinstance(getattr(plugin, name), str)
            or not getattr(plugin, name).strip()
        ):
            raise BackendPluginError(f"{source}: {name} must be a non-empty string")
    for name in ("SUPPORTED_OS", "ACCELERATORS"):
        if not hasattr(plugin, name):
            continue
        choices = getattr(plugin, name)
        if not isinstance(choices, tuple) or not choices or any(
            not isinstance(value, str) or not value.strip() for value in choices
        ):
            raise BackendPluginError(f"{source}: {name} must be a non-empty tuple of names")
    modes = getattr(plugin, "OFFLOAD_MODES", ())
    if not isinstance(modes, tuple) or any(
        not isinstance(mode, str) or not mode.strip() for mode in modes
    ) or len(set(modes)) != len(modes):
        raise BackendPluginError(f"{source}: OFFLOAD_MODES must be a tuple of unique mode names")
    concurrency = getattr(plugin, "DEFAULT_CONCURRENCY", None)
    if concurrency is not None and (
        isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1
    ):
        raise BackendPluginError(f"{source}: DEFAULT_CONCURRENCY must be a positive integer or None")
    columns = getattr(plugin, "PROFILE_COLUMNS", {})
    defaults = getattr(plugin, "PROFILE_DEFAULT_COLUMNS", ())
    if not isinstance(columns, Mapping) or any(
        not isinstance(option, str) or not option for option in columns
    ):
        raise BackendPluginError(f"{source}: PROFILE_COLUMNS must be a mapping")
    if not isinstance(defaults, tuple) or any(
        not isinstance(column, tuple)
        or len(column) != 2
        or any(not isinstance(item, str) or not item for item in column)
        for column in (*columns.values(), *defaults)
    ):
        raise BackendPluginError(
            f"{source}: profile columns must be (field, label) string tuples"
        )
    if hasattr(plugin, "submitted_job") != hasattr(plugin, "job_status"):
        raise BackendPluginError(
            f"{source}: submitted_job() and job_status() must be provided together"
        )

    routes = getattr(plugin, "INTERNAL_ROUTES", frozenset())
    if not isinstance(routes, frozenset) or any(
        not isinstance(route, str) or not route.startswith("/") for route in routes
    ):
        raise BackendPluginError(
            f"{source}: INTERNAL_ROUTES must be a frozenset of absolute paths"
        )
    offload_hooks = ("offload_modes", "offload", "resume_offload")
    if modes or any(hasattr(plugin, name) for name in offload_hooks):
        for name in offload_hooks:
            if not callable(getattr(plugin, name, None)):
                raise BackendPluginError(f"{source}: offloading requires {name}()")


# audit: purpose=catalog.manage; effects=filesystem,state,unknown; role=shared-helper
def load_backends(
    package: str | ModuleType = "inference_manager.backends",
    *, refresh: bool = False,
) -> dict[str, ModuleType]:
    """Import and validate every public module/package in a backend package."""

    parent = importlib.import_module(package) if isinstance(package, str) else package
    if refresh:
        importlib.invalidate_caches()
        for name in list(sys.modules):
            if name.startswith(parent.__name__ + '.'):
                del sys.modules[name]
                child = name[len(parent.__name__) + 1:]
                if '.' not in child:
                    parent.__dict__.pop(child, None)
        if parent.__name__ == __name__:
            parent.__path__ = [str(backend_directory())]
    paths = getattr(parent, "__path__", None)
    if paths is None:
        raise BackendPluginError(f"{parent.__name__} is not a package")
    plugins: dict[str, ModuleType] = {}
    for item in sorted(pkgutil.iter_modules(paths), key=lambda item: item.name):
        if item.name.startswith("_"):
            continue
        plugin = importlib.import_module(f"{parent.__name__}.{item.name}")
        _validate_plugin(plugin)
        plugin._SOURCE_DIGEST = backend_source_digest(plugin)
        if plugin.NAME in plugins:
            raise BackendPluginError(f"duplicate backend name: {plugin.NAME}")
        plugins[plugin.NAME] = plugin
    if not plugins:
        raise BackendPluginError(f"no backend plugins found in {parent.__name__}")
    return plugins


# audit: purpose=identity.hash; effects=filesystem,state; role=shared-helper
def backend_source_digest(plugin: ModuleType) -> str:
    """Hash exact Python source implementing one plugin."""

    if digest := getattr(plugin, "_SOURCE_DIGEST", None):
        return str(digest)
    source = Path(getattr(plugin, "__file__", ""))
    if not source.is_file():
        raise BackendPluginError(f"cannot locate backend source: {plugin.__name__}")
    paths = (
        sorted(source.parent.rglob("*.py"))
        if source.name == "__init__.py"
        else [source]
    )
    digest = hashlib.sha256()
    for path in paths:
        name = str(path.relative_to(source.parent if len(paths) > 1 else path.parent))
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    value = digest.hexdigest()
    plugin._SOURCE_DIGEST = value
    return value


# audit: purpose=process.launch; effects=pure; role=shared-helper
def native_args(
    value: Mapping[str, Any] | str | None,
    *,
    reserved: frozenset[str] = frozenset(),
) -> list[str]:
    """Render models.yaml native arguments without interpreting backend options."""

    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise BackendPluginError("backend arguments must be a JSON object") from exc
    if value is None:
        return []
    if not isinstance(value, Mapping):
        raise BackendPluginError("backend arguments must be a JSON object")

    argv: list[str] = []
    for name, item in value.items():
        if (
            not isinstance(name, str)
            or not name
            or name.startswith("--")
            or "_" in name
        ):
            raise BackendPluginError(
                "backend argument keys must be exact hyphenated names without leading --"
            )
        if name in reserved:
            raise BackendPluginError(f"cannot override manager-owned --{name}")
        flag = f"--{name}"
        for native in item if isinstance(item, (list, tuple)) else [item]:
            if isinstance(native, bool):
                if native:
                    argv.append(flag)
            elif native is not None:
                argv.extend(
                    [
                        flag,
                        str(native)
                        if isinstance(native, (int, float, str))
                        else json.dumps(native),
                    ]
                )
    return argv


# audit: purpose=http.request; effects=network; role=shared-helper
def native_request(
    method: str,
    base_url: str,
    path: str,
    headers: Mapping[str, str] | None = None,
    *,
    timeout: float = 5,
    **kwargs: Any,
) -> requests.Response:
    """Call a private backend route; payload and completion rules stay native."""
    response = requests.request(
        method,
        base_url.rstrip("/") + "/" + path.lstrip("/"),
        headers=dict(headers or {}),
        timeout=timeout,
        **kwargs,
    )
    response.raise_for_status()
    return response


_LABEL_RE = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)="((?:\\.|[^"])*)"')


# audit: purpose=metrics.parse; effects=pure; role=shared-helper
def prometheus_samples(
    text: str,
    metric: str,
    model: str | None = None,
    **required_labels: str,
) -> list[tuple[dict[str, str], float]]:
    samples = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.split("{", 1)[0].split(None, 1)[0] != metric:
            continue
        labels: dict[str, str] = {}
        if "{" in line:
            label_text = line.split("{", 1)[1].split("}", 1)[0]
            for key, value in _LABEL_RE.findall(label_text):
                try:
                    labels[key] = json.loads(f'"{value}"')
                except json.JSONDecodeError:
                    labels[key] = value
        if model is not None and labels.get("model_name", model) != model:
            continue
        if any(labels.get(key) != value for key, value in required_labels.items()):
            continue
        try:
            number = float(line.rsplit(None, 1)[1])
        except (IndexError, ValueError):
            continue
        samples.append((labels, number))
    return samples


# audit: purpose=metrics.aggregate; effects=pure; role=shared-helper
def prometheus_sum(
    text: str,
    metric: str,
    model: str | None = None,
    **required_labels: str,
) -> float:
    return sum(
        value for _, value in prometheus_samples(text, metric, model, **required_labels)
    )


# audit: purpose=metrics.aggregate; effects=pure; role=shared-helper
def prometheus_sum_by_position(
    text: str, metric: str, model: str | None = None
) -> dict[int, float]:
    positions: dict[int, float] = {}
    for labels, value in prometheus_samples(text, metric, model):
        try:
            position = int(labels["position"])
        except (KeyError, ValueError):
            continue
        positions[position] = positions.get(position, 0.0) + value
    return positions


__all__ = [
    "BackendPluginError",
    "backend_source_digest",
    "load_backends",
    "native_args",
    "native_request",
    "prometheus_samples",
    "prometheus_sum",
    "prometheus_sum_by_position",
]
