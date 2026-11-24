"""Stage independent backend runtimes and atomically select verified generations."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import uuid
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .config import backend_env_prefix, backend_paths

_OWNERS = (".inference-manager-installation.json", ".llm-control-installation.json")
_CURRENT = "current.json"


class RuntimeInstallError(RuntimeError):
    pass


# audit: purpose=path.resolve; effects=pure; role=shared-helper
def python_executable(runtime: Path) -> Path:
    return runtime / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


# audit: purpose=runtime.install; effects=filesystem,network,process,terminal; role=shared-helper
def checkout_source(
    repository: str, ref: str, source: Path, *, env: Mapping[str, str]
) -> str:
    """Clone a detached source revision into a new staging directory."""
    for command in (
        ["git", "clone", "--no-checkout", "--", repository, str(source)],
        ["git", "-C", str(source), "checkout", "--detach", ref],
    ):
        subprocess.run(command, env=dict(env), check=True)
    return subprocess.run(
        ["git", "-C", str(source), "rev-parse", "HEAD"],
        env=dict(env), check=True, text=True, capture_output=True,
    ).stdout.strip()


# audit: purpose=runtime.install; effects=filesystem; role=shared-helper
def install_adapter(runtime: Path) -> Path:
    """Copy package code for isolated tools without exposing manager packages."""
    adapter = runtime / "adapter"
    shutil.copytree(
        Path(__file__).resolve().parent,
        adapter / "inference_manager",
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".venv"),
    )
    return adapter


# audit: purpose=state.read; effects=filesystem; role=shared-helper
def read_json_object(path: Path) -> dict[str, Any]:
    """Read optional operational state; missing, malformed or non-object is empty."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


# audit: purpose=state.read; effects=filesystem; role=internal
def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeInstallError(f"invalid installation metadata: {path}") from exc
    if not isinstance(value, dict):
        raise RuntimeInstallError(f"invalid installation metadata: {path}")
    return value


# audit: purpose=state.write; effects=filesystem; role=shared-helper
def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


# audit: purpose=state.read; effects=filesystem; role=internal
def _current(root: Path, backend: str) -> dict[str, Any] | None:
    path = root / _CURRENT
    if not path.exists():
        return None
    value = _read_json(path)
    if value.get("format") != 1 or value.get("backend") != backend:
        raise RuntimeInstallError(f"unrecognized runtime selection: {path}")
    for key in ("active", "previous"):
        generation = value.get(key)
        if key == "previous" and generation is None:
            continue
        if not isinstance(generation, dict) or any(
            not isinstance(generation.get(field), str)
            or not Path(generation[field]).is_absolute()
            for field in ("runtime", "source")
        ):
            raise RuntimeInstallError(f"invalid {key} generation: {path}")
    return value


# audit: purpose=runtime.verify; effects=filesystem; role=internal
def _owned(root: Path, backend: str, kind: str) -> bool:
    markers = [root / name for name in _OWNERS if (root / name).exists()]
    return bool(markers) and all(_read_json(marker) == {
        "format": 1,
        "backend": backend,
        "kind": kind,
    } for marker in markers)


# audit: purpose=runtime.verify; effects=filesystem; role=internal
def _available_root(root: Path, backend: str, kind: str) -> bool:
    return not root.exists() or (
        root.is_dir() and (not any(root.iterdir()) or _owned(root, backend, kind))
    )


# audit: purpose=path.resolve; effects=filesystem; role=internal
def _storage_root(selected: Path, default: Path, backend: str, kind: str) -> Path:
    if _available_root(selected, backend, kind):
        return selected
    if selected != default and _available_root(default, backend, kind):
        return default
    raise RuntimeInstallError(
        f"{kind} location contains an external installation: {selected}; "
        f"choose an empty managed {kind} directory before installing"
    )


# audit: purpose=runtime.install; effects=filesystem; role=internal
def _claim(root: Path, backend: str, kind: str) -> None:
    root.mkdir(parents=True, exist_ok=True)
    if any((root / name).exists() for name in _OWNERS):
        if not _owned(root, backend, kind):
            raise RuntimeInstallError(
                f"installation location belongs to another backend: {root}"
            )
        return
    marker = root / _OWNERS[0]
    value = {"format": 1, "backend": backend, "kind": kind}
    try:
        with marker.open("x", encoding="utf-8") as stream:
            json.dump(value, stream)
    except FileExistsError:
        if not _owned(root, backend, kind):
            raise RuntimeInstallError(
                f"installation location belongs to another backend: {root}"
            ) from None


# audit: purpose=runtime.install; effects=filesystem; role=internal
@contextmanager
def _installation_lock(root: Path):
    path = root / ".install-lock"
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise RuntimeInstallError(
            f"another installation holds {path}; remove a stale lock only after confirming its process stopped"
        ) from None
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump({"pid": os.getpid()}, stream)
        yield
    finally:
        path.unlink(missing_ok=True)


# audit: purpose=environment.resolve; effects=filesystem; role=internal
def _isolated_environment(
    env: Mapping[str, str], runtime: Path | None = None
) -> dict[str, str]:
    child = dict(env)
    previous = child.pop("VIRTUAL_ENV", None)
    child.pop("PYTHONPATH", None)
    child.pop("PYTHONHOME", None)
    path = child.get("PATH", os.defpath).split(os.pathsep)
    if previous:
        old_bin = str(python_executable(Path(previous)).parent)
        path = [
            item for item in path if os.path.normcase(item) != os.path.normcase(old_bin)
        ]
    if runtime is not None and python_executable(runtime).is_file():
        binary = str(python_executable(runtime).parent)
        path = [binary, *(item for item in path if item != binary)]
        child["VIRTUAL_ENV"] = str(runtime)
    child["PATH"] = os.pathsep.join(path)
    return child


# audit: purpose=environment.resolve; effects=filesystem,unknown; role=shared-helper
def runtime_environment(
    plugin: Any,
    config_dir: Path,
    env: Mapping[str, str],
    *,
    overrides: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Use a verified generation or retain the explicitly selected external setup."""
    prefix = backend_env_prefix(plugin.NAME)
    child = {**env, **(overrides or {})}
    paths = backend_paths(config_dir, plugin.NAME, child)
    runtime = Path(paths["runtime"])
    marker = _current(runtime, plugin.NAME)
    if marker:
        active = marker["active"]
        runtime = Path(active["runtime"])
        child[f"{prefix}_RUNTIME_DIR"] = str(runtime)
        child[f"{prefix}_SOURCE_DIR"] = active["source"]
        if hook := getattr(plugin, "activate_environment", None):
            child = hook(runtime, Path(active["source"]), child)
    elif child.get(f"{prefix}_RUNTIME_DIR"):
        child[f"{prefix}_RUNTIME_DIR"] = str(runtime)
    # Native entry settings win activation defaults; runtime/source already
    # selected the generation above and must not point back at its parent.
    child.update({
        key: value for key, value in (overrides or {}).items()
        if key not in {f"{prefix}_RUNTIME_DIR", f"{prefix}_SOURCE_DIR"}
    })
    if resolve := getattr(plugin, "resolve_environment", None):
        child = resolve(child, config_dir)
    selected = child.get(f"{prefix}_RUNTIME_DIR")
    return {
        **_isolated_environment(child, Path(selected) if selected else None),
        **{key: child[key] for key in (overrides or {})
           if key in {"PYTHONPATH", "PYTHONHOME"}},
    }


# audit: purpose=environment.resolve; effects=filesystem,unknown; role=shared-helper
def launch_environment(
    plugin: Any,
    config_dir: Path,
    env: Mapping[str, str],
    *,
    paths: Mapping[str, str] | None = None,
    overrides: Mapping[str, str] | None = None,
    gpu_ids=(),
) -> dict[str, str]:
    """Resolve one child environment; native command builders consume this result."""
    from .gpu import DEVICE_ENV_KEYS, device_environment

    child = {**env, **(overrides or {}), "INFERENCE_MANAGER_CONFIG_DIR": str(config_dir)}
    prefix = backend_env_prefix(plugin.NAME)
    child.update({
        f"{prefix}_{kind.upper()}_DIR": value for kind, value in (paths or {}).items()
        if kind in {"runtime", "source"}
    })
    child = runtime_environment(plugin, config_dir, child, overrides=overrides)
    if prepare := getattr(plugin, "prepare_environment", None):
        child = prepare(child)
    visibility = device_environment(child, gpu_ids)
    if gpu_ids:
        for key in DEVICE_ENV_KEYS:
            child.pop(key, None)
    child.update(visibility)
    return child


# audit: purpose=environment.resolve; effects=filesystem; role=internal
def _plugin_environment(plugin, config_dir, env, runtime, source, previous=None):
    prefix = backend_env_prefix(plugin.NAME)
    child = _isolated_environment(env, runtime)
    child.update(
        {
            "INFERENCE_MANAGER_CONFIG_DIR": str(config_dir),
            "INFERENCE_MANAGER_CHILD_ENV_RESOLVED": "1",
            "UV_PROJECT_ENVIRONMENT": str(runtime),
            f"{prefix}_RUNTIME_DIR": str(runtime),
            f"{prefix}_SOURCE_DIR": str(source),
        }
    )
    for kind in ("runtime", "source"):
        key = f"{prefix}_PREVIOUS_{kind.upper()}_DIR"
        child.pop(key, None)
        if previous and previous.get(kind):
            child[key] = str(previous[kind])
    return child


# audit: purpose=process.launch; effects=process,terminal,unknown; role=internal
def _run(command: list[str], *, env: Mapping[str, str], cwd: Path) -> None:
    try:
        subprocess.run(command, env=dict(env), cwd=cwd, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeInstallError(f"runtime command failed: {command[0]}") from exc


# audit: purpose=runtime.verify; effects=filesystem,process,terminal,unknown; role=internal
def _verify(plugin, runtime, source, env, *, uv=None, no_python_env=False):
    if hook := getattr(plugin, "activate_environment", None):
        env = hook(runtime, source, dict(env))
    env = launch_environment(
        plugin,
        Path(env.get("INFERENCE_MANAGER_CONFIG_DIR") or "."),
        env,
        paths={"runtime": str(runtime), "source": str(source)},
    )
    if not no_python_env and uv:
        overrides = read_json_object(runtime / 'resolution.json').get('dependency_overrides', {})
        if overrides:
            from .dependencies import verify_overridden_dependencies
            verify_overridden_dependencies(runtime, overrides, env, uv)
        else:
            _run(
                [uv, "pip", "check", "--python", str(python_executable(runtime))],
                env=env,
                cwd=runtime,
            )
    if plugin.verify_runtime(runtime, source, env) is False:
        raise RuntimeInstallError(f"{plugin.NAME} runtime verification failed")
    from .dependencies import verify_resolution
    verify_resolution(runtime, source, env)


# audit: purpose=runtime.install,runtime.select; effects=filesystem,network,process,terminal,unknown; role=shared-helper
def install_backend(
    plugin: Any,
    config_dir: Path,
    env: Mapping[str, str],
    *,
    rebuild: bool = False,
    no_python_env: bool = False,
    choose_version=None,
) -> dict[str, Any]:
    """Install a new immutable generation; callers persist returned env updates.

    Every explicit install stages anew, including when rebuild is false. Plugin
    code owns source/build/CUDA work. Existing unowned directories are preserved.
    Failed generations remain available for diagnostics and never become active.
    """
    del rebuild
    config_dir = config_dir.resolve()
    supported = getattr(plugin, "SUPPORTED_OS", ("Linux", "Windows", "Darwin"))
    if platform.system() not in supported:
        raise RuntimeInstallError(
            f"{plugin.NAME} installation is unsupported on {platform.system()}"
        )
    if no_python_env and not getattr(plugin, "NO_PYTHON_ENV", False):
        raise RuntimeInstallError(f"{plugin.NAME} requires a Python environment")
    for hook in ("install_runtime", "verify_runtime"):
        if not callable(getattr(plugin, hook, None)):
            raise RuntimeInstallError(f"{plugin.NAME} does not implement {hook}()")
    prefix = backend_env_prefix(plugin.NAME)
    selected = {
        key: Path(value)
        for key, value in backend_paths(config_dir, plugin.NAME, env).items()
    }
    default_env = {
        key: value
        for key, value in env.items()
        if key not in {f"{prefix}_RUNTIME_DIR", f"{prefix}_SOURCE_DIR"}
    }
    defaults = {
        key: Path(value)
        for key, value in backend_paths(config_dir, plugin.NAME, default_env).items()
    }
    roots = {
        key: _storage_root(value, defaults[key], plugin.NAME, key)
        for key, value in selected.items()
    }
    if roots["runtime"] == roots["source"]:
        raise RuntimeInstallError("runtime and source storage directories must differ")
    project = Path(
        plugin.runtime_project(env)
        if hasattr(plugin, "runtime_project")
        else Path(plugin.__file__).parent
    ).resolve()
    uv = shutil.which("uv", path=env.get("PATH"))
    if not no_python_env and uv is None:
        raise RuntimeInstallError("uv is required to install backend environments")
    if not no_python_env and not all(
        (project / name).is_file() for name in ("pyproject.toml", "uv.lock")
    ):
        raise RuntimeInstallError(
            f"backend dependency manifest and lock are required: {project}"
        )
    for kind, root in roots.items():
        _claim(root, plugin.NAME, kind)
    with _installation_lock(roots["runtime"]):
        marker = _current(roots["runtime"], plugin.NAME)
        previous = dict(marker["active"]) if marker else {}
        external = {
            key: str(path)
            for key, path in selected.items()
            if path.is_dir() and path != roots[key]
        }
        if "runtime" in external:
            external["generation"] = "external"
            external["no_python_env"] = not python_executable(
                Path(external["runtime"])
            ).is_file()
        previous.update(external)
        generation = uuid.uuid4().hex
        runtime = roots["runtime"] / "versions" / generation
        source = roots["source"] / "versions" / generation
        runtime.parent.mkdir(exist_ok=True)
        source.parent.mkdir(exist_ok=True)
        child = _plugin_environment(plugin, config_dir, env, runtime, source, previous)
        resolution = {}
        if not no_python_env:
            from .dependencies import resolve_recipe
            project, child, resolution = resolve_recipe(
                plugin, project, runtime.with_name(generation + '.recipe'), config_dir, child, uv,
                choose_version=choose_version,
            )
        elif choose_version is not None:
            choose_version(['native-only recipe'])
        if no_python_env:
            runtime.mkdir()
        else:
            _run(
                [
                    uv,
                    "sync",
                    "--frozen",
                    "--no-dev",
                    "--no-install-project",
                    "--project",
                    str(project),
                    "--python",
                    str(getattr(plugin, "PYTHON_VERSION", "3.12")),
                ],
                env=child,
                cwd=project,
            )
            child = _plugin_environment(
                plugin, config_dir, child, runtime, source, previous
            )
        if resolution:
            resolution['backend'] = plugin.NAME
            _write_json(runtime / 'resolution.json', resolution)
        plugin.install_runtime(runtime, source, child)
        _verify(plugin, runtime, source, child, uv=uv, no_python_env=no_python_env)
        if resolution:
            from .dependencies import installed_versions
            resolution['installed'] = installed_versions(python_executable(runtime), None, env=child, cwd=runtime)
            _write_json(runtime / 'resolution.json', resolution)
            frozen = subprocess.check_output([uv, 'pip', 'freeze', '--python', str(python_executable(runtime))], env=child, text=True)
            (runtime / 'requirements.lock').write_text(frozen, encoding='utf-8')
        active = {
            "generation": generation,
            "runtime": str(runtime),
            "source": str(source),
            "no_python_env": no_python_env,
            **({'version': resolution.get('source', {}).get('version') or resolution['installed'][resolution['package']],
                'recipe': resolution['recipe']} if resolution else {}),
        }
        # An external source alone is useful for copying nodes but is not a
        # complete rollback runtime. Preserve full external selections only.
        rollback = (
            marker["active"]
            if marker
            else (
                external
                if all(key in external for key in ("runtime", "source"))
                else None
            )
        )
        _write_json(
            roots["runtime"] / _CURRENT,
            {
                "format": 1,
                "backend": plugin.NAME,
                "active": active,
                "previous": rollback,
            },
        )
        return {
            "backend": plugin.NAME,
            **active,
            "previous": rollback,
            "environment_updates": {
                f"{prefix}_RUNTIME_DIR": str(roots["runtime"]),
                f"{prefix}_SOURCE_DIR": str(roots["source"]),
            },
        }


# audit: purpose=runtime.select; effects=filesystem,process,terminal,unknown; role=shared-helper
def rollback_backend(
    plugin: Any, config_dir: Path, env: Mapping[str, str]
) -> dict[str, Any]:
    """Verify the retained generation before swapping the active pointer."""
    root = Path(backend_paths(config_dir, plugin.NAME, env)["runtime"])
    if not root.is_dir():
        raise RuntimeInstallError(f"no managed runtime exists: {root}")
    with _installation_lock(root):
        marker = _current(root, plugin.NAME)
        if not marker or not marker.get("previous"):
            raise RuntimeInstallError(
                f"no rollback generation exists for {plugin.NAME}"
            )
        previous = marker["previous"]
        runtime, source = Path(previous["runtime"]), Path(previous["source"])
        child = _plugin_environment(
            plugin, config_dir, env, runtime, source, marker["active"]
        )
        _verify(
            plugin,
            runtime,
            source,
            child,
            uv=shutil.which("uv", path=env.get("PATH")),
            no_python_env=previous.get("no_python_env", False),
        )
        _write_json(
            root / _CURRENT,
            {**marker, "active": previous, "previous": marker["active"]},
        )
        return {
            "backend": plugin.NAME,
            **previous,
            "previous": marker["active"],
            "environment_updates": {},
        }
