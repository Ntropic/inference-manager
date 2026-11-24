from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from inference_manager import runtime


def plugin(tmp_path, name="fake"):
    project = tmp_path / "plugins" / name
    project.mkdir(parents=True)
    (project / "pyproject.toml").write_text(
        f'[project]\nname = "{name}"\nversion = "0.0.1"\nrequires-python = ">=3.12"\ndependencies = []\n'
    )
    (project / "uv.lock").write_text("version = 1\n")
    return SimpleNamespace(
        NAME=name,
        __file__=str(project / "__init__.py"),
        install_runtime=lambda _runtime, source, _env: source.mkdir(),
        verify_runtime=lambda *_args: None,
    )


def environment(tmp_path):
    return {"INFERENCE_MANAGER_DATA_DIR": str(tmp_path / "data"), "PATH": os.defpath}


@pytest.fixture
def fake_uv(monkeypatch):
    calls = []
    monkeypatch.setattr(runtime.shutil, "which", lambda *_args, **_kwargs: "/tools/uv")

    def run(command, *, env, cwd):
        calls.append((command, dict(env), cwd))
        if command[1] == "sync":
            target = Path(env["UV_PROJECT_ENVIRONMENT"])
            executable = runtime.python_executable(target)
            executable.parent.mkdir(parents=True)
            executable.touch()
            (target / "pyvenv.cfg").write_text("include-system-site-packages = false\n")

    monkeypatch.setattr(runtime, "_run", run)
    return calls


def test_activation_follows_verification_and_retains_rollback(tmp_path, fake_uv):
    backend = plugin(tmp_path)
    env = environment(tmp_path)
    root = tmp_path / "data/runtimes/fake"
    seen = []

    def verify(target, source, child):
        assert target.is_dir() and source.is_dir()
        assert target.name == source.name
        seen.append(
            json.loads((root / "current.json").read_text())
            if (root / "current.json").exists()
            else None
        )
        assert child["VIRTUAL_ENV"] == str(target)

    backend.verify_runtime = verify
    first = runtime.install_backend(backend, tmp_path, env)
    assert seen == [None]
    # Existing generations keep their ownership files and remain upgradeable.
    for directory in (root, tmp_path / "data/sources/fake"):
        owner = directory / ".inference-manager-installation.json"
        owner.rename(directory / ".llm-control-installation.json")
    second = runtime.install_backend(backend, tmp_path, env)
    assert not (root / ".inference-manager-installation.json").exists()
    assert seen[-1]["active"]["runtime"] == first["runtime"]
    marker = json.loads((root / "current.json").read_text())
    assert marker["active"]["runtime"] == second["runtime"]
    assert marker["previous"]["runtime"] == first["runtime"]
    assert runtime.python_executable(Path(first["runtime"])).is_file()
    rolled_back = runtime.rollback_backend(backend, tmp_path, env)
    assert rolled_back["runtime"] == first["runtime"]
    assert (
        runtime.rollback_backend(backend, tmp_path, env)["runtime"] == second["runtime"]
    )
    (root / ".inference-manager-installation.json").write_text(
        '{"format":1,"backend":"unrelated","kind":"runtime"}'
    )
    with pytest.raises(runtime.RuntimeInstallError, match="another backend"):
        runtime._claim(root, backend.NAME, "runtime")


def test_failed_install_and_failed_rollback_preserve_active_generation(
    tmp_path, fake_uv
):
    backend = plugin(tmp_path)
    env = environment(tmp_path)
    first = runtime.install_backend(backend, tmp_path, env)
    second = runtime.install_backend(backend, tmp_path, env)
    marker = tmp_path / "data/runtimes/fake/current.json"
    original = marker.read_bytes()

    def fail(*_args):
        raise RuntimeError("incompatible custom node dependency")

    backend.verify_runtime = fail
    with pytest.raises(RuntimeError, match="custom node"):
        runtime.install_backend(backend, tmp_path, env)
    assert marker.read_bytes() == original
    assert not marker.with_name(".install-lock").exists()
    with pytest.raises(RuntimeError, match="custom node"):
        runtime.rollback_backend(backend, tmp_path, env)
    assert marker.read_bytes() == original
    assert Path(first["runtime"]).is_dir() and Path(second["runtime"]).is_dir()


def test_dependency_failure_never_activates_first_generation(
    tmp_path, fake_uv, monkeypatch
):
    backend = plugin(tmp_path)
    monkeypatch.setattr(
        runtime,
        "_run",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("lock mismatch")),
    )
    with pytest.raises(RuntimeError, match="lock mismatch"):
        runtime.install_backend(backend, tmp_path, environment(tmp_path))
    assert not (tmp_path / "data/runtimes/fake/current.json").exists()


def test_external_installations_are_preserved_until_caller_selects_new_runtime(
    tmp_path, fake_uv
):
    backend = plugin(tmp_path)
    external_runtime = tmp_path / "external-runtime"
    external_source = tmp_path / "external-source"
    external_runtime.mkdir()
    external_source.mkdir()
    (external_runtime / "keep").write_text("runtime")
    (external_source / "custom-node").write_text("user source")
    env = {
        **environment(tmp_path),
        "INFERENCE_MANAGER_FAKE_RUNTIME_DIR": str(external_runtime),
        "INFERENCE_MANAGER_FAKE_SOURCE_DIR": str(external_source),
    }
    seen = []
    backend.install_runtime = lambda _target, source, child: (
        source.mkdir(),
        seen.append(dict(child)),
    )
    result = runtime.install_backend(backend, tmp_path, env)
    assert list(external_runtime.iterdir()) == [external_runtime / "keep"]
    assert list(external_source.iterdir()) == [external_source / "custom-node"]
    assert seen[0]["INFERENCE_MANAGER_FAKE_PREVIOUS_RUNTIME_DIR"] == str(external_runtime)
    assert seen[0]["INFERENCE_MANAGER_FAKE_PREVIOUS_SOURCE_DIR"] == str(external_source)
    assert runtime.runtime_environment(backend, tmp_path, env)[
        "INFERENCE_MANAGER_FAKE_RUNTIME_DIR"
    ] == str(external_runtime)
    selected = runtime.runtime_environment(
        backend, tmp_path, {**env, **result["environment_updates"]}
    )
    assert selected["INFERENCE_MANAGER_FAKE_RUNTIME_DIR"] == result["runtime"]
    rollback = runtime.rollback_backend(
        backend, tmp_path, {**env, **result["environment_updates"]}
    )
    assert rollback["runtime"] == str(external_runtime)
    assert rollback["no_python_env"] is True
    assert len([call for call in fake_uv if call[0][1:3] == ["pip", "check"]]) == 1


def test_unowned_default_location_is_never_claimed(tmp_path, fake_uv):
    backend = plugin(tmp_path)
    external = tmp_path / "data/runtimes/fake"
    external.mkdir(parents=True)
    (external / "important").write_text("keep")
    with pytest.raises(runtime.RuntimeInstallError, match="external installation"):
        runtime.install_backend(backend, tmp_path, environment(tmp_path))
    assert list(external.iterdir()) == [external / "important"]


def test_uv_projects_and_child_python_paths_are_independent(tmp_path, fake_uv):
    first, second = plugin(tmp_path, "one"), plugin(tmp_path, "two")
    manager = tmp_path / "manager"
    manager_bin = runtime.python_executable(manager).parent
    env = {
        **environment(tmp_path),
        "VIRTUAL_ENV": str(manager),
        "PYTHONPATH": str(manager / "site-packages"),
        "PYTHONHOME": str(manager),
        "UV_PROJECT_ENVIRONMENT": str(manager),
        "PATH": str(manager_bin) + os.pathsep + os.defpath,
    }
    one = runtime.install_backend(first, tmp_path, env)
    two = runtime.install_backend(second, tmp_path, env)
    syncs = [call for call in fake_uv if call[0][1] == "sync"]
    assert len(syncs) == 2
    for command, child, _cwd in syncs:
        assert "--frozen" in command and "--no-install-project" in command
        assert "PYTHONPATH" not in child and "PYTHONHOME" not in child
        assert str(manager_bin) not in child["PATH"].split(os.pathsep)
        assert child["UV_PROJECT_ENVIRONMENT"] != str(manager)
    assert (
        syncs[0][0][syncs[0][0].index("--project") + 1]
        != syncs[1][0][syncs[1][0].index("--project") + 1]
    )
    assert one["runtime"] != two["runtime"]
    assert env["PYTHONPATH"] == str(manager / "site-packages")


def test_recipe_selection_is_plugin_owned(tmp_path, fake_uv):
    backend = plugin(tmp_path)
    alternate = tmp_path / "alternate"
    alternate.mkdir()
    (alternate / "pyproject.toml").touch()
    (alternate / "uv.lock").touch()
    backend.runtime_project = lambda _env: alternate
    runtime.install_backend(backend, tmp_path, environment(tmp_path))
    assert fake_uv[0][0][fake_uv[0][0].index("--project") + 1] == str(alternate)


def test_native_only_install_requires_explicit_plugin_optout(tmp_path, fake_uv):
    backend = plugin(tmp_path)
    with pytest.raises(
        runtime.RuntimeInstallError, match="requires a Python environment"
    ):
        runtime.install_backend(
            backend, tmp_path, environment(tmp_path), no_python_env=True
        )
    backend.NO_PYTHON_ENV = True
    result = runtime.install_backend(
        backend, tmp_path, environment(tmp_path), no_python_env=True
    )
    assert result["no_python_env"] is True
    assert fake_uv == []


def test_unsupported_platform_rejected_before_writing_but_external_launch_retained(
    tmp_path, fake_uv
):
    backend = plugin(tmp_path)
    backend.SUPPORTED_OS = ("unavailable-platform",)
    env = environment(tmp_path)
    with pytest.raises(runtime.RuntimeInstallError, match="unsupported"):
        runtime.install_backend(backend, tmp_path, env)
    assert not (tmp_path / "data").exists()
    assert runtime.runtime_environment(backend, tmp_path, env)["PATH"] == os.defpath


def test_plugin_activation_switches_native_executables_and_rollback(tmp_path, fake_uv):
    backend = plugin(tmp_path)
    backend.activate_environment = lambda target, _source, env: {
        **env,
        "NATIVE_BINARY": str(target / "native"),
    }
    env = {**environment(tmp_path), "NATIVE_BINARY": "/external/native"}
    first = runtime.install_backend(backend, tmp_path, env)
    second = runtime.install_backend(backend, tmp_path, env)
    assert runtime.runtime_environment(backend, tmp_path, env)["NATIVE_BINARY"] == str(
        Path(second["runtime"]) / "native"
    )
    runtime.rollback_backend(backend, tmp_path, env)
    assert runtime.runtime_environment(backend, tmp_path, env)["NATIVE_BINARY"] == str(
        Path(first["runtime"]) / "native"
    )


def test_entry_native_override_wins_activation_and_resolver_reentry(tmp_path, fake_uv):
    backend = plugin(tmp_path)
    backend.activate_environment = lambda target, _source, env: {
        **env,
        "NATIVE_BINARY": str(target / "native"),
    }
    env = {**environment(tmp_path), "NATIVE_BINARY": "/legacy/native"}
    runtime.install_backend(backend, tmp_path, env)
    selected = runtime.runtime_environment(
        backend, tmp_path, env, overrides={"NATIVE_BINARY": "/entry/native"}
    )
    assert selected["NATIVE_BINARY"] == "/entry/native"
    assert (
        runtime.runtime_environment(backend, tmp_path, selected)["NATIVE_BINARY"]
        == "/entry/native"
    )


def test_install_lock_prevents_concurrent_generation_changes(tmp_path, fake_uv):
    backend = plugin(tmp_path)
    runtime.install_backend(backend, tmp_path, environment(tmp_path))
    root = tmp_path / "data/runtimes/fake"
    marker = (root / "current.json").read_bytes()
    with (
        runtime._installation_lock(root),
        pytest.raises(runtime.RuntimeInstallError, match="another installation"),
    ):
        runtime.install_backend(backend, tmp_path, environment(tmp_path))
    assert (root / "current.json").read_bytes() == marker


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not installed")
def test_real_offline_uv_environment_remains_executable_after_activation(tmp_path):
    backend = plugin(tmp_path)
    backend.PYTHON_VERSION = sys.executable
    project = Path(backend.__file__).parent
    (project / "uv.lock").unlink()
    env = {
        **os.environ,
        **environment(tmp_path),
        "PATH": os.environ.get("PATH", os.defpath),
        "UV_CACHE_DIR": str(tmp_path / "uv-cache"),
        "UV_OFFLINE": "1",
    }
    subprocess.run(
        [
            shutil.which("uv"),
            "lock",
            "--project",
            str(project),
            "--python",
            sys.executable,
            "--offline",
        ],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    def verify(target, _source, child):
        actual = subprocess.check_output(
            [
                str(runtime.python_executable(target)),
                "-c",
                "import sys; print(sys.prefix)",
            ],
            env=child,
            text=True,
        ).strip()
        assert Path(actual) == target

    backend.verify_runtime = verify
    result = runtime.install_backend(backend, tmp_path, env)
    active = runtime.runtime_environment(backend, tmp_path, env)
    verify(Path(result["runtime"]), Path(result["source"]), active)


@pytest.mark.skipif(shutil.which('uv') is None, reason='uv is not installed')
def test_real_resolver_preserves_lock_with_patch_bounds_pins_and_safe_rollback(tmp_path, monkeypatch):
    from zipfile import ZipFile
    from inference_manager import dependencies

    wheels = tmp_path / 'local wheels'
    wheels.mkdir()
    for package, versions in {'sample_extra': ('1.0', '2.0'), 'sample_tracing': ('1.0b1',), 'sample_helper': ('1.0', '2.0'), 'sample_engine': ('1.0', '1.1', '2.0', '2.1rc1')}.items():
        for version in versions:
            with ZipFile(wheels / f'{package}-{version}-py3-none-any.whl', 'w') as archive:
                metadata = f'Metadata-Version: 2.1\nName: {package}\nVersion: {version}\n'
                if package == 'sample_engine':
                    metadata += 'Requires-Dist: sample-helper==' + ('1.0' if version.startswith('1') else '2.0') + '\n'
                    metadata += 'Requires-Dist: sample-tracing==1.0b1\n'
                directory = f'{package}-{version}.dist-info'
                archive.writestr(directory + '/METADATA', metadata)
                archive.writestr(directory + '/WHEEL', 'Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n')
                archive.writestr(directory + '/RECORD', '')
    backend = plugin(tmp_path)
    backend.PYTHON_VERSION = sys.executable
    project = Path(backend.__file__).parent
    manifest = project / 'pyproject.toml'
    manifest.write_text(manifest.read_text().replace('dependencies = []', 'dependencies = ["sample-engine==1.0", "sample-extra==1.0"]') +
                        '\n[tool.inference-manager]\npackage = "sample-engine"\n')
    env = {**os.environ, **environment(tmp_path), 'PATH': os.environ.get('PATH', os.defpath), 'UV_CACHE_DIR': str(tmp_path / 'cache'),
           'UV_OFFLINE': '1', 'UV_NO_INDEX': '1', 'UV_FIND_LINKS': str(wheels)}
    (project / 'uv.lock').unlink()
    subprocess.run([shutil.which('uv'), 'lock', '--project', str(project), '--python', sys.executable], env=env, check=True)
    # A compatible newer dependency exists, but relaxing a bound must retain its lock.
    manifest.write_text(manifest.read_text().replace('sample-extra==1.0', 'sample-extra>=1.0'))
    original = {path.name: path.read_bytes() for path in (manifest, project / 'uv.lock')}
    bound = tmp_path / 'patch_bounds.py'
    bound.write_text("TARGET_PACKAGES = {'sample-helper': '<2'}\n")
    monkeypatch.setattr(dependencies, 'catalog_patch_groups', lambda *_: [('example@plain', {bound: tmp_path})])
    first = runtime.install_backend(backend, tmp_path, env)
    assert first['version'] == '1.0'  # Preserve the compatible lock despite newer releases.
    assert 'sample-extra==1.0' in (Path(first['runtime']) / 'requirements.lock').read_text()
    bound.write_text("TARGET_PACKAGES = {'sample-helper': '>=2'}\n")
    second = runtime.install_backend(backend, tmp_path, env)
    assert second['version'] == '2.0'  # Prerelease 2.1rc1 is excluded.
    assert 'sample-extra==1.0' in (Path(second['runtime']) / 'requirements.lock').read_text()
    marker = tmp_path / 'data/runtimes/fake/current.json'
    original_marker = marker.read_bytes()
    with pytest.raises(RuntimeError, match='sample-helper'):
        runtime.rollback_backend(backend, tmp_path, env)
    assert marker.read_bytes() == original_marker
    bound.write_text("TARGET_PACKAGES = {'sample-helper': '<2'}\n")
    assert runtime.rollback_backend(backend, tmp_path, env)['version'] == '1.0'
    pinned = runtime.install_backend(backend, tmp_path, {**env, 'INFERENCE_MANAGER_FAKE_VERSION': '1.0'})
    assert pinned['version'] == '1.0'
    original_marker = marker.read_bytes()
    with pytest.raises(RuntimeError, match='Compatibility requirements'):
        runtime.install_backend(backend, tmp_path, {**env, 'INFERENCE_MANAGER_FAKE_VERSION': '2.0'})
    assert marker.read_bytes() == original_marker
    assert 'sample-engine==1.0' in (Path(pinned['runtime']) / 'requirements.lock').read_text()
    assert all((project / name).read_bytes() == content for name, content in original.items())
    # Alternative patches must not intersect mutually exclusive backend ranges.
    alternatives = tmp_path / 'patch variants'
    alternatives.mkdir()
    for name, targets in {'old': {'sample-engine': '<2', 'sample-helper': '<2'},
                          'new': {'sample-engine': '>=2', 'sample-helper': '>=2'}}.items():
        (alternatives / f'patch_{name}.py').write_text(f'TARGET_PACKAGES = {targets!r}\nPATCH_VERSION = "1"\n')
    group = {path: alternatives for path in sorted(alternatives.glob('*.py'))}
    catalog_reads = []
    def catalog(*args):
        catalog_reads.append(args)
        return [('example@plain', group)]
    monkeypatch.setattr(dependencies, 'catalog_patch_groups', catalog)
    retained = runtime.install_backend(backend, tmp_path, env)
    assert retained['version'] == '1.0'  # A newer patch alternative must not force an upgrade.
    assert len(catalog_reads) == 2  # One snapshot for resolution, one for final verification.
    pinned_variant = runtime.install_backend(backend, tmp_path, {**env, 'INFERENCE_MANAGER_FAKE_VERSION': '1.0'})
    assert pinned_variant['version'] == '1.0'
    # Ordinary environment selection must never invoke resolution.
    monkeypatch.setattr(dependencies, 'resolve_recipe', lambda *_: pytest.fail('resolved on launch'))
    runtime.runtime_environment(backend, tmp_path, env)
