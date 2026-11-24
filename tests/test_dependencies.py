from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from inference_manager import dependencies


@pytest.mark.parametrize('locked,pin,expected_calls', [
    ('0.29.0', None, ['0.29.0']), ('0.28.0', None, ['0.28.0']),
    ('0.27.0', None, ['0.28.0', '0.29.0']),
    ('0.29.0', '0.28.0', ['0.28.0']), ('0.28.0', '0.29.0', ['0.29.0']),
    ('0.29.0', '0.30.0', []),
])
def test_patch_resolution_prefers_lock_and_skips_conflicting_pins(tmp_path, monkeypatch, locked, pin, expected_calls):
    project = tmp_path / 'project'
    project.mkdir()
    (project / 'pyproject.toml').write_text('[tool.inference-manager]\npackage="vllm"\n')
    (project / 'uv.lock').write_text(f'[[package]]\nname="vllm"\nversion="{locked}"\n')
    catalog = []
    for name in ('first', 'second', 'third'):
        directory = tmp_path / name
        directory.mkdir()
        group = {}
        for version in ('0.28.0', '0.29.0'):
            path = directory / f'patch_{version}.py'
            path.write_text(f'TARGET_PACKAGES = {{"vllm": "{version}"}}\n')
            group[path] = tmp_path
        catalog.append((name, group))
    monkeypatch.setattr(dependencies, 'catalog_patch_groups', lambda *_: catalog)
    calls = []

    def resolve(plugin, project, destination, env, uv, constraints, origins, *, overrides=None):
        pins = constraints['vllm'].split(',')
        assert len(pins) == 1, 'mixed pins must never reach uv'
        version = pins[0].removeprefix('==')
        calls.append(version)
        destination.mkdir()
        (destination / 'version').write_text(version)
        return destination, env, {'package': 'vllm', 'requirements': constraints}

    monkeypatch.setattr(dependencies, '_resolve_recipe', resolve)
    monkeypatch.setattr(dependencies, 'resolved_versions',
                        lambda candidate, *_: {'vllm': (candidate / 'version').read_text()})
    env = {'INFERENCE_MANAGER_VLLM_VERSION': pin} if pin else {}
    args = (SimpleNamespace(NAME='vllm'), project, tmp_path / 'result', tmp_path, env, 'uv')
    if not expected_calls:
        with pytest.raises(RuntimeError, match='no compatible patch/backend combination'):
            dependencies.resolve_recipe(*args)
        assert calls == []
        assert not (tmp_path / 'result').exists()
        return
    destination, _, metadata = dependencies.resolve_recipe(*args)
    assert calls == expected_calls
    assert (destination / 'version').read_text() == expected_calls[-1]
    assert metadata['requirements'] == {'vllm': '==' + expected_calls[-1]}
    import shutil
    shutil.rmtree(destination)
    offered = []
    def choose(versions):
        offered.extend(versions)
        return versions[-1]
    destination, _, _ = dependencies.resolve_recipe(*args, choose_version=choose)
    assert offered == ([pin] if pin else ['0.29.0', '0.28.0'])
    assert (destination / 'version').read_text() == offered[-1]
    shutil.rmtree(destination)
    def cancel(versions):
        raise SystemExit('cancelled')
    with pytest.raises(SystemExit, match='cancelled'):
        dependencies.resolve_recipe(*args, choose_version=cancel)
    assert not destination.exists()


def test_manager_and_tool_groups_share_one_dependency_declaration(tmp_path, monkeypatch):
    project = tmp_path / "pyproject.toml"
    project.write_text('''[project]
dependencies = ["manager-dep==1"]
[dependency-groups]
base = ["tool-dep==2"]
tool = [{include-group = "base"}, "extra-dep==3"]
''')
    monkeypatch.setattr(dependencies, "package_resource", lambda _: project)
    assert dependencies.dependency_group("core") == ["manager-dep==1"]
    assert dependencies.dependency_group("tool") == [
        "manager-dep==1", "tool-dep==2", "extra-dep==3"
    ]
    project.write_text(project.read_text().replace("manager-dep==1", "manager-dep==4"))
    assert dependencies.pinned_versions("tool")["manager-dep"] == "4"


def test_recipe_requirements_preserve_selected_versions_and_wheel_pins(tmp_path):
    project = tmp_path / "pyproject.toml"
    project.write_text('''[project]
dependencies = ["Torch==2.13.0+cu130", "some_package[extra]==1.2", "unpinned>=1", "native-cubin @ https://example.invalid/native_cubin-2.3-py3-none-any.whl"]
''')
    assert dependencies.requirement_versions(dependencies.project_dependencies(project)) == {
        "torch": "2.13.0+cu130", "some-package": "1.2", "native-cubin": "2.3"
    }


def test_versions_and_imports_use_explicit_environment(tmp_path, monkeypatch):
    monkeypatch.setattr(dependencies, "python_executable", lambda _: Path(sys.executable))
    for version in ("1", "2"):
        root = tmp_path / version
        metadata = root / f"example_package-{version}.dist-info"
        metadata.mkdir(parents=True)
        (metadata / "METADATA").write_text(f"Name: example-package\nVersion: {version}\n")
        (root / "native_probe.py").write_text(
            f"import os\nassert os.environ['SELECTED'] == '{version}'\nprint('native import output')\n"
        )
        env = {**os.environ, "PYTHONPATH": str(root), "SELECTED": version}
        dependencies.verify_venv(root, {"example-package": version}, imports=("native_probe",), env=env)
        assert dependencies.installed_versions(Path(sys.executable), ["absent-package"], env=env) == {
            "absent-package": "missing"
        }
        with pytest.raises(RuntimeError, match=f"expected 99, found {version}"):
            dependencies.verify_venv(root, {"example-package": "99"}, env=env)


def test_patch_ranges_are_read_without_imports_and_include_catalog_variants(tmp_path):
    from inference_manager.monkey_patches import patch_requirements

    patches = tmp_path / 'monkey_patches/group'
    patches.mkdir(parents=True)
    (patches / 'first').mkdir()
    (patches / 'second').mkdir()
    first = patches / 'first/patch_first.py'
    first.write_text("TARGET_PACKAGES = {'vllm': '>=0.28,<0.29'}\nraise AssertionError('must not import')\n")
    (patches / 'second/patch_second.py').write_text("TARGET_PACKAGES = {'vllm': '<=0.28.1', 'torch': '>=2.13'}\n")
    (tmp_path / 'models.yaml').write_text('''backend_defaults:
  vllm:
    monkey_patches: [group/first/patch_first.py]
models:
  example:
    backend: vllm
    load_target: org/model
    variants:
      patched:
        monkey_patches: [group]
''')
    required, origins = dependencies.catalog_requirements(tmp_path, 'vllm')
    dependencies.check_versions(required, {'vllm': '0.28.1', 'torch': '2.13.0+cu130'})
    with pytest.raises(RuntimeError, match='vllm'):
        dependencies.check_versions(required, {'vllm': '0.28.2', 'torch': '2.13'})
    assert any('example@patched' in origin for origin in origins['torch'])
    first.write_text("TARGET_PACKAGES = make_requirements()\n")
    with pytest.raises(ValueError, match='literal mapping'):
        patch_requirements(first)


def test_source_release_orders_stable_tags_and_peels_revisions(tmp_path):
    import subprocess
    from inference_manager.runtime import checkout_source

    repository = tmp_path / 'native source'
    repository.mkdir()
    for arguments in (['init', '-q'], ['commit', '--allow-empty', '-qm', 'release'],
                      ['tag', 'v0.4.9'], ['tag', '-am', 'release', 'v0.4.10'], ['tag', 'v0.5.0rc1']):
        subprocess.run(['git', '-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', *arguments],
                       cwd=repository, check=True, capture_output=True)
    commit = subprocess.check_output(['git', '-C', str(repository), 'rev-parse', 'HEAD'], text=True).strip()
    policy = {'package': 'engine', 'repository': str(repository)}
    release = dependencies.source_release(policy, {'engine': '>=0.4,<0.5'}, 'ENGINE', os.environ)
    assert release['version'] == '0.4.10' and release['commit'] == commit
    assert checkout_source(str(repository), release['commit'], tmp_path / 'checkout', env=os.environ) == commit
    assert dependencies.source_release(policy, {'engine': '==0.4.9'}, 'ENGINE', os.environ)['version'] == '0.4.9'
    with pytest.raises(RuntimeError, match='no stable release'):
        dependencies.source_release(policy, {'engine': '<0.4'}, 'ENGINE', os.environ)
    with pytest.raises(RuntimeError, match='no stable release'):
        dependencies.source_release(policy, {'engine': '>=0.4'}, 'ENGINE', {**os.environ, 'ENGINE_COMMIT': 'b' * 40})
