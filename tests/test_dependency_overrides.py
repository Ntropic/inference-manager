import tomllib
import subprocess
from types import SimpleNamespace

import pytest

from inference_manager import dependencies, runtime
from inference_manager.monkey_patches import patch_overrides


@pytest.mark.parametrize('other_error,actual', [('', '2'), ('The package `engine` requires `other==1`, but `2` is installed', '2'), ('unexpected check failure', '2'), ('', '1')])
def test_override_verification_only_accepts_recorded_conflicts(tmp_path, monkeypatch, other_error, actual):
    monkeypatch.setattr(dependencies, 'installed_versions', lambda *a, **kw: {'dep': actual})
    output = 'Checked 3 packages in 1ms\nFound ' + str(1 + bool(other_error)) + ' incompatibilities\nThe package `engine` requires `dep[gpu]==1`, but `2` is installed\n' + other_error
    monkeypatch.setattr(dependencies.subprocess, 'run', lambda *a, **kw: subprocess.CompletedProcess(a[0], 1, '', output))
    if other_error or actual != '2':
        with pytest.raises(RuntimeError):
            dependencies.verify_overridden_dependencies(tmp_path, {'dep[gpu]': '==2'}, {}, 'uv')
    else:
        dependencies.verify_overridden_dependencies(tmp_path, {'dep[gpu]': '==2'}, {}, 'uv')


def test_patch_override_validation_and_resolution(tmp_path, monkeypatch):
    patch = tmp_path / 'patch_test.py'
    patch.write_text("TARGET_PACKAGES = {'engine':'1', 'dep':'2'}\nDEPENDENCY_OVERRIDES = {'dep[gpu]':'2'}\n")
    overrides = {}
    constraints, origins = dependencies.patch_constraints([('model', {patch: tmp_path})], overrides=overrides)
    assert overrides == {'dep[gpu]': '==2'}
    project = tmp_path / 'project'
    project.mkdir()
    original = '[project]\nname="demo"\nversion="1"\ndependencies=["engine==1", "dep==1"]\n[tool.uv]\npackage=false\n[tool.inference-manager]\npackage="engine"\n'
    (project / 'pyproject.toml').write_text(original)
    (project / 'uv.lock').write_text('version=1\n')
    calls = []
    monkeypatch.setattr(runtime, '_run', lambda command, **kwargs: calls.append(command))
    result, _, metadata = dependencies._resolve_recipe(SimpleNamespace(NAME='engine'), project,
        tmp_path / 'resolved', {}, 'uv', constraints, origins, overrides=overrides)
    manifest = tomllib.loads((result / 'pyproject.toml').read_text())
    assert manifest['tool']['uv']['override-dependencies'] == ['dep[gpu]==2']
    assert 'dep==2' in calls[0] and 'dep==1,==2' not in calls[0]
    assert metadata['dependency_overrides'] == overrides
    assert (project / 'pyproject.toml').read_text() == original
    dependencies.check_versions(metadata['requirements'], {'engine': '1', 'dep': '2'})
    with pytest.raises(RuntimeError):
        dependencies.check_versions(metadata['requirements'], {'engine': '1', 'dep': '1'})
    patch.write_text("TARGET_PACKAGES = {'dep':'1'}\nDEPENDENCY_OVERRIDES = {'dep':'2'}\n")
    with pytest.raises(ValueError, match='must match'):
        patch_overrides(patch)


def test_overrides_do_not_erase_other_patch_constraints(tmp_path):
    paths = []
    for index, version in enumerate(('1', '2')):
        path = tmp_path / f'patch_{index}.py'
        path.write_text(f'TARGET_PACKAGES = {{"dep": "{version}"}}\nDEPENDENCY_OVERRIDES = {{"dep": "{version}"}}\n')
        paths.append(('model', {path: tmp_path}))
    overrides = {}
    requirements, _ = dependencies.patch_constraints(paths, overrides=overrides)
    assert requirements == overrides
    with pytest.raises(RuntimeError):
        dependencies.check_versions(requirements, {'dep': '2'})
