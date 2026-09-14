from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from inference_manager import plugins
from inference_manager.cli import main as cli


@pytest.fixture
def bundle(tmp_path):
    source = tmp_path / 'repo'
    files = {
        'backends/toy/__init__.py': '''NAME = 'toy'
DISPLAY_NAME = 'Toy'
RESERVED_ARGS = frozenset()
MODEL_KEYS = frozenset({'monkey_patches'})
def build_command(*args, **kwargs): return []
def install_status(*args, **kwargs): return 'source only'
def install(*args, **kwargs): return 0
''',
        'models/toy/chat.yaml': 'models:\n  toy-chat:\n    backend: toy\n    load_target: org/model\n    monkey_patches: [toy]\n',
        'monkey_patches/toy/patch_example.py': "TARGET_PACKAGES = {'toy': '>=1,<2'}\ndef apply(): pass\n",
    }
    for relative, content in files.items():
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    for arguments in (['init', '-q'], ['add', '.'], ['commit', '-qm', 'bundle']):
        subprocess.run(['git', '-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', *arguments], cwd=source, check=True)
    target = tmp_path / 'config'
    target.mkdir()
    (target / 'config.yaml').write_text('autoload: false\n')
    (target / 'models').mkdir()
    env = {**os.environ, 'GIT_CONFIG_COUNT': '1',
           'GIT_CONFIG_KEY_0': f'url.{source.as_uri()}.insteadOf',
           'GIT_CONFIG_VALUE_0': 'https://github.com/acme/bundle.git'}
    return source, target, env


def test_mixed_bundle_installs_validates_and_preserves_local_changes(bundle):
    source, target, env = bundle
    result = plugins.install_github('https://github.com/Acme/Bundle', target, env=env)
    assert result['installed_files'] == 3
    assert (target / 'backends/toy/__init__.py').read_bytes() == (source / 'backends/toy/__init__.py').read_bytes()
    assert set(result['files']) == {'backends/toy/__init__.py', 'models/toy/chat.yaml', 'monkey_patches/toy/patch_example.py'}
    receipt = target / 'state/plugins/acme/bundle.json'
    assert json.loads(receipt.read_text())['commit'] == result['commit']
    assert plugins.install_github('https://github.com/acme/bundle.git', target, env=env)['installed_files'] == 0
    patch = target / 'monkey_patches/toy/patch_example.py'
    patch.write_text(patch.read_text() + '# local edit\n')
    before = receipt.read_bytes()
    with pytest.raises(ValueError, match='conflicts with local content'):
        plugins.install_github('https://github.com/acme/bundle', target, env=env)
    assert receipt.read_bytes() == before and patch.read_text().endswith('# local edit\n')
    assert not (target / '.git').exists() and not (target / 'runtimes').exists()


def test_bundle_validation_and_failed_publication_leave_no_partial_install(bundle, monkeypatch):
    source, target, env = bundle
    # Existing catalog collision is caught by the real shared catalog validator.
    (target / 'models/existing.yaml').write_text('models:\n  toy-chat:\n    backend: toy\n    load_target: old/model\n')
    with pytest.raises(ValueError, match='duplicate model'):
        plugins.install_github('https://github.com/acme/bundle', target, env=env)
    assert not (target / 'backends').exists()
    (target / 'models/existing.yaml').unlink()
    monkeypatch.setattr(plugins, '_write_json', lambda *_: (_ for _ in ()).throw(OSError('disk full')))
    with pytest.raises(OSError, match='disk full'):
        plugins.install_github('https://github.com/acme/bundle', target, env=env)
    assert not (target / 'backends').exists() and not list((target / 'models').iterdir())
    for url in ('https://github.com/acme/bundle/tree/main', 'https://user:token@github.com/acme/bundle',
                'file:///tmp/repository', 'https://github.com/acme/bundle?x=1'):
        with pytest.raises(ValueError, match='expected https'):
            plugins.github_repository(url)
    if os.name != 'nt':
        (source / 'monkey_patches/toy/escape.py').symlink_to('../../../outside.py')
        subprocess.run(['git', 'add', '.'], cwd=source, check=True)
        subprocess.run(['git', '-c', 'user.name=Test', '-c', 'user.email=test@example.invalid',
                        'commit', '-qm', 'invalid link'], cwd=source, check=True)
        with pytest.raises(ValueError, match='symlinks'):
            plugins.install_github('https://github.com/acme/bundle', target, env=env)
        assert not (target / 'monkey_patches').exists()


def test_plugin_cli_prefers_existing_home_even_over_config_env(tmp_path, monkeypatch):
    from inference_manager import config
    home = tmp_path / 'home'
    home.mkdir()
    shipped = tmp_path / 'package/.inference-manager'
    shipped.mkdir(parents=True)
    monkeypatch.setattr(Path, 'home', lambda: home)
    monkeypatch.setattr(config, 'shipped_config_dir', lambda: shipped)
    monkeypatch.setenv('INFERENCE_MANAGER_CONFIG_DIR', str(shipped))
    calls = []
    def install(url, target, **kwargs):
        calls.append((url, target, kwargs['ref'], kwargs['update']))
        if url.endswith('/broken'):
            raise ValueError('local edit')
        return {'installed_files': 0, 'removed_files': 0, 'config_dir': str(target), 'commit': 'abc'}
    monkeypatch.setattr(plugins, 'install_github', install)
    assert cli.completion_candidates(['plugin', '']) == ['install', 'update']
    assert cli.completion_candidates(['plugin', 'install', '--r']) == ['--ref']
    assert cli.main(['plugin', 'install', 'https://github.com/acme/bundle', '--ref', 'v1']) == 0
    installed = home / '.inference-manager'
    installed.mkdir()
    assert cli.main(['plugin', 'install', 'https://github.com/acme/bundle']) == 0
    assert [call[1:] for call in calls] == [(shipped, 'v1', False), (installed, 'HEAD', False)]
    assert cli.main(['plugin', 'update', 'https://github.com/acme/bundle', '--ref', 'v2']) == 0
    assert calls[-1][1:] == (installed, 'v2', True)
    receipts = installed / 'state/plugins/acme'
    receipts.mkdir(parents=True)
    for name in ('broken', 'bundle'):
        (receipts / f'{name}.json').write_text('{}')
    assert cli.main(['plugin', 'update']) == 1
    assert [call[0] for call in calls[-2:]] == ['https://github.com/acme/broken', 'https://github.com/acme/bundle']
    assert all(call[1:] == (installed, None, True) for call in calls[-2:])
    with pytest.raises(SystemExit, match='--ref requires'):
        cli.main(['plugin', 'update', '--ref', 'v3'])


def test_update_tracks_saved_ref_and_recovers_changed_added_and_deleted_files(bundle, monkeypatch):
    source, target, env = bundle
    url = 'https://github.com/acme/bundle'
    subprocess.run(['git', 'checkout', '-qb', 'release'], cwd=source, check=True)
    first = plugins.install_github(url, target, ref='release', env=env)
    receipt = target / 'state/plugins/acme/bundle.json'
    before = receipt.read_bytes()
    model = Path('models/toy/chat.yaml')
    patch = Path('monkey_patches/toy/patch_example.py')
    added = Path('monkey_patches/toy/patch_new.py')
    (source / model).write_text((source / model).read_text().replace('org/model', 'org/new-model'))
    (source / patch).rename(source / added)
    subprocess.run(['git', 'add', '.'], cwd=source, check=True)
    subprocess.run(['git', '-c', 'user.name=Test', '-c', 'user.email=test@example.invalid',
                    'commit', '-qm', 'update bundle'], cwd=source, check=True)
    with pytest.raises(ValueError, match='use plugin update'):
        plugins.install_github(url, target, ref='release', env=env)
    (target / patch).write_text((target / patch).read_text() + '# local edit\n')
    with pytest.raises(ValueError, match='local content'):
        plugins.install_github(url, target, update=True, env=env)
    assert receipt.read_bytes() == before and not (target / added).exists()
    (target / patch).write_bytes((source / added).read_bytes())
    with monkeypatch.context() as context:
        context.setattr(plugins, '_write_json', lambda *_: (_ for _ in ()).throw(OSError('disk full')))
        with pytest.raises(OSError, match='disk full'):
            plugins.install_github(url, target, update=True, env=env)
    assert receipt.read_bytes() == before and not (target / added).exists()
    assert (target / patch).exists() and 'org/model' in (target / model).read_text()
    updated = plugins.install_github(url, target, update=True, env=env)
    assert updated['ref'] == 'release' and updated['commit'] != first['commit']
    assert updated['installed_files'] == 2 and updated['removed_files'] == 1
    assert not (target / patch).exists() and (target / added).exists()
    assert 'org/new-model' in (target / model).read_text()
    assert plugins.install_github(url, target, update=True, env=env)['installed_files'] == 0
    # An explicit commit stays pinned on subsequent updates.
    pinned = plugins.install_github(url, target, ref=first['commit'], update=True, env=env)
    assert pinned['commit'] == first['commit']
    assert plugins.install_github(url, target, update=True, env=env)['commit'] == first['commit']


def test_update_rejects_unrecorded_repositories_and_unsafe_receipt_paths(bundle):
    _, target, env = bundle
    url = 'https://github.com/acme/bundle'
    with pytest.raises(ValueError, match='not installed'):
        plugins.install_github(url, target, update=True, env=env)
    result = plugins.install_github(url, target, env=env)
    receipt = target / 'state/plugins/acme/bundle.json'
    outside = target.parent / 'untouched'
    outside.write_text('keep')
    result['files']['models/../../untouched'] = 'invalid'
    receipt.write_text(json.dumps(result))
    with pytest.raises(ValueError, match='invalid plugin path'):
        plugins.install_github(url, target, update=True, env=env)
    assert outside.read_text() == 'keep'
