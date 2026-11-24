import importlib
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from inference_manager import bundled
from inference_manager.backends import load_backends
from inference_manager.cli import main
from inference_manager.config import install_config_dir


def put(root, name, text):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_updates_preserve_custom_entries_and_backup_replacements(tmp_path, monkeypatch):
    source, target = tmp_path / 'source', tmp_path / 'home'
    put(source, 'backends/demo/__init__.py', 'new backend')
    put(source, 'models/demo.yaml', 'backend_defaults: {demo: {args: {new: true}}}\nmodels: {shipped: {backend: demo, args: {value: 2}, variants: {mtp: {args: {n: 3}}}}}')
    put(source, 'monkey_patches/demo/patch_base.py', 'new patch')
    put(target, 'backends/demo/__init__.py', 'old backend')
    put(target, 'backends/custom/__init__.py', 'custom backend')
    custom_models = put(target, 'models/custom/old.yaml', 'backend_defaults: {demo: {args: {old: true}}}\nmodels: {shipped: {backend: demo, args: {value: 1}, variants: {mine: {load_target: ./mine}, mtp: {args: {n: 1}}}}, custom: {backend: demo, load_target: ./custom}}')
    put(target, 'monkey_patches/demo/patch_base.py', 'old patch')
    put(target, 'monkey_patches/demo/patch_custom.py', 'custom patch')
    env = put(target, '.env', 'SECRET=preserved\n')
    config = put(target, 'config.yaml', 'default_model: custom\n')
    put(target, 'runtimes/demo/weights', 'untouched')
    monkeypatch.setattr(bundled, '_validate_bundle', lambda *_: None)

    result = bundled.update_bundled(target, source, set(bundled.KINDS), keep_backup=True)
    backup = Path(result['backup'])
    assert (backup / 'backends/demo/__init__.py').read_text() == 'old backend'
    assert (target / 'backends/demo/__init__.py').read_text() == 'new backend'
    assert (target / 'backends/custom/__init__.py').read_text() == 'custom backend'
    assert (target / 'monkey_patches/demo/patch_custom.py').read_text() == 'custom patch'
    assert yaml.safe_load(custom_models.read_text())['models'] == {'custom': {'backend': 'demo', 'load_target': './custom'}}
    merged = yaml.safe_load((target / 'models/demo.yaml').read_text())
    assert merged['backend_defaults'] == {'demo': {'args': {'new': True}}}
    assert merged['models']['shipped']['args'] == {'value': 2}
    assert merged['models']['shipped']['variants'] == {
        'mine': {'load_target': str(target / 'models/custom/mine')}, 'mtp': {'args': {'n': 3}}}
    assert env.read_text() == 'SECRET=preserved\n'
    assert config.read_text() == 'default_model: custom\n'
    assert (target / 'runtimes/demo/weights').read_text() == 'untouched'
    assert bundled.update_bundled(target, source, set(bundled.KINDS))['updated'] == 0


def test_component_opt_out_and_retired_owned_files(tmp_path, monkeypatch):
    source, target = tmp_path / 'source', tmp_path / 'home'
    target.mkdir()
    put(source, 'backends/demo/__init__.py', 'old')
    obsolete = put(source, 'backends/demo/old.py', 'old helper')
    custom = put(source, 'backends/demo/edited.py', 'original')
    monkeypatch.setattr(bundled, '_validate_bundle', lambda *_: None)
    bundled.update_bundled(target, source, {'backends'})
    obsolete.unlink()
    custom.unlink()
    put(target, 'backends/demo/edited.py', 'custom edit')
    put(source, 'backends/demo/__init__.py', 'new')
    put(source, 'models/demo.yaml', 'models: {}')
    result = bundled.update_bundled(target, source, {'backends'}, keep_backup=True)
    assert result['retired'] == 1
    assert not (target / 'backends/demo/old.py').exists()
    assert (target / 'backends/demo/edited.py').read_text() == 'custom edit'
    assert not (target / 'models/demo.yaml').exists()
    assert (Path(result['backup']) / 'backends/demo/old.py').read_text() == 'old helper'


@pytest.mark.parametrize('failure', ['validation', 'publication', 'concurrent', 'symlink'])
def test_failed_updates_do_not_overwrite_originals(tmp_path, monkeypatch, failure):
    source, target = tmp_path / 'source', tmp_path / 'home'
    put(source, 'backends/demo/a.py', 'new a')
    put(source, 'backends/demo/b.py', 'new b')
    a = put(target, 'backends/demo/a.py', 'old a')
    b = put(target, 'backends/demo/b.py', 'old b')
    def validate(*_):
        if failure == 'validation':
            raise ValueError('invalid bundle')
        if failure == 'concurrent':
            a.write_text('concurrent edit')
    monkeypatch.setattr(bundled, '_validate_bundle', validate)
    if failure == 'publication':
        replace = os.replace
        def fail_second(src, dst):
            if Path(dst) == b:
                raise OSError('publication failed')
            return replace(src, dst)
        monkeypatch.setattr(bundled.os, 'replace', fail_second)
    if failure == 'symlink':
        (target / 'backends/demo/link.py').symlink_to(source / 'backends/demo/a.py')
    with pytest.raises((ValueError, OSError)):
        bundled.update_bundled(target, source, {'backends'})
    assert a.read_text() == ('concurrent edit' if failure == 'concurrent' else 'old a')
    assert b.read_text() == 'old b'
    assert not (target / 'state/bundled-files.json').exists()


def test_retire_only_equivalent_metadata_delegates(tmp_path, monkeypatch):
    source, target = tmp_path / 'source', tmp_path / 'home'
    base = 'monkey_patches/demo/patch_base.py'
    put(source, base, "TARGET_PACKAGES = {'vllm': '0.29.0'}\nPATCH_VERSION = '2'\ndef apply(): pass\n")
    put(target, base, "TARGET_PACKAGES = {'vllm': '0.28.0'}\nPATCH_VERSION = '1'\ndef apply(): pass\n")
    delegate = "from .patch_base import apply\nTARGET_PACKAGES = {'vllm': '0.29.0'}\nPATCH_VERSION = '1'\n__all__ = ['apply']\n"
    put(target, 'monkey_patches/demo/patch_v029.py', delegate)
    put(target, 'monkey_patches/demo/patch_v_custom.py', delegate + 'def custom(): pass\n')
    put(target, 'monkey_patches/demo/patch_v_last.py', delegate + 'APPLY_LAST = True\n')
    monkeypatch.setattr(bundled, '_validate_bundle', lambda *_: None)
    result = bundled.update_bundled(target, source, {'monkey_patches'})
    assert result['retired'] == 1
    assert not (target / 'monkey_patches/demo/patch_v029.py').exists()
    assert (target / 'monkey_patches/demo/patch_v_custom.py').exists()
    assert (target / 'monkey_patches/demo/patch_v_last.py').exists()


def test_retire_split_sm120_entrypoints_without_receipt(tmp_path, monkeypatch):
    source, target = tmp_path / 'source', tmp_path / 'home'
    replacement = 'monkey_patches/sm120/vllm_pr_59791/patch_vllm_pr_59791.py'
    put(source, replacement, "TARGET_PACKAGES = {'vllm': '0.29.0'}\ndef apply(): pass\n")
    old = 'monkey_patches/sm120/nvfp4_writer/patch_nvfp4_writer.py'
    content = ('"""Linear-scale writer adaptation; equivalent layout fix to vLLM #46329 / issue #50084."""\n'
               'from ..nvfp4_kv_sm120 import patch_nvfp4_kv_sm120 as base\n\n'
               'TARGET_PACKAGES = {"vllm": "0.29.0", "flashinfer-python": "0.6.18"}\n'
               'PATCH_VERSION = "1"\n\n\ndef apply():\n'
               '    import vllm.v1.attention.backends.flashinfer as flashinfer\n'
               '    base._patch_writer(flashinfer)\n')
    put(target, old, content)
    custom = put(target, 'monkey_patches/sm120/nvfp4_graphs/patch_nvfp4_graphs.py',
                 'custom modified patch')
    monkeypatch.setattr(bundled, '_validate_bundle', lambda *_: None)
    result = bundled.update_bundled(target, source, {'monkey_patches'})
    assert result['retired'] == 1
    assert not (target / old).exists()
    assert result['backup'] is None
    assert not (target / 'backups').exists()
    assert not list(target.glob('.bundled-*'))
    assert custom.read_text() == 'custom modified patch'


def test_shipped_configuration_validates_on_fresh_install_and_upgrade(tmp_path):
    target = install_config_dir(home=tmp_path, environ={}, components=set(bundled.KINDS))
    original = (target / 'config.yaml').read_bytes()
    assert (target / 'models/vllm/models.yaml').is_file()
    assert bundled.update_bundled(target, Path(__file__).resolve().parents[1] / '.inference-manager', set(bundled.KINDS))['updated'] == 0
    assert (target / 'config.yaml').read_bytes() == original
    offload_patch = target / 'monkey_patches/offloading/stale_shm/patch_stale_shm.py'
    shipped_patch = offload_patch.read_bytes()
    assert b'os.memfd_create' in shipped_patch
    previous_patch = shipped_patch.replace(b'PATCH_VERSION = "3"', b'PATCH_VERSION = "2"', 1)
    assert previous_patch != shipped_patch
    offload_patch.write_bytes(previous_patch)
    install_config_dir(home=tmp_path, environ={}, components={'monkey_patches'})
    assert offload_patch.read_bytes() == shipped_patch
    assert (target / 'config.yaml').read_bytes() == original


def test_refresh_reads_replaced_backend_and_discovers_new_backend(tmp_path, monkeypatch):
    source, target = tmp_path / 'source', tmp_path / 'demo_backends_refresh'
    put(target, '__init__.py', '')
    recipe = "NAME = DISPLAY_NAME = 'demo'\nRESERVED_ARGS = frozenset()\ndef build_command(*a): return []\ndef install_status(*a): return 'old'\ndef install(*a, **kw): return 0\n"
    path = put(target, 'backends/demo.py', recipe)
    # A separate package isolates this reload test from the suite's imported backends.
    monkeypatch.syspath_prepend(str(tmp_path))
    parent = importlib.import_module(target.name)
    parent.__path__ = [str(target / 'backends')]
    assert load_backends(parent)['demo'].install_status() == 'old'
    put(source, 'backends/demo.py', recipe.replace("'old'", "'new'"))
    os.utime(source / 'backends/demo.py', ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns))
    put(source, 'backends/extra.py', recipe.replace("'demo'", "'extra'"))
    monkeypatch.setattr(bundled, '_validate_bundle', lambda *_: None)
    bundled.update_bundled(target, source, {'backends'})
    refreshed = load_backends(parent, refresh=True)
    assert set(refreshed) == {'demo', 'extra'}
    assert refreshed['demo'].install_status() == 'new'


def test_install_prompts_update_then_reload_then_optional_actions(tmp_path, monkeypatch):
    import questionary
    events = []
    put(tmp_path, '.env', 'INFERENCE_MANAGER_BACKEND_API_KEY=secret\n')
    monkeypatch.setattr(main.sys.stdin, 'isatty', lambda: True)
    def checkbox(message, **kwargs):
        events.append('prompt')
        assert all(choice.checked == (choice.value != 'backup') for choice in kwargs['choices'])
        return SimpleNamespace(ask=lambda: list(bundled.KINDS))
    monkeypatch.setattr(questionary, 'checkbox', checkbox)
    def update(*, components, keep_backup):
        assert not keep_backup
        assert components == set(bundled.KINDS)
        events.append('update')
        return tmp_path
    monkeypatch.setattr(main, 'install_config_dir', update)
    def reload(*, refresh):
        assert refresh
        events.append('reload')
        return {'new': object()}
    monkeypatch.setattr(main, 'load_backends', reload)
    def actions(backends, *_):
        assert 'new' in backends
        events.append('actions')
        return set()
    monkeypatch.setattr(main, 'select_install_actions', actions)
    monkeypatch.setattr(main, 'validate_install_env', lambda *_: {})
    monkeypatch.setattr(main, 'validate_models_file', lambda *_: None)
    monkeypatch.setattr(main, 'config_environment', lambda *_: {})
    monkeypatch.setattr(main, 'configure_installation', lambda *_: pytest.fail('no backend selected'))
    monkeypatch.setattr(main, 'restart_user_service', lambda: pytest.fail('must not restart'))
    assert main.cmd_install([]) == 0
    assert events == ['prompt', 'update', 'reload', 'actions']
    monkeypatch.setattr(questionary, 'checkbox', lambda *a, **kw: SimpleNamespace(ask=lambda: None))
    with pytest.raises(SystemExit, match='cancelled before'):
        main.cmd_install([])
    assert events == ['prompt', 'update', 'reload', 'actions']


@pytest.mark.parametrize('screen', ['bundled', 'actions'])
def test_install_selectors_share_questionary_style(tmp_path, monkeypatch, screen):
    import questionary

    monkeypatch.setenv('HOME', str(tmp_path))
    common = questionary.prompts.common
    monkeypatch.setattr(common, 'INDICATOR_UNSELECTED', '○')
    monkeypatch.setattr(common, 'INDICATOR_SELECTED', '●')

    def checkbox(message, **kwargs):
        assert (common.INDICATOR_UNSELECTED, common.INDICATOR_SELECTED) == ('[ ]', '[x]')
        assert kwargs['instruction'] == '(Up/Down move, Space toggle, Enter accept)'
        assert all(choice.checked == (screen == 'bundled' and choice.value != 'backup') for choice in kwargs['choices'])
        return SimpleNamespace(ask=lambda: [])

    monkeypatch.setattr(questionary, 'checkbox', checkbox)
    if screen == 'bundled':
        assert main.select_bundled_updates(set(bundled.KINDS)) == set()
    else:
        assert main.select_install_actions({}, tmp_path, {}) == set()


def test_install_copy_flags_and_unattended_confirmation(tmp_path, monkeypatch):
    monkeypatch.setattr(main.sys.stdin, 'isatty', lambda: False)
    monkeypatch.setattr(main, 'install_config_dir', lambda **_: pytest.fail('no confirmation'))
    with pytest.raises(SystemExit) as exc:
        main.cmd_install(['vllm'])
    assert exc.value.code == 2
    args = main.build_parser().parse_args(['install', '--no-copy-models', '--no-copy-patches'])
    assert args.copy_backends and not args.copy_models and not args.copy_patches
