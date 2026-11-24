import json
import sys
from types import ModuleType

import pytest

from inference_manager.backends.vllm import patches


def test_empty_variant_patch_list_disables_inherited_patches():
    from inference_manager.backends.vllm import merge_variant
    original = {'monkey_patches': ['sm120'], 'launch_env': {}}
    backend = []
    assert merge_variant(original, {'monkey_patches': []})['monkey_patches'] == backend
    assert merge_variant(original, {})['monkey_patches'] == backend + ['sm120']
    assert original['monkey_patches'] == ['sm120']
    assert merge_variant(original, {'inherit_monkey_patches': False})['monkey_patches'] == backend
    assert merge_variant(original, {'monkey_patches': ['sm120/vllm_pr_46329'],
                                   'inherit_monkey_patches': False})['monkey_patches'] == backend + ['sm120/vllm_pr_46329']
    assert merge_variant(original, {'monkey_patches': ['qwen/dflash2']})['monkey_patches'] == backend + ['sm120', 'qwen/dflash2']
    assert merge_variant({}, {}).get('monkey_patches', []) == backend
    assert merge_variant({'monkey_patches': backend}, {})['monkey_patches'] == backend


def test_patch_diagnostics_verifies_split_kv_guard(monkeypatch, capsys):
    monkeypatch.setenv('INFERENCE_MANAGER_PATCH_DIAGNOSTICS', '1')
    monkeypatch.setenv('INFERENCE_MANAGER_DISABLE_NVFP4_SPLIT_KV', '1')
    monkeypatch.setenv('CUDA_LAUNCH_BLOCKING', '1')
    monkeypatch.setattr(patches, 'apply_patch_bundles', lambda *args: None)
    flashinfer = ModuleType('flashinfer')
    prefill = ModuleType('flashinfer.prefill')
    prefill._nvfp4_kv_requires_disabled_split_kv = lambda dtype, device: True
    flashinfer.prefill = prefill
    torch = ModuleType('torch')
    torch.uint8 = 'uint8'
    torch.device = lambda value: value
    for name, module in [('flashinfer', flashinfer), ('flashinfer.prefill', prefill), ('torch', torch)]:
        monkeypatch.setitem(sys.modules, name, module)
    patches.apply_patches([])
    output = json.loads(capsys.readouterr().err.split('] ', 1)[1])
    assert output['cuda_launch_blocking'] == '1'
    assert output['nvfp4_release_guard'] is True
    assert output['nvfp4_split_kv_override'] is False
    prefill._inference_manager_nvfp4_split_kv_shape_scope = True
    with pytest.raises(RuntimeError, match='opt-out verification failed'):
        patches.apply_patches([])
