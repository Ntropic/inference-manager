"""CPU-only guard/planner checks; never import FlashInfer or initialize CUDA."""
from __future__ import annotations

import ast
from functools import wraps
from inspect import unwrap
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import yaml

from inference_manager.monkey_patches import apply_patches, load_module, patch_files

PATCH_ROOT = Path(__file__).resolve().parents[1] / '.inference-manager/monkey_patches'
PATCH = PATCH_ROOT / 'nvfp4/nvfp4_split_kv/patch_nvfp4_split_kv.py'


def _api(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        return function(*args, **kwargs)
    return wrapped


def _nvfp4_kv_requires_disabled_split_kv(dtype, device):
    return dtype in ('uint8', 'float4_e2m1fn_x2')


class Planner:
    device = "cuda"
    @_api
    def plan(self, kv_data_type, head_dim_qk=None, head_dim_vo=None,
             disable_split_kv=False):
        head_dim_vo = head_dim_qk if head_dim_vo is None else head_dim_vo
        if self._backend == 'fa2':
            if not disable_split_kv and _nvfp4_kv_requires_disabled_split_kv(
                    kv_data_type, self.device
                ):
                disable_split_kv = True
        return disable_split_kv

    begin_forward = plan


def _module():
    return SimpleNamespace(
        _nvfp4_kv_requires_disabled_split_kv=_nvfp4_kv_requires_disabled_split_kv,
        BatchPrefillWithPagedKVCacheWrapper=type('Paged', (Planner,), {}),
        BatchPrefillWithRaggedKVCacheWrapper=type('Ragged', (Planner,), {}),
    )


def test_shape_scoped_split_kv_and_version_selection():
    selected = patch_files(['nvfp4/nvfp4_split_kv'], PATCH_ROOT,
                           installed={'vllm': '0.34.0rc1.dev1205+g8d5e012ab', 'flashinfer-python': '0.7.4'})
    assert [path.name for path in selected] == ['patch_nvfp4_split_kv.py']
    patch = load_module(next(iter(selected)), PATCH_ROOT)
    assert patch.PATCH_VERSION == '4'
    module = _module()
    platform = SimpleNamespace(is_device_capability_family=lambda value: value == 120)
    assert patch._patch_split_kv(module, platform) is True
    plan = module.BatchPrefillWithPagedKVCacheWrapper.plan
    assert patch._patch_split_kv(module, platform) is False
    assert module.BatchPrefillWithPagedKVCacheWrapper.plan is plan
    for cls in (module.BatchPrefillWithPagedKVCacheWrapper,
                module.BatchPrefillWithRaggedKVCacheWrapper):
        assert cls.begin_forward is cls.plan
        planner = cls()
        planner._backend = 'fa2'
        for dtype in ('uint8', 'float4_e2m1fn_x2'):
            for qk, vo, guarded in [(64, 64, False), (128, 128, False),
                                    (256, 256, False), (256, None, False),
                                    (512, 256, True), (512, 512, True),
                                    (256, 128, True), (None, None, True), (0, 0, True)]:
                assert planner.plan(dtype, qk, vo) is guarded
                assert planner.begin_forward(dtype, qk, vo, disable_split_kv=True)
        planner._backend = 'other'
        assert planner.plan('uint8', 512, 256) is False
    platform.is_device_capability_family = lambda _: False
    planner._backend = 'fa2'
    assert planner.plan('uint8', 256) is True
    platform.is_device_capability_family = lambda _: pytest.fail('non-FP4 must not query GPU')
    for dtype in ('bfloat16', 'float16', 'float8_e4m3fn'):
        assert planner.plan(dtype, 256) is False
    assert _nvfp4_kv_requires_disabled_split_kv('uint8', 'cuda') is True
    with pytest.raises(RuntimeError, match='no compatible'):
        patch_files(['nvfp4/nvfp4_split_kv'], PATCH_ROOT,
                    installed={'vllm': '0.28.0', 'flashinfer-python': '0.6.16.post3'})


def test_split_kv_opt_out_retains_release_guard(monkeypatch):
    patch = load_module(PATCH, PATCH_ROOT)
    monkeypatch.setenv('INFERENCE_MANAGER_DISABLE_NVFP4_SPLIT_KV', '1')
    monkeypatch.setattr(patch, '_patch_split_kv', lambda *args: pytest.fail('override must not run'))
    monkeypatch.setitem(sys.modules, 'flashinfer.prefill', None)
    patch.apply()
    module = _module()
    for cls in (module.BatchPrefillWithPagedKVCacheWrapper,
                module.BatchPrefillWithRaggedKVCacheWrapper):
        planner = cls()
        planner._backend = 'fa2'
        assert planner.plan('uint8', 256, 256) is True


def test_split_kv_selected_separately_and_public_apply_works(monkeypatch):
    from inference_manager import monkey_patches

    config = yaml.safe_load((PATCH_ROOT.parent / 'models/vllm/models.yaml').read_text())
    selections = config['backend_defaults']['vllm']['monkey_patches']
    installed = {'vllm': '0.34.0rc1.dev1205+g8d5e012ab', 'flashinfer-python': '0.7.4', 'triton': '3.8.0',
                 'nvidia-cutlass-dsl': '4.8.0', 'nvidia-cutlass-dsl-libs-cu13': '4.8.0'}
    selected = patch_files(selections, PATCH_ROOT, installed=installed)
    assert PATCH in selected
    assert not any('sm120' in str(selection) for selection in selections)
    assert not (PATCH_ROOT / 'sm120/vllm_pr_59791').exists()

    module = _module()
    parent = ModuleType('flashinfer')
    parent.prefill = module
    monkeypatch.setitem(sys.modules, 'flashinfer', parent)
    monkeypatch.setitem(sys.modules, 'flashinfer.prefill', module)
    monkeypatch.setitem(sys.modules, 'vllm.platforms', SimpleNamespace(
        current_platform=SimpleNamespace(is_device_capability_family=lambda family: family == 120)))
    monkeypatch.setattr(monkey_patches, 'package_version', installed.__getitem__)
    apply_patches(['nvfp4/nvfp4_split_kv'], PATCH_ROOT)
    planner = module.BatchPrefillWithPagedKVCacheWrapper()
    planner._backend = 'fa2'
    assert planner.plan('uint8', 256) is False
    assert planner.plan('uint8', 512, 256) is True

    with pytest.raises(RuntimeError, match='no compatible'):
        patch_files(['nvfp4/nvfp4_split_kv'], PATCH_ROOT,
                    installed={'vllm': '0.34.0rc1.dev1205+g8d5e012ab', 'flashinfer-python': '0.7.0.post1'})


def test_split_kv_rejects_source_drift_without_partial_install():
    patch = load_module(PATCH, PATCH_ROOT)
    module = _module()
    module.BatchPrefillWithRaggedKVCacheWrapper.plan = lambda: None
    module.BatchPrefillWithRaggedKVCacheWrapper.begin_forward = module.BatchPrefillWithRaggedKVCacheWrapper.plan
    original = module.BatchPrefillWithPagedKVCacheWrapper.plan
    with pytest.raises(RuntimeError, match='expected one'):
        patch._patch_split_kv(module, SimpleNamespace())
    assert module.BatchPrefillWithPagedKVCacheWrapper.plan is original
    assert not getattr(module, patch._SPLIT_KV_MARKER, False)


def test_split_kv_matches_installed_flashinfer_source():
    source = Path(os.environ.get('FLASHINFER_TEST_SOURCE', ''))
    if not source.is_file():
        pytest.skip('set FLASHINFER_TEST_SOURCE to FlashInfer 0.6.18 prefill.py')
    module = _module()
    for node in ast.parse(source.read_text()).body:
        if isinstance(node, ast.ClassDef) and node.name.startswith('BatchPrefillWith'):
            method = next(item for item in node.body if getattr(item, 'name', None) == 'plan')
            namespace = {'flashinfer_api': _api}
            exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), 'exec'), namespace)
            setattr(module, node.name, type(node.name, (),
                    {'plan': namespace['plan'], 'begin_forward': namespace['plan']}))
    patch = load_module(PATCH, PATCH_ROOT)
    patch._patch_split_kv(module, SimpleNamespace(is_device_capability_family=lambda _: True))
    for cls in (module.BatchPrefillWithPagedKVCacheWrapper, module.BatchPrefillWithRaggedKVCacheWrapper):
        gate = unwrap(cls.plan).__globals__['_inference_manager_nvfp4_split_kv_guard']
        assert gate('uint8', 'cuda', 256, 256) is False
        assert gate('uint8', 'cuda', 512, 256) is True
        assert cls.begin_forward is cls.plan
