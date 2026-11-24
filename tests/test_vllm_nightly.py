"""Check maintained patches against the pinned nightly wheel without GPU work."""
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import pytest


def test_nightly_patch_stack(tmp_path):
    python = os.environ.get('VLLM_NIGHTLY_TEST_PYTHON')
    if not python:
        pytest.skip('set VLLM_NIGHTLY_TEST_PYTHON to the managed nightly runtime')
    script = r'''
from pathlib import Path
import os
import json
from importlib.metadata import version
import torch
import yaml
import vllm.platforms
from vllm.platforms.cpu import CpuPlatform
from inference_manager import monkey_patches as patches

assert version('vllm') == '0.34.0rc1.dev1205+g8d5e012ab'
assert version('flashinfer-python') == '0.7.4'
assert version('nvidia-cutlass-dsl') == '4.8.0'
vllm.platforms._current_platform = CpuPlatform()
root = Path.cwd() / '.inference-manager'
original = patches.load_module
def load(path, base):
    module = original(path, base)
    if hasattr(module, 'blackwell'):
        module.blackwell = lambda: True
    return module
patches.load_module = load
os.environ['INFERENCE_MANAGER_B12X_TMA_BIT85'] = '1'
selected = yaml.safe_load((root / 'models/vllm/models.yaml').read_text())['backend_defaults']['vllm']['monkey_patches']
selected += ['nvfp4/b12x_cpasync', 'nvfp4/flashinfer_prefill_plan_buffers',
             'qwen/dflash2', 'qwen/dflash_quantized_draft']
os.environ['INFERENCE_MANAGER_PATCHES'] = json.dumps(selected)
patches.apply_patches(selected, root / 'monkey_patches')
assert not torch.cuda.is_initialized()
print('PASS: nightly maintained patch stack applies without CUDA initialization')

import inspect
from vllm.model_executor.models import qwen3_dflash2
from vllm.v1.attention.backends import flashinfer as attention
from flashinfer import prefill
for wrapper in (prefill.BatchPrefillWithPagedKVCacheWrapper,
                prefill.BatchPrefillWithRaggedKVCacheWrapper):
    assert wrapper.begin_forward is wrapper.plan
    assert '_im_prefill_plan(self, args)' in wrapper.plan._inference_manager_patch_source
table = torch.ones(3, 2)
ids = torch.tensor([[[-1, 9], [9, -1]]])
logits = torch.zeros(1, 2, 2)
hidden = torch.ones(1, 2, 2)
anchor = torch.tensor([99])
assert torch.equal(
    qwen3_dflash2._score_edges(table, table, ids, logits, hidden, anchor, 2),
    qwen3_dflash2._score_edges_reference(
        table, table, ids.clamp(0, 2), logits, hidden, anchor, 2
    ),
)
assert not hasattr(attention.FlashInferImpl, '_inference_manager_pr59791')
assert 'nvfp4_quantize_append_paged_kv_cache_with_slot_mapping' in inspect.getsource(attention.FlashInferImpl.do_kv_cache_update)
assert not (root / 'monkey_patches/sm120/vllm_pr_59791').exists()
'''
    result = subprocess.run([python, '-c', script],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
        timeout=120, env=os.environ | {'CUDA_VISIBLE_DEVICES': '',
        'HF_HUB_OFFLINE': '1', 'PYTHONDONTWRITEBYTECODE': '1',
        'XDG_CACHE_HOME': str(tmp_path), 'FLASHINFER_WORKSPACE_BASE': str(tmp_path),
        'CUDA_HOME': str(Path(python).parent.parent / 'lib/python3.12/site-packages/nvidia/cu13')})
    assert result.returncode == 0, result.stdout + result.stderr


def test_prefill_buffers_wait_before_reusing_a_slot(monkeypatch):
    from inference_manager.monkey_patches import load_module

    root = Path(__file__).resolve().parents[1] / '.inference-manager/monkey_patches'
    patch = load_module(
        root / 'nvfp4/flashinfer_prefill_plan_buffers/patch_flashinfer_prefill_plan_buffers.py',
        root,
    )

    class Event:
        pending = False
        waits = 0

        def query(self):
            return not self.pending

        def record(self, stream):
            assert not self.pending
            self.pending = True

        def synchronize(self):
            self.waits += 1
            self.pending = False

    first = SimpleNamespace(shape=(8,), dtype='uint8')
    second = object()
    torch = SimpleNamespace(empty=lambda *args, **kwargs: second,
                            cuda=SimpleNamespace(Event=Event, current_stream=lambda device: device))
    monkeypatch.setitem(sys.modules, 'torch', torch)
    wrapper = SimpleNamespace(
        _pin_memory_int_workspace_buffer=first, device='cuda:0',
        _cached_module=SimpleNamespace(plan=lambda _, __, pinned: pinned),
    )
    assert [patch._plan(wrapper, [None, None, first]) for _ in range(3)] == [first, second, first]
    events = [event for _, event in wrapper._im_prefill_plan_slots]
    assert [event.waits for event in events] == [1, 0]
    reset = patch._reset(lambda obj: all(event.query() for event in events))
    assert reset(wrapper)
    assert not hasattr(wrapper, '_im_prefill_plan_slots')
