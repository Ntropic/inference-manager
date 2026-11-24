from pathlib import Path
from types import SimpleNamespace
from inference_manager.monkey_patches import load_module


def test_boundary_sync_only_once_before_second_request():
    root = Path(__file__).resolve().parents[1] / '.inference-manager/monkey_patches'
    patch = load_module(root / 'diagnostics/request_boundary_sync/patch_request_boundary_sync.py', root)
    events = []
    def original(self, scheduler_output, dummy_run=False):
        events.append('execute')
        return 42
    run = patch.wrap_execute(original, lambda: events.append('sync'))
    runner = SimpleNamespace()
    def output(*ids):
        return SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(req_id=i) for i in ids])
    assert run(runner, output('dummy'), True) == 42
    assert not hasattr(runner, '_im_boundary_seen')
    run(runner, output('one'))
    run(runner, output())
    run(runner, output('one'))
    assert 'sync' not in events
    run(runner, output('two'))
    assert events[-2:] == ['sync', 'execute']
    run(runner, output('three'))
    assert events.count('sync') == 1


def test_boundary_sync_failure_prevents_execution():
    root = Path(__file__).resolve().parents[1] / '.inference-manager/monkey_patches'
    patch = load_module(root / 'diagnostics/request_boundary_sync/patch_request_boundary_sync.py', root)
    import pytest
    events = []
    def original(self, scheduler_output, dummy_run=False):
        events.append('execute')
    def fail():
        raise RuntimeError('sync failed')
    runner = SimpleNamespace(_im_boundary_seen={'one'})
    output = SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(req_id='two')])
    with pytest.raises(RuntimeError, match='sync failed'):
        patch.wrap_execute(original, fail)(runner, output)
    assert not events
