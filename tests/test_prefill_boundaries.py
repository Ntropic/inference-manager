import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

spec = importlib.util.spec_from_file_location('boundaries', Path(__file__).parents[1] / '.inference-manager/monkey_patches/diagnostics/prefill_boundaries/patch_prefill_boundaries.py')
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


def test_gated_prefill_only(tmp_path):
    marker = tmp_path / 'armed'
    events = []
    def sync(): events.append('sync')
    def original(self, scheduler):
        events.append('run')
        return 42
    run = p.wrap_execute(original, marker, sync)
    s = NS(scheduled_new_reqs=[], scheduled_cached_reqs=NS(num_output_tokens=[0], num_computed_tokens=[2048]), num_scheduled_tokens={'r':2048}, total_num_scheduled_tokens=2048)
    assert run(None,s) == 42
    assert events == ['run']
    marker.touch()
    events.clear()
    assert run(None,s) == 42
    assert events == ['sync','run','sync']
    assert p._ACTIVE.get() is None
    s.scheduled_cached_reqs.num_output_tokens=[1]
    events.clear()
    run(None,s)
    assert events == ['run']


def test_failed_precheck_does_not_run_operation():
    import pytest
    token = p._ACTIVE.set({})
    def fail(): raise RuntimeError('earlier failure')
    try:
        with pytest.raises(RuntimeError, match='earlier failure'):
            p.wrap_operation(lambda: pytest.fail('must not run'), 'test', fail)()
    finally:
        p._ACTIVE.reset(token)


def test_page_bounds():
    import pytest
    assert p.validate_pages([0,2],[0,2],[3,0],[1],2,4,16)['page_max'] == 3
    for indices in ([-1,0],[4,0]):
        with pytest.raises(ValueError, match='index out of range'):
            p.validate_pages([0,2],[0,2],indices,[1],2,4,16)
    with pytest.raises(ValueError, match='capacity'):
        p.validate_pages([0,3],[0,2],[0,1],[1],2,4,16)


def test_measured_skip_rejects_replay_drift(tmp_path):
    import json
    import pytest
    calibration = tmp_path / 'counts'
    Path(str(calibration) + '.ready').write_text(json.dumps({
        'launches': 1, 'calls': [[[2, 24, 256], 'bf16', 'fa2']]}))
    calls = []
    wrapped = p.wrap_counted_prefill(lambda *a: calls.append(a), calibration)
    q = NS(shape=(2, 24, 256), dtype='bf16')
    owner = NS(_backend='fa2')
    token = p._ACTIVE.set({})
    try:
        with pytest.raises(RuntimeError, match='boundary not reached'):
            wrapped(owner, q)
    finally:
        p._ACTIVE.reset(token)
    wrapped(owner, q)
    with pytest.raises(RuntimeError, match='differs'):
        wrapped(owner, q)
    token = p._ACTIVE.set({})
    try:
        wrapped(owner, q)
    finally:
        p._ACTIVE.reset(token)
    assert len(calls) == 2


def test_real_tvm_plan_logging_preserves_kernel_arguments():
    import os
    import subprocess
    import pytest
    python = os.environ.get('VLLM_031_TEST_PYTHON')
    if not python:
        pytest.skip('requires installed vLLM runtime')
    script = r'''
import contextlib, importlib.util, io, json, torch, tvm_ffi
spec = importlib.util.spec_from_file_location('diag', PATCH_PATH)
p = importlib.util.module_from_spec(spec); spec.loader.exec_module(p)
q=torch.ones(2,2,8); k=torch.zeros(4,1,16,8); out=torch.empty_like(q)
plan=tvm_ffi.convert([1,2,3])
args=[torch.empty(32),torch.empty(32),plan,q,k,k,torch.tensor([0,2]),
      torch.tensor([0,2]),torch.tensor([0,3]),torch.tensor([1]),out,None,0,1]
seen=[]; log=io.StringIO(); token=p._ACTIVE.set({'test':True})
try:
    with contextlib.redirect_stdout(log):
        p.wrap_paged_run(lambda *a: seen.append(a), lambda: None)(*args)
finally:
    p._ACTIVE.reset(token)
assert len(seen)==1 and all(a is b for a,b in zip(args,seen[0]))
line=next(l for l in log.getvalue().splitlines() if l.startswith('[prefill-inputs] '))
assert json.loads(line.removeprefix('[prefill-inputs] '))['plan_info']==[1,2,3]
assert list(plan)==[1,2,3]
'''
    script = 'PATCH_PATH = ' + repr(str(Path(p.__file__).resolve())) + '\n' + script
    subprocess.run([python, '-c', script], check=True, capture_output=True, text=True)


def test_snapshot_roundtrip_aliases_and_cap():
    import os
    import subprocess
    import pytest
    python = os.environ.get('VLLM_031_TEST_PYTHON')
    if not python:
        pytest.skip('requires installed torch runtime')
    script = r'''
import importlib.util, torch
spec=importlib.util.spec_from_file_location('p', PATCH_PATH)
p=importlib.util.module_from_spec(spec); spec.loader.exec_module(p)
base=torch.arange(200,dtype=torch.float32)
a=base[20:60:2]; b=base[21:61:2]
snapshot=p.capture_arguments([a,b,[1,2,3],None,False,0.5], ('fa2',))
assert len(snapshot['buffers'])==1 and snapshot['bytes']==160
restored=p.restore_arguments(snapshot)
assert restored[0].untyped_storage().data_ptr()==restored[1].untyped_storage().data_ptr()
assert restored[0].stride()==a.stride()
assert restored[1].data_ptr()-restored[0].data_ptr()==4
torch.testing.assert_close(restored[0],a); torch.testing.assert_close(restored[1],b)
assert restored[2:]==[[1,2,3],None,False,0.5]
try: p.capture_arguments([a,b,[1]], ('fa2',), limit=100)
except ValueError: pass
else: raise AssertionError('cap ignored')
'''
    subprocess.run([python, '-c', 'PATCH_PATH=' + repr(str(Path(p.__file__).resolve())) + '\n' + script],
                   check=True, capture_output=True, text=True)
