"""Exact saved pair: gated diagnostics or a PDL isolation comparison."""
import hashlib
import http.client
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
from urllib.parse import quote

os.umask(0o077)
pdl_modes = {
    '--pdl-off': ('all', 'pdl-off-oct12'),
    '--pdl-b12x-off': ('b12x', 'pdl-b12x-off-oct12'),
    '--pdl-attention-off': ('attention', 'pdl-attention-off-oct12'),
}
wait_modes = {'--b12x-pdl-waits': 'both', '--b12x-pdl-waits-entry': 'entry',
              '--b12x-pdl-waits-output': 'output', '--b12x-pdl-waits-fast': 'both'}
pdl_modes.update({option: ('attention', f'b12x-pdl-waits-{mode}-oct13')
                  for option, mode in wait_modes.items()})
pdl_modes['--b12x-pdl-waits-fast'] = ('attention', 'b12x-pdl-waits-fast-oct13')
pdl_modes['--pdl-off-fast'] = ('all', 'pdl-off-fast-oct13')
pdl_modes['--pdl-off-sync'] = ('all', 'pdl-off-sync-oct13')
pdl_modes['--pdl-off-no-graphs'] = ('all', 'pdl-off-no-graphs-oct13')
pdl_modes['--pdl-off-baseline'] = ('all', 'pdl-off-baseline-v032-oct18')
pdl_modes['--pdl-on-baseline'] = (None, 'pdl-on-baseline-v032-oct18-r2')
pdl_modes['--mtp3-baseline'] = (None, 'mtp3-baseline-v032-oct18')
pdl_modes['--request2-only'] = ('all', 'request2-only-oct14')
pdl_modes['--boundary-sync'] = ('all', 'boundary-sync-oct14')
assert sys.argv[1:] in ([], ['--b12x-checks'], ['--output-handoff'], ['--patch-free'],
                        *([mode] for mode in pdl_modes))
pdl = pdl_modes.get(sys.argv[1] if len(sys.argv) > 1 else '')
wait_mode = wait_modes.get(sys.argv[1] if len(sys.argv) > 1 else '')
pdl_off = pdl is not None and pdl[0] is not None
handoff = sys.argv[1:] == ['--output-handoff']
b12x = sys.argv[1:] == ['--b12x-checks']
patch_free = sys.argv[1:] == ['--patch-free']
root = Path('/home/vllm/.inference-manager/replays/' +
            ('patch-free-v032-oct18' if patch_free else
             pdl[1] if pdl is not None else 'output-handoff-oct12' if handoff else
             'b12x-patched-oct11' if b12x else 'fence-capture-oct11'))
marker = Path(str(root) + '.armed')
assert not marker.exists(), 'refusing an already armed diagnostic'
root.mkdir(mode=0o700, exist_ok=True)
assert not any(root.iterdir()), 'preserve previous results'
model = 'qwen3.8:27b-quasar-pruned@mtp3'
runtime = Path('/home/vllm/.inference-manager/runtimes/vllm/versions/5eabdb55d84443dd8cdfac12442eceaf/bin/python')

def control(path, payload=None):
    conn = http.client.HTTPConnection('127.0.0.1', 8000, timeout=60)
    conn.request('GET' if payload is None else 'POST', '/control/' + path,
                 body=None if payload is None else json.dumps(payload),
                 headers={'Content-Type': 'application/json'})
    response = conn.getresponse()
    value = json.load(response)
    conn.close()
    assert response.status in (200, 202), (response.status, value)
    return value

for _ in range(600):
    state = control('status')
    residents = state['residents']
    if len(residents) == 1:
        resident = residents[0]
        assert resident['state'] != 'failed'
        if (resident['state'] == 'idle' and not resident['active_requests']
                and not state['running'] and not state['waiting']
                and state['selected_model'] == model
                and state['selected_instance_id'] == resident['instance_id']):
            instance = resident['instance_id']
            break
    time.sleep(2)
else:
    raise RuntimeError('model not ready')

if patch_free:
    argv = Path(f"/proc/{resident['pid']}/cmdline").read_bytes().decode().split('\0')
    launch_env = dict(entry.split(b'=', 1) for entry in
                      Path(f"/proc/{resident['pid']}/environ").read_bytes().split(b'\0')
                      if b'=' in entry)
    # The backend entrypoint treats an absent variable as an empty patch list.
    assert json.loads(launch_env.get(b'INFERENCE_MANAGER_PATCHES', b'[]')) == []
    assert '--speculative-config' not in argv
    assert '--enforce-eager' in argv and '--compilation-config' not in argv
    assert '--no-async-scheduling' in argv and '--async-scheduling' not in argv
    assert '--no-enable-prefix-caching' in argv and '--enable-prefix-caching' not in argv
    assert '--kv-offloading-size' not in argv and '--kv-transfer-config' not in argv
    assert argv[argv.index('--kv-cache-dtype') + 1] == 'fp8'
    assert argv[argv.index('--linear-backend') + 1] == 'flashinfer_b12x'
    assert argv[argv.index('--attention-backend') + 1] == 'FLASHINFER'
    assert b'INFERENCE_MANAGER_PDL_OFF' not in launch_env
    print(json.dumps({'event': 'experiment', 'patches': [], 'mtp': False,
                      'pdl': 'upstream default', 'runtime': argv[0],
                      'instance_id': instance, 'diagnostic_capture': False}), flush=True)

if sys.argv[1:] == ['--pdl-on-baseline']:
    argv = Path(f"/proc/{resident['pid']}/cmdline").read_bytes().decode().split('\0')
    launch_env = dict(entry.split(b'=', 1) for entry in
                      Path(f"/proc/{resident['pid']}/environ").read_bytes().split(b'\0')
                      if b'=' in entry)
    bundles = json.loads(launch_env.get(b'INFERENCE_MANAGER_PATCHES', b'[]'))
    paths = [path for bundle in bundles for path in bundle.get('paths', [])]
    assert set(paths) == {
        'tma_descriptor_bit85/cutedsl', 'tma_descriptor_bit85/triton',
        'nvfp4/b12x_cpasync', 'nvfp4/flashinfer_pr_5176', 'offloading/stale_shm',
        'nvfp4/nvfp4_split_kv', 'qwen/qwen_mtp_shared_weights',
        'qwen/qwen_gdn_mtp_bounds', 'nvfp4/flashinfer_plan_workspace_fence'}, paths
    assert b'INFERENCE_MANAGER_PDL_OFF' not in launch_env
    assert '--speculative-config' not in argv
    assert '--enforce-eager' in argv and '--compilation-config' not in argv
    assert '--no-async-scheduling' in argv and '--async-scheduling' not in argv
    assert '--no-enable-prefix-caching' in argv and '--enable-prefix-caching' not in argv
    assert '--kv-offloading-size' not in argv and '--kv-transfer-config' not in argv
    assert argv[argv.index('--kv-cache-dtype') + 1] == 'fp8'
    assert launch_env[b'INFERENCE_MANAGER_DISABLE_NVFP4_SPLIT_KV'] == b'1'
    assert launch_env[b'INFERENCE_MANAGER_B12X_TMA_BIT85'] == b'1'
    print(json.dumps({'event': 'experiment', 'pdl': 'upstream default',
                      'mtp': False, 'instance_id': instance,
                      'diagnostic_capture': False}), flush=True)

if sys.argv[1:] == ['--mtp3-baseline']:
    argv = Path(f"/proc/{resident['pid']}/cmdline").read_bytes().decode().split('\0')
    launch_env = dict(entry.split(b'=', 1) for entry in
                      Path(f"/proc/{resident['pid']}/environ").read_bytes().split(b'\0')
                      if b'=' in entry)
    paths = [path for bundle in json.loads(launch_env.get(b'INFERENCE_MANAGER_PATCHES', b'[]'))
             for path in bundle.get('paths', [])]
    assert set(paths) == {
        'tma_descriptor_bit85/cutedsl', 'tma_descriptor_bit85/triton',
        'nvfp4/b12x_cpasync', 'nvfp4/flashinfer_pr_5176', 'offloading/stale_shm',
        'nvfp4/nvfp4_split_kv', 'qwen/qwen_mtp_shared_weights',
        'qwen/qwen_gdn_mtp_bounds', 'nvfp4/flashinfer_plan_workspace_fence'}, paths
    assert b'INFERENCE_MANAGER_PDL_OFF' not in launch_env
    assert json.loads(argv[argv.index('--speculative-config') + 1]) == {
        'method': 'mtp', 'num_speculative_tokens': 3}
    assert '--enforce-eager' in argv and '--compilation-config' not in argv
    assert '--no-async-scheduling' in argv and '--async-scheduling' not in argv
    assert '--no-enable-prefix-caching' in argv and '--enable-prefix-caching' not in argv
    assert '--kv-offloading-size' not in argv and '--kv-transfer-config' not in argv
    assert argv[argv.index('--kv-cache-dtype') + 1] == 'fp8'
    print(json.dumps({'event': 'experiment', 'pdl': 'upstream default',
                      'mtp': 3, 'instance_id': instance,
                      'diagnostic_capture': False}), flush=True)

if pdl_off:
    # Verify the launched backend, not merely the editable catalog on disk.
    launch_env = dict(entry.split(b'=', 1) for entry in
                      Path(f"/proc/{resident['pid']}/environ").read_bytes().split(b'\0')
                      if b'=' in entry)
    actual = launch_env.get(b'INFERENCE_MANAGER_PDL_OFF', b'').decode()
    assert actual == pdl[0], f'PDL mode mismatch: expected {pdl[0]}, got {actual}'
    bundles = json.loads(launch_env.get(b'INFERENCE_MANAGER_PATCHES', b'[]'))
    paths = [path for bundle in bundles for path in bundle.get('paths', [])]
    assert 'nvfp4/flashinfer_pdl_off' in paths, 'PDL-off patch is not selected'
    if sys.argv[1:] == ['--pdl-off-baseline']:
        assert set(paths) == {
            'tma_descriptor_bit85/cutedsl', 'tma_descriptor_bit85/triton',
            'nvfp4/b12x_cpasync', 'nvfp4/flashinfer_pr_5176', 'offloading/stale_shm',
            'nvfp4/nvfp4_split_kv', 'qwen/qwen_mtp_shared_weights',
            'qwen/qwen_gdn_mtp_bounds', 'nvfp4/flashinfer_plan_workspace_fence',
            'nvfp4/flashinfer_pdl_off'}, paths
        assert launch_env[b'INFERENCE_MANAGER_DISABLE_NVFP4_SPLIT_KV'] == b'1'
        assert launch_env[b'INFERENCE_MANAGER_B12X_TMA_BIT85'] == b'1'
    actual_waits = launch_env.get(b'INFERENCE_MANAGER_B12X_PDL_WAITS', b'').decode()
    assert actual_waits == (wait_mode or ''), 'B12x wait mode does not match replay'
    if sys.argv[1:] == ['--boundary-sync']:
        bundles = json.loads(launch_env[b'INFERENCE_MANAGER_PATCHES'])
        assert any('diagnostics/request_boundary_sync' in bundle.get('paths', []) for bundle in bundles)
    if sys.argv[1:] in (['--b12x-pdl-waits-fast'], ['--pdl-off-fast'], ['--pdl-off-sync'], ['--pdl-off-no-graphs']):
        argv = Path(f"/proc/{resident['pid']}/cmdline").read_bytes().decode().split('\0')
        assert json.loads(argv[argv.index('--speculative-config') + 1]) == {
            'method': 'mtp', 'num_speculative_tokens': 3}
        if sys.argv[1:] == ['--pdl-off-sync']:
            assert '--no-async-scheduling' in argv and '--async-scheduling' not in argv
        else:
            assert '--async-scheduling' in argv and '--no-async-scheduling' not in argv
        assert '--enforce-eager' not in argv
        assert json.loads(argv[argv.index('--compilation-config') + 1]) == {
            'mode': 3, 'cudagraph_mode': 'NONE' if sys.argv[1:] == ['--pdl-off-no-graphs'] else 'PIECEWISE'}
        assert argv[argv.index('--kv-cache-dtype') + 1] == 'fp8'
    if sys.argv[1:] in (['--pdl-off-baseline'], ['--request2-only'], ['--boundary-sync']):
        argv = Path(f"/proc/{resident['pid']}/cmdline").read_bytes().decode().split('\0')
        assert '--speculative-config' not in argv
        assert '--no-async-scheduling' in argv and '--async-scheduling' not in argv
        assert '--enforce-eager' in argv and '--compilation-config' not in argv
        assert argv[argv.index('--kv-cache-dtype') + 1] == 'fp8'
    print(json.dumps({'event': 'experiment', 'pdl_off': actual,
                      'b12x_pdl_waits': actual_waits,
                      'instance_id': instance, 'diagnostic_capture': False}), flush=True)

db = sqlite3.connect('file:/home/vllm/.inference-manager/request-history/history.sqlite3?mode=ro', uri=True)
rows = db.execute('select id,request,started,finished from requests where id in (1,2) order by id').fetchall()
assert [r[0] for r in rows] == [1, 2]
assert [hashlib.sha256(r[1]).hexdigest() for r in rows] == [
    '2ee73b15aa53f7132e24ba1f702f32105f7369261017a357dcdfafa743477cda',
    'b02e5af1faa8aa45d789551014a9c577634b333ed694e5b2a7f8459c25882361']
gap = rows[1][2] - rows[0][3]
assert 0 <= gap < 60
if sys.argv[1:] == ['--request2-only']:
    rows = rows[1:]
    assert [row[0] for row in rows] == [2]
for ident, body, _, _ in rows:
    if ident == 2:
        time.sleep(gap)
        if not (handoff or pdl_off or patch_free):
            marker.touch(exist_ok=False)
    state = control('status')
    assert not state['running'] and not state['waiting'], 'unrelated work is active or queued'
    assert len(state['residents']) == 1
    resident = state['residents'][0]
    assert resident['instance_id'] == instance and not resident['active_requests']
    assert state['selected_instance_id'] == instance
    print(json.dumps({'event': 'start', 'id': ident, 'time': time.time(),
                      'sha256': hashlib.sha256(body).hexdigest()}), flush=True)
    conn = http.client.HTTPConnection('127.0.0.1', 8000, timeout=10800)
    conn.request('POST', '/backends/' + quote(model, safe='') + '/v1/chat/completions',
                 body=body, headers={'Content-Type': 'application/json', 'Accept': 'text/event-stream'})
    response = conn.getresponse()
    done = error = False
    with (root / f'{ident}.response.sse').open('xb') as output:
        while line := response.readline():
            output.write(line)
            output.flush()
            if line.startswith(b'data:'):
                value = line[5:].strip()
                if value == b'[DONE]':
                    done = True
                    break
                try:
                    event = json.loads(value)
                    error |= isinstance(event, dict) and bool(event.get('error'))
                except ValueError:
                    pass
    conn.close()
    success = response.status == 200 and done and not error
    print(json.dumps({'event': 'complete' if success else 'failed', 'id': ident, 'time': time.time()}), flush=True)
    if not success:
        break

if b12x or handoff or pdl_off or patch_free or sys.argv[1:] in (['--pdl-on-baseline'], ['--mtp3-baseline']):
    marker.unlink(missing_ok=True)
    raise SystemExit(0 if success else 1)

snapshot = root / 'paged-run.pt'
assert snapshot.exists(), 'no eligible operation was captured; inspect logs'
probe = subprocess.run(['nvidia-smi', '-L'], capture_output=True, timeout=15)
assert probe.returncode == 0, 'snapshot saved; GPU recovery required for isolated replay'
for _ in range(30):
    state = control('status')
    if not state['running'] and all(not r['active_requests'] for r in state['residents']):
        break
    time.sleep(2)
else:
    raise RuntimeError('requests still active; will not unload')
assert all(r['instance_id'] == instance for r in state['residents']), 'backend changed'
if state['residents']:
    control('models/unload', {'instance_id': instance})
print('Starting isolated snapshot replay; full-model backend released.', flush=True)
with (root / 'isolated-replay.log').open('xb') as output:
    result = subprocess.run([
        '/opt/cuda/bin/compute-sanitizer', '--tool', 'memcheck', '--target-processes', 'all',
        '--error-exitcode', '86', '--print-limit', '100', '--kernel-name',
        'kernel_substring=BatchPrefillWithPagedKVCacheKernel', '--log-file', str(root / 'sanitizer.log'),
        str(runtime), str(Path(__file__).with_name('replay_paged_snapshot.py')), str(snapshot)],
        stdout=output, stderr=subprocess.STDOUT, timeout=600)
print(json.dumps({'event': 'isolated_replay_finished', 'returncode': result.returncode}), flush=True)
raise SystemExit(result.returncode)
