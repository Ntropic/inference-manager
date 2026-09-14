"""AMD kernel accounting and the same per-GPU contracts used by NVIDIA."""
from types import SimpleNamespace

import pytest

from inference_manager import gpu, runtime
from inference_manager.contracts import ConfigurationIdentity
from inference_manager.memory import MemoryProfiles


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(value))
    return path


@pytest.fixture
def amd(tmp_path, monkeypatch):
    device = tmp_path / 'pci/0000:03:00.0'
    for name, value in {'vendor': '0x1002', 'device': '0x1234', 'unique_id': '1234',
                        'product_name': 'AMD test', 'mem_info_vram_total': 16 * 2**30,
                        'mem_info_vram_used': 3 * 2**30}.items():
        write(device / name, value)
    root = tmp_path / 'drm'
    (root / 'card7').mkdir(parents=True)
    (root / 'card7/device').symlink_to(device, target_is_directory=True)
    devices = gpu._amd_devices(root)
    monkeypatch.setattr(gpu, '_amd_devices', lambda: devices)
    monkeypatch.setattr(gpu, '_query', lambda *_: [])
    monkeypatch.setattr(gpu, '_process_table', lambda: {100: (1, 100), 101: (100, 100), 999: (1, 999)})
    for pid in (100, 101, 999):
        (tmp_path / f'proc/{pid}/fdinfo').mkdir(parents=True)
    return devices, tmp_path / 'proc', device


def fd(proc, pid, descriptor, client, amount, *, extra=''):
    write(proc / f'{pid}/fdinfo/{descriptor}',
          f'drm-driver: amdgpu\ndrm-pdev: 0000:03:00.0\ndrm-client-id: {client}\ndrm-resident-vram: {amount} KiB\n' + extra)
    path = proc / f'{pid}/fd/{descriptor}'
    path.parent.mkdir(exist_ok=True)
    path.symlink_to('/dev/dri/renderD128')


def test_amd_accounting_deduplicates_clients_and_preserves_unknown(amd, monkeypatch):
    devices, proc, _ = amd
    uuid = devices[0]['uuid']
    assert uuid == 'AMD-0000000000001234'
    read_usage = gpu._amd_process_usage
    monkeypatch.setattr(gpu, '_amd_process_usage', lambda pid, devices: read_usage(pid, devices, proc))
    assert gpu.telemetry(100, [uuid]) == {uuid: 0.0}
    fd(proc, 100, 3, 40, 1024**2)
    fd(proc, 101, 4, 40, 1024**2)  # inherited descriptor, one DRM client
    fd(proc, 101, 5, 41, 512 * 1024)
    fd(proc, 999, 3, 99, 8 * 1024**2)  # unrelated process
    assert gpu.telemetry(100, [uuid]) == {uuid: 1.5}
    info = proc / '101/fdinfo/5'
    info.write_text(info.read_text().replace('drm-resident-vram:', 'drm-memory-vram:'))
    assert gpu.telemetry(100, [uuid]) == {uuid: 1.5}
    info.write_text(info.read_text() + 'drm-shared-vram: \n')
    assert gpu.telemetry(100, [uuid]) == {uuid: None}
    info.write_text(info.read_text() + 'drm-shared-vram: 4 KiB\n')
    assert gpu.telemetry(100, [uuid]) == {uuid: None}
    info.unlink()  # a disappeared descriptor does not count towards the next sample
    assert gpu.telemetry(100, [uuid]) == {uuid: 1.0}
    (proc / '100/fd/3').unlink()
    assert gpu.telemetry(100, [uuid]) == {uuid: None}


def test_mixed_inventory_visibility_and_profile_budgets(amd, monkeypatch, tmp_path):
    devices, _, _ = amd
    uuid = devices[0]['uuid']
    nvidia = {'vendor': 'nvidia', 'uuid': 'GPU-N', 'total_gib': 24.0, 'used_gib': 2.0}
    snapshot = {'devices': [nvidia, *devices]}
    selected = gpu.device_environment({'CUDA_VISIBLE_DEVICES': '0', 'HIP_VISIBLE_DEVICES': '1'}, [uuid])
    assert selected == {'ROCR_VISIBLE_DEVICES': 'GPU-0000000000001234'}
    assert gpu.selected_gpu_snapshot(snapshot, selected)['selected_uuids'] == [uuid]
    assert gpu.selected_gpu_snapshot(snapshot, gpu.device_environment({}, ['GPU-N']))['selected_uuids'] == ['GPU-N']
    assert 'total_gib' not in gpu.selected_gpu_snapshot(snapshot, {})
    assert gpu.selected_gpu_snapshot(snapshot, {**selected, 'HIP_VISIBLE_DEVICES': '1'})['selected_uuids'] is None
    with pytest.raises(ValueError, match='separate entries'):
        gpu.device_environment({}, ['GPU-N', uuid])
    plugin = SimpleNamespace(NAME='fake')
    monkeypatch.setattr(runtime, 'runtime_environment', lambda _plugin, _config, env, **_: env)
    inherited = {'CUDA_VISIBLE_DEVICES': '0', 'HIP_VISIBLE_DEVICES': '1', 'GPU_DEVICE_ORDINAL': '0'}
    child = runtime.launch_environment(plugin, tmp_path, inherited, gpu_ids=[uuid])
    assert gpu.device_environment(child) == selected
    assert inherited['HIP_VISIBLE_DEVICES'] == '1'
    monkeypatch.setattr(gpu, 'gpu_memory_snapshot', lambda: snapshot)
    monkeypatch.setattr(gpu, '_process_usage', lambda _: {'GPU-N': 2.0})
    monkeypatch.setattr(gpu, '_amd_process_usage', lambda *_: {uuid: 4.0})
    measured = gpu.telemetry(100, ['GPU-N', uuid])
    assert measured == {'GPU-N': 2.0, uuid: 4.0}
    assert gpu.telemetry(100, ['GPU-N']) == {'GPU-N': None}  # allocation outside assignment
    profiles = MemoryProfiles(tmp_path / 'profiles.json')
    identity = ConfigurationIdentity('config', (), 'install', (), '')
    profiles.record(identity, 'active', measured)
    profiles.confirm(identity, 'active')
    assert profiles.sharing_budget({'gpu_ids': tuple(measured)}, identity) == measured


def test_amd_missing_identity_and_compute_accounting_are_not_guessed(amd, tmp_path):
    devices, proc, _ = amd
    uuid = devices[0]['uuid']
    write(proc / '100/fdinfo/3', 'pos: 0\n')
    (proc / '100/fd').mkdir()
    (proc / '100/fd/3').symlink_to('/dev/kfd')
    assert gpu._amd_process_usage(100, devices, proc) == {uuid: None}
    with pytest.raises(ValueError, match='stable AMD'):
        gpu.device_environment({}, ['AMD-PCI-0000:03:00.0'])
