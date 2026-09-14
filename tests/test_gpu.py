from __future__ import annotations

import json
import types

import pytest

from inference_manager import gpu
from inference_manager.backend import BackendError, BackendManager, launch_key
from inference_manager.contracts import ConfigurationIdentity
from inference_manager.memory import MemoryProfiles
from inference_manager.registry import Registry


@pytest.fixture(autouse=True)
def no_host_amd_inventory(monkeypatch):
    monkeypatch.setattr(gpu, "_amd_devices", lambda: [])


def test_inventory_and_owned_processes_cover_each_gpu(monkeypatch):
    rows = {
        "gpu": [
            [
                "0",
                "GPU-A",
                "First GPU",
                "2048",
                "8192",
                "580",
                "Disabled",
                "0000:01:00.0",
            ],
            [
                "1",
                "GPU-B",
                "Second GPU",
                "4096",
                "16384",
                "580",
                "[N/A]",
                "0000:02:00.0",
            ],
        ],
        "compute-apps": [
            ["GPU-A", "100", "1024"],
            ["GPU-B", "101", "2048"],
            ["GPU-A", "999", "4096"],
        ],
    }
    monkeypatch.setattr(gpu, "_query", lambda kind, _fields: rows[kind])
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(
        gpu, "_process_table", lambda: {100: (1, 100), 101: (100, 100), 999: (1, 999)}
    )
    monkeypatch.setattr(
        gpu,
        "_process_query",
        lambda: {
            uuid: [
                (int(pid), memory + " MiB", "C")
                for device, pid, memory in rows["compute-apps"]
                if device == uuid
            ]
            for uuid in ("GPU-A", "GPU-B")
        },
    )
    snapshot = gpu.gpu_memory_snapshot()
    assert "total_gib" not in snapshot
    assert (
        gpu.selected_gpu_snapshot(snapshot, {"CUDA_VISIBLE_DEVICES": "GPU-B"})[
            "total_gib"
        ]
        == 16
    )
    assert "total_gib" not in gpu.selected_gpu_snapshot(
        snapshot, {"CUDA_VISIBLE_DEVICES": "1"}
    )
    assert (
        gpu.selected_gpu_snapshot(
            snapshot, {"CUDA_VISIBLE_DEVICES": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
        )["total_gib"]
        == 16
    )
    assert "total_gib" not in gpu.selected_gpu_snapshot(
        snapshot, {"CUDA_VISIBLE_DEVICES": "MIG-unknown"}
    )
    assert "total_gib" not in gpu.selected_gpu_snapshot(
        snapshot, {"CUDA_VISIBLE_DEVICES": "GPU-A,GPU-B"}
    )
    assert [device["uuid"] for device in snapshot["devices"]] == ["GPU-A", "GPU-B"]
    assert gpu.telemetry(100, ["GPU-A", "GPU-B"]) == {"GPU-A": 1, "GPU-B": 2}
    rows["compute-apps"] = [["GPU-A", "100", "[N/A]"]]
    assert gpu.telemetry(100, ["GPU-A", "GPU-B"]) == {"GPU-A": None, "GPU-B": 0.0}
    rows["gpu"] = []
    assert gpu.gpu_memory_snapshot() == {}


@pytest.fixture
def telemetry_source(monkeypatch):
    devices = [
        {"uuid": "GPU-A", "mig_mode": "Disabled"},
        {"uuid": "GPU-B", "mig_mode": "Disabled"},
    ]
    processes = {"GPU-A": [], "GPU-B": []}
    table = {
        100: (1, 100),
        101: (100, 100),
        102: (101, 102),
        103: (1, 100),
        999: (1, 999),
    }
    monkeypatch.setattr(gpu, "gpu_memory_snapshot", lambda: {"devices": devices})
    monkeypatch.setattr(gpu, "_process_query", lambda: processes)
    monkeypatch.setattr(gpu, "_process_table", lambda: table)
    return devices, processes, table


def test_telemetry_confirms_zero_only_with_complete_native_data(
    telemetry_source, monkeypatch
):
    assert gpu.telemetry(100, ["GPU-A", "GPU-B"]) == {"GPU-A": 0.0, "GPU-B": 0.0}
    assert gpu.telemetry(100, []) == {}
    monkeypatch.setattr(gpu, "_process_query", lambda: None)
    assert gpu.telemetry(100, ["GPU-A"]) == {"GPU-A": None}
    monkeypatch.setattr(gpu, "_process_query", dict)
    assert gpu.telemetry(100, ["GPU-A"]) == {"GPU-A": None}


def test_telemetry_accounts_descendants_groups_and_graphics_without_other_apps(
    telemetry_source,
):
    _, processes, _ = telemetry_source
    processes["GPU-A"] = [
        (100, "512 MiB", "C"),
        (102, "1024 MiB", "G"),
        (999, "8000 MiB", "G"),
    ]
    processes["GPU-B"] = [(101, "2048 MiB", "C"), (103, "512 MiB", "C")]
    assert gpu.telemetry(100, ["GPU-A", "GPU-B"]) == {"GPU-A": 1.5, "GPU-B": 2.5}
    assert gpu.telemetry(100, ["GPU-A"]) == {"GPU-A": None}


def test_telemetry_missing_or_mig_devices_are_individually_unknown(telemetry_source):
    devices, processes, _ = telemetry_source
    processes["GPU-A"] = [(100, "1024 MiB", "C")]
    assert gpu.telemetry(100, ["GPU-A", "GPU-missing"]) == {
        "GPU-A": 1.0,
        "GPU-missing": None,
    }
    devices[1]["mig_mode"] = "Enabled"
    assert gpu.telemetry(100, ["GPU-A", "GPU-B", "MIG-child"]) == {
        "GPU-A": 1.0,
        "GPU-B": None,
        "MIG-child": None,
    }


@pytest.mark.parametrize("memory", ["N/A", "[N/A]", "NaN MiB", "-1 MiB", "12 KiB"])
def test_unsupported_process_memory_never_becomes_zero(memory, telemetry_source):
    _, processes, _ = telemetry_source
    processes["GPU-A"] = [(100, memory, "C")]
    assert gpu.telemetry(100, ["GPU-A", "GPU-B"]) == {"GPU-A": None, "GPU-B": 0.0}


def test_uncertain_process_ownership_does_not_create_a_measurement(
    telemetry_source, monkeypatch
):
    _, processes, table = telemetry_source
    processes["GPU-A"] = [(400, "1024 MiB", "C")]
    assert gpu.telemetry(100, ["GPU-A", "GPU-B"]) == {"GPU-A": None, "GPU-B": 0.0}
    processes["GPU-A"] = [(999, "1024 MiB", "M")]
    assert gpu.telemetry(100, ["GPU-A"]) == {"GPU-A": None}
    table.pop(100)
    assert gpu.telemetry(100, ["GPU-B"]) == {"GPU-B": None}
    monkeypatch.setattr(gpu, "_process_table", lambda: None)
    assert gpu.telemetry(100, ["GPU-B"]) == {"GPU-B": None}


def test_posix_process_table_uses_portable_parent_and_group_columns(monkeypatch):
    calls = []
    monkeypatch.setattr(gpu, "os", types.SimpleNamespace(name="posix"))
    monkeypatch.setattr(
        gpu.subprocess,
        "check_output",
        lambda command, **kwargs: (
            calls.append(command) or "100 1 100\n101 100 102\n999 1 999\n"
        ),
    )
    assert gpu._process_table() == {100: (1, 100), 101: (100, 102), 999: (1, 999)}
    assert calls == [["ps", "-e", "-o", "pid=", "-o", "ppid=", "-o", "pgid="]]
    monkeypatch.setattr(
        gpu.subprocess, "check_output", lambda *_args, **_kwargs: "unavailable"
    )
    assert gpu._process_table() is None


def test_windows_process_snapshot_uses_toolhelp_and_closes_handle(monkeypatch):
    import ctypes

    closed = []
    entries = iter([(100, 1), (101, 100), (999, 1)])

    def next_entry(_handle, pointer):
        pair = next(entries, None)
        if pair is None:
            return False
        pointer._obj.th32ProcessID, pointer._obj.th32ParentProcessID = pair
        return True

    def function(call):
        class NativeFunction:
            def __call__(self, *args):
                return call(*args)

        return NativeFunction()

    kernel = types.SimpleNamespace(
        CreateToolhelp32Snapshot=function(lambda *_: 42),
        Process32FirstW=function(next_entry),
        Process32NextW=function(next_entry),
        CloseHandle=function(closed.append),
    )
    monkeypatch.setattr(
        ctypes, "WinDLL", lambda *_args, **_kwargs: kernel, raising=False
    )
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 18, raising=False)
    assert gpu._windows_process_table() == {
        100: (1, None),
        101: (100, None),
        999: (1, None),
    }
    assert closed == [42]
    kernel.Process32FirstW = function(lambda *_: False)
    assert gpu._windows_process_table() is None
    assert closed == [42, 42]


def test_native_xml_preserves_empty_process_lists_and_wddm_unknown(monkeypatch):
    xml = """<nvidia_smi_log>
<gpu><uuid>GPU-A</uuid><processes><process_info><pid>100</pid><type>G</type><used_memory>1024 MiB</used_memory></process_info></processes></gpu>
<gpu><uuid>GPU-B</uuid><processes /></gpu>
<gpu><uuid>GPU-C</uuid><driver_model><current_dm>WDDM</current_dm></driver_model><processes /></gpu>
<gpu><uuid>GPU-D</uuid><processes>N/A</processes></gpu>
<gpu><uuid>GPU-E</uuid><processes><unsupported_schema /></processes></gpu>
</nvidia_smi_log>"""
    monkeypatch.setattr(gpu.subprocess, "check_output", lambda *_args, **_kwargs: xml)
    assert gpu._process_query() == {
        "GPU-A": [(100, "1024 MiB", "G")],
        "GPU-B": [],
        "GPU-C": None,
        "GPU-D": None,
        "GPU-E": None,
    }
    monkeypatch.setattr(
        gpu.subprocess, "check_output", lambda *_args, **_kwargs: "not XML"
    )
    assert gpu._process_query() is None


def test_hardware_identity_ignores_indices_and_usage_but_preserves_physical_changes():
    devices = [
        {
            "uuid": "GPU-A",
            "index": 0,
            "name": "A",
            "total_gib": 16,
            "driver_version": "580",
            "mig_mode": "Disabled",
            "pci_bus_id": "01:00.0",
            "used_gib": 2,
        },
        {
            "uuid": "GPU-B",
            "index": 1,
            "name": "B",
            "total_gib": 24,
            "driver_version": "580",
            "mig_mode": "Disabled",
            "pci_bus_id": "02:00.0",
            "used_gib": 4,
        },
    ]
    original = gpu.hardware_identity(devices)
    reordered = [
        {**device, "index": 1 - device["index"], "used_gib": 10}
        for device in reversed(devices)
    ]
    assert gpu.hardware_identity(reordered) == original
    for field, changed in (
        ("uuid", "GPU-C"),
        ("name", "new GPU"),
        ("total_gib", 32),
        ("driver_version", "590"),
        ("mig_mode", "Enabled"),
        ("pci_bus_id", "03:00.0"),
    ):
        altered = [{**devices[0], field: changed}, devices[1]]
        assert gpu.hardware_identity(altered) != original


def test_memory_profiles_persist_peaks_and_budget_per_gpu(tmp_path):
    devices = [
        {
            "uuid": "GPU-A",
            "name": "A",
            "total_gib": 16,
            "free_gib": 8,
            "driver_version": "580",
        },
        {
            "uuid": "GPU-B",
            "name": "B",
            "total_gib": 24,
            "free_gib": 20,
            "driver_version": "580",
        },
    ]
    path = tmp_path / "memory.json"
    profiles = MemoryProfiles(path)
    config = {"gpu_ids": ("GPU-A", "GPU-B"), "memory": {"sharing_margin_gib": 1}}

    def identity(key):
        return ConfigurationIdentity(
            key,
            (),
            "runtime",
            tuple(json.dumps(item, sort_keys=True) for item in gpu.hardware_identity(devices)),
            "",
        )

    first, second = identity("first-key"), identity("second-key")
    profiles.record(first, "startup", {"GPU-A": 6.0, "GPU-B": 2.0})
    assert profiles.estimates(config, first)["startup"] == {
        "GPU-A": None,
        "GPU-B": None,
    }
    profiles.confirm(first, "startup")
    profiles.record(first, "active", {"GPU-A": 6.0, "GPU-B": 2.0})
    profiles.record(first, "active", {"GPU-A": 4.0, "GPU-B": 1.0})
    profiles.confirm(first, "active")
    profiles.record(second, "active", {"GPU-A": 4.0, "GPU-B": 1.0})
    profiles.confirm(second, "active")
    profiles = MemoryProfiles(path)
    assert profiles.estimates(config, first)["active"] == {"GPU-A": 6.0, "GPU-B": 2.0}
    assert profiles.sharing_budget(config, second) == {"GPU-A": 4.0, "GPU-B": 1.0}
    # The profile stores per-GPU measurements; placement and safety margin are policy.
    assert profiles.estimates(config, identity("changed-key"))["active"] == {
        "GPU-A": None,
        "GPU-B": None,
    }
    devices[0]["pci_bus_id"] = "changed-slot"
    assert profiles.get(identity("first-key")) is None
    devices[0]["uuid"] = "GPU-REPLACED"
    assert profiles.get(identity("first-key")) is None
    assert set(json.loads(path.read_text())["profiles"]) == {first.key(), second.key()}


def test_unknown_or_mig_telemetry_does_not_create_zero_budget(
    tmp_path, telemetry_source
):
    devices, _processes, _table = telemetry_source
    devices[0]["mig_mode"] = "Enabled"
    profiles = MemoryProfiles(tmp_path / "memory.json")
    identity = ConfigurationIdentity("config", (), "runtime", ("GPU-A",), "")
    config = {"gpu_ids": ("GPU-A",)}
    sample = gpu.telemetry(100, config["gpu_ids"])
    assert sample == {"GPU-A": None}
    profiles.record(identity, "active", sample)
    profiles.confirm(identity, "active")
    assert profiles.sharing_budget(config, identity) == {"GPU-A": None}
    devices.clear()
    assert gpu.telemetry(100, config["gpu_ids"]) == {"GPU-A": None}


def test_gpu_environment_and_generic_variant_override(tmp_path):
    record = {"name": "model", "backend": "llama.cpp", "load_target": "model.gguf"}
    assert launch_key(record, {"CUDA_VISIBLE_DEVICES": "0"}) != launch_key(
        record, {"CUDA_VISIBLE_DEVICES": "1"}
    )
    record["launch_env"] = {"CUDA_VISIBLE_DEVICES": "GPU-selected"}
    assert launch_key(record, {"CUDA_VISIBLE_DEVICES": "0"}) == launch_key(
        record, {"CUDA_VISIBLE_DEVICES": "1"}
    )
    path = tmp_path / "models.yaml"
    path.write_text("""backend_defaults:
  llama.cpp:
    launch_env: {CUDA_DEVICE_ORDER: PCI_BUS_ID}
models:
  model:
    backend: llama.cpp
    load_target: ./model.gguf
    launch_env: {CUDA_VISIBLE_DEVICES: GPU-A}
    variants:
      other:
        launch_env: {CUDA_VISIBLE_DEVICES: GPU-B}
""")
    variant = Registry(path, tmp_path / "cache").get_model("model@other")
    assert variant["launch_env"] == {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": "GPU-B",
    }


@pytest.fixture
def resident_processes(monkeypatch):
    children, workers = [], []

    class DeferredThread:
        def __init__(self, target, args=(), **_kwargs):
            self.run = lambda: target(*args)

        def start(self):
            workers.append(self.run)

        def join(self):
            pass

    def launch(*_args):
        child = types.SimpleNamespace(pid=100 + len(children), running=True)
        child.poll = lambda: None if child.running else 0
        children.append(child)
        return child

    monkeypatch.setattr("inference_manager.backend.launch_child", launch)
    monkeypatch.setattr("inference_manager.backend.stream_child_logs", lambda *_args: None)
    monkeypatch.setattr("inference_manager.backend.threading.Thread", DeferredThread)
    monkeypatch.setattr(gpu, "gpu_memory_snapshot", dict)
    return children, workers


def test_cleanup_preserves_other_managers_and_busy_residents(
    tmp_path, monkeypatch, resident_processes
):
    backend = types.SimpleNamespace(
        NAME="native",
        _SOURCE_DIGEST="native",
        busy=lambda *_args: True,
    )
    manager = BackendManager(
        tmp_path, "http://127.0.0.1:8001", runtime_env={}, backends={"native": backend}
    )
    monkeypatch.setattr(
        manager, "_next_port_locked", lambda: 40000 + len(manager.residents)
    )
    first = manager.start_instance({"name": "image", "backend": "native"})
    with pytest.raises(BackendError, match="queued or running jobs"):
        manager.stop_instance(first)
    second = manager.start_instance({"name": "next", "backend": "native"})
    manager.select_instance(second)
    assert set(manager.residents) == {first, second}
    assert all(child.running for child in resident_processes[0])
    with pytest.raises(BackendError, match="queued or running jobs"):
        manager.unload()


def test_idle_readiness_then_lazy_gpu_allocation_is_measured(
    tmp_path, monkeypatch, resident_processes
):
    record = {
        "name": "images",
        "backend": "native",
        "load_target": "local",
        "gpu_ids": ["GPU-A"],
        "memory": {"calibration_operations": 1},
    }
    plugin = types.SimpleNamespace(
        NAME="native", _SOURCE_DIGEST="native", model_names=lambda *_args: ["images"]
    )
    manager = BackendManager(
        tmp_path, "http://127.0.0.1:8001", runtime_env={}, backends={"native": plugin}
    )
    monkeypatch.setattr(manager, "_next_port_locked", lambda: 40000)
    devices = [
        {
            "uuid": "GPU-A",
            "name": "A",
            "total_gib": 16,
            "free_gib": 12,
            "driver_version": "580",
        }
    ]
    monkeypatch.setattr(gpu, "gpu_memory_snapshot", lambda: {"devices": devices})
    usage = {"GPU-A": 0.0}
    manager.calibration.telemetry = lambda _pid, _gpu_ids: usage
    instance_id = manager.start_instance(record)
    entry = manager.residents[instance_id]

    def sample_window():
        window = manager.calibration.windows[instance_id]
        manager.calibration._sample(window)
        if not window.repeat:
            manager.calibration._stop(instance_id)

    sample_window()
    assert manager.ready_instance(instance_id)
    sample_window()
    estimates = manager.memory.estimates(entry.configuration, entry.identity)
    assert estimates["startup"] == estimates["idle"] == {"GPU-A": 0.0}
    assert estimates["active"] == {"GPU-A": None}
    binding = manager.bind_request(instance_id, kind="job")
    usage = {"GPU-A": 4}
    sample_window()
    manager.request_event(binding.request_id, "submitted")
    assert manager.calibration.status(instance_id)["successful_operations"] == 0
    manager.request_event(binding.request_id, "completed")
    usage = {"GPU-A": 1}
    sample_window()
    assert manager.memory.sharing_budget(entry.configuration, entry.identity) == {
        "GPU-A": 4
    }
    assert manager.calibration.status(instance_id)["complete"]
    workers = len(resident_processes[1])
    later = manager.bind_request(instance_id)
    manager.request_event(later.request_id, "completed")
    assert len(resident_processes[1]) == workers
    manager.calibration.close()


def test_launch_and_stop_leave_other_instances_offload_files(
    tmp_path, monkeypatch, resident_processes
):
    other = tmp_path / "vllm_offload_other.mmap"
    other.write_bytes(b"owned by another backend")
    manager = BackendManager(tmp_path, "http://127.0.0.1:8001", runtime_env={})
    monkeypatch.setattr(manager, "_next_port_locked", lambda: 40000)
    monkeypatch.setattr(
        "inference_manager.backend.stop_child", lambda child: setattr(child, "running", False)
    )
    record = {
        "name": "one",
        "backend": "vllm",
        "load_target": "org/example",
        "args": {"kv-offloading-size": 16},
    }
    instance_id = manager.start_instance(record)
    assert other.read_bytes() == b"owned by another backend"
    manager.stop_instance(instance_id)
    assert other.read_bytes() == b"owned by another backend"
