from __future__ import annotations

import hashlib
import os
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from inference_manager.identity import IdentityStore
from inference_manager.memory import MemoryProfiles
from inference_manager.monkey_patches import fingerprints, patch_files
from inference_manager.runtime import python_executable


def write(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(contents if isinstance(contents, bytes) else contents.encode())
    return path


@pytest.fixture
def setup(tmp_path):
    root = tmp_path / "configuration with spaces"
    checkpoint = write(root / "weights/model.safetensors", b"first weights")
    source = write(
        root / "native/main.py", "raise RuntimeError('never import native code')"
    )
    module = write(
        root / "plugin/__init__.py", "raise RuntimeError('never import native code')"
    )
    runtime = root / "runtime"
    write(runtime / "pyvenv.cfg", "version = 3.12.9")
    write(
        runtime / "lib/python3.12/site-packages/native-1.dist-info/RECORD",
        "native/library.so,sha256=first,100",
    )
    config = {
        "name": "example",
        "backend": "fake",
        "load_target": str(checkpoint.parent),
        "args": {"context": 2048},
        "environment": {"CUDA_VISIBLE_DEVICES": "GPU-A"},
        "paths": {"source": str(source.parent), "runtime": str(runtime)},
        "gpu_ids": ("GPU-A",),
        "offload_modes": ("sleep",),
        "memory": {"concurrency": 2, "sharing_margin_gib": 2},
        "artifacts": {"resolved_dependencies": {}},
    }
    hardware = [
        {
            "uuid": "GPU-A",
            "name": "A",
            "driver_version": "580",
            "total_gib": 24,
            "index": 0,
            "used_gib": 4,
            "mig_mode": "Disabled",
            "pci_bus_id": "01:00.0",
        },
        {
            "uuid": "GPU-B",
            "name": "B",
            "driver_version": "580",
            "total_gib": 16,
            "index": 1,
            "used_gib": 8,
            "mig_mode": "Disabled",
            "pci_bus_id": "02:00.0",
        },
    ]
    plugin = SimpleNamespace(__file__=str(module), MODEL_REQUIRED=True)
    return SimpleNamespace(
        root=root,
        checkpoint=checkpoint,
        source=source,
        module=module,
        runtime=runtime,
        configuration=config,
        plugin=plugin,
        hardware=hardware,
        store=IdentityStore(root / "state/fingerprint-cache.json"),
        prepared={},
    )


def resolve(setup, **overrides):
    values = {
        key: getattr(setup, key)
        for key in ("configuration", "plugin", "prepared", "hardware")
    }
    values.update(overrides)
    return setup.store.resolve(**values)


@pytest.mark.parametrize(
    "field,value",
    [
        ("args", {"context": 4096}),
        ("environment", {"CUDA_VISIBLE_DEVICES": "GPU-A", "NATIVE_MODE": "other"}),
        ("memory", {"concurrency": 3, "sharing_margin_gib": 2}),
        ("offload_modes", ("other",)),
        ("gpu_ids", ("GPU-B",)),
        ("checkpoint", b"changed weights"),
        ("source", b"changed backend"),
        ("driver_version", "590"),
        ("patches", "changed patch fingerprint"),
    ],
)
def test_effective_changes_invalidate_persisted_memory_profiles(setup, field, value):
    first = resolve(setup)
    profiles = MemoryProfiles(setup.root / "state/memory.json")
    profiles.record(first, "startup", {"GPU-A": 3.0})
    profiles.confirm(first, "startup")
    reloaded = MemoryProfiles(profiles.path)
    assert reloaded.estimates(setup.configuration, first)["startup"] == {"GPU-A": 3.0}
    if field in {"checkpoint", "source"}:
        getattr(setup, field).write_bytes(value)
    elif field == "driver_version":
        setup.hardware[0][field] = value
    elif field == "patches":
        setup.prepared["_plugin_launch_fingerprint"] = {field: value}
    else:
        setup.configuration[field] = value
    changed = resolve(setup)
    assert reloaded.get(changed) is None
    assert all(value is None for value in reloaded.estimates(setup.configuration, changed)["startup"].values())
    assert reloaded.get(first) is not None
    reloaded.reset(first)
    assert MemoryProfiles(profiles.path).get(first) is None


def test_private_runtime_values_and_gpu_enumeration_do_not_change_identity(setup):
    first = resolve(setup)
    changed = deepcopy(setup.configuration)
    changed.update(pid=123, port=42000, launch_id="temporary", instance_id="resident")
    changed["environment"].update(
        INFERENCE_MANAGER_BACKEND_PORT="42000",
        INFERENCE_MANAGER_LAUNCH_KEY="temporary",
        INFERENCE_MANAGER_STATUS_FILE="private-status.json",
        PYTEST_CURRENT_TEST="case",
    )
    hardware = [
        {**device, "index": 10 + index, "used_gib": 12, "free_gib": 0}
        for index, device in enumerate(reversed(setup.hardware))
    ]
    assert resolve(setup, configuration=changed, hardware=hardware) == first
    assert setup.configuration["environment"] == {"CUDA_VISIBLE_DEVICES": "GPU-A"}
    hardware[0]["driver_version"] = "590"
    assert resolve(setup, hardware=hardware).gpu_identities != first.gpu_identities


def test_checkpoint_content_cache_survives_restart_and_detects_same_size_edit(
    setup, monkeypatch
):
    first = resolve(setup)
    setup.store = IdentityStore(setup.store.path)
    original = hashlib.file_digest
    hashed = []

    def count(stream, algorithm):
        hashed.append(Path(stream.name))
        return original(stream, algorithm)

    monkeypatch.setattr(hashlib, "file_digest", count)
    assert resolve(setup) == first
    assert hashed == []
    before = setup.checkpoint.stat()
    setup.checkpoint.write_bytes(b"other weights")
    os.utime(setup.checkpoint, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert resolve(setup).checkpoint_digests != first.checkpoint_digests
    assert hashed == [setup.checkpoint.resolve()]
    setup.checkpoint.unlink()
    assert resolve(setup).checkpoint_digests != first.checkpoint_digests


def test_dependencies_have_deterministic_order_and_content_identity(setup):
    first_dep = write(setup.root / "draft model.gguf", b"draft")
    second_dep = write(setup.root / "vision adapter.gguf", b"vision")
    dependencies = {"draft": str(first_dep), "vision": str(second_dep)}
    setup.configuration["artifacts"]["resolved_dependencies"] = dependencies
    first = resolve(setup)
    setup.configuration["artifacts"]["resolved_dependencies"] = dict(
        reversed(list(dependencies.items()))
    )
    assert resolve(setup) == first
    first_dep.write_bytes(b"new draft")
    assert resolve(setup).checkpoint_digests != first.checkpoint_digests


@pytest.mark.parametrize("target", ["source", "module"])
def test_native_source_and_plugin_content_are_not_imported(setup, target):
    first = resolve(setup)
    getattr(setup, target).write_text(
        "raise RuntimeError('changed, still never imported')"
    )
    assert resolve(setup).installation_digest != first.installation_digest


def test_dependency_metadata_changes_without_walking_installed_packages(
    setup, monkeypatch
):
    package = setup.runtime / "lib/python3.12/site-packages"
    library = write(package / "native/library.so", b"huge native package fixture")
    walk = os.walk

    def bounded_walk(path, *args, **kwargs):
        assert not Path(path).resolve().is_relative_to(setup.runtime.resolve())
        return walk(path, *args, **kwargs)

    monkeypatch.setattr(os, "walk", bounded_walk)
    first = resolve(setup)
    # Deliberate boundary: unrecorded manual site-packages edits need reinstall/reset.
    library.write_bytes(b"edited without package metadata update")
    assert resolve(setup) == first
    write(package / "native-1.dist-info/RECORD", "native/library.so,sha256=second,101")
    assert resolve(setup).installation_digest != first.installation_digest
    second = resolve(setup)
    write(package / "extra-2.dist-info/METADATA", "Name: extra\nVersion: 2\n")
    assert resolve(setup).installation_digest != second.installation_digest


def test_patch_entrypoint_helpers_and_binary_assets_change_identity(setup):
    bundle = setup.root / "custom patches"
    entry = write(
        bundle / "patch_example.py", "def apply(): raise RuntimeError('do not execute')"
    )
    helper = write(bundle / "helpers.py", "VALUE = 1")
    asset = write(bundle / "tables.bin", b"binary patch asset")

    def patched():
        return resolve(
            setup,
            prepared={
                "_plugin_launch_fingerprint": {
                    "patches": fingerprints(patch_files([{"root": str(bundle), "paths": ["./"]}], setup.root))
                }
            },
        )

    for path in (entry, helper, asset):
        first = patched()
        path.write_bytes(path.read_bytes() + b" changed")
        assert patched().patch_digest != first.patch_digest


def test_custom_node_symlinks_and_nested_source_directories_are_fingerprinted(setup):
    setup.plugin.IDENTITY_EXCLUDE_DIRS = {"models", "user"}
    ignored = write(
        setup.source.parent / "models/checkpoint.json", "ignored native data"
    )
    nested = write(
        setup.source.parent / "custom_nodes/node/models/layer.py", "VERSION = 1"
    )
    external = write(setup.root / "external node/web/extension.js", "version = 1")
    try:
        (setup.source.parent / "custom_nodes/linked").symlink_to(
            external.parent.parent, target_is_directory=True
        )
        (external.parent.parent / "cycle").symlink_to(
            setup.source.parent, target_is_directory=True
        )
    except OSError:
        pytest.skip("symlinks unavailable")
    first = resolve(setup)
    ignored.write_text("changed data")
    assert resolve(setup) == first
    nested.write_text("VERSION = 2")
    second = resolve(setup)
    assert second.installation_digest != first.installation_digest
    external.write_text("version = 2")
    assert resolve(setup).installation_digest != second.installation_digest


def test_file_changed_during_hash_is_not_cached(setup, monkeypatch):
    original = hashlib.file_digest

    def mutate(stream, algorithm):
        result = original(stream, algorithm)
        Path(stream.name).write_bytes(b"changed during fingerprint")
        return result

    monkeypatch.setattr(hashlib, "file_digest", mutate)
    with pytest.raises(ValueError, match="changed while fingerprinting"):
        setup.store.file(setup.checkpoint)
    assert str(setup.checkpoint.resolve()) not in setup.store.files


def test_corrupt_cache_entry_is_rehashed(setup):
    setup.store.files[str(setup.checkpoint.resolve())] = []
    assert (
        setup.store.file(setup.checkpoint)
        == hashlib.sha256(setup.checkpoint.read_bytes()).hexdigest()
    )


def test_backend_hooks_cover_executable_adapter_libraries_and_native_config(setup):
    from inference_manager.backends import comfyui, llama_cpp, vllm

    executable = write(python_executable(setup.runtime), b"native interpreter")
    adapter = write(setup.runtime / "adapter/inference_manager/start_vllm.py", "VERSION = 1")
    plugin = SimpleNamespace(_SOURCE_DIGEST="vllm", identity_files=vllm.identity_files)
    first = resolve(setup, plugin=plugin)
    adapter.write_text("VERSION = 2")
    assert (
        resolve(setup, plugin=plugin).installation_digest != first.installation_digest
    )
    first = resolve(setup, plugin=plugin)
    executable.write_bytes(b"new native interpreter")
    assert (
        resolve(setup, plugin=plugin).installation_digest != first.installation_digest
    )

    binary = write(setup.runtime / "bin/llama-server", b"native server")
    library = write(binary.parent / "libggml.so.1", b"native library")
    setup.configuration["environment"]["INFERENCE_MANAGER_LLAMA_SERVER_BIN"] = str(binary)
    plugin = SimpleNamespace(
        _SOURCE_DIGEST="llama", identity_files=llama_cpp.identity_files
    )
    first = resolve(setup, plugin=plugin)
    library.write_bytes(b"new native library")
    assert (
        resolve(setup, plugin=plugin).installation_digest != first.installation_digest
    )

    config_file = write(setup.root / "native paths.yaml", "models: /one")
    config = {
        **setup.configuration,
        "load_target": None,
        "args": {"extra-model-paths-config": str(config_file)},
    }
    config["environment"] = {
        "INFERENCE_MANAGER_COMFYUI_SOURCE_DIR": str(setup.source.parent),
        "INFERENCE_MANAGER_COMFYUI_PYTHON": str(executable),
    }
    plugin = SimpleNamespace(
        _SOURCE_DIGEST="comfy",
        MODEL_REQUIRED=False,
        identity_files=comfyui.identity_files,
    )
    first = resolve(setup, configuration=config, plugin=plugin)
    config_file.write_text("models: /two")
    assert (
        resolve(setup, configuration=config, plugin=plugin).installation_digest
        != first.installation_digest
    )


def test_windows_cache_stamp_uses_native_change_time(setup, monkeypatch):
    import ctypes
    import sys

    from inference_manager import identity

    clock = [100]
    handles = []

    class Query:
        def __call__(self, handle, info_class, info, _size):
            assert info_class == 0  # FileBasicInfo
            handles.append(handle)
            info._obj.ChangeTime = clock[0]
            return True

    monkeypatch.setattr(
        ctypes,
        "WinDLL",
        lambda *_args, **_kwargs: SimpleNamespace(GetFileInformationByHandleEx=Query()),
        raising=False,
    )
    monkeypatch.setitem(
        sys.modules,
        "msvcrt",
        SimpleNamespace(get_osfhandle=lambda descriptor: descriptor),
    )
    monkeypatch.setattr(identity, "os", SimpleNamespace(name="nt"))
    first = identity._stamp(setup.checkpoint.stat(), setup.checkpoint)
    clock[0] = 101
    second = identity._stamp(setup.checkpoint.stat(), setup.checkpoint)
    assert first[:-1] == second[:-1]
    assert first[-1] == 100 and second[-1] == 101
    assert len(handles) == 2
