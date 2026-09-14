from __future__ import annotations

import builtins
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

import inference_manager.backends.vllm.patches as patch_loader
import inference_manager.monkey_patches as patch_helpers
from inference_manager.backends.vllm.patches import apply_patches
from inference_manager.monkey_patches import load_module, patch_files, validate_selections


ROOT = Path(__file__).resolve().parent.parent
PATCH_ROOT = patch_loader.PATCH_ROOT


def test_patch_variants_prefer_specificity_then_revision_and_allow_explicit_files(tmp_path):
    root = tmp_path / 'patches'
    leaf = root / 'nvfp4/kv_cache'
    leaf.mkdir(parents=True)
    broad = leaf / 'patch_broad.py'
    narrow = leaf / 'patch_narrow.py'
    exact = leaf / 'patch_exact.py'
    for path, targets, revision in (
        (broad, {'vllm': '>=0.28,<0.30'}, '99'),
        (narrow, {'vllm': '>=0.28,<0.29'}, '2'),
        (exact, {'vllm': '==0.28.1', 'torch': '>=2'}, '1'),
    ):
        path.write_text(f'TARGET_PACKAGES = {targets!r}\nPATCH_VERSION = {revision!r}\nraise AssertionError("no import")\n')
    installed = {'vllm': '0.28.1', 'torch': '2.1'}
    assert list(patch_files(['nvfp4'], root, installed=installed)) == [exact]
    assert list(patch_files(['nvfp4/kv_cache'], root, installed={'vllm': '0.28.2'})) == [narrow]
    assert list(patch_files(['nvfp4'], root, installed={'vllm': '0.29.0'})) == [broad]
    for selections in (['nvfp4', 'nvfp4/kv_cache/patch_broad.py'], ['nvfp4/kv_cache/patch_broad.py', 'nvfp4']):
        assert list(patch_files(selections, root, installed=installed)) == [broad]
    with pytest.raises(RuntimeError, match='no compatible'):
        patch_files(['nvfp4/kv_cache/patch_exact.py'], root, installed={'vllm': '0.29'})
    newer = leaf / 'patch_newer.py'
    newer.write_text(narrow.read_text().replace("'2'", "'3'"))
    assert list(patch_files(['nvfp4'], root, installed={'vllm': '0.28.2'})) == [newer]
    (leaf / 'patch_tied.py').write_text(newer.read_text())
    with pytest.raises(RuntimeError, match='ambiguous'):
        patch_files(['nvfp4'], root, installed={'vllm': '0.28.2'})
    with pytest.raises(RuntimeError, match='no compatible'):
        patch_files(['nvfp4'], root, installed={'vllm': '0.31'})
    (root / 'nvfp4/patch_mixed.py').write_text(broad.read_text())
    with pytest.raises(ValueError, match='leaf patch directories'):
        patch_files(['nvfp4'], root)


def _require_vllm_028() -> Path:
    python = ROOT / ".venv/bin/python"
    if not python.is_file():
        pytest.skip("pinned vLLM environment is unavailable")
    found = subprocess.run(
        [
            str(python),
            "-c",
            "from importlib.metadata import version; print(version('vllm'))",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if found.returncode != 0 or found.stdout.strip() != "0.28.0":
        pytest.skip("offline smoke requires the staged vLLM 0.28.0 runtime")
    return python


def test_configured_patch_files_run_in_order(tmp_path, monkeypatch) -> None:
    patch_dir = tmp_path / "patches"
    patch_dir.mkdir()
    for name in ("first", "second"):
        (patch_dir / name).mkdir()
        (patch_dir / name / f"patch_{name}.py").write_text(
            "TARGET_PACKAGES = {'test-package': '>=1,<=1'}\n"
            f"import builtins\ndef apply():\n    builtins._patch_order.append('{name}')\n",
            encoding="utf-8",
        )
    monkeypatch.setattr(builtins, "_patch_order", [], raising=False)
    monkeypatch.setattr(patch_helpers, "package_version", lambda _name: "1")

    apply_patches([{"root": str(patch_dir), "paths": ["first/patch_first.py", "second/patch_second.py"]}])

    assert builtins._patch_order == ["first", "second"]


def test_all_patch_files_are_validated_before_any_patch_runs(
    tmp_path, monkeypatch
) -> None:
    patch_dir = tmp_path / "patches"
    patch_dir.mkdir()
    (patch_dir / "first").mkdir()
    (patch_dir / "first/patch_first.py").write_text(
        "TARGET_PACKAGES = {'test-package': '1'}\n"
        "import builtins\ndef apply():\n    builtins._patch_order.append('first')\n",
        encoding="utf-8",
    )
    (patch_dir / "broken").mkdir()
    (patch_dir / "broken/patch_broken.py").write_text(
        "TARGET_PACKAGES = {'test-package': '1'}\nvalue = 1\n", encoding="utf-8"
    )
    monkeypatch.setattr(builtins, "_patch_order", [], raising=False)
    monkeypatch.setattr(patch_helpers, "package_version", lambda _name: "1")

    with pytest.raises(RuntimeError, match="must define apply"):
        apply_patches([{"root": str(patch_dir), "paths": ["first/patch_first.py", "broken/patch_broken.py"]}])

    assert builtins._patch_order == []


def test_patch_targets_reject_everything_before_mutation(tmp_path, monkeypatch) -> None:
    patch_dir = tmp_path / "patches"
    patch_dir.mkdir()
    (patch_dir / "first").mkdir()
    patch_dir.joinpath("first/patch_first.py").write_text(
        "TARGET_PACKAGES = {'vllm': '0.28.0'}\n"
        "raise AssertionError('incompatible batches must not import patches')\n"
        "import builtins\ndef apply():\n    builtins._patch_order.append('first')\n",
        encoding="utf-8",
    )
    (patch_dir / "wrong").mkdir()
    patch_dir.joinpath("wrong/patch_wrong.py").write_text(
        "TARGET_PACKAGES = {'vllm': '0.29.0'}\n"
        "import builtins\ndef apply():\n    builtins._patch_order.append('wrong')\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(builtins, "_patch_order", [], raising=False)
    monkeypatch.setattr(patch_helpers, "package_version", lambda _name: "0.28.0")

    with pytest.raises(RuntimeError, match=r"wrong.*vllm==0\.29\.0.*0\.28\.0"):
        apply_patches([{"root": str(patch_dir), "paths": ["first/patch_first.py", "wrong/patch_wrong.py"]}])

    assert builtins._patch_order == []


def test_apply_last_patches_keep_stable_order(tmp_path, monkeypatch) -> None:
    patch_dir = tmp_path / "patches"
    patch_dir.mkdir()
    for name, apply_last in (("last_one", True), ("first", False), ("last_two", True)):
        (patch_dir / name).mkdir()
        patch_dir.joinpath(name, f"patch_{name}.py").write_text(
            "TARGET_PACKAGES = {'test-package': '1'}\n"
            f"APPLY_LAST = {apply_last!r}\n"
            f"import builtins\ndef apply():\n    builtins._patch_order.append('{name}')\n",
            encoding="utf-8",
        )
    monkeypatch.setattr(builtins, "_patch_order", [], raising=False)
    monkeypatch.setattr(patch_helpers, "package_version", lambda _name: "1")

    apply_patches([{"root": str(patch_dir), "paths": ["last_one/patch_last_one.py", "first/patch_first.py", "last_two/patch_last_two.py"]}])

    assert builtins._patch_order == ["first", "last_one", "last_two"]


def test_shipped_patch_groups_load() -> None:
    assert {path.name for path in PATCH_ROOT.iterdir() if path.is_dir() and path.name != "__pycache__"} == {"sm120", "nvfp4", "qwen"}
    files = patch_files(["sm120/nvfp4_kv_sm120/patch_nvfp4_kv_sm120.py", "sm120", "nvfp4", "qwen/"], PATCH_ROOT)
    assert len(files) == 9
    assert set(files.values()) == {PATCH_ROOT}
    for path, root in files.items():
        patch = load_module(path, root)
        assert callable(patch.apply)
        assert patch.TARGET_PACKAGES["vllm"] == "0.28.0"


def test_directory_selection_deduplicates_and_orders_apply_last_globally(
    tmp_path, monkeypatch
) -> None:
    directory = tmp_path / "patches"
    nested = directory / "nested"
    nested.mkdir(parents=True)
    (directory / "helper.py").write_text("VALUE = 'nested'\n", encoding="utf-8")
    (directory / "last").mkdir()
    (directory / "last/patch_last.py").write_text(
        "TARGET_PACKAGES = {'test-package': '1'}\nAPPLY_LAST = True\n"
        "import builtins\ndef apply(): builtins._patch_order.append('last')\n",
        encoding="utf-8",
    )
    (nested / "patch_first.py").write_text(
        "TARGET_PACKAGES = {'test-package': '1'}\n"
        "from ..helper import VALUE\n"
        "import builtins\ndef apply(): builtins._patch_order.append(VALUE)\n",
        encoding="utf-8",
    )
    # Helpers are importable but are not implicitly executed as patch entrypoints.
    (directory / "not_an_entrypoint.py").write_text(
        "raise AssertionError('helper was selected as patch')\n", encoding="utf-8"
    )
    monkeypatch.setattr(builtins, "_patch_order", [], raising=False)
    monkeypatch.setattr(patch_helpers, "package_version", lambda _name: "1")
    monkeypatch.setattr(patch_loader, "PATCH_ROOT", directory)
    apply_patches(["last/patch_last.py", ".", "nested/patch_first.py"])

    assert builtins._patch_order == ["nested", "last"]
    builtins._patch_order.clear()
    apply_patches(["nested"])
    assert builtins._patch_order == ["nested"]


def test_helpers_with_same_name_are_isolated_between_patch_bundles(tmp_path):
    modules = []
    for name in ("first", "second"):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "__init__.py").write_text(
            f"PACKAGE = {name!r}\n", encoding="utf-8"
        )
        (directory / "helper.py").write_text(f"VALUE = {name!r}\n", encoding="utf-8")
        patch = directory / "patch_example.py"
        patch.write_text(
            "from .helper import VALUE\nfrom . import PACKAGE\n", encoding="utf-8"
        )
        modules.append(load_module(patch))
    assert [module.VALUE for module in modules] == ["first", "second"]
    assert [module.PACKAGE for module in modules] == ["first", "second"]


def test_bundle_paths_require_explicit_confined_single_root(tmp_path):
    for path in ("", "../patch.py", r"..\patch.py", "/patch.py", r"C:\patch.py", r"C:patch.py", r"\\host\share\patch.py"):
        with pytest.raises(ValueError, match="within monkey_patches"):
            validate_selections([path])
    for path in ("../patch.py", r"..\patch.py", "/patch.py", r"C:\patch.py", r"C:patch.py", r"\\host\share\patch.py"):
        with pytest.raises(ValueError, match="explicit relative"):
            validate_selections([{"paths": [path]}])
    root = tmp_path / "bundle"
    group = root / "group"
    group.mkdir(parents=True)
    patch = group / "patch_one.py"
    patch.write_text("def apply(): pass\n")
    assert patch_files([{"paths": ["group/patch_one.py", "group/", r"group\patch_one.py"]}], root) == {patch: root}
    bundles = [{"paths": ["group/"]}, {"root": str(group), "paths": ["patch_one.py"]}]
    assert patch_files(bundles, root) == patch_files(list(reversed(bundles)), root) == {patch: root}
    outside = tmp_path / "patch_outside.py"
    outside.write_text("raise AssertionError('outside patch executed')\n")
    try:
        (root / "patch_escape.py").symlink_to(outside)
    except (OSError, NotImplementedError):
        return  # Symlink creation can require privileges on Windows.
    with pytest.raises(ValueError, match="escapes its root"):
        patch_files([{"paths": ["./"]}], root)


def test_shared_rewriter_loads_in_an_isolated_adapter_and_composes(tmp_path):
    import inference_manager.monkey_patches as loader

    # Older adapters carry this standalone bundle loader, not the new helper API.
    shutil.copy2(loader.__file__, tmp_path / "legacy_adapter.py")
    (tmp_path / "native.py").write_text(
        "OFFSET = 1\ndef answer(value):\n    return value + OFFSET\n"
    )
    script = """
import sys
from functools import wraps
from pathlib import Path
from legacy_adapter import load_module
import native

directory = Path(sys.argv[1])
patches = [load_module(directory / name, directory) for name in (
    "sm120/nvfp4_kv_sm120/patch_nvfp4_kv_sm120.py", "qwen/dflash2/patch_dflash2.py",
    "nvfp4/nvfp4_xqa_decode/patch_nvfp4_xqa_decode.py", "qwen/qwen_mtp_pp2/patch_qwen_mtp_pp2.py"
)]
assert len({patch._rewrite.func for patch in patches}) == 1
assert "inference_manager" not in sys.modules
assert "llm_control" not in sys.modules

@wraps(native.answer)
def wrapped(value):
    return native.answer(value)

rewritten = patches[0]._rewrite(wrapped, [("OFFSET", "(OFFSET + 1)", 1)])
composed = patches[1]._rewrite(rewritten, [("+ 1", "+ 2", 1)])
assert composed(10) == 13
assert composed.__module__ == native.answer.__module__
assert composed.__qualname__ == native.answer.__qualname__
assert "(OFFSET + 2)" in composed._inference_manager_patch_source
for patch in patches:
    try:
        patch._rewrite(native.answer, [("missing", "replacement", 1)])
    except RuntimeError as exc:
        assert str(exc) == f"{patch.NAME} does not support this vLLM source: expected 1, found 0: 'missing'"
    else:
        raise AssertionError("source mismatch was accepted")
assert native.answer(10) == 11
"""
    subprocess.run(
        [sys.executable, "-S", "-c", script, str(PATCH_ROOT)],
        cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(tmp_path)}, check=True,
        capture_output=True, text=True, timeout=30,
    )


def test_migration_resolves_legacy_precedence_before_normal_loading(tmp_path, monkeypatch):
    from inference_manager.backends.vllm.migration import convert_record_patches

    legacy = tmp_path / "bugfixes"
    canonical = tmp_path / "backends/vllm/monkey_patches"
    legacy.mkdir()
    canonical.mkdir(parents=True)
    for path, value in ((legacy / "custom.py", "legacy"), (canonical / "patch_custom.py", "canonical")):
        path.write_text(
            "TARGET_PACKAGES = {'test-package': '1'}\n"
            f"VALUE = {value!r}\n"
            "import builtins\ndef apply(): builtins._patch_order.append(VALUE)\n",
            encoding="utf-8",
        )
    assert convert_record_patches({"vllm_patches": ["custom"]}, tmp_path)["monkey_patches"] == [
        {"root": str(legacy), "paths": ["custom.py"]}
    ]
    (tmp_path / "config.yaml").touch()
    converted = convert_record_patches({
        "vllm_patches": ["custom", "patch_custom"],
        "monkey_patches": [str(legacy / "custom.py")],
    }, tmp_path)
    monkeypatch.setattr(builtins, "_patch_order", [], raising=False)
    monkeypatch.setattr(patch_helpers, "package_version", lambda _name: "1")
    apply_patches(converted["monkey_patches"])
    assert builtins._patch_order == ["canonical", "legacy"]
    collision = tmp_path / "custom"
    collision.mkdir()
    (collision / "patch_directory.py").write_text(
        "TARGET_PACKAGES = {'test-package': '1'}\n"
        "import builtins\ndef apply(): builtins._patch_order.append('directory')\n",
        encoding="utf-8",
    )
    converted = convert_record_patches({"vllm_patches": ["custom"]}, tmp_path)
    assert converted["monkey_patches"] == [{"root": str(collision), "paths": ["./"]}]
    apply_patches(converted["monkey_patches"])
    assert builtins._patch_order[-1] == "directory"


def test_patch_fingerprint_includes_helper_code_and_assets(tmp_path):
    from inference_manager.backends import vllm

    directory = tmp_path / "patches"
    directory.mkdir()
    (directory / "patch_example.py").write_text("def apply(): pass\n", encoding="utf-8")
    helper = directory / "helper.py"
    helper.write_text("VALUE = 1\n", encoding="utf-8")
    asset = directory / "kernel.patch"
    asset.write_text("first\n", encoding="utf-8")
    record = {"monkey_patches": [{"root": str(directory), "paths": ["patch_example.py"]}]}

    def fingerprint():
        return vllm.prepare_launch(record, parking_enabled=False)[
            "_plugin_launch_fingerprint"
        ]["patches"]

    original = fingerprint()
    cache = directory / "__pycache__"
    cache.mkdir()
    (cache / "helper.pyc").write_bytes(b"runtime cache")
    assert fingerprint() == original
    helper.write_text("VALUE = 2\n", encoding="utf-8")
    changed_helper = fingerprint()
    assert changed_helper != original
    asset.write_text("other\n", encoding="utf-8")
    assert fingerprint() != changed_helper


def test_patch_conversion_preserves_variants_and_rejects_unknown_aliases(tmp_path):
    from inference_manager.backends.vllm.migration import convert_record_patches

    original = {
        "vllm_patches": ["nvfp4_kv_sm120"],
        "variants": {"extra": {"monkey_patches": [str(PATCH_ROOT / "patch_nvfp4_xqa_decode.py")]}},
    }
    converted = convert_record_patches(original, tmp_path)
    assert converted["monkey_patches"] == [{"paths": ["sm120/nvfp4_kv_sm120/patch_nvfp4_kv_sm120.py"]}]
    assert converted["variants"]["extra"]["monkey_patches"] == [{"paths": ["nvfp4/nvfp4_xqa_decode/patch_nvfp4_xqa_decode.py"]}]
    assert convert_record_patches(converted, tmp_path) == converted
    assert original["vllm_patches"] == ["nvfp4_kv_sm120"]
    grouped = convert_record_patches({"monkey_patches": [str(PATCH_ROOT)]}, tmp_path)
    assert grouped["monkey_patches"] == [{"paths": [
        path.relative_to(PATCH_ROOT).as_posix()
        for path in sorted(PATCH_ROOT.rglob("patch_*.py"), key=lambda path: path.name)
    ]}]
    with pytest.raises(ValueError, match="unknown legacy vllm patch"):
        convert_record_patches({"vllm_patches": ["does_not_exist"]}, tmp_path)




def test_flashinfer_plan_workspace_patch_fences_only_reuse(monkeypatch) -> None:
    patch = load_module(PATCH_ROOT / "nvfp4/flashinfer_plan_workspace_fence/patch_flashinfer_plan_workspace_fence.py", PATCH_ROOT)
    events = []

    class Event:
        def synchronize(self):
            events.append("wait")

        def record(self, stream):
            events.append(("record", stream))

    class Builder:
        device = "cuda:0"

        def build(self, value):
            events.append(("build", value))
            return value

    module = SimpleNamespace(FlashInferMetadataBuilder=Builder)
    monkeypatch.setattr(patch, "_new_event", Event)
    monkeypatch.setattr(patch, "_current_stream", lambda device: ("stream", device))

    assert patch._install(module) is True
    assert patch._install(module) is False
    builder = Builder()
    assert builder.build(1) == 1
    assert builder.build(2) == 2
    assert events == [
        ("build", 1),
        ("record", ("stream", "cuda:0")),
        "wait",
        ("build", 2),
        ("record", ("stream", "cuda:0")),
    ]


def test_nvfp4_patch_uses_flashinfer_writer_and_exact_nvfp4() -> None:
    patch = load_module(PATCH_ROOT / "sm120/nvfp4_kv_sm120/patch_nvfp4_kv_sm120.py", PATCH_ROOT)
    source = Path(patch.__file__).read_text(encoding="utf-8")

    assert "flashinfer_sm120_prefill.patch" in source
    assert "disable_split_kv" not in source
    assert "enable_pdl=(False if " not in source
    assert "_nvfp4_quantize_append_paged_kv_cache_with_slot_mapping_kernel" in source
    assert "_C_stable_libtorch.abi3.so" not in source

    config = SimpleNamespace(cache_config=SimpleNamespace(cache_dtype="nvfp4"))
    module = SimpleNamespace(
        current_platform=SimpleNamespace(
            is_device_capability_family=lambda family: family == 120
        ),
        get_current_vllm_config_or_none=lambda: config,
    )
    assert patch._configured(module) is True
    config.cache_config.cache_dtype = "nvfp4_4over6"
    assert patch._configured(module) is False


def test_nvfp4_builder_init_selects_native_decode_state() -> None:
    patch = load_module(PATCH_ROOT / "sm120/nvfp4_kv_sm120/patch_nvfp4_kv_sm120.py", PATCH_ROOT)

    def original_supports(is_prefill=False):
        return False

    def original_can_use(*_args, **_kwargs):
        return True

    module = SimpleNamespace(
        supports_trtllm_attention=original_supports,
        can_use_trtllm_attention=original_can_use,
    )
    state = SimpleNamespace()

    with patch._native_fa2_initialization(module, True):
        assert module.supports_trtllm_attention(is_prefill=True)
        state.use_trtllm_decode_attention = module.can_use_trtllm_attention(8, 1)
        state.flashinfer_trtllm_api_decode_kernel = (
            "XQA" if state.use_trtllm_decode_attention else None
        )
        state.use_dedicated_xqa = state.flashinfer_trtllm_api_decode_kernel == "XQA"
        state.reorder_batch_threshold = 5 if state.use_dedicated_xqa else 1

    assert state.use_trtllm_decode_attention is False
    assert state.flashinfer_trtllm_api_decode_kernel is None
    assert state.use_dedicated_xqa is False
    assert state.reorder_batch_threshold == 1
    assert module.supports_trtllm_attention is original_supports
    assert module.can_use_trtllm_attention is original_can_use


def test_dflash_context_kv_projection_and_grouped_norm(tmp_path) -> None:
    python = _require_vllm_028()
    script = r"""
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
import vllm.model_executor.models.qwen3_dflash as module
from inference_manager.backends.vllm import patches as patch_loader
from inference_manager.monkey_patches import load_module

cls = module.DFlashQwen3Model
original_build = cls._build_fused_kv_buffers
original_normalize = cls._normalize_context_k
patch_root = patch_loader.PATCH_ROOT
patch = load_module(patch_root / "qwen/dflash_quantized_draft/patch_dflash_quantized_draft.py", patch_root)
patch.apply()
patch.apply()
assert cls._build_fused_kv_buffers is original_build
assert cls._normalize_context_k is original_normalize

norm_shapes = []
def cpu_rms_norm(out, values, weight, epsilon):
    norm_shapes.append(tuple(values.shape))
    if weight.ndim == 2:
        result = torch.stack([
            F.rms_norm(value, (value.shape[-1],), w, epsilon)
            for value, w in zip(values, weight, strict=True)
        ])
    else:
        result = F.rms_norm(values, (values.shape[-1],), weight, epsilon)
    out.copy_(result)

module.ops.rms_norm = cpu_rms_norm

class QKV:
    def __init__(self, index, quantized):
        packed = (torch.arange(60).reshape(12, 5) % 13 - 6).to(torch.int8)
        self.scale = torch.arange(1, 13).float().unsqueeze(1) * (index + 1) / 10
        self.dequantized = packed.float() * self.scale
        self.weight = packed if quantized else self.dequantized
        self.bias = torch.arange(12).float() / 10 + index
        self.calls = 0

    def __call__(self, values):
        self.calls += 1
        return F.linear(values, self.dequantized, self.bias), None

for quantized in (False, True):
    model = cls.__new__(cls)
    torch.nn.Module.__init__(model)
    model.quant_config = object() if quantized else None
    model.hidden_norm = SimpleNamespace(weight=torch.arange(1, 6).float())
    attention = [SimpleNamespace(
        q_size=4, kv_size=4, num_kv_heads=2, head_dim=2,
        qkv_proj=QKV(i, quantized),
        q_norm=SimpleNamespace(variance_epsilon=1e-6),
        k_norm=SimpleNamespace(weight=torch.tensor([1.0 + i, 2.0 + i])),
        rotary_emb=SimpleNamespace(
            head_size=2, cos_sin_cache=torch.zeros(4, 2), is_neox_style=True),
        attn=object(),
    ) for i in range(2)]
    model.layers = [SimpleNamespace(self_attn=attn) for attn in attention]
    model._build_fused_kv_buffers()
    assert hasattr(model, "_fused_kv_weight") is not quantized
    assert model._attn_layers == [attn.attn for attn in attention]

    for tokens in (1, 3):
        context = torch.arange(tokens * 5).reshape(tokens, 5).float() / 7
        normalized = F.rms_norm(context, (5,), model.hidden_norm.weight, 1e-6)
        reference = [F.linear(normalized, a.qkv_proj.dequantized, a.qkv_proj.bias)
                     for a in attention]
        expected_k = torch.stack([qkv[:, 4:8].reshape(tokens, 2, 2)
                                  for qkv in reference])
        expected_v = torch.stack([qkv[:, 8:].reshape(tokens, 2, 2)
                                  for qkv in reference])
        norm_shapes.clear()
        k, v = model._project_context_kv(context, tokens, 2, 2, 2)
        torch.testing.assert_close(k, expected_k)
        torch.testing.assert_close(v, expected_v)
        normed_k = model._normalize_context_k(k)
        torch.testing.assert_close(normed_k, torch.stack([
            F.rms_norm(layer_k, (2,), attn.k_norm.weight, 1e-6)
            for layer_k, attn in zip(expected_k, attention, strict=True)
        ]))
        assert norm_shapes == [(tokens, 5), (2, tokens, 2, 2)]
    assert all(a.qkv_proj.calls == (2 if quantized else 0) for a in attention)

    for obj, attr, invalid, message in (
        (attention[1].rotary_emb, "head_size", 4, "RoPE parameters"),
        (attention[1].q_norm, "variance_epsilon", 0.1, "attn config"),
    ):
        previous = getattr(obj, attr)
        setattr(obj, attr, invalid)
        try:
            model._build_fused_kv_buffers()
        except AssertionError as exc:
            assert message in str(exc)
        else:
            raise AssertionError("upstream layer validation was skipped")
        setattr(obj, attr, previous)
assert not torch.cuda.is_initialized()
"""
    env = os.environ | {
        "CUDA_VISIBLE_DEVICES": "",
        "FLASHINFER_WORKSPACE_BASE": str(tmp_path / "flashinfer"),
        "HF_HUB_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(ROOT),
        "TRANSFORMERS_OFFLINE": "1",
    }
    result = subprocess.run(
        [str(python), "-c", script],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_dflash_patch_copies_backend_and_preserves_kv_rank() -> None:
    from dataclasses import dataclass, replace

    patch = load_module(PATCH_ROOT / "qwen/dflash_quantized_draft/patch_dflash_quantized_draft.py", PATCH_ROOT)

    @dataclass
    class KernelConfig:
        linear_backend: str

    @dataclass
    class Config:
        kernel_config: KernelConfig

    original = Config(KernelConfig("flashinfer_b12x"))
    draft = patch._draft_vllm_config(original, replace, "auto")
    nvfp4_draft = patch._draft_vllm_config(original, replace, "flashinfer_b12x")
    assert original.kernel_config.linear_backend == "flashinfer_b12x"
    assert draft.kernel_config.linear_backend == "auto"
    assert nvfp4_draft.kernel_config.linear_backend == "flashinfer_b12x"
    assert draft.kernel_config is not original.kernel_config


def test_dflash_patch_populates_mapping_before_draft_layers(monkeypatch) -> None:
    patch = load_module(PATCH_ROOT / "qwen/dflash_quantized_draft/patch_dflash_quantized_draft.py", PATCH_ROOT)
    mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
    quant_config = SimpleNamespace(packed_modules_mapping={})

    class Draft:
        _build_context_kv_buffers = _project_context_kv = lambda *args: args

    qwen3_dflash = ModuleType("vllm.model_executor.models.qwen3_dflash")
    qwen3_dflash.DFlashQwen3Model = Draft
    qwen3_dflash.Qwen3ForCausalLM = SimpleNamespace(packed_modules_mapping=mapping)
    qwen3_dflash.get_draft_quant_config = lambda _config: quant_config
    vllm = ModuleType("vllm")
    vllm._custom_ops = SimpleNamespace()
    torch = ModuleType("torch")
    model_executor = ModuleType("vllm.model_executor")
    models = ModuleType("vllm.model_executor.models")
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "vllm.model_executor", model_executor)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models", models)
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.models.qwen3_dflash", qwen3_dflash
    )

    patch.apply()

    assert qwen3_dflash.get_draft_quant_config(None) is quant_config
    assert quant_config.packed_modules_mapping == mapping


def test_dflash2_backport_offline_smoke(tmp_path) -> None:
    python = _require_vllm_028()
    script = r"""
import inspect
from pathlib import Path

import torch

from inference_manager.backends.vllm import patches as patch_loader
from inference_manager.monkey_patches import load_module

root = Path.cwd()
patch_root = patch_loader.PATCH_ROOT
patch = load_module(patch_root / "qwen/dflash2/patch_dflash2.py", patch_root)
patch.apply()
patch.apply()
load_module(patch_root / "qwen/dflash_quantized_draft/patch_dflash_quantized_draft.py", patch_root).apply()
assert not torch.cuda.is_initialized()
from vllm.v1.attention.backends.flashinfer import FlashInferMetadataBuilder
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.model_executor.models.qwen3_dflash2 import _score_edges

prefill = FlashInferMetadataBuilder._get_prefill_wrapper._inference_manager_patch_source
run_model = DFlashSpeculator._run_model._inference_manager_patch_source
score = _score_edges._inference_manager_patch_source
assert 'getattr(self, "use_fa2_nvfp4_kv", False)' in prefill
assert 'input_ids=None' in run_model
assert 'inputs_embeds=self.inputs_embeds[:num_tokens]' in run_model
assert '.clamp(0, vocab_size - 1)' in score

from vllm.model_executor.models import ModelRegistry
assert "DFlash2DraftModel" in ModelRegistry.models

draft = Path("/models/pruned/Qwen3.8-27B-DFlash2-FP8-latin-all")
if draft.is_dir():
    from vllm.config import ModelConfig

    config = ModelConfig(
        model=str(draft), runner="draft", skip_tokenizer_init=True
    )
    assert config.architectures == ["DFlash2DraftModel"]
    assert config.get_vocab_size() == 145545
    assert config.quantization == "compressed-tensors"
assert not torch.cuda.is_initialized()
"""
    env = os.environ | {
        "CUDA_VISIBLE_DEVICES": "",
        "FLASHINFER_WORKSPACE_BASE": str(tmp_path / "flashinfer"),
        "HF_HUB_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(ROOT),
        "TRANSFORMERS_OFFLINE": "1",
    }

    result = subprocess.run(
        [str(python), "-c", script],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stdout + result.stderr


def test_default_and_xqa_patch_stack_offline_smoke(tmp_path) -> None:
    python = _require_vllm_028()
    script = r"""
import torch
import vllm.third_party.flash_linear_attention.ops.kda as kda

from inference_manager.backends.vllm.patches import apply_patches

apply_patches(
    [{"paths": [
        "sm120/nvfp4_kv_sm120/patch_nvfp4_kv_sm120.py",
        "qwen/qwen_mtp_shared_weights/patch_qwen_mtp_shared_weights.py",
        "qwen/qwen_gdn_mtp_bounds/patch_qwen_gdn_mtp_bounds.py",
        "nvfp4/nvfp4_xqa_decode/patch_nvfp4_xqa_decode.py",
        "nvfp4/flashinfer_plan_workspace_fence/patch_flashinfer_plan_workspace_fence.py",
    ]}],
)
from vllm.v1.attention.backends.flashinfer import (
    FlashInferImpl,
    FlashInferMetadataBuilder,
)
from vllm.model_executor.layers.mamba import mamba_utils as copy_utils
from vllm.third_party.flash_linear_attention.ops import fused_recurrent
from vllm.v1.worker import mamba_utils as worker_mamba

assert FlashInferImpl._inference_manager_fa2_nvfp4
assert FlashInferImpl._inference_manager_nvfp4_xqa_decode
assert FlashInferMetadataBuilder.build._inference_manager_flashinfer_plan_workspace_fence
assert "self.use_fa2_nvfp4_kv" in FlashInferImpl.__init__._inference_manager_patch_source
assert "kv_cache_sf=(" in FlashInferImpl.forward._inference_manager_patch_source
assert worker_mamba.get_conv_copy_spec is copy_utils.get_conv_copy_spec
assert worker_mamba.get_temporal_copy_spec is copy_utils.get_temporal_copy_spec
assert (
    kda.fused_recurrent_gated_delta_rule_fwd_kernel
    is fused_recurrent.fused_recurrent_gated_delta_rule_fwd_kernel
)
assert not torch.cuda.is_initialized()
"""
    env = os.environ | {
        "CUDA_VISIBLE_DEVICES": "",
        "FLASHINFER_WORKSPACE_BASE": str(tmp_path / "flashinfer"),
        "HF_HUB_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(ROOT),
        "TRANSFORMERS_OFFLINE": "1",
    }
    result = subprocess.run(
        [str(python), "-c", script],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stdout + result.stderr


def test_nvfp4_patch_applies_flashinfer_prefill_backport(tmp_path, monkeypatch) -> None:
    patch = load_module(PATCH_ROOT / "sm120/nvfp4_kv_sm120/patch_nvfp4_kv_sm120.py", PATCH_ROOT)
    shipped = Path(patch.__file__).with_name("flashinfer_sm120_prefill.patch")
    assert patch._digest(shipped) == patch._FLASHINFER_BACKPORT_SHA256
    assert "repack_fp4_tile_to_bf16" in shipped.read_text(encoding="utf-8")

    managed = tmp_path / "managed"
    managed.mkdir()
    module = managed / "nvfp4_kv_sm120.py"
    module.touch()
    backport = managed / "flashinfer_sm120_prefill.patch"
    backport.write_text(
        "--- a/include/flashinfer/attention/prefill.cuh\n"
        "+++ b/include/flashinfer/attention/prefill.cuh\n"
        "@@ -1 +1 @@\n-before\n+after\n",
        encoding="utf-8",
    )
    header = tmp_path / "prefill.cuh"
    header.write_text("before\n", encoding="utf-8")
    monkeypatch.setattr(patch, "__file__", str(module))
    monkeypatch.setattr(patch, "_FLASHINFER_BACKPORT_SHA256", patch._digest(backport))
    monkeypatch.setattr(
        patch, "_FLASHINFER_PREFILL_BEFORE_SHA256", patch._digest(header)
    )
    monkeypatch.setattr(
        patch,
        "_FLASHINFER_PREFILL_AFTER_SHA256",
        hashlib.sha256(b"after\n").hexdigest(),
    )

    patch._install_flashinfer_backport(header)
    patch._install_flashinfer_backport(header)

    assert patch._digest(header) == patch._FLASHINFER_PREFILL_AFTER_SHA256


def test_qwen_mtp_pp2_is_narrow_and_fail_closed() -> None:
    patch = load_module(PATCH_ROOT / "qwen/qwen_mtp_pp2/patch_qwen_mtp_pp2.py", PATCH_ROOT)
    source = Path(patch.__file__).read_text(encoding="utf-8")
    spec = SimpleNamespace(
        method="mtp",
        num_speculative_tokens=2,
        target_parallel_config=SimpleNamespace(
            pipeline_parallel_size=2, tensor_parallel_size=1
        ),
        draft_parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )

    patch._validate_spec(spec)
    patch._require_partition({"VLLM_PP_LAYER_PARTITION": "38,26"})
    with pytest.raises(RuntimeError, match="VLLM_PP_LAYER_PARTITION"):
        patch._require_partition({})
    spec.num_speculative_tokens = 3
    with pytest.raises(RuntimeError, match="MTP2"):
        patch._validate_spec(spec)

    assert "pipeline_parallel_size=1" in source
    assert "draft_embed_quant_bits" not in source
    assert "token_ids[0]" not in source
