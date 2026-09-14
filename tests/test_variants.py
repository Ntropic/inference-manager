from __future__ import annotations

from pathlib import Path

import pytest

from inference_manager.registry import Registry, RegistryError
from inference_manager.schemas import served_names


def test_variant_selectors_and_fim_are_composed(tmp_path: Path) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(
        """\
models:
  qwen:
    backend: vllm
    load_target: /models/qwen
    request_profiles:
      fim: {endpoint: completions, fim: true}
    variants:
      mtp3:
        args: {speculative-config: {method: mtp, num_speculative_tokens: 3}}
      dflash2:
        dependencies:
          draft: {source_model: org/draft}
        args: {speculative-config: {method: dflash, model: '${dependency:draft}'}}
""",
        encoding="utf-8",
    )
    registry = Registry(path, tmp_path / "cache")

    assert registry.get_model("qwen")["variant"] is None
    plain = registry.get_model("qwen@plain")
    assert plain["variant"] is None
    assert plain["selector"] == "qwen@plain"
    assert registry.get_model(plain["selector"])["variant"] is None
    assert (
        registry.get_model("qwen@mtp3")["args"]["speculative-config"]["method"] == "mtp"
    )
    mtp = registry.get_model("qwen@mtp3")
    assert mtp["name"] == "qwen"
    assert mtp["selector"] == "qwen@mtp3"
    assert served_names(mtp) == ["qwen"]
    assert (
        registry.get_model("qwen@dflash2")["args"]["speculative-config"]["model"]
        == "org/draft"
    )
    assert registry.selector_for_request("qwen@mtp3:fim") == "qwen@mtp3"
    assert registry.resolve_request_profile("qwen@mtp3:fim")[0] == "qwen"
    assert "qwen@dflash2:fim" in registry.request_model_names()
    assert [record["selector"] for record in registry.response_payload()["models"]] == [
        "qwen",
        "qwen@mtp3",
        "qwen@dflash2",
    ]


def test_default_variant_changes_bare_selector_only_when_declared(
    tmp_path: Path,
) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(
        """\
models:
  qwen:
    backend: vllm
    load_target: /models/qwen
    default_variant: mtp3
    variants:
      mtp3: {args: {speculative-config: {method: mtp}}}
""",
        encoding="utf-8",
    )
    registry = Registry(path, tmp_path / "cache")

    assert registry.get_model("qwen")["variant"] == "mtp3"
    plain = registry.get_model("qwen@plain")
    assert plain["variant"] is None
    assert plain["selector"] == "qwen@plain"
    assert registry.get_model(plain["selector"])["variant"] is None
    assert [record["selector"] for record in registry.response_payload()["models"]] == [
        "qwen",
        "qwen@mtp3",
        "qwen@plain",
    ]
    with pytest.raises(RegistryError, match="unknown variant"):
        registry.get_model("qwen@unknown")


def test_global_model_variant_args_merge_in_order(tmp_path: Path) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(
        """\
backend_defaults:
  vllm:
    args:
      speculative-config: {method: dflash, linear_backend: auto, num_speculative_tokens: 5}
models:
  qwen:
    backend: vllm
    load_target: /models/qwen
    args:
      speculative-config: {model: /models/draft}
    variants:
      wide:
        args:
          speculative-config: {num_speculative_tokens: 12}
""",
        encoding="utf-8",
    )

    speculative = Registry(path, tmp_path / "cache").get_model("qwen@wide")["args"][
        "speculative-config"
    ]

    assert speculative == {
        "method": "dflash",
        "model": "/models/draft",
        "linear_backend": "auto",
        "num_speculative_tokens": 12,
    }


def test_variant_launch_env_merges_over_model_and_blocks_manager_keys(
    tmp_path: Path,
) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(
        """\
models:
  qwen:
    backend: vllm
    load_target: /models/qwen
    launch_env: {BASE_ONLY: 'yes', OVERRIDE: base}
    variants:
      pp2:
        launch_env: {VLLM_PP_LAYER_PARTITION: '38,26', OVERRIDE: variant}
""",
        encoding="utf-8",
    )
    registry = Registry(path, tmp_path / "cache")

    assert registry.get_model("qwen@pp2")["launch_env"] == {
        "BASE_ONLY": "yes",
        "OVERRIDE": "variant",
        "VLLM_PP_LAYER_PARTITION": "38,26",
    }

    path.write_text(
        """\
models:
  qwen:
    backend: vllm
    load_target: /models/qwen
    variants:
      bad:
        launch_env: {INFERENCE_MANAGER_PATCHES: nope}
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="launch_env.*manager-owned"):
        registry.get_model("qwen@bad")
