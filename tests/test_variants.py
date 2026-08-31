from __future__ import annotations

from pathlib import Path

import pytest

from llm_control.registry import Registry, RegistryError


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
    assert registry.get_model("qwen@plain")["variant"] is None
    assert (
        registry.get_model("qwen@mtp3")["args"]["speculative-config"]["method"] == "mtp"
    )
    assert (
        registry.get_model("qwen@dflash2")["args"]["speculative-config"]["model"]
        == "org/draft"
    )
    assert registry.selector_for_request("qwen@mtp3:fim") == "qwen@mtp3"
    assert registry.resolve_request_profile("qwen@mtp3:fim")[0] == "qwen"
    assert "qwen@dflash2:fim" in registry.request_model_names()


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
    assert registry.get_model("qwen@plain")["variant"] is None
    with pytest.raises(RegistryError, match="unknown variant"):
        registry.get_model("qwen@unknown")
