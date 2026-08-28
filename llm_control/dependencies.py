from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


def project_setting(name: str) -> str:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return str(project["tool"]["llm-control"][name])


def dependency_group(name: str) -> list[str]:
    groups = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "dependency-groups"
    ]
    dependencies: list[str] = []
    for item in groups[name]:
        if isinstance(item, dict):
            dependencies.extend(dependency_group(item["include-group"]))
        else:
            dependencies.append(item)
    return dependencies


def pinned_versions(group: str) -> dict[str, str]:
    versions = {}
    for dependency in dependency_group(group):
        if match := re.match(r"([\w.-]+)(?:\[[^]]+\])?==([^; ]+)", dependency):
            versions[match[1].lower().replace("_", "-")] = match[2]
        elif match := re.search(r"/([\w.]+)-([\w.]+)-py\d", dependency):
            versions[match[1].lower().replace("_", "-")] = match[2]
    return versions


if __name__ == "__main__":
    print(project_setting(sys.argv[1]))
