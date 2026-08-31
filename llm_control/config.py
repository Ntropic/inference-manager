from __future__ import annotations

import argparse
import os
import shutil
from collections.abc import Mapping
from pathlib import Path


CONFIG_DIR_ENV = "LLM_CONTROL_CONFIG_DIR"
CONFIG_NAME = ".llm-control"


def config_candidates(
    package_dir: Path | None = None,
    home: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> list[Path]:
    """Return config locations in discovery order."""
    package_dir = package_dir or Path(__file__).resolve().parent
    environ = os.environ if environ is None else environ
    candidates: list[Path] = []
    if configured := environ.get(CONFIG_DIR_ENV):
        candidates.append(Path(configured).expanduser())
    candidates.extend(((home or Path.home()) / CONFIG_NAME, package_dir.parent / CONFIG_NAME))
    return list(dict.fromkeys(path.resolve() for path in candidates))


def find_config_dir(
    package_dir: Path | None = None,
    home: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> Path:
    candidates = config_candidates(package_dir, home, environ)
    for candidate in candidates:
        if (candidate / "models.yaml").is_file():
            return candidate
    checked = ", ".join(map(str, candidates))
    raise FileNotFoundError(f"llm-control config not found; checked: {checked}")


def read_env(path: Path) -> dict[str, str]:
    """Read simple KEY=VALUE files, retaining present empty values."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        key = key.strip()
        if key:
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            values[key] = value
    return values


def config_environment(
    config_dir: Path,
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Merge process and config environment; selected .env wins by presence."""
    merged = dict(os.environ if environ is None else environ)
    selected = read_env(config_dir / ".env")
    selected.pop(CONFIG_DIR_ENV, None)
    merged.update(selected)
    return merged


def resolve_huggingface_token(env: Mapping[str, str]) -> str | bool | None:
    """Return an explicit token, False for anonymous, or None for the credential store."""
    if "HUGGING_FACE_HUB_TOKEN" in env:
        return env["HUGGING_FACE_HUB_TOKEN"] or False
    if "HF_TOKEN" in env:
        return env["HF_TOKEN"] or False
    return None


def resolve_path(config_dir: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return (config_dir / path).resolve() if not path.is_absolute() else path.resolve()


def sync_managed_patches(
    config_dir: Path,
    package_dir: Path | None = None,
) -> Path:
    """Copy shipped patch code without replacing user configuration."""
    package_dir = package_dir or Path(__file__).resolve().parent
    source = package_dir.parent / CONFIG_NAME / "bugfixes"
    target = config_dir / "bugfixes"
    if source.resolve() != target.resolve():
        shutil.copytree(
            source,
            target,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    return config_dir


def install_config_dir(
    package_dir: Path | None = None,
    home: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> Path:
    package_dir = package_dir or Path(__file__).resolve().parent
    environ = os.environ if environ is None else environ
    target = Path(environ[CONFIG_DIR_ENV]).expanduser() if environ.get(CONFIG_DIR_ENV) else (home or Path.home()) / CONFIG_NAME
    target = target.resolve()
    if (target / "models.yaml").is_file():
        return sync_managed_patches(target, package_dir)
    source = package_dir.parent / CONFIG_NAME
    if not (source / "models.yaml").is_file():
        raise FileNotFoundError(f"shipped config not found: {source}")
    shutil.copytree(
        source,
        target,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(".env", "*.bak", "state", "__pycache__"),
    )
    example, env_file = target / ".env.example", target / ".env"
    if example.is_file() and not env_file.exists():
        shutil.copy2(example, env_file)
    if env_file.exists():
        env_file.chmod(0o600)
    return sync_managed_patches(target, package_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Locate or install llm-control config.")
    parser.add_argument("--install", action="store_true", help="copy shipped defaults when absent")
    args = parser.parse_args(argv)
    print(install_config_dir() if args.install else find_config_dir())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
