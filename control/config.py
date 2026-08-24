from __future__ import annotations

import argparse
import os
from pathlib import Path


CONFIG_DIR_ENV = "VLLM_CONTROL_CONFIG_DIR"


def config_candidates(
    package_dir: Path | None = None,
    home: Path | None = None,
    environ: dict[str, str] | None = None,
) -> list[Path]:
    package_dir = package_dir or Path(__file__).resolve().parent
    environ = os.environ if environ is None else environ
    candidates = [
        (home or Path.home()) / ".config",
        package_dir.parent / ".config",
    ]
    if configured := environ.get(CONFIG_DIR_ENV):
        candidates.append(Path(configured).expanduser())
    return list(dict.fromkeys(candidates))


def find_config_dir(
    package_dir: Path | None = None,
    home: Path | None = None,
    environ: dict[str, str] | None = None,
) -> Path:
    candidates = config_candidates(package_dir, home, environ)
    for candidate in candidates:
        if (candidate / "models.yaml").is_file():
            return candidate
    checked = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"vLLM control config not found; checked: {checked}")


def install_config_dir(
    package_dir: Path | None = None,
    home: Path | None = None,
    environ: dict[str, str] | None = None,
) -> Path:
    try:
        return find_config_dir(package_dir, home, environ)
    except FileNotFoundError:
        target = (home or Path.home()) / ".config"
        (target / "benchmarks").mkdir(parents=True, exist_ok=True)
        (target / "monkey-patches").mkdir(parents=True, exist_ok=True)
        (target / "models.yaml").write_text(
            "backend_defaults: {}\nmodels: {}\n",
            encoding="utf-8",
        )
        return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--install", action="store_true")
    args = parser.parse_args(argv)
    path = install_config_dir() if args.install else find_config_dir()
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
