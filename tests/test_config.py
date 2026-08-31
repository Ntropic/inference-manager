from __future__ import annotations

from pathlib import Path

from llm_control.config import (
    CONFIG_DIR_ENV,
    config_environment,
    find_config_dir,
    install_config_dir,
    resolve_path,
    sync_managed_patches,
)


def write_config(path: Path, env: str = "") -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "models.yaml").write_text("models: {}\n", encoding="utf-8")
    if env:
        (path / ".env").write_text(env, encoding="utf-8")


def test_config_resolution_order(tmp_path: Path) -> None:
    home = tmp_path / "home"
    package_dir = tmp_path / "install" / "llm_control"
    configured = tmp_path / "explicit"
    package_dir.mkdir(parents=True)
    write_config(package_dir.parent / ".llm-control")
    write_config(home / ".llm-control")
    write_config(configured)

    assert find_config_dir(package_dir, home, {CONFIG_DIR_ENV: str(configured)}) == configured
    assert find_config_dir(package_dir, home, {}) == (home / ".llm-control").resolve()


def test_env_file_wins_by_presence_including_empty(tmp_path: Path) -> None:
    config = tmp_path / ".llm-control"
    write_config(config, "FROM_FILE=yes\nEMPTY=\nQUOTED='value'\n")

    merged = config_environment(
        config,
        {"FROM_FILE": "no", "EMPTY": "process", "PROCESS_ONLY": "kept"},
    )

    assert merged["FROM_FILE"] == "yes"
    assert merged["EMPTY"] == ""
    assert merged["QUOTED"] == "value"
    assert merged["PROCESS_ONLY"] == "kept"


def test_config_selector_is_process_only(tmp_path: Path) -> None:
    config = tmp_path / ".llm-control"
    write_config(config, f"{CONFIG_DIR_ENV}=/from-file\n")

    assert config_environment(config, {CONFIG_DIR_ENV: "/from-process"})[CONFIG_DIR_ENV] == "/from-process"
    assert CONFIG_DIR_ENV not in config_environment(config, {})


def test_relative_paths_resolve_from_config(tmp_path: Path) -> None:
    config = tmp_path / ".llm-control"
    assert resolve_path(config, "models/cache") == (config / "models/cache").resolve()
    assert resolve_path(config, tmp_path / "absolute") == (tmp_path / "absolute").resolve()


def test_install_copies_shipped_defaults(tmp_path: Path) -> None:
    package_dir = tmp_path / "install" / "llm_control"
    source = package_dir.parent / ".llm-control"
    home = tmp_path / "home"
    package_dir.mkdir(parents=True)
    write_config(source)
    (source / ".env.example").write_text("PORT=8000\n", encoding="utf-8")
    (source / ".env").write_text("SECRET=do-not-copy\n", encoding="utf-8")
    (source / "models.yaml.bak").write_text("secret backup\n", encoding="utf-8")
    (source / "bugfixes").mkdir()

    target = install_config_dir(package_dir, home, {})

    assert target == (home / ".llm-control").resolve()
    assert (target / "models.yaml").is_file()
    assert (target / "bugfixes").is_dir()
    assert (target / ".env").read_text(encoding="utf-8") == "PORT=8000\n"
    assert (target / ".env").stat().st_mode & 0o777 == 0o600
    assert not (target / "models.yaml.bak").exists()


def test_managed_patches_update_without_replacing_local_config(tmp_path: Path) -> None:
    package_dir = tmp_path / "install" / "llm_control"
    shipped = package_dir.parent / ".llm-control" / "bugfixes"
    live = tmp_path / ".llm-control"
    package_dir.mkdir(parents=True)
    shipped.mkdir(parents=True)
    write_config(live)
    (shipped / "managed.py").write_text("new\n", encoding="utf-8")
    (live / "bugfixes").mkdir()
    (live / "bugfixes" / "managed.py").write_text("old\n", encoding="utf-8")
    (live / "bugfixes" / "local.py").write_text("local\n", encoding="utf-8")

    sync_managed_patches(live, package_dir)

    assert (live / "models.yaml").read_text(encoding="utf-8") == "models: {}\n"
    assert (live / "bugfixes" / "managed.py").read_text(encoding="utf-8") == "new\n"
    assert (live / "bugfixes" / "local.py").read_text(encoding="utf-8") == "local\n"
