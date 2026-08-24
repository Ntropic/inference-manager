from __future__ import annotations

from .config import CONFIG_DIR_ENV, find_config_dir, install_config_dir


def write_config(path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "models.yaml").write_text("models: {}\n", encoding="utf-8")


def test_config_resolution_order_and_marker(tmp_path) -> None:
    home = tmp_path / "home"
    package_dir = tmp_path / "install" / "control"
    sibling = package_dir.parent / ".config"
    configured = tmp_path / "from-env"
    home.mkdir()
    package_dir.mkdir(parents=True)
    (home / ".config").mkdir()  # An ordinary desktop config directory is not ours.
    write_config(sibling)
    write_config(configured)

    assert find_config_dir(package_dir, home, {CONFIG_DIR_ENV: str(configured)}) == sibling

    write_config(home / ".config")
    assert find_config_dir(package_dir, home, {CONFIG_DIR_ENV: str(configured)}) == home / ".config"


def test_environment_config_is_last_fallback(tmp_path) -> None:
    package_dir = tmp_path / "install" / "control"
    configured = tmp_path / "from-env"
    package_dir.mkdir(parents=True)
    write_config(configured)

    assert find_config_dir(
        package_dir, tmp_path / "home", {CONFIG_DIR_ENV: str(configured)}
    ) == configured


def test_install_creates_home_config_only_when_none_exists(tmp_path) -> None:
    package_dir = tmp_path / "install" / "control"
    home = tmp_path / "home"
    package_dir.mkdir(parents=True)

    assert install_config_dir(package_dir, home, {}) == home / ".config"
    assert (home / ".config" / "models.yaml").read_text(encoding="utf-8") == (
        "backend_defaults: {}\nmodels: {}\n"
    )
    assert (home / ".config" / "benchmarks").is_dir()
    assert (home / ".config" / "monkey-patches").is_dir()
