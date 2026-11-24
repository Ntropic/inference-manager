from __future__ import annotations

import argparse
import builtins
import io
import runpy
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from inference_manager.cli import benchmark as benchmark_cli


ROOT = Path(__file__).resolve().parent.parent
CONTROL = runpy.run_path(str(ROOT / "inference_manager" / "cli" / "main.py"))
CONTROL.update(vars(benchmark_cli))


class TTY(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_reload_requires_confirmation(monkeypatch):
    calls = []
    monkeypatch.setitem(CONTROL['cmd_reload'].__globals__, 'request', lambda *a, **kw: {'running': [{}], 'waiting': []})
    monkeypatch.setitem(CONTROL['cmd_reload'].__globals__, 'restart_user_service', lambda: calls.append('restart'))
    monkeypatch.setattr(CONTROL['sys'], 'stdin', io.StringIO())
    with pytest.raises(SystemExit, match='pass --yes'):
        CONTROL['main'](['reload'])
    assert calls == []
    assert CONTROL['main'](['reload', '--yes']) == 0
    assert calls == ['restart']


@pytest.mark.parametrize('status,confirm', [
    ({'running': [], 'waiting': []}, False),
    ({'running': [], 'waiting': [{}]}, True),
    ({'running': [], 'waiting': [], 'residents': [{'active_requests': 1}]}, True),
    ({}, True),
    (None, True),
    (TimeoutError, True),
])
def test_reload_checks_pending_work(monkeypatch, status, confirm):
    calls = []
    def request(method, path, *, timeout):
        assert (method, path, timeout) == ('GET', '/control/status', 5)
        if status is TimeoutError:
            raise CONTROL['requests'].Timeout('unavailable')
        return status
    monkeypatch.setitem(CONTROL['cmd_reload'].__globals__, 'request', request)
    monkeypatch.setitem(CONTROL['cmd_reload'].__globals__, 'restart_user_service', lambda: calls.append('restart'))
    monkeypatch.setattr(CONTROL['sys'], 'stdin', io.StringIO())
    if confirm:
        with pytest.raises(SystemExit, match='pass --yes'):
            CONTROL['main'](['reload'])
        assert calls == []
    else:
        assert CONTROL['main'](['reload']) == 0
        assert calls == ['restart']


def test_logs_routes_service_and_kernel(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(CONTROL['subprocess'], 'run', lambda command, **kwargs: calls.append(command) or SimpleNamespace(returncode=0))
    monkeypatch.setitem(CONTROL['cmd_logs'].__globals__, 'cmd_crash_logs', lambda args: calls.append('kernel') or 0)
    assert CONTROL['main'](['logs', '-f']) == 0
    assert calls[-1] == ['journalctl', '--user', '-u', 'inference-manager.service', '-b', '0', '--no-pager', '--follow']
    assert CONTROL['main'](['logs', '--kernel']) == 0
    assert calls[-1] == 'kernel'
    with pytest.raises(SystemExit, match='require --kernel'):
        CONTROL['main'](['logs', '--at', '2026-09-15'])
    existing = tmp_path / 'existing.log'
    existing.write_text('preserve')
    with pytest.raises(FileExistsError):
        CONTROL['main'](['logs', '--output', str(existing)])
    assert existing.read_text() == 'preserve'


def test_generic_runtime_verification_does_not_import_gpu_packages(
    tmp_path, monkeypatch
) -> None:
    import sys

    from inference_manager import dependencies

    run = subprocess.run
    blocked_imports = """
import sys
class BlockGpuImports:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'vllm', 'flashinfer'}:
            raise ImportError('GPU packages unavailable')
sys.meta_path.insert(0, BlockGpuImports())
"""

    def isolated_run(command, **kwargs):
        return run(
            [sys.executable, "-I", "-c", blocked_imports + command[2], *command[3:]],
            **kwargs,
        )

    monkeypatch.setattr(dependencies.subprocess, "run", isolated_run)
    dependencies.verify_venv(tmp_path, {})
    with pytest.raises(RuntimeError, match="GPU packages unavailable"):
        dependencies.verify_venv(tmp_path, {}, imports=("torch",))


def test_manager_runtime_pins_are_independent_of_backends(monkeypatch) -> None:
    from inference_manager import backends, dependencies
    from inference_manager.cli import context

    monkeypatch.setattr(dependencies, "pinned_versions", lambda _group: {"core": "1"})
    monkeypatch.setattr(
        backends, "load_backends",
        lambda: {
            "first": SimpleNamespace(runtime_dependencies=lambda _root: {"first-package": "2"}),
            "second": SimpleNamespace(runtime_dependencies=lambda _root: {"second-package": "3"}),
        },
    )
    assert context.expected_runtime_versions() == {"core": "1"}
    monkeypatch.setattr(
        backends, "load_backends",
        lambda: {"conflicting": SimpleNamespace(runtime_dependencies=lambda _root: {"core": "2"})},
    )
    assert context.expected_runtime_versions() == {"core": "1"}


def test_manager_runtime_versions_exclude_backend_packages(
    tmp_path, monkeypatch
) -> None:
    import os
    import sys

    from inference_manager import backends, dependencies
    from inference_manager.cli import context

    python = tmp_path / "runtime/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    distribution = tmp_path / "extra_package-1.dist-info"
    distribution.mkdir()
    (distribution / "METADATA").write_text("Name: extra-package\nVersion: 1\n")
    monkeypatch.setattr(context, "RUNTIME_VENV", python.parent.parent)
    monkeypatch.setattr(dependencies, "pinned_versions", lambda _group: {})
    monkeypatch.setattr(
        backends,
        "load_backends",
        lambda: {
            "example": SimpleNamespace(
                runtime_dependencies=lambda _root: {"extra-package": "1"}
            )
        },
    )
    run = subprocess.run
    monkeypatch.setattr(
        dependencies.subprocess,
        "run",
        lambda command, **kwargs: run(
            [sys.executable, *command[1:]],
            **{**kwargs, "env": {**os.environ, "PYTHONPATH": str(tmp_path)}},
        ),
    )
    assert context.runtime_versions() == context.expected_runtime_versions() == {}


def model_config(path: Path) -> bytes:
    content = b"models:\n  one:\n    backend: vllm\n    load_target: org/one\n"
    path.mkdir()
    (path / "models.yaml").write_bytes(content)
    return content


def test_edit_validates_and_backs_up(tmp_path, monkeypatch) -> None:
    config = tmp_path / ".inference-manager"
    original = model_config(config)
    globals_ = CONTROL["cmd_edit"].__globals__
    monkeypatch.setitem(globals_, "CONFIG_DIR", config)
    monkeypatch.setitem(
        globals_,
        "run_editor",
        lambda path: path.write_text("models: {}\n", encoding="utf-8"),
    )

    assert CONTROL["cmd_edit"](argparse.Namespace(backup=True)) == 0
    assert (config / "models.yaml.bak").read_bytes() == original
    assert (config / "models.yaml").read_text(encoding="utf-8") == "models: {}\n"


def test_edit_named_entry_opens_its_fragment_and_preserves_other_files(
    tmp_path, monkeypatch
) -> None:
    root = tmp_path / "config.yaml"
    root.write_text("# manager settings\nautoload: false\n", encoding="utf-8")
    directory = tmp_path / "backends/vllm"
    directory.mkdir(parents=True)
    fragment = directory / "one.yaml"
    fragment.write_text(
        "models: {one: {load_target: org/one, variants: {fast: {}}}}\n",
        encoding="utf-8",
    )
    other = directory / "two.yaml"
    other.write_text("# independent\nmodels: {}\n", encoding="utf-8")
    originals = {path: path.read_bytes() for path in (root, fragment, other)}

    def edit(path: Path) -> None:
        assert path == fragment
        path.write_text(
            path.read_text(encoding="utf-8").replace("org/one", "org/new"),
            encoding="utf-8",
        )

    globals_ = CONTROL["cmd_edit"].__globals__
    monkeypatch.setitem(globals_, "CONFIG_DIR", tmp_path)
    monkeypatch.setitem(globals_, "run_editor", edit)
    assert CONTROL["cmd_edit"](argparse.Namespace(name="one@fast")) == 0
    assert not fragment.with_suffix(".yaml.bak").exists()
    assert b"org/new" in fragment.read_bytes()
    assert root.read_bytes() == originals[root]
    assert other.read_bytes() == originals[other]


@pytest.mark.parametrize("choice", ["r", "v"])
def test_edit_redo_and_revert_then_reopen(choice, tmp_path, monkeypatch) -> None:
    config = tmp_path / ".inference-manager"
    original = model_config(config)
    calls = 0

    def edit(target: Path) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            target.write_text("models: [\n", encoding="utf-8")
            return
        assert target.read_bytes() == (original if choice == "v" else b"models: [\n")
        target.write_text("models: {}\n", encoding="utf-8")

    globals_ = CONTROL["cmd_edit"].__globals__
    monkeypatch.setitem(globals_, "CONFIG_DIR", config)
    monkeypatch.setitem(globals_, "run_editor", edit)
    monkeypatch.setattr(CONTROL["sys"], "stdin", TTY())
    monkeypatch.setattr(builtins, "input", lambda _prompt: choice)

    assert CONTROL["cmd_edit"](argparse.Namespace()) == 0
    assert calls == 2


def test_edit_abort_restores_original(tmp_path, monkeypatch) -> None:
    config = tmp_path / ".inference-manager"
    original = model_config(config)
    globals_ = CONTROL["cmd_edit"].__globals__
    monkeypatch.setitem(globals_, "CONFIG_DIR", config)
    monkeypatch.setitem(
        globals_,
        "run_editor",
        lambda path: path.write_text("models: [\n", encoding="utf-8"),
    )
    monkeypatch.setattr(CONTROL["sys"], "stdin", TTY())
    monkeypatch.setattr(builtins, "input", lambda _prompt: "a")

    assert CONTROL["cmd_edit"](argparse.Namespace()) == 1
    assert (config / "models.yaml").read_bytes() == original


@pytest.mark.parametrize(
    ("answers", "expected"),
    [
        ([True, False], ["purge"]),
        ([False, True], ["remove"]),
        ([True, True], ["purge", "remove"]),
    ],
)
def test_rm_prompts_for_cache_and_yaml_independently(
    answers, expected, tmp_path, monkeypatch
) -> None:
    import inference_manager.downloader
    import inference_manager.registry

    actions = []

    class Registry:
        def __init__(self, *_args):
            pass

        def get_model(self, name):
            return {"name": name, "backend": "vllm", "load_target": "org/model"}

        def remove_model(self, _name):
            actions.append("remove")

    class Downloader:
        def __init__(self, *_args):
            pass

        def purge(self, _record):
            actions.append("purge")
            return ["models--org--model"]

    values = iter(answers)
    globals_ = CONTROL["cmd_rm"].__globals__
    monkeypatch.setattr(inference_manager.registry, "Registry", Registry)
    monkeypatch.setattr(inference_manager.downloader, "Downloader", Downloader)
    monkeypatch.setitem(globals_, "CONFIG_DIR", tmp_path)
    monkeypatch.setitem(globals_, "ENV", {})
    monkeypatch.setitem(
        globals_, "request", lambda *_: {"selected_model": None, "loaded_model": None}
    )
    monkeypatch.setitem(
        globals_, "prompt_yes_no", lambda *_args, **_kwargs: next(values)
    )
    monkeypatch.setattr(CONTROL["sys"], "stdin", TTY())

    assert CONTROL["cmd_rm"](argparse.Namespace(name="model")) == 0
    assert actions == expected


def test_rm_refuses_active_model_before_prompt(monkeypatch) -> None:
    globals_ = CONTROL["cmd_rm"].__globals__
    monkeypatch.setitem(
        globals_,
        "request",
        lambda *_: {"selected_model": "model", "loaded_model": None},
    )
    monkeypatch.setitem(
        globals_, "prompt_yes_no", lambda *_args, **_kwargs: pytest.fail("prompted")
    )
    monkeypatch.setattr(CONTROL["sys"], "stdin", TTY())

    with pytest.raises(SystemExit, match="active model"):
        CONTROL["cmd_rm"](argparse.Namespace(name="model"))




def test_help_version_and_completion_are_parser_driven(capsys) -> None:
    parser = CONTROL["build_parser"]()
    commands = CONTROL["_subparser_choices"](parser)
    assert not {'rollback', 'cleanup', 'current', 'memory', 'overhead', 'crash-logs', 'plugin', 'completion'} & commands.keys()
    top_level = CONTROL["completion_candidates"]([""])
    assert set(commands) < set(top_level)
    assert CONTROL["completion_candidates"](["--"]) == ["--help", "--version"]
    load_options = sorted(
        option
        for action in commands["load"]._actions
        for option in action.option_strings
    )
    assert CONTROL["completion_candidates"](["load", "--"]) == [
        option for option in load_options if option.startswith("--")
    ]
    assert CONTROL["completion_candidates"](["add-completions", ""]) == ["bash"]
    assert CONTROL["completion_candidates"](["eval", ""]) == [
        "livecodebench",
        "terminal-bench",
    ]
    help_text = parser.format_help()
    for heading in (
        "Manager and setup:",
        "Models:",
        "Information and monitoring:",
        "Benchmarks and profiling:",
    ):
        assert heading in help_text

    for argv in (["--version"], ["--help"], *([name, "--help"] for name in commands)):
        with pytest.raises(SystemExit) as exc:
            CONTROL["main"](list(argv))
        assert exc.value.code == 0
    capsys.readouterr()


def test_bashrc_setup_is_idempotent(tmp_path) -> None:
    bashrc = tmp_path / ".bashrc"
    bashrc.write_text("export KEEP=yes\n", encoding="utf-8")

    CONTROL["configure_bashrc"](bashrc)
    CONTROL["configure_bashrc"](bashrc)

    text = bashrc.read_text(encoding="utf-8")
    assert text.count(CONTROL["BASHRC_START"]) == 1
    assert text.count("source <(inference-manager add-completions bash)") == 1
    assert "export KEEP=yes" in text
    assert str(ROOT) not in text


def test_bashrc_completion_does_not_add_missing_path(tmp_path) -> None:
    bashrc = tmp_path / ".bashrc"

    CONTROL["configure_bashrc"](bashrc, add_path=False, completion=True)

    text = bashrc.read_text(encoding="utf-8")
    assert ".local/bin" not in text
    assert "inference-manager add-completions bash" in text


def test_bashrc_merges_old_and_new_installer_blocks(tmp_path):
    path = tmp_path / '.bashrc'
    original = (
        'export KEEP=yes\n'
        '# llm-control installer: start\n'
        'export PATH="$HOME/.local/bin:$PATH"\n'
        'source <(llm-control completion bash)\n'
        '# llm-control installer: end\n'
        'alias keep=true\n'
        '# inference-manager installer: start\n'
        'source <(inference-manager completion bash)\n'
        '# inference-manager installer: end\n'
    )
    path.write_text(original)
    assert CONTROL['BASHRC_PATTERN'].sub('', original) == 'export KEEP=yes\nalias keep=true\n'
    CONTROL['configure_bashrc'](path, add_path=False, completion=False)
    updated = path.read_text()
    assert 'llm-control' not in updated
    assert 'inference-manager completion bash' not in updated
    assert updated.count('source <(inference-manager add-completions bash)') == 1
    assert '$HOME/.local/bin' in updated
    assert 'export KEEP=yes\nalias keep=true\n' in updated
    CONTROL['configure_bashrc'](path, add_path=False, completion=False)
    assert path.read_text() == updated


def test_install_selector_shows_status_and_validates_backends(
    tmp_path, monkeypatch
) -> None:
    checkout = tmp_path / "checkout"
    config = tmp_path / ".inference-manager"
    config.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    (home / ".bashrc").write_text(
        'export PATH="$HOME/.local/bin:$PATH"\n',
        encoding="utf-8",
    )
    unit = home / ".config" / "systemd" / "user" / "inference-manager.service"
    unit.parent.mkdir(parents=True)
    unit.touch()

    captured = {}
    answer = ["vllm", "completion", "service"]

    class Choice:
        def __init__(self, title, value, checked=False):
            self.title = title
            self.value = value
            self.checked = checked

    def checkbox(message, **kwargs):
        captured.update(message=message, **kwargs)
        return SimpleNamespace(ask=lambda: answer)

    indicators = SimpleNamespace(
        INDICATOR_UNSELECTED="○",
        INDICATOR_SELECTED="●",
    )
    globals_ = CONTROL["select_install_actions"].__globals__
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setitem(globals_, "ROOT", checkout)
    monkeypatch.setitem(
        CONTROL["sys"].modules,
        "questionary",
        SimpleNamespace(
            Choice=Choice,
            checkbox=checkbox,
            prompts=SimpleNamespace(common=indicators),
        ),
    )

    backends = {
        "vllm": SimpleNamespace(
            DISPLAY_NAME="vLLM",
            install_status=lambda *_: "installed: vLLM 0.27.1, Torch 2.13.0+cu130",
        ),
        "llama.cpp": SimpleNamespace(
            DISPLAY_NAME="llama.cpp",
            install_status=lambda *_: "installed: b10451 (10bf611)",
        ),
    }

    assert CONTROL["select_install_actions"](backends, config, {}) == set(answer)
    assert (indicators.INDICATOR_UNSELECTED, indicators.INDICATOR_SELECTED) == (
        "[ ]",
        "[x]",
    )
    choices = {choice.value: choice for choice in captured["choices"]}
    assert not any(choice.checked for choice in choices.values())
    assert "path" not in choices
    assert "vLLM 0.27.1" in choices["vllm"].title
    assert "Torch 2.13.0+cu130" in choices["vllm"].title
    assert "b10451 (10bf611)" in choices["llama.cpp"].title
    assert "installed" in choices["service"].title
    assert "validate" not in captured  # Updating bundled files alone is a complete install.


def test_bash_completion_preserves_colon_model_prefix(tmp_path) -> None:
    trace = tmp_path / "args"
    script = f'''
inference-manager() {{
    printf '%s\\n' "$@" > "$TRACE"
    printf '%s\\n' qwen3.8:27b qwen3.8:72b
}}
source "{ROOT / "completions" / "inference-manager.bash"}"
COMP_LINE='inference-manager load qwen3.8:'
COMP_POINT=${{#COMP_LINE}}
COMP_WORDS=(inference-manager load qwen3.8 :)
COMP_CWORD=3
_inference_manager
printf '<%s>\\n' "${{COMPREPLY[@]}}"
'''
    completed = subprocess.run(
        ["bash", "--noprofile", "--norc", "-c", script],
        env={"TRACE": str(trace)},
        text=True,
        capture_output=True,
        check=True,
    )

    assert completed.stdout.splitlines() == ["<27b>", "<72b>"]
    assert trace.read_text(encoding="utf-8").splitlines() == [
        "__complete",
        "load",
        "qwen3.8:",
    ]


@pytest.mark.parametrize(("status", "token"), [(200, "public-secret"), (200, ""), (401, "public-secret")])
def test_public_request_uses_configured_bearer(monkeypatch, status, token) -> None:
    from inference_manager.cli import context

    seen = {}
    globals_ = CONTROL["request"].__globals__
    monkeypatch.setitem(globals_, "ENV", {"INFERENCE_MANAGER_HOST": "proxy", "INFERENCE_MANAGER_PORT": "9000",
                                         "INFERENCE_MANAGER_PUBLIC_API_KEY": token})
    monkeypatch.setattr(context, "ENV", {"INFERENCE_MANAGER_PUBLIC_API_KEY": "inherited-secret"})
    response = CONTROL["requests"].Response()
    response.status_code = status
    response._content = b'{"error": "denied"}' if status == 401 else b'{}'
    monkeypatch.setattr(CONTROL["requests"], "request",
                        lambda method, url, **kwargs: seen.update(method=method, url=url, **kwargs) or response)
    if status == 401:
        with pytest.raises(SystemExit, match='request failed: {"error": "denied"}'):
            CONTROL["request"]("GET", "/control/models")
    else:
        assert CONTROL["request"]("GET", "/control/models") == {}
    assert seen == {"method": "GET", "url": "http://proxy:9000/control/models", "json": None,
                    "headers": {"Authorization": f"Bearer {token}"} if token else {}, "timeout": 300}


def test_external_evals_use_public_bearer(monkeypatch) -> None:
    globals_ = CONTROL["eval_env"].__globals__
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-shell-key")
    monkeypatch.setitem(
        globals_, "ENV", {"INFERENCE_MANAGER_PUBLIC_API_KEY": "public-secret"}
    )
    monkeypatch.setitem(globals_, "read_control_url", lambda _env: "http://proxy")

    env = CONTROL["eval_env"]("model")

    assert env["OPENAI_API_KEY"] == "public-secret"
    assert env["OPENAI_BASE_URL"] == "http://proxy/v1"


def test_no_legacy_project_names_or_private_files_remain() -> None:
    legacy_cli = "vllm" + "-control"
    legacy_env = "VLLM" + "_CONTROL"
    forbidden_files = {"AGENTS.md", "SPEC.md"}
    release_files = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        text=True,
    ).splitlines()
    for relative in release_files:
        path = ROOT / relative
        if not path.is_file():
            continue
        assert path.name not in forbidden_files
        if path.name == ".env" or path.suffix in {".pyc", ".gguf", ".bin"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        assert legacy_cli not in text
        assert legacy_env not in text
