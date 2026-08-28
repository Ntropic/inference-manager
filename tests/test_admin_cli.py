from __future__ import annotations

import argparse
import builtins
import io
import runpy
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from llm_control.cli import benchmark as benchmark_cli


ROOT = Path(__file__).resolve().parent.parent
CONTROL = runpy.run_path(str(ROOT / "llm_control" / "cli" / "main.py"))
CONTROL.update(vars(benchmark_cli))


class TTY(io.StringIO):
    def isatty(self) -> bool:
        return True


def model_config(path: Path) -> bytes:
    content = b"models:\n  one:\n    backend: vllm\n    load_target: org/one\n"
    path.mkdir()
    (path / "models.yaml").write_bytes(content)
    return content


def test_edit_validates_and_backs_up(tmp_path, monkeypatch) -> None:
    config = tmp_path / ".llm-control"
    original = model_config(config)
    globals_ = CONTROL["cmd_edit"].__globals__
    monkeypatch.setitem(globals_, "CONFIG_DIR", config)
    monkeypatch.setitem(
        globals_,
        "run_editor",
        lambda path: path.write_text("models: {}\n", encoding="utf-8"),
    )

    assert CONTROL["cmd_edit"](argparse.Namespace()) == 0
    assert (config / "models.yaml.bak").read_bytes() == original
    assert (config / "models.yaml").read_text(encoding="utf-8") == "models: {}\n"


@pytest.mark.parametrize("choice", ["r", "v"])
def test_edit_redo_and_revert_then_reopen(choice, tmp_path, monkeypatch) -> None:
    config = tmp_path / ".llm-control"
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
    config = tmp_path / ".llm-control"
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
    import llm_control.downloader
    import llm_control.registry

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
    monkeypatch.setattr(llm_control.registry, "Registry", Registry)
    monkeypatch.setattr(llm_control.downloader, "Downloader", Downloader)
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


@pytest.mark.parametrize("interactive", [False, True])
def test_cleanup_only_removes_stale_yaml_interactively(
    interactive, tmp_path, monkeypatch
) -> None:
    import llm_control.registry

    config = tmp_path / ".llm-control"
    model_config(config)
    env_file = config / ".env"
    env_file.write_text("LLM_CONTROL_BACKEND_API_KEY=secret\n", encoding="utf-8")
    env_file.chmod(0o600)
    cache = tmp_path / "cache"
    state = tmp_path / "state"
    cache.mkdir()
    state.mkdir()
    removed = []

    class Registry:
        def __init__(self, *_args):
            pass

        def cache_issues(self):
            return [
                {
                    "name": "stale",
                    "kind": "missing-local-path",
                    "stale": True,
                    "action": "remove",
                }
            ]

        def remove_model(self, name):
            removed.append(name)

    globals_ = CONTROL["cmd_cleanup"].__globals__
    monkeypatch.setattr(llm_control.registry, "Registry", Registry)
    monkeypatch.setitem(globals_, "CONFIG_DIR", config)
    monkeypatch.setitem(
        globals_,
        "ENV",
        {
            "LLM_CONTROL_BACKEND_API_KEY": "secret",
            "LLM_CONTROL_HOST": "127.0.0.1",
            "LLM_CONTROL_HF_CACHE_DIR": str(cache),
            "LLM_CONTROL_STATE_FILE": str(state / "control-state.json"),
        },
    )
    monkeypatch.setitem(globals_, "validate_models_file", lambda _path: None)
    monkeypatch.setitem(globals_, "huggingface_token", lambda: "token")
    monkeypatch.setitem(globals_, "runtime_versions", lambda: {"requests": "1"})
    monkeypatch.setitem(
        globals_, "expected_runtime_versions", lambda: {"requests": "1"}
    )
    monkeypatch.setitem(globals_, "prompt_yes_no", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(
        CONTROL["subprocess"],
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=1),
    )
    monkeypatch.setattr(
        CONTROL["sys"], "stdin", TTY() if interactive else io.StringIO()
    )

    assert CONTROL["cmd_cleanup"](argparse.Namespace()) == 1
    assert removed == (["stale"] if interactive else [])


def test_help_version_and_completion_are_parser_driven(capsys) -> None:
    parser = CONTROL["build_parser"]()
    commands = CONTROL["_subparser_choices"](parser)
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
    assert CONTROL["completion_candidates"](["completion", ""]) == ["bash"]
    assert CONTROL["completion_candidates"](["eval", ""]) == [
        "livecodebench",
        "terminal-bench",
    ]
    help_text = parser.format_help()
    for heading in (
        "Setup:",
        "Models:",
        "Monitoring/Diagnostics:",
        "Profiling/Benchmarking:",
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
    assert text.count("source <(llm-control completion bash)") == 1
    assert "export KEEP=yes" in text
    assert str(ROOT) not in text


def test_bashrc_completion_does_not_add_missing_path(tmp_path) -> None:
    bashrc = tmp_path / ".bashrc"

    CONTROL["configure_bashrc"](bashrc, add_path=False, completion=True)

    text = bashrc.read_text(encoding="utf-8")
    assert ".local/bin" not in text
    assert "llm-control completion bash" in text


def test_install_selector_shows_status_and_validates_backends(
    tmp_path, monkeypatch
) -> None:
    checkout = tmp_path / "checkout"
    runtime = checkout / ".venv"
    (runtime / ".vllm-install").parent.mkdir(parents=True)
    (runtime / ".vllm-install").touch()
    llama = checkout / "run" / "backends" / "llama.cpp"
    (llama / "bin").mkdir(parents=True)
    (llama / "bin" / "llama-server").touch()
    (llama / ".install").write_text(
        "ref=b10451\ncommit=10bf611e533d81f739128304991c5e133c6aebd8\n",
        encoding="utf-8",
    )
    home = tmp_path / "home"
    home.mkdir()
    (home / ".bashrc").write_text(
        'export PATH="$HOME/.local/bin:$PATH"\n',
        encoding="utf-8",
    )
    unit = home / ".config" / "systemd" / "user" / "llm-control.service"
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
    monkeypatch.setitem(globals_, "RUNTIME_VENV", runtime)
    monkeypatch.setitem(
        globals_,
        "runtime_versions",
        lambda: {
            "vllm": "0.27.1",
            "torch": "2.13.0+cu130",
            "flashinfer-python": "0.6.16.post3",
        },
    )
    monkeypatch.setitem(
        CONTROL["sys"].modules,
        "questionary",
        SimpleNamespace(
            Choice=Choice,
            checkbox=checkbox,
            prompts=SimpleNamespace(common=indicators),
        ),
    )

    assert CONTROL["select_install_actions"]() == set(answer)
    assert (indicators.INDICATOR_UNSELECTED, indicators.INDICATOR_SELECTED) == (
        "[ ]",
        "[x]",
    )
    choices = {choice.value: choice for choice in captured["choices"]}
    assert not any(choice.checked for choice in choices.values())
    assert "path" not in choices
    assert "vLLM 0.27.1" in choices["vllm"].title
    assert "Torch 2.13.0+cu130" in choices["vllm"].title
    assert "FlashInfer 0.6.16.post3" in choices["vllm"].title
    assert "b10451 (10bf611)" in choices["llama.cpp"].title
    assert "installed" in choices["service"].title
    assert captured["validate"]([]) == "Select at least one backend."
    assert captured["validate"](["service"]) == "Select at least one backend."
    assert captured["validate"](["llama.cpp"]) is True


def test_bash_completion_preserves_colon_model_prefix(tmp_path) -> None:
    trace = tmp_path / "args"
    script = f'''
llm-control() {{
    printf '%s\\n' "$@" > "$TRACE"
    printf '%s\\n' qwen3.8:27b qwen3.8:72b
}}
source "{ROOT / "completions" / "llm-control.bash"}"
COMP_LINE='llm-control load qwen3.8:'
COMP_POINT=${{#COMP_LINE}}
COMP_WORDS=(llm-control load qwen3.8 :)
COMP_CWORD=3
_llm_control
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


def test_public_request_uses_configured_bearer(monkeypatch) -> None:
    seen = {}

    class Response:
        text = ""

        def raise_for_status(self):
            pass

        def json(self):
            return {}

    globals_ = CONTROL["request"].__globals__
    monkeypatch.setitem(
        CONTROL["public_headers"].__globals__,
        "ENV",
        {"LLM_CONTROL_PUBLIC_API_KEY": "public-secret"},
    )
    monkeypatch.setitem(globals_, "read_control_url", lambda: "http://proxy")
    monkeypatch.setattr(
        CONTROL["requests"],
        "request",
        lambda *args, **kwargs: seen.update(kwargs) or Response(),
    )

    assert CONTROL["request"]("GET", "/control/models") == {}
    assert seen["headers"] == {"Authorization": "Bearer public-secret"}


def test_external_evals_use_public_bearer(monkeypatch) -> None:
    globals_ = CONTROL["eval_env"].__globals__
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-shell-key")
    monkeypatch.setitem(
        globals_, "ENV", {"LLM_CONTROL_PUBLIC_API_KEY": "public-secret"}
    )
    monkeypatch.setitem(globals_, "read_control_url", lambda: "http://proxy")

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
