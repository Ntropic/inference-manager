"""Basalt's native CUDA engine and OpenAI-compatible server."""

import hashlib
import platform
import subprocess
import tarfile
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

from .. import native_args
from ...runtime import python_executable, runtime_environment

NAME = "basalt"
DISPLAY_NAME = "Basalt"
SUPPORTED_OS = ("Linux",)
ACCELERATORS = ("cuda",)
MAX_CONTEXT_ARG = "max-context"
PROFILE_CONCURRENCY_ARG = "parallel"
VERSION = "0.6.2"
ARCHIVE = f"basalt-v{VERSION}-linux-x64"
SHA256 = "38bf309e4285b467b678baa8163281decb8a411e3da6b33e52019fc113e40af6"
RESERVED_ARGS = frozenset({
    "alias", "api-key", "api-key-file", "config", "engine-bin", "gpu",
    "host", "image-dir", "image-url-host", "mock-engine", "model", "open",
    "port", "python",
})
ENGINE_BIN = "INFERENCE_MANAGER_BASALT_ENGINE_BIN"


# audit: purpose=model.resolve; effects=pure; role=entrypoint
def identity_files(configuration):
    if engine := (configuration.get("launch_env") or {}).get(ENGINE_BIN):
        return [Path(engine)]
    return []


# audit: purpose=runtime.install; effects=filesystem,network; role=entrypoint
def install_runtime(runtime, source, env):
    if platform.machine() != "x86_64":
        raise RuntimeError("Basalt's bundled release requires Linux x86_64")
    with TemporaryDirectory(dir=runtime) as tmp:
        if local_archive := env.get("INFERENCE_MANAGER_BASALT_ARCHIVE_FILE"):
            archive = Path(local_archive)
        else:
            archive = Path(tmp) / f"{ARCHIVE}.tar.gz"
            urlretrieve(
                f"https://github.com/jesdga95/basalt/releases/download/v{VERSION}/{archive.name}",
                archive,
            )
        with archive.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != SHA256:
            raise RuntimeError("Basalt release checksum mismatch")
        source.mkdir()
        with tarfile.open(archive) as bundle:
            bundle.extractall(source, filter="data")


# audit: purpose=runtime.verify; effects=process; role=entrypoint
def verify_runtime(runtime, source, env):
    subprocess.run(
        [str(source / ARCHIVE / "bin/basalt"), "serve", "--python",
         str(python_executable(runtime)), "--help"],
        env=dict(env), check=True, stdout=subprocess.DEVNULL, timeout=30,
    )


# audit: purpose=runtime.verify; effects=filesystem; role=entrypoint
def install_status(root, config_dir, env):
    import sys

    effective = runtime_environment(sys.modules[__name__], config_dir, env)
    source = effective.get("INFERENCE_MANAGER_BASALT_SOURCE_DIR")
    if source and (Path(source) / ARCHIVE / "bin/basalt").is_file():
        return f"installed: {VERSION}"
    return "not installed"


# audit: purpose=path.resolve; effects=filesystem; role=shared-helper
def checkpoint_file(target, pattern):
    """Resolve a downloaded repository directory to Basalt's native file argument."""
    directory = Path(target)
    if not directory.is_dir():
        return target
    files = sorted(directory.glob(pattern))
    if pattern == "*.safetensors":
        # The whole-adapter repository also includes the smaller archival representation.
        files = [path for path in files if path.name != "all-packed.safetensors"]
    if len(files) != 1:
        raise ValueError(f"expected one runtime {pattern} checkpoint in {directory}, found {len(files)}")
    if pattern == "*.safetensors" and not files[0].with_suffix(".json").is_file():
        raise ValueError(f"missing loop configuration for {files[0]}")
    return str(files[0])


# audit: purpose=process.launch; effects=filesystem; role=entrypoint
def build_command(load_target, args, served_names, *, host, port, api_key, root, env):
    load_target = checkpoint_file(load_target, "*.basalt")
    if args.get("loop-adapter"):
        args = {**args, "loop-adapter": checkpoint_file(args["loop-adapter"], "*.safetensors")}
    runtime = Path(env["INFERENCE_MANAGER_BASALT_RUNTIME_DIR"])
    release = Path(env["INFERENCE_MANAGER_BASALT_SOURCE_DIR"]) / ARCHIVE
    python = str(python_executable(runtime))
    if engine := env.get(ENGINE_BIN):
        command = [python, str(release / "serve/server.py"),
                   "--engine-bin", engine, "--model", load_target]
    else:
        command = [str(release / "bin/basalt"), "serve", load_target, "--python", python]
    command.extend([
        "--host", host, "--port", str(port), "--image-remote-only",
    ])
    if served_names:
        command.extend(["--alias", served_names[0]])
    if api_key:
        command.extend(["--api-key", api_key])
    return command + native_args(args, reserved=RESERVED_ARGS)


# audit: purpose=ui.format; effects=pure; role=entrypoint
def monitor_snapshot(metrics):
    # audit: purpose=ui.format; effects=pure; role=internal
    def number(value, suffix="", precision=1):
        return "-" if value is None else f"{value:.{precision}f}{suffix}"

    live = metrics.get("live") or {}
    slots = live.get("slots") or {}
    last = (metrics.get("requests") or [{}])[0]
    engine = metrics.get("engine") or {}
    offered = last.get("drafts_offered")
    accepted = last.get("drafts_accepted")
    acceptance = 100 * accepted / offered if offered and accepted is not None else None
    hit_rate = last.get("hit_rate")
    prompt = last.get("prompt_tokens")
    reused = last.get("reused")
    prompt_ms = last.get("prompt_ms")
    prefill = 1000 * max(0, prompt - reused) / prompt_ms if (
        prompt is not None and reused is not None and prompt_ms
    ) else None
    return (
        f"{datetime.now():%H:%M:%S} │ {live.get('state', 'unknown')} "
        f"│ active {slots.get('active', '-')} │ queued {live.get('queued', '-')} "
        f"│ live prefill {number(live.get('prefill_tok_s_mean'), ' tok/s')} "
        f"│ live decode {number(live.get('tok_s'), ' tok/s')} "
        f"│ KV ceiling {engine.get('elastic_kv_ceiling') or engine.get('max_context') or '-'}\n"
        f"         │ last TTFT {number(last.get('ttft_s'), ' s', 2)} "
        f"│ prefill {number(prefill, ' tok/s')} "
        f"│ decode {number(last.get('decode_tok_s'), ' tok/s')} "
        f"│ cached prompt {number(reused, ' tokens', 0)} "
        f"│ draft acceptance {number(acceptance, '%')} "
        f"│ expert hit rate {number(100 * hit_rate if hit_rate is not None else None, '%')}"
    )
