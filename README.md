# llm-control

Small Linux service for running local language models behind one
OpenAI-compatible endpoint. It adds the operational pieces that backend servers
do not provide together:

- switch between vLLM and llama.cpp models without restarting the manager;
- optionally move Qwen image encoding to CPU to preserve GPU memory;
- apply model-scoped compatibility patches without modifying installed packages;
- download, verify, describe, and safely remove managed model caches;
- profile launch configurations and benchmark speed and quality.

> **Hardware scope:** shipped defaults and runtime pins target one NVIDIA RTX
> 5090 (Blackwell SM120), CUDA 13, and NVFP4 Qwen models. Treat them as a tested
> hardware recipe, not portable defaults. Edit the copied config before using
> another GPU or model family.

Package and benchmark pins live in `pyproject.toml`; `.env` contains only
deployment settings and secrets.

## Install

Requirements: Linux, Bash, systemd user services, Python 3.12, `uv`, an NVIDIA
driver, and a CUDA toolchain. Clone this GitHub repository into a directory
named `llm-control`, then run the interactive installer:

```bash
cd llm-control
./llm-control install
```

The installer copies config to `~/.llm-control/`, then uses `uv` to create or
reuse one managed `.venv`. Its checkbox shows installed backend versions and
lets you choose vLLM, llama.cpp, the user service, command link, and Bash
completion before installation starts. The PATH option appears only when
`~/.local/bin` is missing. Non-interactive installation stops instead of
guessing answers.

## Use

```bash
llm-control doctor
llm-control ls
llm-control pull qwen3.8:27b
llm-control load qwen3.8:27b
llm-control current
llm-control unload
```

`llm-control add` opens `models.yaml` with `$VISUAL`, then `$EDITOR`.
`llm-control rm MODEL` refuses to remove an active model and confirms cache and
config removal separately. Run `llm-control COMMAND --help` for every command's
options.

Manual completion setup:

```bash
source <(llm-control completion bash)
```

### Profile and benchmark

```bash
llm-control profile qwen3.8:27b --runs 5
llm-control benchmark qwen3.8:27b --tasks smoke --task-limit 10
```

The profiler compares launch settings and restores the exact model that was
active before the run, including after failure or Ctrl-C. The benchmark command
runs a prompt-corpus speed check and optional `lm-eval` tasks. See
[BENCHMARKS.md](BENCHMARKS.md) for result semantics and experimental harnesses.

## Config and model paths

Config discovery stops at the first directory containing `models.yaml`:

1. `LLM_CONTROL_CONFIG_DIR` from the process environment;
2. `~/.llm-control/`;
3. the repository's `.llm-control/`.

Within the selected directory, values explicitly present in `.env` override
process environment values—even when empty. Process environment values then
override built-in defaults. `LLM_CONTROL_CONFIG_DIR` itself is process-only
because it selects that `.env`. Shipped `.env.example` omits Hugging Face and
public API tokens.

Relative filesystem paths in config resolve from the selected config directory.
A `load_target` may be:

- a Hugging Face repository ID such as `org/model`, downloaded under
  `LLM_CONTROL_HF_CACHE_DIR` by `pull`;
- an absolute local checkpoint or GGUF path;
- a config-relative local path explicitly beginning with `./` or `../` (or a
  home-relative path beginning with `~/`).

Use the explicit prefix for relative local files: bare `org/model` syntax is a
Hugging Face ID.

Managed downloads contain `hf_checkpoint_manifest.json` with relative snapshot
and weight paths plus sizes. This manifest is the completeness source of truth.
Removal stays inside the configured managed cache and rejects traversal or
symlink escape. `pull` never rewrites `models.yaml`; missing remote cache means
“not downloaded,” while a missing explicit local path is stale.

Minimal registry entry:

```yaml
models:
  example:
    backend: vllm
    load_target: org/example
    args:
      max-model-len: 32768
```

Backend `args` use exact native option names without leading `--`. Model values
override `backend_defaults`; temporary `load` options override both. Patch names
select exact files from `monkey-patches/` and are applied only to that launch.

For gated Hugging Face models, use `hf auth login` or set `HF_TOKEN` /
`HUGGING_FACE_HUB_TOKEN`. A token in the selected `.env` would win over the
shell. systemd does not source `.bashrc`, so prefer the Hugging Face credential
store or the service `.env` for daemon downloads.

## API and authentication

The public listener serves `/v1/*` and `/control/*`; the backend listens on a
separate private port. Installation generates `LLM_CONTROL_BACKEND_API_KEY` in
the selected `.env` with mode `0600`. The proxy removes caller authorization and
uses this private key for backend requests.

Set `LLM_CONTROL_PUBLIC_API_KEY` manually to require
`Authorization: Bearer …` on every public API route. Without it, APIs are
unauthenticated; binding `LLM_CONTROL_HOST` beyond loopback therefore exposes
model execution and lifecycle controls to the network.

```bash
curl -H 'Authorization: Bearer <public-key>' \
  http://127.0.0.1:8000/control/models/current

curl -H 'Authorization: Bearer <public-key>' \
  -H 'Content-Type: application/json' \
  http://127.0.0.1:8000/v1/chat/completions \
  -d '{"model":"qwen3.8:27b","messages":[{"role":"user","content":"Hello"}]}'
```

Control routes intentionally exclude config mutation. Edit and validate
`models.yaml` through the CLI instead.

| Method | Route | Purpose |
| --- | --- | --- |
| `GET` | `/control/models` | List configured models and cache state |
| `GET` | `/control/models/current` | Report active model and backend state |
| `POST` | `/control/models/load` | Load a model synchronously |
| `POST` | `/control/models/load-async` | Start a load job |
| `POST` | `/control/models/unload` | Stop the backend |
| `POST` | `/control/models/pull` | Start a managed download |
| `GET` | `/control/jobs/{id}` | Inspect an asynchronous job |
| `GET` | `/control/overhead` | Report measured runtime overhead |

See [ARCHITECTURE.md](ARCHITECTURE.md) for process and trust boundaries.

## License

GPL-3.0-only. Imported patch provenance and upstream Apache-2.0 terms are in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
