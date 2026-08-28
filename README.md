# llm-control

**Manage and serve local LLMs. One API. Multiple backends.**

- **Lifecycle** — register, pull, validate, load, switch, unload, remove
- **Backends** — vLLM and llama.cpp; one OpenAI-compatible `/v1/*` API
- **Control API** — model switching, downloads, jobs, status, overhead
- **Supervision** — backend processes, ports, credentials, runtime state
- **vLLM patches** — model-scoped hacks; no installed-package edits
- **GPU memory** — CPU vision encoding; native KV-cache offload
- **Performance** — live monitoring, benchmarks, profiling, evals
- **Debugging** — cleanup, crash capture, focused runtime diagnostics

> ### Example: Qwen3.8-27B Quasar Pruned - NVFP4 - MTP3
>
> Settings shipped in default config.
>
> | Capability | Result | Capability | Result |
> | --- | ---: | --- | ---: |
> | Full context | **262,144 tok** | GPU KV cache | **500,015 tok** |
> | Single stream | **109 tok/s** | 4-stream aggregate | **391 tok/s** |
> | Prompt processing | **12.3K tok/s** | Concurrent sequences | **4** |
> | CPU KV offload | **~744,901 tok** | Vision encoding | **CPU** |

Ships with SM120 NVFP4 KV-cache and Qwen MTP patches, plus ready-to-run Qwen3.8
profiles for base, Quasar, pruned, and GGUF variants.

## Install

Requires Linux with Bash, Python 3.12, `uv`, an NVIDIA driver, and a CUDA
toolchain. The systemd user service is optional.

```bash
git clone <repository-url> llm-control
cd llm-control
./llm-control install
```

Installer:

- copies config to `~/.llm-control/`
- creates/reuses one `.venv`
- installs selected vLLM and/or llama.cpp backends
- offers `~/.local/bin/llm-control`
- offers generated systemd user service
- shows installed versions before changes
- aborts non-interactive runs; no guessed answers

Package pins: `pyproject.toml`. Deployment settings and secrets: `.env`.

## CLI

```text
llm-control COMMAND [ARGUMENT ...]
```

| Command | Purpose |
| --- | --- |
| `ls` | model list |
| `current` | current model |
| `install` | setup |
| `info` | cache usage |
| `monitor` | live metrics |
| `crash-logs` | crash report |
| `crash-watch` | crash capture |
| `unload` | stop model |
| `edit` | edit config |
| `load MODEL` | load model |
| `pull MODEL [MODEL ...]` | download models |
| `rm MODEL` | remove model |
| `overhead` | memory overhead |
| `cleanup` | stale entries |
| `eval livecodebench [MODEL ...]` | code eval |
| `eval terminal-bench [MODEL ...]` | terminal eval |
| `profile MODEL [MODEL ...]` | settings sweep |
| `benchmark MODEL [MODEL ...]` | speed/quality |

Run `COMMAND --help` for options. Benchmark details: [BENCHMARKS.md](BENCHMARKS.md).

## Config

First directory containing `models.yaml` wins:

1. process `LLM_CONTROL_CONFIG_DIR`
2. `~/.llm-control/`
3. repository `.llm-control/`

Value precedence:

```text
selected .env > process environment > built-in defaults
```

Key presence wins. Empty `.env` value still overrides process environment.
`LLM_CONTROL_CONFIG_DIR` stays process-only: it selects `.env`.

### Model paths

- `org/model` — Hugging Face repo; `pull` downloads it
- `/absolute/path` — local checkpoint or GGUF
- `./path`, `../path` — relative to selected config directory
- `~/path` — home-relative local path

Hugging Face auth: `hf auth login`, `HF_TOKEN`, or
`HUGGING_FACE_HUB_TOKEN`. systemd does not read `.bashrc`; use Hugging Face
credential storage or service `.env`.

Managed cache:

- `hf_checkpoint_manifest.json` beside model data
- relative snapshot/weight paths and sizes
- manifest = completeness source of truth
- `pull` never rewrites `models.yaml`
- purge rejects traversal and symlink escape

Minimal model:

```yaml
models:
  example:
    backend: vllm
    load_target: org/example
    args:
      max-model-len: 32768
```

Argument merge order:

```text
backend_defaults < model args < temporary load overrides
```

Backend `args` use native option names without `--`. `vllm_patches` selects
files from `monkey-patches/`; patches apply only to that launch.

The shipped vLLM config reuses its startup memory plan when the model, launch
settings, environment, and patches are unchanged. Any change invalidates it.

## API and auth

- public inference: `/v1/*`
- public management: `/control/*`
- private backend: separate loopback port
- installer-generated backend key: mode-`0600` `.env`
- proxy replaces caller authorization with backend credential

Optional public auth:

```dotenv
LLM_CONTROL_PUBLIC_API_KEY=change-me
```

Set: bearer auth required for every `/v1/*` and `/control/*` request. Unset:
no public auth. Do not expose an unauthenticated non-loopback bind to an
untrusted network.

Inference-request model switching is off by default. Enable it in `.env` with:

```dotenv
LLM_CONTROL_API_MODEL_SWITCHING=1
```

When enabled, `GET /v1/models` lists every model in `models.yaml` plus each
`MODEL:PROFILE` submodel under `request_profiles`. An inference request naming a
different entry loads its base model before forwarding the request. When
disabled, inference requests do not switch models and `/v1/models` describes
only the active backend.

| Method | Route | Purpose |
| --- | --- | --- |
| `GET` | `/control/models` | Models and cache state |
| `GET` | `/control/models/current` | Active model and backend |
| `POST` | `/control/models/load` | Synchronous load |
| `POST` | `/control/models/load-async` | Asynchronous load |
| `POST` | `/control/models/unload` | Stop backend |
| `POST` | `/control/models/pull` | Download model |
| `GET` | `/control/jobs/{id}` | Job status |
| `GET` | `/control/overhead` | Runtime overhead |

Control API never edits `models.yaml`. Use `edit` and `rm`.

Process and trust boundaries: [ARCHITECTURE.md](ARCHITECTURE.md).

## License

GPL-3.0-only. Patch provenance: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
