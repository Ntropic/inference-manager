# Local vLLM Service

This repository manages a native vLLM installation and its local model
registry.

- The checksum-pinned vLLM 0.27.1 SM120 wheel is installed in `.venv-pr45005`.
- `vllm-control.service` exposes the public API on `0.0.0.0:8000` and
  supervises `vllm serve` on `127.0.0.1:8001`.
- The configured default model is loaded when the service starts.
- Installation uses the verified local wheel; Podman is not used.

OpenAI-compatible clients should use:

```text
http://127.0.0.1:8000/v1
```

## Runtime Layout

The control service handles `/control/*`, forwards `/v1/*` to the backend,
and owns the backend child process. Every launch resolves the selected model
directly from `models.yaml`; there is no generated launch manifest.

| Component | Location |
| --- | --- |
| Packaged vLLM runtime | `.venv-pr45005` |
| Model configuration | `.config/` |
| Control service | `control/app.py` |
| Backend launch helpers | `control/start_vllm.py` |
| Runtime status | `run/backend-status.json` |
| Hugging Face models | `/models/models` |
| Pruned models | `/models/pruned` |

Configuration is resolved by the first directory containing `models.yaml`:
`~/.config`, the `control` package's sibling `.config`, then
`VLLM_CONTROL_CONFIG_DIR`. On install, an empty `~/.config` layout is created
only when none of those locations is valid. Benchmarks and monkey patches live
under the selected directory's `benchmarks/` and `monkey-patches/` subfolders.

Install or upgrade the complete runtime with `vllm-control install`. It verifies
the pinned wheel checksum, installs it with Torch cu130 and standard FlashInfer
`0.6.16.post3` plus matching cubins, and installs the user service. It does not
compile or repackage vLLM.

## Runtime Source

The installed vLLM wheel is stock, checksum-pinned vLLM 0.27.1. Compatibility
fixes live in `.config/monkey-patches` and are selected per model; installed
vLLM and FlashInfer files are never modified. llama.cpp is built from pinned
tag `b10451` into `run/backends/llama.cpp`.

## Services

Interactively select one or both supported backends and enable/restart the
native user service:

```bash
vllm-control install
```

For non-interactive installs, select backends explicitly:

```bash
vllm-control install --backend vllm
vllm-control install --backend llama.cpp
vllm-control install --all
```

Use `--no-start` to install and enable it without restarting the active
service. The configured `default_model` is loaded whenever the service starts.

Inspect them with:

```bash
systemctl --user status vllm-control --no-pager
journalctl --user -u vllm-control -f
```

Restarting the service reloads the configured default model:

```bash
systemctl --user restart vllm-control
```

## Model Control

```bash
./vllm-control ls
./vllm-control current
./vllm-control load qwen3.8:27b
./vllm-control load qwen3.8:27b-pruned
./vllm-control unload
```

Enable Bash completion for commands and configured model names:

```bash
source <(./vllm-control completion bash)
```

`load` streams launch progress. Add `--json` for the complete result or
`--no-stream` for the blocking control request.

Temporary launch overrides do not modify `.config/models.yaml`:

```bash
./vllm-control load qwen3.8:27b \
  --attention-backend FLASHINFER \
  --speculative-config '{"method":"mtp","num_speculative_tokens":4}'
```

Models use backend-native option names. Keys are written without `--`; no
flag names or values are translated:

```yaml
default_model: example

backend_defaults:
  vllm:
    args:
      max-num-seqs: 8
  llama.cpp:
    args:
      gpu-layers: auto

models:
  example:
    backend: vllm
    load_target: org/example
    vision_device: cpu
    args:
      max-model-len: 128000
      speculative-config:
        method: mtp
        num_speculative_tokens: 2
```

Optional `vllm_patches` select exact file stems from `.config/monkey-patches/`.
No runtime monkey patches are configured for the standard NVFP4 deployment.
`vision_device: cpu` runs Qwen3.5 image encoding in the proxy and uses vLLM's
native zero-limit multimodal mode to avoid loading the GPU vision tower.

Backend defaults are merged with model `args`, then temporary CLI flags.
Manager-owned `host`, `port`, model target, and served-name flags are rejected
inside `args`. `add` likewise requires `--backend vllm` or
`--backend llama.cpp`.

Optional request defaults live beside the model under `request_profile`.
Its base `parameters` are merged first, the most-specific matching
`subprofiles` entry second, and caller JSON last. Conditions use exact dotted
request paths such as `chat_template_kwargs.enable_thinking`.

The current registry contains Qwen 3.8 vLLM and GGUF variants; run
`./vllm-control ls` for the configured names and paths.

Only the registry names are exposed to clients. Filesystem paths and
Hugging Face repository names remain internal.

## Control API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/control/models` | List configured models |
| `GET` | `/control/models/current` | Show the active model and runtime state |
| `POST` | `/control/models` | Register a model |
| `POST` | `/control/models/load` | Load a model |
| `POST` | `/control/models/unload` | Unload the backend |
| `POST` | `/control/models/pull` | Download a model |
| `DELETE` | `/control/models/{name}` | Remove an inactive registry entry |

The control API is available on port `8000` to the local network and has no
authentication. Restrict this port to trusted networks at the host firewall.

## API Checks

```bash
curl http://127.0.0.1:8000/control/models/current
curl http://127.0.0.1:8000/v1/models
```

Short completion request:

```bash
curl http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8:27b-pruned",
    "prompt": "def add(a, b):",
    "max_tokens": 16,
    "temperature": 0
  }'
```

## Environment

Human-managed values belong in `.env`:

```bash
CONTROL_HOST=127.0.0.1
CONTROL_PORT=8000
VLLM_BACKEND_PORT=8001
HF_CACHE_DIR=/models/models
PRUNED_MODELS_DIR=/models/pruned
HUGGING_FACE_HUB_TOKEN=
VLLM_ATTENTION_BACKEND=FLASHINFER
VLLM_KV_CACHE_LAYOUT=HND
```

CUDA 13 runtime libraries, FlashInfer, PyTorch, and vLLM are resolved from
`.venv-pr45005`. The systemd control unit supplies their `PATH`,
`LD_LIBRARY_PATH`, and CUDA toolchain locations.

Verify installed package versions with:

```bash
.venv-pr45005/bin/python -c \
  'import importlib.metadata as m; print("vllm", m.version("vllm")); print("torch", m.version("torch")); print("flashinfer", m.version("flashinfer-python"))'
```

## FIM Completion

Qwen FIM uses the raw completions endpoint:

```text
<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>
```

Because `/v1/completions` bypasses the chat template, it does not produce a
reasoning block. Continue should use its `autocomplete` role and this template:

```yaml
promptTemplates:
  autocomplete: |
    <|fim_prefix|>{{{prefix}}}<|fim_suffix|>{{{suffix}}}<|fim_middle|>
```

## Profiling

`vllm-control profile` varies loader settings, sends sequential prefill and
decode requests, and restores the previously active model afterward:

```bash
./vllm-control profile qwen3.8:27b \
  --attention-backend FLASHINFER TRITON_ATTN \
  --speculative-config '{"method":"mtp","num_speculative_tokens":0}' \
    '{"method":"mtp","num_speculative_tokens":2}' \
  --runs 20
```

Results are written under `profiles/<timestamp>-<model-name>/`. Use
`--no-save` for a throwaway run. Unsupported combinations are recorded
without stopping the remaining cases.

The profiler reports:

- prefill throughput from vLLM prefill KV-token and timing metrics
- decode throughput excluding the first token produced during prefill
- overall and per-position MTP acceptance
- launch failures and grouped exceptions

## Hardware Notes

- The host GPU is an RTX 5090 / SM120.
- Configured Qwen weights use NVFP4.
- KV cache uses the pinned SM120 NVFP4 FlashInfer path.
- Native CPU KV offloading remains enabled; the source backports do not
  serialize or disable its asynchronous transfers.
- MTP speculative decoding is configured per model in `.config/models.yaml`.
