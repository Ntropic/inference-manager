# Local vLLM Service

This repository manages a native vLLM installation and its local model
registry.

- vLLM `0.27.1` is installed in `.venv-pr45005`.
- `vllm-runtime.service` supervises `vllm serve` on `127.0.0.1:8001`.
- `vllm-control-proxy.service` exposes the public API on `0.0.0.0:8000`.
- Both components run as systemd user services.
- Podman and the sibling vLLM source checkout are not used by the running
  backend.

OpenAI-compatible clients should use:

```text
http://127.0.0.1:8000/v1
```

## Runtime Layout

The control proxy handles `/control/*` and forwards `/v1/*` to the backend.
Model changes are written to `.env.vllm-runtime`. The runtime supervisor
detects that change and restarts only its `vllm serve` child process.

| Component | Location |
| --- | --- |
| Packaged vLLM runtime | `.venv-pr45005` |
| Model registry | `models.yaml` |
| Generated launch configuration | `.env.vllm-runtime` |
| Runtime supervisor | `control/start_vllm.py` |
| Control proxy | `control/app.py` |
| Runtime status | `run/backend-status.json` |
| Hugging Face models | `/models/models` |
| Pruned models | `/models/pruned` |

The old `install-vllm` and Compose files describe a legacy bootstrap path.
They are not part of the currently running service and should not be used to
start or upgrade the packaged runtime.

## Services

Install and enable the native user units:

```bash
mkdir -p ~/.config/systemd/user
ln -sf /home/vllm/vllm/systemd/vllm-runtime.service \
  ~/.config/systemd/user/vllm-runtime.service
ln -sf /home/vllm/vllm/systemd/vllm-control-proxy.service \
  ~/.config/systemd/user/vllm-control-proxy.service
systemctl --user daemon-reload
systemctl --user enable --now vllm-runtime vllm-control-proxy
```

Inspect them with:

```bash
systemctl --user status vllm-runtime vllm-control-proxy --no-pager
journalctl --user -u vllm-runtime -f
journalctl --user -u vllm-control-proxy -f
```

Restarting the proxy does not reload the model:

```bash
systemctl --user restart vllm-control-proxy
```

Restarting `vllm-runtime` restarts the loaded backend model:

```bash
systemctl --user restart vllm-runtime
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

Temporary launch overrides do not modify `models.yaml`:

```bash
./vllm-control load qwen3.8:27b \
  --attention-backend FLASHINFER \
  --speculative-config '{"method":"mtp","num_speculative_tokens":4}'
```

Models use backend-native option names. Keys are written without `--`; no
flag names or values are translated:

```yaml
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
    vllm_patches:
      - qwen_mtp_shared_weights
    args:
      max-model-len: 128000
      speculative-config:
        method: mtp
        num_speculative_tokens: 2
```

`vllm_patches` is an allow-listed set of in-memory patches; it never edits the
installed vLLM package. `qwen_mtp_shared_weights` skips duplicate MTP embedding
and LM-head allocations when the checkpoint marks them shared. `vision_device:
cpu` runs Qwen3.5 image encoding in the proxy and uses vLLM's native zero-limit
multimodal mode to avoid loading the GPU vision tower.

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

`.env.vllm-runtime` is generated state. Do not edit it while using
`vllm-control`; model loads rewrite it.

CUDA 13 runtime libraries, FlashInfer, PyTorch, and vLLM are resolved from
`.venv-pr45005`. The systemd runtime unit supplies their `PATH`,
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
- KV cache currently uses FP8 because optimized SM120 NVFP4 KV-attention
  kernels are not available in this runtime.
- MTP speculative decoding is configured per model in `models.yaml`.
