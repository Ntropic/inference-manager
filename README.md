# Inference Manager

Local inference management for **vLLM, llama.cpp and ComfyUI**.

- Serve language models through an OpenAI-compatible API and ComfyUI through its browser, native API and WebSockets.
- Keep multiple models resident, queue requests and offload or stop idle backends when GPU memory is needed.
- Assign one or more GPUs per configuration; learn VRAM requirements during a short calibration period.
- Install each backend in an isolated environment, with modular model catalogs and selectable monkey patches.

> [!TIP]
> **RTX 5090 · Qwen3.8-27B NVFP4:** up to **103 output tokens/s** for one request,
> **425 tokens/s** aggregate at 16 concurrent requests, and a **713,758-token GPU KV pool**.
> Throughput and capacity are separate results. See [Benchmarks](#benchmarks).

Optional vLLM monkey patches adapt **unmerged upstream PRs** for NVFP4 stability
and functionality, especially **NVFP4 KV cache on consumer Blackwell**
([#46329](https://github.com/vllm-project/vllm/pull/46329),
[#50288](https://github.com/vllm-project/vllm/pull/50288)). Additional modifications
address quantized drafts, cache handling and FlashInfer workspace synchronization.
See [attribution and upstream status](THIRD_PARTY_NOTICES.md).

## Installation

Requires Python 3.12 and [uv 0.12.3 or newer](https://docs.astral.sh/uv/getting-started/installation/).
Clone the repository into the `inference-manager` directory, then install the
command:

```bash
git clone <repository-url> inference-manager
cd inference-manager
uv tool install .
inference-manager install
inference-manager serve
```

Add a repository containing backends, monkey patches or model catalogs with
`inference-manager plugin install https://github.com/OWNER/REPOSITORY`.
Use `inference-manager plugin update URL` to update one, or `inference-manager plugin update` to update all installed repositories.
Bundles go to the home configuration when present; see [plugin installation](docs/plugins.md#github-bundles).

The installer selects backends, a default GPU and public ports. For a specific
backend, use `inference-manager install vllm`, `inference-manager install llama.cpp` or
`inference-manager install comfyui`. Foreground operation needs no systemd; Linux user
service integration is optional.

The manager supports Linux, Windows and macOS without Torch or CUDA. Backend
support depends on the platform. Linux has NVIDIA and AMD discovery and VRAM
accounting, with separate CUDA/ROCm backend choices. Windows/macOS native support
depends on the backend. See [accelerator setup and limits](docs/configuration.md#amd-and-nvidia).

Each backend has its own uv environment and dependency lock, including llama.cpp's
CMake/Ninja build tools. Its inference server remains a native executable.
Native libraries and executable paths are set per child process; the GPU driver
is shared. Building llama.cpp with CUDA requires a compatible local toolkit.
**SM120 is optional:** only the vLLM SM120 recipe and matching model settings
select it. The manager does not enforce a GPU architecture.

Configuration and active backend plugins live in `~/.inference-manager/`.
The repository's `.inference-manager/` supplies the same layout: each backend owns
its code, dependency files, models and patches. Managed runtimes and native source
checkouts stay separate; existing installations and model caches can be reused. See [installation and configuration](docs/configuration.md).

Previously named `llm-control`: the command is now `inference-manager` and Python
imports use `inference_manager`. Existing configuration and installed runtimes
remain supported; see [rename compatibility](docs/configuration.md#rename-compatibility).

## Usage

Start `inference-manager serve`, then use another terminal. The bundled Qwen3.8 models use vLLM:

```bash
inference-manager ls
inference-manager load qwen3.8:27b
inference-manager info --watch
inference-manager memory
inference-manager unload qwen3.8:27b
```

Fresh configurations allow a request's `model` field to select and load an entry,
but do not load anything at startup. Use `MODEL@VARIANT:REQUEST_PROFILE` to select
a variant and request defaults. Native launch options can be forwarded with
`inference-manager load qwen3.8:27b --max-model-len 4096`.

Add YAML files anywhere under `models/`; each entry declares its `backend`.
Use `backend_defaults` for defaults keyed by backend ID. Patch selections name
files or directories relative to the sibling `monkey_patches/`. Shared vLLM settings live in `models/vllm/models.yaml` under
`backend_defaults.vllm`; model files contain overrides. Manager settings belong in `config.yaml`; machine-specific paths,
GPU defaults and ports belong in `.env`. Existing catalogs can be converted with
`inference-manager migrate-config`, which backs up and validates the result before activation.

By default, memory calibration covers startup and the first three successful
operations, then stops sampling. Configuration, checkpoint, installation or patch changes
invalidate the profile. Explicit estimates take precedence; sharing adds a
configurable 2 GiB margin per resident on a shared GPU. Unknown requirements run
exclusively. ComfyUI needs an explicit service budget to share a GPU because each
graph may load different models. These budgets guide admission, not hard VRAM limits.

Offloading is configured per backend or entry. vLLM exposes `sleep-1` and
`sleep-2`; ComfyUI exposes native memory release. If an idle backend cannot release
enough memory, the manager stops it and reloads it when needed. Active inference
and unfinished native jobs retain their reservations. GPU selection does not
configure tensor parallelism; use the backend's native arguments for that.

ComfyUI is a named service, such as `images`, without a fixed model. Open its
backend gateway for the normal browser UI, or submit an inline graph or saved
workflow name through the shared API. Graphs use ComfyUI's normal save mechanism.

## Documentation

- [Configuration](docs/configuration.md): catalogs, patches, GPU scheduling,
  storage, runtime versions, and migration.
- [API](docs/api.md): authentication, LLM and ComfyUI routes, management calls,
  and CLI equivalents.
- [Backend plugins](docs/plugins.md): plugin layout, installation contracts,
  lifecycle hooks, and validation.
- [Architecture](ARCHITECTURE.md): component ownership and request flow.
- [Benchmarks](BENCHMARKS.md): measurement entry points and published results.

## Benchmarks

Qwen3.8-27B, NVFP4 weights and KV cache, one 32 GB RTX 5090. Values below are
mean output tokens/s. MTP and DFlash2 use the best measured draft length for each
model. Speculative decoding varies with the prompt; throughput is not a quality score.

| Weights | Plain, one request | Best MTP, one request | Best DFlash2, one request | Plain, 16 requests total |
| --- | ---: | ---: | ---: | ---: |
| Qwen | 58 | 81 | 90 | 325 |
| Qwen pruned | 60 | **103** | — | 342 |
| Quasar | 67 | 87 | **102** | 412 |
| Quasar pruned | **71** | 102 | 96 | **425** |

Quasar pruned with MTP reaches 102 tokens/s for a single request, **44% above
plain decoding**. Plain decoding provides the highest aggregate throughput at
16 concurrent requests across these models. A dash means no available result.

| Weights | Configured context limit | Plain GPU KV pool | MTP3 GPU KV pool | DFlash5 GPU KV pool |
| --- | ---: | ---: | ---: | ---: |
| Qwen | 128,000 | 438,153 | 313,600 | 203,590 |
| Qwen pruned | 262,144 | 539,860 | 424,770 | 301,880 |
| Quasar | 262,144 | 609,939 | 475,742 | 338,059 |
| Quasar pruned | 262,144 | **713,758** | **565,551** | **419,311** |

KV pools are shared across requests and exclude CPU offload. A pool size or
configured context limit does not establish successful generation at that length.

## API reference

The shared API defaults to `http://127.0.0.1:8000`. Backend gateways use the ports
saved during installation. Set `INFERENCE_MANAGER_PUBLIC_API_KEY` in `.env` to require
`Authorization: Bearer KEY`; the browser gateway provides a session login.

### Language models

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8:27b","messages":[{"role":"user","content":"Hello"}]}'
```

Use `"stream": true` for streaming. `/v1/models` lists available language-model
selectors when request-selected loading is enabled. Completions, tool calling,
vision and embeddings depend on the selected backend and model.

### ComfyUI

```bash
curl http://127.0.0.1:8000/backends/images/prompt \
  -H 'Content-Type: application/json' \
  -d '{"workflow":"portrait.json"}'
```

Send exactly one of `workflow` or native `prompt`. Saved workflows are resolved
from that service's ComfyUI workflow store and copied when the request is accepted.
Native options and responses are preserved. A returned `prompt_id` acknowledges
submission; queue/history tracking retains the workload until execution finishes,
even if the browser disconnects.

### Management

| Method | Route | Purpose / body |
| --- | --- | --- |
| `GET` | `/control/status` | Residents, GPUs, running requests, queue reasons and calibration |
| `GET` | `/control/models` | Catalog and selected entry |
| `POST` | `/control/models/load` | Load and select: `{"name":"qwen3.8:27b"}` |
| `POST` | `/control/models/load-async` | Same request; returns a management job |
| `POST` | `/control/models/offload` | `{"name":"qwen3.8:27b","mode":"sleep-1"}` |
| `POST` | `/control/models/unload` | Stop an idle entry: `{"name":"qwen3.8:27b"}` |
| `GET` | `/control/memory` | GPU inventory and saved state estimates |
| `POST` | `/control/memory/recalibrate` | Reset learned measurements: `{"name":"qwen3.8:27b"}` |
| `GET` | `/control/jobs/{id}` | Management job status |
| `GET` | `/backends/images/workflows` | Saved ComfyUI workflows |

Load requests accept `extra_args` for temporary native launch overrides.
See the [API documentation](docs/api.md) for routing, authentication, streaming,
uploads, job completion and error behavior.

GPL-3.0-only. See [LICENSE](LICENSE).
