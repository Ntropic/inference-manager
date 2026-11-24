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

Optional vLLM monkey patches provide upstream backports and local workarounds
for NVFP4, quantized drafts, cache handling and FlashInfer synchronization.
Source references, modification notes and applicable upstream licenses live
alongside the [individual patches](.inference-manager/monkey_patches/), in their
headers, `ATTRIBUTION.md` and `LICENSE*` files. These upstream terms remain in
force alongside inference-manager's [GPL-3.0-only license](LICENSE).

## Diagnostic request history

Set `INFERENCE_MANAGER_REQUEST_HISTORY_DIR` to an absolute private directory in
your home configuration's `.env`, then restart the manager. This opt-in recorder
stores the exact forwarded JSON and response bytes for chat completions,
completions and Responses API calls (including tool content and usage). It does
not record authentication headers or execute tools. Each record includes an
ordered ID, timestamps, backend instance ID and model arguments.

Retention is at most 2,000 requests. A 2 GiB disk budget reserves two thirds for
SQLite page overhead and transaction journals; payloads rotate sooner. Oldest
completed requests are removed first, never active requests. Backend connection
errors, HTTP 5xx, stream error events or missing completion markers freeze
recording and rotation. An unfinished request at startup also freezes history.
This is conservative: a freeze indicates evidence to inspect, not proof of a GPU
crash. Oversized/too many active requests freeze capture as incomplete. Disk
errors stop recording with a warning, without stopping inference.

List records, then export one into a **new** directory:

```bash
python tools/export_request_history.py ~/.inference-manager/request-history/history.sqlite3
python tools/export_request_history.py ~/.inference-manager/request-history/history.sqlite3 --id 123 --out /tmp/request-123
```

The exported `request.json` is accepted by `tools/replay_last_call.py` for chat
completion replay. `response.bin` contains the exact response stream. Keep the
database private: conversations and tool results may contain secrets. Files are
0600 in a 0700 directory. Response writes are buffered in 64 KiB batches; abrupt
manager/host death may lose that final buffer. Backend failures flush it normally.
After reviewing a frozen capture, stop the manager and move the entire history
directory to a safe location before restarting to create fresh history. Archived
copies are outside the recorder's budget. WebSockets/native APIs are not captured.

## Installation

Requires Python 3 to run the checkout launcher and [uv 0.12.3 or newer](https://docs.astral.sh/uv/getting-started/installation/).
Clone the repository into the `inference-manager` directory, then install the
command:

```bash
git clone <repository-url> inference-manager
cd inference-manager
./inference-manager install
inference-manager serve
```

The checkout launcher installs or refreshes the manager as an isolated uv tool
with Python 3.12, then forwards the install arguments to that installed command.
uv obtains Python 3.12 if needed. The existing backend environments stay separate.
Ensure uv's tool executable directory is on your PATH to use `inference-manager`
directly. `./inference-manager install --service` bootstraps the manager and
repairs/starts its service without reinstalling backends.

Add a repository containing backends, monkey patches or model catalogs with
`inference-manager add-plugin https://github.com/OWNER/REPOSITORY`.
Use `inference-manager add-plugin --update URL` to update one, or `inference-manager add-plugin --update` to update all installed repositories.
Bundles go to the home configuration when present; see [plugin installation](docs/plugins.md#github-bundles).

The installer has two screens, in this order:

1. Update bundled **backends, models and monkey patches** (all checked by default,
   including upgrades). Custom additions remain; optional backups default to off.
2. After reloading the updated backend definitions, select backend installations
   and integrations (all unchecked). Leave this screen empty to update files only.

Updating files does not reinstall an engine or restart the service. Bundled model
names and backend defaults replace matching declarations; additional model names
and variants remain. `.env`, root `config.yaml`, weights and runtimes are preserved.
Use `--no-copy-backends`, `--no-copy-models` or `--no-copy-patches` to opt out of
individual updates. `--yes` accepts the enabled updates without the first screen.
See [update and backup rules](docs/configuration.md#bundled-updates).

When installing a backend, the installer selects a default GPU and public ports. For a specific
backend, use `inference-manager install vllm`, `inference-manager install llama.cpp` or
`inference-manager install comfyui`. Foreground operation needs no systemd; Linux user
service integration is optional.

To request a specific backend version, use `inference-manager install vllm --version 0.34.0`.
The requested version must satisfy the selected recipe and all configured patches;
the option applies to this install only and does not change saved version pins.
After resolution, the installer offers compatible versions and asks you to choose,
with the newest match selected by default. Cancel to leave the runtime unchanged;
use `--yes` for unattended acceptance. Saved version pins restrict the choices.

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

### Reinstalling the manager

`inference-manager install --service` installs or repairs and starts the Linux
user service using the current manager interpreter and package location. It does
not reinstall backends. Run it after moving a checkout or replacing the manager
installation. Interactive installation also allows selecting only the service.

For a manager installed with `uv tool`, uninstall and reinstall with:

```bash
inference-manager uninstall
uv tool uninstall inference-manager
cd /path/to/inference-manager
./inference-manager install --service
inference-manager info --watch
```

`uninstall` stops and removes the user service, the checkout command link when
owned by this checkout, and the installer-marked Bash configuration block. It
preserves configuration, model weights and backend runtimes. `uv tool uninstall`
removes the Python package separately; omit that step for a checkout that was
never installed as a tool. For pip installations, use that environment's
`python -m pip uninstall inference-manager` instead.

Startup uses `default_model` and `autoload` from the selected `config.yaml`.
Reinstallation preserves those settings. With `autoload: true`, the service
loads the configured default model; otherwise use `inference-manager load MODEL`.
Use `inference-manager serve` instead of service installation for foreground use.

## Usage

`inference-manager -h` groups commands into information/monitoring, models,
manager/setup, and benchmarks/profiling. Plain `info` shows the compact model,
loaded/API state, engine status, GPU name and backend-specific cache summary.
`--watch` refreshes it; `--json` returns the raw current-model response instead.
Status requests time out after five seconds, and the basic summary prints before
fetching optional native metrics. Detailed reports require `info --current`,
`info --memory [NAME ...]`, or `info --overhead`; they are not dumped by default.
Use `logs -f` for service logs or `logs --kernel --output PATH` for a kernel
failure report. `reload` restarts the user service after confirmation and
interrupts active requests; `unload` stops only a model resident.
Select an older compatible backend with `install BACKEND --version VERSION`;
there is no separate `rollback` or `cleanup` command.
For Bash completions, use `source <(inference-manager add-completions bash)`;
the interactive installer can add this to `.bashrc`.

Start `inference-manager serve`, then use another terminal. The bundled Qwen3.8 models use vLLM:

```bash
inference-manager ls
inference-manager load qwen3.8:27b
inference-manager info --watch
inference-manager info --memory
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
