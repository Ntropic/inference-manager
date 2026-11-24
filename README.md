# Inference Manager

Manage local inference servers through one API and CLI.

- **vLLM:** language and vision models; CUDA and ROCm on Linux.
- **llama.cpp:** language models; CPU, CUDA, ROCm and Metal.
- **ComfyUI:** image workflows through its browser, API and WebSockets.
- Queue requests, manage GPU memory, and run backends in isolated environments.

> [!TIP]
> **RTX 5090 · Inkling-2-Mini pruned:** **426 output tok/s across four concurrent requests** and a **457,889-token GPU KV pool** with DSpark, CPU vision and CPU KV offload. See [benchmarks](#benchmarks).

## Installation

Requires Python 3 and [uv 0.12.3+](https://docs.astral.sh/uv/getting-started/installation/). Install the manager and select backends interactively:

```bash
git clone <repository-url> inference-manager
cd inference-manager
./inference-manager install
```

- Run `inference-manager serve` in a terminal, or `inference-manager install --service` for a Linux user service.
- Install a backend with `inference-manager install <backend>` (`vllm`, `llama.cpp`, or `comfyui`); add plugins with `inference-manager add-plugin URL`.
- Configuration lives in `~/.inference-manager/`. See [configuration](docs/configuration.md) and [plugins](docs/plugins.md).

## Usage

```bash
inference-manager ls
inference-manager load inkling2:mini-nvfp4-pruned@dspark-offload-cpu-vision
inference-manager info --watch
inference-manager monitor
inference-manager logs -f
inference-manager unload
```

- `inference-manager --help` lists commands. Use `info --memory` for memory profiles and `systemctl --user status inference-manager` for service status.
- Select variants with `MODEL@VARIANT` and request profiles with `MODEL@VARIANT:PROFILE`. Set `default_model` and `autoload` in `config.yaml` for startup.
- `inference-manager reload` restarts the service and interrupts active requests.

## API

The default endpoint is `http://127.0.0.1:8000`.

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling2:mini-nvfp4-pruned@dspark-offload-cpu-vision","messages":[{"role":"user","content":"Hello"}]}'
```

- Set `INFERENCE_MANAGER_PUBLIC_API_KEY` in `.env` to require bearer authentication. `GET /v1/models` lists language models.
- ComfyUI uses `/backends/<service>/`; management routes include `/control/status` and `/control/models`. See the [API reference](docs/api.md).

## Benchmarks

**Inkling-2-Mini**

NVFP4 with 7-token DSpark on one RTX 5090 (32 GB).

| Metric | Original | [Pruned](https://huggingface.co/Ntropic/Inkling-2-Mini-latin-all/tree/main) |
| --- | ---: | ---: |
| Prefill | 10,984 tok/s | 11,410 tok/s |
| Output throughput, 1 request at a time | 234 tok/s | 261 tok/s |
| Output throughput, 4 concurrent requests total | 431 tok/s | 426 tok/s |
| GPU KV capacity | 388,916 tokens | 457,889 tokens |


**Qwen3.8-27B Quasar**

NVFP4 with MTP3 on one RTX 5090 (32 GB).

| Metric | Original | [Pruned](https://huggingface.co/Ntropic/Qwen3.8-27B-QUASAR-NVFP4-MTP-latin-all/tree/main) |
| --- | ---: | ---: |
| Output throughput, 1 request | 78 tok/s | 95 tok/s |
| Output throughput, 4 requests total | 180 tok/s | 155 tok/s |
| Output throughput, 16 requests total | 308 tok/s | 351 tok/s |
| GPU KV capacity | 475,742 tokens | 565,551 tokens |



## Documentation

[Configuration](docs/configuration.md) · [API](docs/api.md) · [Plugins](docs/plugins.md) · [Architecture](ARCHITECTURE.md) · [Benchmarks](BENCHMARKS.md)

Patch attribution and licenses are in the [patch directories](.inference-manager/monkey_patches/). Inference Manager is [GPL-3.0-only](LICENSE).
