# vLLM NVIDIA Compose Setup

This project runs the locally built vLLM image from the sibling source repository.

- `vllm` uses `localhost/vllm-openai:local` by default
- Podman GPU access maps the host NVIDIA compute device nodes directly
- `proxy` listens on `127.0.0.1:8000`
- `vllm` listens behind it on `127.0.0.1:8001`

Continue or other OpenAI-compatible clients should talk to:

- `http://127.0.0.1:8000/v1`

## Services

### `vllm`

- uses `localhost/vllm-openai:local` unless `VLLM_IMAGE` is overridden
- maps `/dev/nvidia0`, `/dev/nvidiactl`, `/dev/nvidia-uvm`, and `/dev/nvidia-uvm-tools`
- uses `control/start_vllm.py` to apply model runtime options and expose model names

### `proxy`

- handles `/control/*`
- forwards `/v1/*` to `vllm:8001`
- writes `models.yaml`
- writes `.env.vllm-runtime`
- triggers model switches by updating `.env.vllm-runtime`

### Backend Reloads

- the `vllm` container stays up
- `control/start_vllm.py` supervises `vllm serve`
- when `.env.vllm-runtime` changes, the backend process is restarted inside the container

## Important Files

- `compose.yml`
- `.env`
- `.env.example`
- `.env.vllm-runtime`
- `models.yaml`
- `control/`
- `vllm-control`
- `vllm-proxy`

## Start Clean

```bash
cd /home/vllm/vllm
podman-compose down --remove-orphans || true
podman system reset -f
df -h /
podman system df
```

## NVIDIA Device Setup

The host must expose NVIDIA compute device nodes:

```bash
ls -l /dev/nvidia0 /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools
```

## Pull and Start

`install-vllm` is a bootstrap helper. It ensures the sibling vLLM source
checkout exists, builds missing local images, builds the small control proxy
image, and then runs `podman-compose up -d --build`. If `../vllm-src-main`
already exists, the installer prints its branch and commit but does not pull,
fetch, checkout, reset, or otherwise modify it. It only pulls when `VLLM_IMAGE`
explicitly names a non-local registry image:

```bash
cd /home/vllm/vllm
./install-vllm
```

Force a full rebuild without deleting images:

```bash
cd /home/vllm/vllm
./install-vllm --rebuild
```

Drop stale local images for this repo before rebuild, keeping only current target
tags:

```bash
cd /home/vllm/vllm
./install-vllm --rebuild --prune
```

You can also enable pruning by default in `.env`:

```bash
VLLM_PRUNE_OLD_IMAGES=1
```

For a full rootless Podman reset before pulling fresh images:

```bash
cd /home/vllm/vllm
./install-vllm --clean
```

Or use the proxy-only helper:

```bash
./vllm-proxy up
```

For normal starts after the images exist, use Compose directly:

```bash
podman-compose up -d
```

## Control API

- `GET /control/models`
- `POST /control/models`
- `POST /control/models/load`
- `GET /control/models/current`
- `DELETE /control/models/{name}`

## Control Helper

The top-level `vllm-control` helper talks to the control API:

```bash
./vllm-control ls
./vllm-control current
```

It does not start containers. Start the services with Compose before using it.

### Add the quantized coder model

```bash
./vllm-control add qwen2.5-coder:7b Firworks/Hemlock-Coder-7B-nvfp4 \
  --quantization compressed-tensors \
  --kv-cache-dtype fp8_e4m3 \
  --attention-backend FLASHINFER \
  --kv-cache-layout HND \
  --max-model-len 32768
```

### Built-in Qwen3.6 NVFP4 models

The registry includes one canonical entry per Qwen3.6 model:

- `qwen3.6:35b` -> `nvidia/Qwen3.6-35B-A3B-NVFP4`
- `qwen3.6:27b` -> `inferRouter/Qwen3.6-27B-NVFP4`

Load them with:

```bash
./vllm-control load qwen3.6:35b
./vllm-control load qwen3.6:27b
```

Only clean model names are exposed through `/v1/models`; internal load targets stay hidden.

MTP is a temporary launch option rather than a separate model entry:

```bash
./vllm-control load qwen3.6:35b --speculative-tokens 2
./vllm-control load qwen3.6:35b --moe-backend flashinfer_b12x \
  --speculative-tokens 2 --mtp-moe-backend flashinfer_cutlass
./vllm-control load qwen3.6:35b --speculative-tokens 0
```

### DiffusionGemma config

- keep model-specific launch knobs in `models.yaml` under `vllm_args`
- runtime overrides still use the same `./vllm-control load` flow

```bash
./vllm-control load diffusiongemma:26b
```

`models.yaml` entry:

```yaml
diffusiongemma:26b:
  load_target: google/diffusiongemma-26B-A4B-it
  max_num_seqs: 4
  max_model_len: 262144
  gpu_memory_utilization: 0.85
  vllm_args:
    hf-overrides:
      diffusion_sampler: entropy_bound
      diffusion_entropy_bound: 0.1
    diffusion-config:
      canvas_length: 256
```

### Add a GGUF quant variant

```bash
./vllm-control add qwen3-q4km 'unsloth/Qwen3-0.6B-GGUF:Q4_K_M' \
  --source-model unsloth/Qwen3-0.6B-GGUF \
  --quant-variant Q4_K_M \
  --tokenizer Qwen/Qwen3-0.6B
```

### Load a model

```bash
./vllm-control load qwen2.5-coder:7b
```

Temporary launch overrides do not modify `models.yaml`:

```bash
./vllm-control load qwen3.6:35b \
  --attention-backend TRITON_ATTN \
  --moe-backend marlin \
  --speculative-tokens 2
```

### Pull a model without loading it

```bash
./vllm-control pull qwen3.6:27b
./vllm-control pull qwen3.6:35b
```

Multiple models can be pulled sequentially:

```bash
./vllm-control pull qwen3.6:27b qwen3.6:35b
```

`load` streams progress by default. In an interactive terminal it keeps one live status line with the backend stage, elapsed time, local cache size, and incomplete download blobs. It hides raw connection exceptions while the backend process is starting. For a detachable load, run it in `screen`:

```bash
screen -S vllm-load
cd /home/vllm/vllm
./vllm-control load qwen3.6:35b
```

Detach with `Ctrl-a d` and reattach with:

```bash
screen -r vllm-load
```

Use the old blocking API behavior only if needed:

```bash
./vllm-control load qwen3.6:35b --no-stream
```

Print the final job payload as JSON when you need debugging detail:

```bash
./vllm-control load qwen3.6:35b --json
```

### Remove an inactive model

```bash
./vllm-control rm qwen2.5-coder:7b
```

## Model Names Accepted by Clients

Configured model names are exposed to clients:

```json
{ "model": "qwen2.5-coder:7b" }
```

Internal Hugging Face IDs and quantization names are not served as model names.

## Registry Rules

- `models.yaml` contains configured model profiles
- models added through the control API are downloaded before registration
- entries with recorded cache paths are removed on startup if their cache content is missing
- recorded cache paths point at the Hugging Face repo cache directory under
  `hf-cache/hub/`, so `./vllm-control rm` can remove both snapshot links and
  downloaded blob files

## Environment

Human-managed settings in `.env`:

```bash
CONTROL_HOST=127.0.0.1
CONTROL_PORT=8000
VLLM_BACKEND_PORT=8001
NVIDIA_VISIBLE_DEVICES=all
NVIDIA_DRIVER_CAPABILITIES=compute,utility
HF_CACHE_DIR=./hf-cache
HUGGING_FACE_HUB_TOKEN=your_token_here
VLLM_IMAGE=localhost/vllm-openai:local
# RTX 5090 is compute capability 12.0. Set explicitly to avoid broad CUDA arch builds.
VLLM_TORCH_CUDA_ARCH_LIST=12.0
BASE_BUILD_MAX_JOBS=8
BASE_BUILD_NVCC_THREADS=4
PODMAN_BUILD_JOBS=24
VLLM_WHEELHOUSE_DIR=.wheelhouse/cuda
VLLM_CMAKE_CUDA_FLAGS=-Wno-deprecated-declarations
RUN_WHEEL_CHECK=false
VLLM_SRC_DIR=../vllm-src-main
VLLM_SRC_REMOTE=git@github.com:Ntropic/vllm.git
VLLM_SRC_BRANCH=qwen3-5-mtp-share-backbone
VLLM_ATTENTION_BACKEND=FLASHINFER
VLLM_KV_CACHE_LAYOUT=HND
```

Generated runtime state in `.env.vllm-runtime`:

```bash
VLLM_LOAD_TARGET=Firworks/Hemlock-Coder-7B-nvfp4
VLLM_DTYPE=auto
VLLM_MAX_MODEL_LEN=32768
VLLM_MAX_NUM_SEQS=
VLLM_MAX_NUM_BATCHED_TOKENS=
VLLM_GPU_MEMORY_UTILIZATION=
VLLM_SERVED_MODEL_NAMES=["qwen2.5-coder:7b"]
VLLM_TOKENIZER=
VLLM_QUANTIZATION=compressed-tensors
VLLM_KV_CACHE_DTYPE=fp8_e4m3
VLLM_ATTENTION_BACKEND=FLASHINFER
VLLM_KV_CACHE_LAYOUT=HND
VLLM_MOE_BACKEND=
VLLM_ENABLE_PREFIX_CACHING=
VLLM_ENABLE_CHUNKED_PREFILL=
VLLM_ASYNC_SCHEDULING=
VLLM_ENABLE_EXPERT_PARALLEL=
VLLM_ENFORCE_EAGER=
VLLM_REASONING_PARSER=
VLLM_TOOL_CALL_PARSER=
VLLM_SPECULATIVE_CONFIG=
VLLM_TRUST_REMOTE_CODE=
```

## Checks

```bash
curl http://127.0.0.1:8000/control/models
curl http://127.0.0.1:8000/v1/models
podman logs -f vllm
podman logs -f vllm-proxy
```

## Backend Profiler

`vllm-control profile` starts the Compose services, profiles the Cartesian product of
all loader arguments passed after the model name, and restores the previously
active model using its stored configuration. Profiler-specific flags include
`--pp-tokens`, `--tg-tokens`, `--runs`, `--temperature`, `--load-timeout`,
`--startup-timeout`, `--output`, `--resume`, `--retry-failed`, and `--no-save`.
Every other `--flag value...` is treated as a matrix dimension and forwarded to
`vllm-control load` as `--flag value` for each generated case.


The existing Qwen3.6 27B profile matrix only varies attention backend and MTP
token count. KV cache dtype stays at the model default and no MoE backend is
set:

```bash
./vllm-control profile qwen3.6:27b \
  --attention-backend FLASHINFER TRITON_ATTN \
  --speculative-tokens 0 1 2 3 4 \
  --runs 20
```

KV cache dtype and layout can be added as profiler matrix dimensions:

```bash
./vllm-control profile qwen3.6:27b \
  --attention-backend FLASHINFER TRITON_ATTN \
  --moe-backend flashinfer_b12x \
  --mtp-moe-backend flashinfer_cutlass triton \
  --speculative-tokens 0 1 2 3 \
  --runs 20 
```

The profiler runs requests sequentially. PP throughput is computed from vLLM's
prefill KV-token and prefill-time metrics. TG throughput uses decode time and
excludes the first generated token produced during prefill. Unsupported backend
combinations are recorded and do not stop the remaining cases.

For targeted diagnostics without a full Cartesian product, repeat
`--case ATTENTION MOE MTP`. It is a shortcut for `--attention-backend`,
`--moe-backend`, and `--speculative-tokens`, and can be combined with other
loader matrix dimensions that do not redefine those three flags. Matrix
iteration follows argument order, with the last listed argument varying fastest.
If a load fails for an MTP prefix, later cases with the same loader arguments
except a positive `--speculative-tokens` value are skipped.

Results are retained under `profiles/<timestamp>-<model-name>/`. The main
artifacts also include the filesystem-safe model name, for example
`qwen3.6_35b-results.tsv`, `qwen3.6_35b-table.txt`, and
`qwen3.6_35b-exceptions.tsv`. By default, each run also includes settings, load
logs, Prometheus snapshots, request responses, and the final restore log. The
terminal prints the same clean summary stored in the table file. The summary
table labels throughput columns with the configured token counts, for example
`pp512 tok/s` and `tg128 tok/s`. It shows overall MTP acceptance as `accept` and
per-position acceptance as `acc1`, `acc2`, and `acc3`; the full TSV keeps the raw
`pos0_rate`, `pos1_rate`, and `pos2_rate` fields. Failed loads also write one
`exception.txt` in the case directory, while the exceptions TSV separately groups
identical failures across the matrix so tracebacks do not obscure the results.
Measured request phases stop after their first failed request instead of
repeating it for every configured run. The profiler never writes benchmark
winners or temporary overrides to `models.yaml`.

Add `--no-save` for throwaway sweeps. In that mode, the profiler writes no
profile artifacts, but still prints per-case status, concise load failure
diagnostics, and the final table.

## Notes

- backend uses the locally built `localhost/vllm-openai:local` image
- NVFP4 weights are supported on the configured models
- FP8 E4M3 KV cache is the supported runtime path for RTX 5090 / SM120
- NVFP4 KV cache is not enabled on SM120 unless upstream optimized attention kernels become available
- the default coder model name points to a quantized NVFP4-derived coder checkpoint, not the old BF16 Qwen checkpoint
- client model names are explicit config keys; internal load targets are intentionally hidden from `/v1/models`
- base-model switching restarts the `vllm` process inside the container
- `control/` is the implementation directory mounted into the containers
- `vllm-control` is the user-facing CLI for the control API
- `vllm-control profile` owns Compose startup only for profiling runs
- `vllm-proxy` is an optional shell wrapper for starting only the proxy service
- `/control/*` has no authentication in this setup
