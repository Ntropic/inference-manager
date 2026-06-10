# vLLM NVIDIA Compose Setup

This project runs the locally built vLLM image from the sibling source repository.

- `vllm` uses `localhost/vllm-openai:local` by default
- Podman GPU access uses NVIDIA CDI: `nvidia.com/gpu=all`
- `proxy` listens on `127.0.0.1:8000`
- `vllm` listens behind it on `127.0.0.1:8001`

Continue or other OpenAI-compatible clients should talk to:

- `http://127.0.0.1:8000/v1`

## Services

### `vllm`

- uses `localhost/vllm-openai:local` unless `VLLM_IMAGE` is overridden
- uses `nvidia.com/gpu=all`
- uses `control/start_vllm.py` to apply model runtime options and expose clean aliases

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
- `vllm-profiler`
- `vllm-proxy`

## Start Clean

```bash
cd /home/vllm/vllm
podman-compose down --remove-orphans || true
podman system reset -f
df -h /
podman system df
```

## NVIDIA CDI Setup

The host must have NVIDIA container CDI configured before Podman can attach the GPU:

```bash
sudo pacman -S nvidia-container-toolkit
sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
podman run --rm --device nvidia.com/gpu=all docker.io/nvidia/cuda:12.8.1-base-ubuntu24.04 nvidia-smi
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
  --alias qwen2.5-coder:7b \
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

Only the aliases are exposed through `/v1/models`; the internal NVFP4 load targets stay hidden from clients.

MTP is a temporary launch option rather than a separate model entry:

```bash
./vllm-control load qwen3.6:35b --speculative-tokens 2
./vllm-control load qwen3.6:35b --moe-backend flashinfer_b12x \
  --speculative-tokens 2 --mtp-moe-backend flashinfer_cutlass
./vllm-control load qwen3.6:35b --speculative-tokens 0
```

### Add a GGUF quant variant

```bash
./vllm-control add qwen3-q4km 'unsloth/Qwen3-0.6B-GGUF:Q4_K_M' \
  --source-model unsloth/Qwen3-0.6B-GGUF \
  --quant-variant Q4_K_M \
  --tokenizer Qwen/Qwen3-0.6B \
  --alias qwen3:q4km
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

Only clean aliases are exposed to clients:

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

`vllm-profiler` starts the Compose services, profiles the Cartesian product of
the requested attention, MoE, and MTP values, and restores the previously active
model using its stored configuration.

```bash
./vllm-profiler qwen3.6:35b \
  --attention-backends FLASHINFER TRITON_ATTN \
  --moe-backends \
    flashinfer_trtllm \
    flashinfer_cutedsl \
    flashinfer_cutlass \
    cutlass \
    marlin \
  --mtp-tokens 0 1 2 \
  --pp-tokens 512 \
  --tg-tokens 128 \
  --runs 3
```

For a two-stage Qwen3.6 27B sweep, first test target backends without MTP:

```bash
./vllm-profiler qwen3.6:27b \
  --attention-backends FLASHINFER TRITON_ATTN \
  --moe-backends \
    flashinfer_trtllm \
    flashinfer_cutedsl \
    flashinfer_cutlass \
    cutlass \
    marlin \
    flashinfer_b12x \
  --mtp-tokens 0 \
  --runs 3
```

Then keep the target MoE backend on `flashinfer_b12x` and vary only the MTP
drafter backend:

```bash
./vllm-profiler qwen3.6:27b \
  --attention-backends FLASHINFER TRITON_ATTN \
  --moe-backends flashinfer_b12x \
  --mtp-moe-backends flashinfer_cutlass triton flashinfer_trtllm \
  --mtp-tokens 1 2 \
  --runs 3
```

KV cache dtype and layout can be added as profiler matrix dimensions:

```bash
./vllm-profiler qwen3.6:27b \
  --attention-backends FLASHINFER TRITON_ATTN \
  --moe-backends flashinfer_b12x \
  --mtp-moe-backends flashinfer_cutlass triton flashinfer_trtllm \
  --mtp-tokens 0 1 2 3 \
  --kv-cache-dtypes fp8_e4m3 turboquant_k8v4 turboquant_4bit_nc turboquant_k3v4_nc turboquant_3bit_nc \
  --kv-cache-layouts HND \
  --pp-tokens 512 \
  --tg-tokens 128 \
  --runs 3 \
  --no-log-output
```

The profiler runs requests sequentially. PP throughput is computed from vLLM's
prefill KV-token and prefill-time metrics. TG throughput uses decode time and
excludes the first generated token produced during prefill. Unsupported backend
combinations are recorded and do not stop the remaining cases.

For targeted diagnostics without a Cartesian product, repeat
`--case ATTENTION MOE MTP`. Explicit cases cannot be combined with the three
matrix-list options. `--mtp-moe-backends` adds another matrix dimension applied
only to the MTP drafter, leaving the target model's `--moe-backends` unchanged.
`--kv-cache-dtypes` and `--kv-cache-layouts` add KV cache dimensions to matrix
sweeps. Iteration order is attention, target MoE, KV dtype, KV layout, MTP MoE,
then MTP token count, with token count varying fastest. MTP-0 baselines run once
per attention/target-MoE/KV pair because no drafter backend is active.

Results are retained under `profiles/<timestamp>-<model-alias>/`. The main
artifacts also include the filesystem-safe model alias, for example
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

Add `--no-log-output` for compact sweeps. In that mode, the profiler stores only
the results TSV and summary table, and the terminal prints only per-case
profiling status, per-case `status: ...` lines, and the final table. Failed
cases still appear in the tables with a redacted failure marker.

## Notes

- backend uses the locally built `localhost/vllm-openai:local` image
- NVFP4 weights are supported on the configured models
- FP8 E4M3 KV cache is the supported runtime path for RTX 5090 / SM120
- NVFP4 KV cache is not enabled on SM120 unless upstream optimized attention kernels become available
- the default coder alias points to a quantized NVFP4-derived coder checkpoint, not the old BF16 Qwen checkpoint
- client model names are aliases only; internal load targets are intentionally hidden from `/v1/models`
- base-model switching restarts the `vllm` process inside the container
- `control/` is the implementation directory mounted into the containers
- `vllm-control` is the user-facing CLI for the control API
- `vllm-profiler` owns Compose startup only for profiling runs
- `vllm-proxy` is an optional shell wrapper for starting only the proxy service
- `/control/*` has no authentication in this setup
