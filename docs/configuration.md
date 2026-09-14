# Configuration

[Usage and installation](../README.md) · [API](api.md) · [Plugins](plugins.md)

## Catalog layout

Configuration is selected by `INFERENCE_MANAGER_CONFIG_DIR`, or defaults to
`~/.inference-manager/`. An explicit selection never falls back. The repository's
template seeds installation; it does not replace the selected active configuration.

```text
~/.inference-manager/
├── .env
├── config.yaml
├── backends/                 # plugin code, manifests and locks
│   ├── vllm/
│   ├── llama_cpp/
│   └── comfyui/
├── models/                   # YAML files, recursively discovered
│   ├── models.yaml
│   └── any-folder/chat.yaml
└── monkey_patches/           # files or recursive directory selections
    ├── sm120/
    ├── nvfp4/
    └── qwen/
```

The repository's `.inference-manager/` template uses the same structure.
GitHub bundles can be added with `inference-manager plugin install URL [--ref REF]`.
They go to the home configuration when present, otherwise the package template;
see [bundle layout and conflict rules](plugins.md#github-bundles).

Installation preserves local settings and source edits. Machine-specific `.env`
values, model settings and runtime state can differ from the template.

`config.yaml` holds manager settings. Every `.yaml`/`.yml` file under `models/`
contributes `models` and/or `backend_defaults`. Folder and file names are arbitrary;
each model declares its `backend`. Backend defaults are keyed by backend ID.
Duplicate model names, backend-default declarations and YAML keys are rejected.
Edits stay in the file that owns the entry. Keep native YAML and workflows outside
`models/`; only this dedicated tree is scanned for catalog fragments.
The bundled `example` uses generic vLLM defaults. The Qwen3.8 NVFP4 fragment scopes
its SM120 settings to its own entries through YAML anchors; other vLLM models do
not inherit those settings. Local pruned entries require matching checkpoint paths.

```yaml
# config.yaml
autoload: false
api_model_switching: true
pull_on_load: true
default_model: null
scheduling_policy: fair
gpu_ids: [GPU-example]
memory:
  sharing_margin_gib: 2
  calibration_operations: 3
```

```yaml
# models/models.yaml
backend_defaults:
  vllm:
    offload_modes: [sleep-1]
```

```yaml
# models/any-folder/chat.yaml
models:
  chat:
    backend: vllm
    load_target: Qwen/Qwen3-0.6B
    args:
      max-model-len: 8192
    variants:
      short:
        args:
          max-model-len: 4096
```

Select `chat@short` for the variant. `default_variant` changes the unqualified
selector; `chat@plain` selects the base entry explicitly. Native arguments keep
their backend spelling. The manager reserves process ports, bind addresses,
credentials, and model-selection flags.

Settings resolve global → backend defaults → entry → variant. More specific
values win. Memory maps merge by state and GPU; lists replace inherited lists,
including empty lists. Patch selections append from backend defaults through entry
and variant; files deduplicate after path resolution. `launch_env`
sets environment overrides for an entry or variant.

## Monkey patches

`monkey_patches` lists paths relative to the selected configuration's
`monkey_patches/` directory. Select a file by its full relative filename, or a
directory to discover its logical patches recursively. Each leaf patch directory
contains one implementation or several compatible-version alternatives. No root declaration
or trailing slash is needed.

```yaml
monkey_patches:
  - sm120
  - nvfp4/nvfp4_xqa_decode
  - qwen
```

The shipped groups are `sm120`, `nvfp4`, and `qwen`. Put each custom patch in its
own directory beneath a group; put its `patch_*.py` variants together there.
The manager chooses a compatible implementation by specificity, then its declared
`PATCH_VERSION`. Neither a variant filename nor a patch version is required in
`models.yaml`. Use an explicit file path to select one implementation yourself.

Add custom files and folders
to the same root. Paths cannot escape it. There is no basename search or implicit
`patch_`/`.py` completion. Selecting a file both directly and through a directory
executes it once; `APPLY_LAST` patches run last globally. Helpers and assets
contribute to memory-profile fingerprints.

`inference-manager migrate-config` moves the old flat shipped patches and their
assets into patch directories, updates explicit catalog paths and backs up the
originals. Group selections remain groups. It preserves local patch edits and
rejects conflicting destinations. Migration retains explicit external patch
bundles when needed to preserve an existing custom installation.

## Installation versions and upgrades

`inference-manager install vllm` also upgrades an existing managed backend. It
selects the newest stable version allowed by any necessary backend compatibility range,
dependency/platform constraints and every configured model/variant's selected
patch alternatives. The bundled backends have no additional release-range caps.
A conflict reports the requirements and their origins; patches
are never silently disabled. A patch pinned to one version can hold an upgrade
at that version. Only widen patch ranges after checking compatibility.

An optional exact pin in the selected `.env` narrows the choice:

```dotenv
INFERENCE_MANAGER_VLLM_VERSION=0.28.0
# INFERENCE_MANAGER_LLAMA_CPP_VERSION=0.4.0
# INFERENCE_MANAGER_COMFYUI_VERSION=0.3.0
```

Remove the pin to restore newest-compatible selection on the next explicit
installation. The backend recipe's `[tool.inference-manager]` declaration defines
the supported range separately from the shipped lock; alternative accelerator
recipes can have different ranges and indexes. No version resolution occurs on
normal launch.

Native backends select stable versioned release tags and record exact commits.
Existing `REF`/`COMMIT` overrides must identify a compatible release tag/commit;
unversioned branches and arbitrary commits cannot establish managed release
compatibility. Custom repositories still use their configured source URL.

New environments and locks are staged, verified, then activated. Failed resolution,
custom-node conflicts or failed native verification leave the active installation
usable. `inference-manager rollback BACKEND` verifies and restores the retained
generation, including compatibility with currently configured patches. Runtime and
patch identity changes invalidate affected memory estimates automatically.
No installed runtime, model file or home-directory configuration is automatically
upgraded by a manager source update.

## GPU selection and scheduling

Use the IDs returned by the manager: NVIDIA `GPU-…` UUIDs or AMD `AMD-…`
unique IDs. Multiple IDs assign multiple GPUs of the same vendor to one native
process; native parallelism and CPU/GPU split arguments still belong in `args`.
Separate residents can use different vendors on the same host.

GPU precedence is global `.env` choice → global YAML → backend `.env` choice →
backend YAML defaults → entry → variant. Empty GPU lists clear inherited choices.

| Setting | Meaning |
| --- | --- |
| `memory.concurrency` | Positive limit per instance; `null` preserves native LLM batching. ComfyUI defaults to one workflow. |
| `memory.exclusivity` | `none`, `gpu`, or `manager`. |
| `scheduling_policy: fair` | Oldest conflicting request gets priority; independent GPUs can proceed. |
| `scheduling_policy: resident-first` | Prefer requests whose configuration is already resident. |
| `offload_modes` | Ordered, backend-defined release modes to try before stopping an idle resident. |

Residents remain loaded when their projected allocations fit. Otherwise the
manager offloads or stops idle instances. Active inference and unfinished native
jobs cannot be evicted. Concurrent requests share one active allocation per
instance. Unknown assignments or unsupported telemetry require conservative,
isolated execution; capacities from different GPUs are never pooled.

vLLM exposes `sleep-1` and `sleep-2`, with compatibility and host-memory checks.
Level 1 retains weights in host memory; level 2 requires supported weight reload.
A higher level does not guarantee more VRAM release. ComfyUI exposes
`unload-models` and `free-memory`, then restores graph models on demand.
llama.cpp uses stop/reload for eviction; its native CPU/GPU split remains intact.

### AMD and NVIDIA

The shared scheduler, calibration and resource reader use per-GPU measurements
for both vendors. NVIDIA uses `nvidia-smi`; Linux AMD uses amdgpu sysfs inventory
and DRM process accounting, without importing Torch or adding a GPU Python dependency.
The [kernel interface](https://docs.kernel.org/gpu/drm-usage-stats.html) provides
client IDs for deduplicating inherited descriptors and resident VRAM counters.
Shared buffers, inaccessible descriptors, unsupported counters and incomplete
compute-client accounting remain unknown; they do not authorize memory sharing.

Explicit `gpu_ids` replace inherited visibility filters. NVIDIA IDs become
`CUDA_VISIBLE_DEVICES`; AMD unique IDs become `ROCR_VISIBLE_DEVICES`, using the
[ROCr UUID format](https://rocm.docs.amd.com/en/develop/reference/system-optimization/gpu-isolation.html).
Native HIP ordinal filters remain usable through `launch_env`, but ambiguous
ordinal mappings do not establish a scheduling assignment. AMD devices without
usable unique IDs appear as `AMD-PCI-…` for observation and are excluded from
automatic assignment. Windows AMD telemetry is currently unavailable; execution
with an externally installed native runtime remains possible with conservative
scheduling.

For AMD on Linux, set the relevant value in the selected `.env` before installation:

| Backend | Setting | Supplied installation path |
| --- | --- | --- |
| vLLM | `INFERENCE_MANAGER_VLLM_RECIPE=rocm` | Separate recipe with vLLM `>=0.18,<0.19` and a `0.18.0+rocm700` baseline, matching Torch/Triton, Python 3.12, Linux x86_64 and glibc ≥2.35. |
| llama.cpp | `INFERENCE_MANAGER_LLAMA_CPP_ACCELERATOR=rocm` | Native HIP build using an installed toolkit; optionally set `INFERENCE_MANAGER_LLAMA_CPP_ROCM_DIR` and `INFERENCE_MANAGER_LLAMA_CPP_GPU_TARGETS`. |
| ComfyUI | `INFERENCE_MANAGER_COMFYUI_TORCH_BACKEND=rocm7.2` | Existing isolated installer selects ROCm PyTorch and verifies `torch.version.hip`. |

The vLLM recipe follows the [published ROCm release wheel](https://docs.vllm.ai/en/v0.28.0/getting_started/installation/gpu/);
its version differs from the CUDA recipe. llama.cpp uses its
[HIP build options](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md#hip),
and ComfyUI follows its [Linux AMD installation](https://github.com/Comfy-Org/ComfyUI#amd-gpus-linux).
A compatible driver and supported AMD GPU remain required. SM120, FlashInfer and
NVFP4 patch groups are optional and are not enabled by these ROCm choices; use
model files and native arguments compatible with the selected backend version.

Validation covers mixed-vendor discovery, live NVIDIA process allocation, AMD
sysfs inventory and synthetic AMD process-accounting fixtures. ROCm inference and
native HIP builds still need validation on supported AMD hardware.

## Memory profiles

Profiles are learned for each exact configuration, checkpoint, runtime, GPU,
and patch identity. Incidental process IDs and private ports are excluded.
Configuration changes invalidate the corresponding learned estimates. The GPU identity
now includes its vendor, so profiles created before this change recalibrate once.

| State | Measurement |
| --- | --- |
| `startup` | Peak while starting and loading. |
| `idle` | Retained allocation after work drains. |
| `active` | Peak during execution, including resident weights. |
| `offloaded:MODE` | Residual allocation after a confirmed release. |
| `resume:MODE` | Peak while restoring that mode. |

Sampling covers startup and the first three successful operations by default,
pauses between operations, and stops after calibration. Streaming completion and
actual native job completion count; failed work does not. First natural offload
and resume transitions receive separate measurements. Status refresh does not
start profiling.

Explicit `memory.estimates` override learned values by state and GPU. Values are
GiB; `null` means unknown and zero means zero. For example:

```yaml
memory:
  estimates:
    active: {GPU-example: 12}
    offloaded:sleep-1: {GPU-example: 1}
    resume:sleep-1: {GPU-example: 14}
```

`sharing_margin_gib` defaults to 2 GiB. The scheduler adds it once per projected
resident on each GPU shared by multiple residents. It is separate from measured
allocation and is not multiplied by concurrent requests.

ComfyUI needs an explicit `memory.service_budget_gib: {GPU-example: 16}` for
sharing across arbitrary graphs. A measurement from one graph cannot establish
a general service budget. Native headroom controls are soft limits.

`inference-manager memory chat` shows estimates and calibration.
`inference-manager memory --recalibrate chat` clears learned measurements; a resident
must be idle. Reload to measure startup again. Profiles also need resetting
after manual runtime edits that leave installed package metadata unchanged.

## Environment, storage, and runtimes

The selected `.env` loads before environment-sensitive libraries and overrides
inherited values by key presence, including empty values. Keep one global `.env`;
backend settings use namespaced variables. Entry `launch_env` overrides apply to
its child process. Changing `INFERENCE_MANAGER_CONFIG_DIR` requires selecting it in the
calling environment, not inside `.env`.

```dotenv
INFERENCE_MANAGER_PORT=8000
INFERENCE_MANAGER_VLLM_PORT=8001
INFERENCE_MANAGER_LLAMA_CPP_PORT=8002
INFERENCE_MANAGER_COMFYUI_PORT=8003
INFERENCE_MANAGER_GPU_IDS=GPU-example
# INFERENCE_MANAGER_VLLM_GPU_IDS=GPU-first,GPU-second
# INFERENCE_MANAGER_VLLM_RUNTIME_DIR=/path/to/environment
# INFERENCE_MANAGER_LLAMA_CPP_SOURCE_DIR=/path/to/llama.cpp
# INFERENCE_MANAGER_COMFYUI_SOURCE_DIR=/path/to/ComfyUI
# INFERENCE_MANAGER_COMFYUI_PYTHON=/path/to/environment/bin/python
```

Installation preserves GPU and public-port choices and rejects conflicts.
Each resident gets a separate private loopback port.

Managed source/runtime roots default to `~/.inference-manager/sources/<backend>` and
`~/.inference-manager/runtimes/<backend>`. `INFERENCE_MANAGER_DATA_DIR` changes their common
root. `paths.source` and `paths.runtime` can override them in YAML. Paths resolve
against their declaring YAML file; `.env` paths resolve against the selected
configuration directory. Backend-owned path arguments also accept bare relative
filenames. Use `./` for local model paths that could resemble Hub repository IDs.

Hugging Face uses `HF_HUB_CACHE`, then `HF_HOME/hub`, then its native cache default.
`INFERENCE_MANAGER_HF_CACHE_DIR` remains an explicit compatibility override.
Fresh installations do not need an `hf-cache/` directory in the checkout; the
selected cache is created when a model is downloaded. An empty legacy directory
is removed automatically once configuration uses another cache.
llama.cpp's `LLAMA_CACHE` and ComfyUI's native model-path configuration are
preserved. ComfyUI's `extra-model-paths-config` can reference YAML under `native/`.

Each backend gets a separate locked uv environment, including llama.cpp's build
tools. Plugins choose CUDA dependencies and paths. llama.cpp CUDA builds require
an existing compatible `nvcc`; `INFERENCE_MANAGER_LLAMA_CPP_ACCELERATOR=cpu` selects a
CPU build. The optional `INFERENCE_MANAGER_VLLM_RECIPE=sm120` selects the specialized
recipe; the default does not impose SM120.

Installation verifies a new generation before activation. Existing external
installations are preserved. `inference-manager rollback BACKEND` verifies and selects
the previous generation. ComfyUI retains persistent model/data locations and
custom nodes; unresolved dependency conflicts prevent activation. Custom-node
`install.py` scripts still use their native installation procedure.

## Editing and migration

`inference-manager edit` opens manager settings; `inference-manager edit chat` opens its
source fragment and validates the full catalog. `inference-manager migrate-config`
moves legacy catalogs into `models/` and backend-nested patches into
`monkey_patches/`, converting local selections to relative paths. It backs up
changed configuration and environment files, validates the conversion, and activates it
atomically. Existing selectors, loading preferences, patches, request profiles,
and effective paths are preserved. Custom patch files, helpers, and assets are preserved; external paths stay external. Repeating migration validates the converted catalog without rewriting it.
If mixed legacy fields would change inherited patch order, migration stops before
writing files and requests an ordering review. It never silently reorders patches.

Fresh installations enable request-selected loading and disable startup autoload.
See [plugin documentation](plugins.md#patches) for custom patches.

## Rename compatibility

Install the renamed distribution with `uv tool install .` and use
`inference-manager`. Python integrations import `inference_manager`; the old
command and module are no longer shipped.

Installation migrates the previous `~/.llm-control/` home into
`~/.inference-manager/` with a backup and validation before activation. Existing
configuration, custom patches and relative paths are preserved during relocation.
Explicit external model caches and backend installations remain external.

Existing `LLM_CONTROL_*` variables are accepted as aliases for
`INFERENCE_MANAGER_*`. New names win when both occur in the same source,
including empty values. The selected `.env` still overrides inherited values,
regardless of which prefix it uses. New settings are written with the new prefix.

Existing user services need reinstalling for the new executable and module name.
Stop and disable `llm-control.service` before installing the new service to avoid
two managers using the same ports. Existing backend runtimes do not need reinstalling.
