# Configuration

For an isolated vLLM variant, `inherit_monkey_patches: false` makes its
`monkey_patches` list replace inherited selections. The default remains additive;
an explicit empty list still disables all patches. vLLM 0.32 supplies SM120 NVFP4 KV cache support and FlashInfer fa2/XQA
routing upstream; the superseded `sm120/vllm_pr_59791` bundle is removed.
The upstream slot-mapping writer replaces that backport's native writer.
CuTe DSL is 4.8.0; retained patches target this exact stack.
`_deferred/` contains non-selectable incomplete upstream
ports and local experiments; it has no `patch_*.py` entrypoints.

[Usage and installation](../README.md) · [API](api.md) · [Plugins](plugins.md)

## Catalog layout

Configuration is selected by `INFERENCE_MANAGER_CONFIG_DIR`, or defaults to
`~/.inference-manager/`. An explicit selection never falls back. The repository's
template supplies installation defaults and the optional bundled updates described below.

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
GitHub bundles can be added with `inference-manager add-plugin URL [--ref REF]`.
They go to the home configuration when present, otherwise the package template;
see [bundle layout and conflict rules](plugins.md#github-bundles).

Installation preserves machine-specific `.env`, root `config.yaml` and runtime
state. Updating bundled components replaces matching shipped declarations/code;
uncheck a component to keep its local edits unchanged.

## Bundled updates

`./inference-manager install` refreshes the installed manager first, then offers:

1. **Bundled files:** backends, models and monkey patches, each checked by default
   on fresh installs and upgrades. This step finishes before discovering backend
   installation choices.
2. **Backend installations and integrations:** reloaded from the updated files,
   all unchecked. An empty selection is valid. Selected engines still resolve
   compatible versions and ask for confirmation, with the newest match as default.

Backends and patches replace matching shipped files, preserving additional files
and entirely custom plugins. Models and backend defaults merge by name across
catalog files: shipped names are replaced, additional names and variants remain.
Local tweaks to shipped entries are replaced too; uncheck Models to retain them.
Mixed custom/bundled YAML files may be reformatted when merged.

Updates are staged and validated before publication. Backups default to off;
select the unchecked backup option or use `install --backup` to retain replaced
and retired files in `backups/bundled-*/`. `edit --backup` and
`migrate-config --backup` also opt in. Temporary rollback copies are removed
after the operation; publication failures still restore originals. A receipt
in `state/bundled-files.json` tracks shipped files for future updates. Obsolete,
unchanged tracked files within retained bundles can be retired; custom-edited
files remain. Equivalent old metadata-only patch delegates are also retired when
their shipped implementation now supplies the same compatibility and ordering.
Custom patch files remain, but their compatibility requirements still apply—being
preserved does not make a patch compatible with every engine version.

Use `--no-copy-backends`, `--no-copy-models` and `--no-copy-patches` to opt out
individually. `--yes` accepts enabled file updates and version selection without
confirmation; unattended named-backend/service installs need this or all three
file-update opt-outs. Root settings, `.env`, model weights and existing runtime
environments are not replaced by this step. No engine install or service restart
happens unless selected separately. Install when idle: changes take effect on
subsequent launches, not in an already-running engine.

## Model declarations

With `autoload: true`, every manager restart loads `default_model`, never the
previously selected model. With no default or `autoload: false`, startup stays unloaded.

`config.yaml` holds manager settings. Every `.yaml`/`.yml` file under `models/`
contributes `models` and/or `backend_defaults`. Folder and file names are arbitrary;
each model declares its `backend`. Backend defaults are keyed by backend ID.
Duplicate model names, backend-default declarations and YAML keys are rejected.
Edits stay in the file that owns the entry. Keep native YAML and workflows outside
`models/`; only this dedicated tree is scanned for catalog fragments.
Shared vLLM defaults live in `models/vllm/models.yaml` under
`backend_defaults.vllm`. Model fragments inherit them and specify only overrides.
The shipped defaults target SM120/NVFP4. Local pruned entries require matching checkpoint paths.

`inkling2:mini-nvfp4` selects the official
[`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
mixed NVFP4/MXFP8 checkpoint. Its
[vLLM recipe](https://recipes.vllm.ai/thinkingmachines/Inkling-2-Mini)
calls for a nightly pending vLLM 0.35. The CUDA recipes pin the November 23
build `0.34.0rc1.dev1205+g8d5e012ab`, which includes Inkling Mini support despite
its prerelease version label. The entries use a 262,144-token context cap, native GPU vision, FP8 KV on SM120,
and Inkling reasoning/tool parsers. Its default
`standard` variant disables the shared Qwen/FlashInfer patches; `@dspark`
enables the recipe's seven-token probabilistic draft configuration.

`inkling2:mini-nvfp4-pruned` uses the local vocabulary-pruned checkpoint at
`/models/pruned/Inkling-2-Mini-latin-all`. It retains the same attention and KV
layout as the official checkpoint. Both entries provide an `@offload` variant
with 16 GiB of native CPU KV offload and stale shared-memory cleanup. Native KV
offload cannot be combined with vLLM sleep/wake. The offload variant has been
checked for startup and short inference; CPU eviction and retrieval have not
been verified on Inkling.
The `@dspark-offload` variant combines the same CPU KV offload with the
seven-token DSpark drafter. The pruned checkpoint has passed startup and a
short inference test in this configuration; actual CPU cache transfers remain
unverified.

Both checkpoints also provide `@dspark-offload-cpu-vision`. It runs the vision
encoder in a persistent CPU worker, leaving the language model and DSpark on
the GPU, and includes the short-convolution cache backport from vLLM #69181.
The patch declares Transformers 5.23.0 through the manager's dependency
resolver. Run `inference-manager install vllm` after adding the patch to the
installed catalog; loading a model does not install dependencies automatically.
The worker processes images sequentially and consumes host RAM for its weights.
The pruned variant has passed a model load and a live CPU-encoded image request;
the model README records measured cache and throughput results.

NVFP4 **weights** do not imply NVFP4 **KV-cache** support:
[Inkling2 attention](https://github.com/vllm-project/vllm/blob/main/vllm/models/inkling2/nvidia/attention.py)
explicitly rejects NVFP4 KV. Current upstream additionally accepts `fp8` and
`fp8_e4m3` KV on SM120 (including RTX 5090); these are optional runtime overrides,
not the default here. This profile has not been inference-tested locally.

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
  - qwen
```

The shipped groups are `sm120`, `nvfp4`, `qwen`, and `offloading`. Put each custom patch in its
own directory beneath a group; put its `patch_*.py` variants together there.

The vLLM defaults select `nvfp4/nvfp4_split_kv` separately from `sm120`.
For vLLM 0.34.0 / FlashInfer 0.7.3, it allows FA2 NVFP4 split-KV planning on SM120
for symmetric heads up to 256. Asymmetric, wider and unknown shapes stay guarded;
explicit `disable_split_kv=True` is still honored. It does not change graph modes,
MTP depth, cache writers or attention routing. This is the scoped backport of
[FlashInfer #4993](https://github.com/flashinfer-ai/flashinfer/pull/4993).
Remove that selection to A/B the fix while retaining the SM120 support patch.
This is experimental: FlashInfer still reports SM120/121 corruption with
split-KV. The default isolation variant keeps the override disabled through
`INFERENCE_MANAGER_DISABLE_NVFP4_SPLIT_KV=1`.
Directory selection `nvfp4` also includes it; avoid that umbrella selection when
disabling it. Restart only when idle to apply a changed patch selection.

The default `offloading` selection cleans stale `vllm_offload_*.mmap` files before
vLLM allocates CPU offload memory. It only removes regular, single-link
files owned by the current user, older than 60 seconds, and belonging to another
engine. A Linux exclusive file lease must confirm that no other descriptor or
mapping holds the file; unsupported leases leave it untouched. Cleanup runs in
an isolated helper and logs each removal. Active caches, the current engine's
file, symlinks and unrelated shared-memory objects are not removed. No model
offloading sizes or system shared-memory limits are changed.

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

`inference-manager install vllm` resolves the configured patch alternatives, then
asks which compatible backend version to install. The newest resolved match is
selected by default; choose an older match or cancel before installation starts.
This lists resolved recipe/patch combinations, not every historical package release.
Other compatible locked dependencies are retained. Conflicting exact patch pins
are rejected before invoking uv.
For unattended installs, pass `--yes` to accept the newest compatible match.
A conflict reports the requirements and their origins; patches
are never silently disabled. A patch pinned to one version can hold an upgrade
at that version. Only widen patch ranges after checking compatibility.

Request an exact version for a single install:

```bash
inference-manager install vllm --version 0.34.0
```

`--version` overrides the saved version pin for this invocation only; it does not
rewrite `.env`. Patch alternatives are selected for that version, and incompatible
patches or recipe dependencies cause an error, not a silent version substitution.
Omit the option to choose among compatible matches (restricted by any saved pin). It requires exactly
one managed backend, and does not change model selection or sampling settings.

For a persistent exact pin, use the selected `.env`:

```dotenv
INFERENCE_MANAGER_VLLM_VERSION=0.34.0
# INFERENCE_MANAGER_LLAMA_CPP_VERSION=0.4.0
# INFERENCE_MANAGER_COMFYUI_VERSION=0.3.0
```

Remove the pin to return to the recipe's compatible locked version on the next
installation. The backend recipe's `[tool.inference-manager]` declaration defines
the supported range separately from the shipped lock; alternative accelerator
recipes can have different ranges and indexes. No version resolution occurs on
normal launch.

The CUDA recipes pin vLLM nightly `0.34.0rc1.dev1205+g8d5e012ab` and FlashInfer
0.7.4, with CUDA 13.0 compiler/headers. The official wheel URLs are pinned to
commit `8d5e012ab97fb267da35b23941538f8a523b7fc2` for reproducibility.
This vLLM build requires Model Runner V2 and defaults to
64-token blocks and extensible KV cache sizing. FlashInfer includes
the graph-mask fix from PR #5176, so its backport is no longer selected.
The selected patches target this stack. The optional 0.32 diagnostic and
experimental patches still require their original versions.
CPU-only patch checks do not establish GPU stability.
After updating the home recipe and patch files, run `inference-manager install vllm`;
uninstalling first is unnecessary. Restart the manager after installation and replay
the failing request once the GPU is visible again.

CPU-offload fixes #52771/#52807 are native in the current release; their old
`qwen/kv_offload_group_trimming` backports are removed.

Native backends select stable versioned release tags and record exact commits.
Existing `REF`/`COMMIT` overrides must identify a compatible release tag/commit;
unversioned branches and arbitrary commits cannot establish managed release
compatibility. Custom repositories still use their configured source URL.

New environments and locks are staged, verified, then activated. Failed resolution,
custom-node conflicts or failed native verification leave the active installation
usable. `inference-manager install BACKEND --version VERSION` installs a compatible
older release after confirmation. Runtime and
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

`inference-manager info --memory chat` shows estimates and calibration.
`inference-manager info --recalibrate chat` clears learned measurements; a resident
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

Both vLLM CUDA recipes select compiler, runtime headers, CRT and CCCL together
through NVIDIA's `cuda-toolkit[nvcc,cccl]==13.0.3.0` package. The toolkit's own
dependency metadata defines the matching component versions; upgrades must
resolve those requirements together with vLLM and Torch.

Before activating a CUDA runtime, verification compiles and links a small kernel using
the selected toolkit and FlashInfer's bundled CCCL headers. Compiler and header
major/minor versions must match, and the host compiler must accept them. This
check also runs on rollback. The default and SM120 recipes both provide CUDA's
linker aliases. Custom host toolchains may need `LIBRARY_PATH` set to the directory
containing the system driver's `libcuda.so`. `INFERENCE_MANAGER_CC` and `INFERENCE_MANAGER_CXX`
apply to both verification and serving. An incompatible external `CUDA_HOME`
or host compiler causes installation to fail without replacing the active
runtime; the error includes the compiler diagnostics. ROCm skips this CUDA check.

Installation verifies a new generation before activation. Existing external
installations are preserved. Use `inference-manager install BACKEND --version VERSION`
to select an older compatible release. ComfyUI retains persistent model/data locations and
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
`~/.inference-manager/` with validation before activation and an optional backup. Existing
configuration, custom patches and relative paths are preserved during relocation.
Explicit external model caches and backend installations remain external.

Existing `LLM_CONTROL_*` variables are accepted as aliases for
`INFERENCE_MANAGER_*`. New names win when both occur in the same source,
including empty values. The selected `.env` still overrides inherited values,
regardless of which prefix it uses. New settings are written with the new prefix.

Existing user services need reinstalling for the new executable and module name.
Stop and disable `llm-control.service` before installing the new service to avoid
two managers using the same ports. Existing backend runtimes do not need reinstalling.
