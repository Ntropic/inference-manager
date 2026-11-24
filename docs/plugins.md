# Backend plugins

[Configuration](configuration.md) · [API](api.md) · [Overview](../README.md)

## Boundaries

The manager owns catalog resolution, downloads, process ownership, public HTTP
and WebSocket routing, request admission, memory profiles, and scheduling.
Plugins own native arguments, runtime dependencies, installation, CUDA/toolchain
selection, readiness, request adaptation, and release behavior.

The service and backend children use the persistent configuration directory as
their working directory, not the installed manager package. Reinstalling the
manager can replace that package while an older process is still running; children
must not inherit its deleted directory. Native plugin commands should use resolved
paths rather than assume the package directory is their working directory.

An optional `info(payload, metrics_text) -> list[str]` hook supplies compact
backend-specific lines for `inference-manager info`. The manager prints model,
loaded/API state, engine status and GPU name; vLLM adds GPU KV capacity/occupancy,
CPU offload configuration and transfer counters. Hooks only format supplied data;
they must not launch models or perform additional network requests.

One resident collection drives every backend. Selecting an entry does not remove
other residents. Requests retain an immutable configuration and instance binding
until actual upstream completion. A pure scheduler reads resource snapshots and
returns load, infer, offload, resume, stop, wait, or reject decisions. The
resident executor performs those decisions; release is credited only after native
confirmation.

The shared manager environment has no Torch, vLLM, or FlashInfer dependency.
Plugin discovery must remain lightweight: import GPU libraries inside the native
runtime, never at plugin-module import time. Blocking hooks run outside the HTTP
event loop. Keep backend semantics in the backend package rather than branching
on backend names in shared code.

## GitHub bundles

```sh
inference-manager add-plugin https://github.com/OWNER/REPOSITORY
inference-manager add-plugin https://github.com/OWNER/REPOSITORY --ref v1.0
inference-manager add-plugin --update https://github.com/OWNER/REPOSITORY
inference-manager add-plugin --update
```

The repository root declares its contents through directory names; no extra
manifest is required. Include any combination of these directories:

```text
repository/
├── backends/my_backend/__init__.py
├── backends/my_backend/pyproject.toml
├── backends/my_backend/uv.lock
├── monkey_patches/my_bundle/example/patch_default.py
├── monkey_patches/my_bundle/example/helper.py
└── models/my_bundle/chat.yaml
```

Paths are copied unchanged into `~/.inference-manager` when that directory exists.
Only when it is absent does the command use the package's shipped configuration
tree (`.inference-manager` in a checkout). This command's home-first rule also
applies when `INFERENCE_MANAGER_CONFIG_DIR` points at the checkout. An incomplete
home configuration produces an error rather than falling back or creating a second
installation.

Use distinct backend and patch-group names. Other bundles' groups are not extended;
this prevents adding patches to someone else's already-enabled group. Model
subdirectories can accumulate fragments. Updates replace only unchanged files owned
by the same repository. Model files are YAML catalog fragments, not model weights.
A model selects patches with paths such as `monkey_patches: [my_bundle]` or
`[my_bundle/example/patch_default.py]`. Installing patch files alone does not select them;
imported model fragments retain their declared settings.

Keep upstream attribution with the patch that uses it: preserve copyright and
license headers, describe adaptations in `ATTRIBUTION.md`, and include the full
applicable `LICENSE*` texts and any required upstream `NOTICE` or author files.
These ordinary files are included in source/wheel distributions and copied with
the patch bundle into the home configuration. License/source documentation does
not make a deferred or experimental patch an enabled or verified upstream fix.

Installation checks out the requested branch/tag/commit (repository `HEAD` by
default), validates the merged configuration using the existing plugin/catalog
validators, then publishes code, patches and model files. Backend validation imports
plugin Python code in a separate manager interpreter; install trusted repositories.
Symlinks and hidden/generated payload files are rejected. Failed validation leaves
configuration unchanged; a publication failure restores replaced/deleted files and
removes files added by that attempt.
The command records the repository URL, exact commit and file hashes under
`state/plugins/OWNER/REPOSITORY.json`.

Repeating the same commit is idempotent if its installed files are unchanged.
Use `add-plugin --update URL` for one installed repository, or `add-plugin --update` without
a URL for every recorded repository in the selected destination. Updates reuse
the saved ref: branches advance, and fixed commits stay pinned. To change the ref,
use `add-plugin --update URL --ref REF`; `--ref` requires a URL. Omitting a URL continues
past individual failures and exits with a nonzero status if any repository failed.

Updates add new files, replace unchanged owned files, and remove unchanged owned
files deleted upstream. Local edits, local deletions and filename/catalog collisions
block that repository's update. Resolve those conflicts before retrying; there is
no force-overwrite mode. Each repository is validated and published separately.
Source uninstall and a dedicated source-rollback command remain deferred; runtime
upgrade/rollback remain separate operations.

Restart the manager after adding or updating bundles. For a new backend, run
`inference-manager install BACKEND` to resolve and install its runtime. Downloading
a bundle does not run that backend's installer or upgrade a resident runtime.
There is no remote plugin-management HTTP endpoint.

The installer is available to Python callers as
`inference_manager.plugins.install_github(url, config_dir, ref=None, update=False, env=None)`.
Pass `update=True` to update an installed repository. An omitted ref selects `HEAD`
for installation and the recorded ref for updates.
CLI destination precedence is handled by its thin command adapter; core Git,
configuration validation and patch helpers remain shared with runtime installation.

## Discovery and metadata

Add a backend package under the selected configuration's `backends/` directory,
for example `~/.inference-manager/backends/custom/__init__.py`. It owns its Python
code and dependency manifests. Catalog YAML belongs under the sibling `models/`
directory; patch files belong under the sibling `monkey_patches/` directory.
The repository supplies the same tree under `.inference-manager/backends/` for
installation. Active plugins load from the selected configuration, so local edits
apply there without changing the manager package.

Public children are imported and validated at startup; prefix private helper
modules with `_`. `NAME` is the public backend ID. For example, the `llama.cpp`
plugin uses `backends/llama_cpp/`; its models declare `backend: llama.cpp`
regardless of which folder contains their YAML.
Shared helpers still import from `inference_manager.backends` and the other
manager modules listed below.

| Declaration | Contract |
| --- | --- |
| `NAME`, `DISPLAY_NAME` | Non-empty strings. |
| `RESERVED_ARGS` | `frozenset` of manager-owned native flags, without `--`. |
| `MODEL_KEYS`, `VARIANT_KEYS` | Optional `frozenset` declarations of backend-specific catalog fields. |
| `MAX_CONTEXT_ARG` | Native context argument displayed by `inference-manager ls`. |
| `SUPPORTED_OS`, `ACCELERATORS` | Supported platform/accelerator names; plugin validation enforces native requirements. |
| `PYTHON_VERSION` | Interpreter requested by the runtime installer; defaults to `3.12`. |
| `MODEL_REQUIRED`, `OPENAI_API` | Whether a checkpoint and OpenAI interface apply. Both default to true. |
| `DEFAULT_CONCURRENCY` | Native batching by default; set a positive per-instance limit when required. |
| `REQUIRE_EXPLICIT_BUDGET` | Require a configured service budget for sharing across arbitrary workloads. |
| `OFFLOAD_MODES` | Ordered tuple of supported opaque mode names. |
| `RUNTIME_IMPORTS`, `RUNTIME_PACKAGES` | Runtime verification and diagnostic metadata. |

Every plugin provides `build_command` and `install_status`. Managed plugins also
provide both `install_runtime` and `verify_runtime`; they need no `install`
wrapper. Legacy plugins can instead provide
`install(root, config_dir, env, *, rebuild=False) -> int`, returning an exit code.
Optional hooks are validated when present. See the
[plugin validator](../inference_manager/backends/__init__.py) for accepted declarations.

## Installation

Each active backend directory contains its own `pyproject.toml` and `uv.lock`. Dependencies,
package indexes, source pins, and alternative recipes stay with that backend.
Independent environments permit incompatible Torch or CUDA requirements.
llama.cpp also uses a Python environment for build tools; its server stays a
native executable. The `--no-python-env` installer option is available only to
plugins explicitly declaring `NO_PYTHON_ENV = True`.

| Hook | Responsibility |
| --- | --- |
| `runtime_project(env) -> Path` | Optional selection of a manifest/lock directory. |
| `install_runtime(runtime, source, env)` | Populate the staged source/build/runtime; never mutate a previous generation. |
| `verify_runtime(runtime, source, env)` | Verify imports, binaries, and compatibility; raise on failure. |
| `activate_environment(runtime, source, env) -> dict` | Select generation-specific executables and settings for launch and staged verification. |
| `install_status(root, config_dir, env) -> str` | Report the current installation. |

`inference_manager.runtime.install_backend` resolves a staged recipe, runs frozen uv
synchronization in a new runtime generation, calls the installer and verifier, and selects
it only after success. It returns environment updates for persistence. The
previous verified generation remains available to rollback. Failed generations
do not replace the active selection.

Installation and upgrade use this same transaction. Plugins supply native
installation and verification work; `inference_manager.runtime.rollback_backend`
restores a verified generation. A separate plugin upgrade controller is unnecessary.

Version resolution requires uv 0.12.3 or newer (per-package prerelease controls).
Stable backends may still require prerelease-numbered dependencies; uv retains
those native requirements while excluding backend prereleases.

Declare release compatibility in the selected recipe's `pyproject.toml`:

```toml
[tool.inference-manager]
package = "vllm"
```

The optional `versions` field constrains releases only when the backend integration
itself requires it. The bundled backends impose no additional release range.
The shipped dependency pin and `uv.lock` provide a reproducible baseline, not an
upgrade ceiling. Installation honors an explicit backend `VERSION` environment
setting and every configured model/variant's patches. Alternative implementations
of one patch are alternatives during resolution, not intersected requirements.
uv retains compatible locked packages in a copy of the recipe, preserving its
indexes, dependency constraints and platform rules. Patch alternatives prefer
the locked backend version; incompatible constraints or explicit version pins
can require different versions without upgrading unrelated locked packages.
The original manifest and lock stay unchanged. Direct wheel URLs remain fixed;
verification checks their installed versions against the same constraints.
Recipes without this table retain their existing frozen installation behavior.

For a source backend, add `repository` and `tag-prefix = "v"` to the table and
use its normalized backend name as `package` (for example `llama-cpp`). The shared
resolver orders stable versioned Git tags with `packaging.version.Version`,
selects a compatible tag and passes its exact `REF`, `COMMIT` and `REPOSITORY`
through the backend environment. The installer must check out that commit.
Dependency/build verification still gates activation; a failed native build does
not trigger an automatic downgrade. Branch-only and arbitrary commit selection
cannot prove release compatibility and are rejected by this managed path.
Build-number tag schemes and prerelease opt-in remain deferred.

Each generation records `resolution.json`, the resolved recipe and `uv.lock`,
and a full `requirements.lock` after native/custom-node installation. Existing
identity hashing includes generation metadata and installed packages, so changed
versions invalidate learned memory estimates. Launch never resolves versions.
Rollback rechecks current patch requirements before restoring the saved generation;
an incompatible patch must be disabled or changed explicitly.

The hook receives backend-prefixed `PREVIOUS_SOURCE_DIR` and
`PREVIOUS_RUNTIME_DIR` values when available. Copy required custom nodes and
resolve their dependencies in the staged installation. Preserve native data
stores outside replaceable generations. Existing external directories are not
claimed or modified by the shared installer.

The shared runtime selects the active generation and removes inherited Python
package paths. `install_adapter` creates an isolated runtime adapter from the
manager helpers and selected backend code, without exposing the manager's
site-packages. Runtime adapters are installation snapshots; the selected
configuration remains the editable backend source.
vLLM launches the current plugin's `entrypoint.py` in the backend interpreter;
its bootstrap imports only the manager package so patch-bundle support stays
current without exposing the manager's dependencies.

System CUDA reuse, version checks, and managed components are plugin decisions.
A virtual environment does not install a kernel driver. The shipped vLLM default
and optional SM120 recipe use separate locks. llama.cpp uses system CUDA tooling
for CUDA builds; ComfyUI resolves its selected Torch backend within its runtime.
Platform declarations describe supported installation paths, not validation on
every physical GPU or operating system.

## Configuration and launch

`resolve_record_paths(record, directory)` resolves native file arguments against
the declaring YAML file. The shared `inference_manager.catalog.resolve_record_paths`
calls this hook once per record and owns variant recursion. Hooks must not call
themselves recursively; they may prepare inherited native values for their variants
before the shared walker visits them. `resolve_environment(env, config_dir)` resolves native
`.env` paths; `prepare_environment(env)` adds native executable, library, or
adapter paths. Both return copied dictionaries and preserve explicit overrides.
Neither selects a runtime generation or changes process-wide environment variables.

`validate_record`, `merge_record`, and `merge_variant` handle declared native
fields. `prepare_launch(record, parking_enabled=...)` produces launch arguments
and fingerprints. `build_command(load_target, args, served_names, *, host,
port, api_key, root, env)` returns the native command as an argument list.

The manager prepares the child environment once through
`inference_manager.runtime.launch_environment`: runtime selection, native path
resolution, isolation, and native environment additions. `build_command`,
`prepare_launch`, and `verify_runtime` consume that prepared environment; they do
not call these preparation hooks again.

The manager also resolves inheritance once into `ResolvedConfiguration`. It carries
common settings, native `backend_options`, served names, and artifact metadata.
`Registry.resolve_configuration` supplies this input to lifecycle operations;
raw catalog dictionaries are not a second launch interface. Do not reload YAML
or rebuild inheritance inside launch or request hooks. Launch arguments and child
environments stay structured until the native process boundary.

`model_names(base_url, headers, record)` confirms readiness. Model-less services
can return their configured name after a native health check. `parse_log`,
`metrics` and profiling hooks supply optional backend diagnostics.
`identity_files(configuration)` identifies additional executable or source files
whose contents affect runtime identity.

`load_cli_payload(tokens)` returns load fields, a diagnostic-load flag, and
remaining native arguments. `apply_load_overrides(record, payload)` validates
temporary load settings. `parse_log` may report `stage`, `memory_profile`, or
`fatal_error`; `metrics` supplies cumulative token, timing, completion, and
speculative-decoding counters. `doctor` returns `(level, message)` pairs with
levels `ok`, `warn`, or `error`.

## Shared helpers

Import these helpers directly from their modules.

Production functions carry audit comments for comparisons across plugins and
shared helpers. See [function audits](../tools/AUDIT.md) for the tag vocabulary,
scanner and review process.

| Import from `inference_manager.backends` | Behavior |
| --- | --- |
| `native_args(value, *, reserved=frozenset()) -> list[str]` | Render native argument names, repeated values, booleans, and JSON objects; reject reserved flags. |
| `native_request(method, base_url, path, headers=None, *, timeout=5, **kwargs) -> requests.Response` | Join a private backend URL, forward native request options, and raise on HTTP errors. |
| `prometheus_samples(text, metric, model=None, **required_labels)` | Return `(labels, value)` pairs for a metric. |
| `prometheus_sum(text, metric, model=None, **required_labels) -> float` | Sum matching metric samples. |
| `prometheus_sum_by_position(text, metric, model=None) -> dict[int, float]` | Sum samples by integer `position`, ignoring invalid positions. |

Response validation, polling deadlines, and completion rules remain in the plugin.
A successful HTTP response alone does not confirm a completed job or memory release.

| Import from `inference_manager.runtime` | Behavior |
| --- | --- |
| `python_executable(runtime: Path) -> Path` | Locate the environment's interpreter on Windows or POSIX. |
| `checkout_source(repository, ref, source: Path, *, env) -> str` | Clone a detached source checkout into a new directory; return its commit hash. |
| `install_adapter(runtime: Path) -> Path` | Copy `inference_manager` into `runtime/adapter`; return the adapter directory. |
| `launch_environment(plugin, config_dir, env, *, paths=None, overrides=None, gpu_ids=()) -> dict[str, str]` | Prepare one child environment at the manager boundary. |
| `read_json_object(path: Path) -> dict` | Read optional operational state; missing, malformed JSON or non-object content returns an empty dictionary. Installation metadata uses a separate strict reader. |

| Import from `inference_manager.gpu` | Behavior |
| --- | --- |
| `gpu_memory_snapshot()` | Combined NVIDIA/AMD inventory with vendor, stable ID and per-device capacity. |
| `telemetry(pid, gpu_ids)` | VRAM attributed to a process and its owned descendants; unavailable accounting returns `None`. |
| `device_environment(env, gpu_ids=())` | Translate stable assignments to CUDA or ROCr visibility. `runtime.launch_environment` applies this once and clears conflicting inherited visibility settings. |
| `hardware_identity(devices)` | Stable hardware fields for configuration fingerprints; excludes current usage and enumeration order. |

Plugins select native runtimes and compiler settings; they do not implement GPU
inventory or process-memory queries. Mixed-vendor hosts can run separate residents.
A single native process accepts GPUs of one vendor. AMD automatic assignment requires
a usable unique ID; PCI-only discovery does not guess a HIP device ordinal.

| Import from `inference_manager.monkey_patches` | Behavior |
| --- | --- |
| `validate_selections(values) -> list[str \| dict]` | Validate relative file/directory selectors and legacy bundles; remove repeated selections. |
| `patch_groups(bundles, base: Path) -> list[dict[Path, Path]]` | Discover logical patch directories and their alternatives; explicit files override automatic selection for their patch. |
| `patch_files(bundles, base: Path, *, installed=None) -> dict[Path, Path]` | Without installed versions, return candidates for validation/fingerprinting. With a package/version mapping, select one implementation per patch. |
| `select_patch(files, installed) -> dict[Path, Path]` | Select one compatible implementation by specificity, then revision; fail on ambiguity or no match. |
| `patch_metadata(path)` | Read literal requirements and the parsed `PATCH_VERSION` without importing patch code. |
| `patch_requirements(path: Path) -> dict[str, str]` | Read literal `TARGET_PACKAGES` via AST without executing code; normalize and validate version ranges. |
| `apply_patches(bundles, base: Path)` | Discover once, check current-runtime compatibility, select implementations and apply them with global `APPLY_LAST` ordering. |
| `load_module(path: Path, root: Path)` | Import an entrypoint in its bundle namespace with relative helper imports. |
| `fingerprints(files) -> list[dict[str, str]]` | Hash selected entrypoints with all bundle helpers and assets. |

Resolve custom roots against the declaring YAML file before discovery. Backends
can call `apply_patches` inside their native runtime; compatibility checking,
variant selection and execution order belong to the shared helper.

| Import from `inference_manager.dependencies` | Behavior |
| --- | --- |
| `version_constraint(value)`, `combine_requirements(*groups)`, `check_versions(expected, installed)` | Shared PEP 440 evaluator for bare pins, exact requirements and bounded ranges; reject missing/incompatible versions. |
| `catalog_requirements(config_dir, backend, *, installed=None)` | Gather requirements and their model/variant/patch origins through the existing catalog resolver. Pass installed versions when choosing between alternatives. |
| `patch_constraints(groups, *, installed=None, choices=None)` | Aggregate an already-discovered catalog snapshot. The installer reuses it for every candidate resolution. |
| `resolve_recipe(...)`, `verify_resolution(...)` | Used by the shared installer and rollback transaction; plugins should not duplicate this orchestration. |
| `project_dependencies(project: Path) -> list[str]` | Read direct requirements from an explicit `pyproject.toml` path. |
| `requirement_versions(requirements) -> dict[str, str]` | Extract exact pins and supported direct-wheel versions; skip unpinned requirements. |
| `installed_versions(python, packages, *, imports=(), env=None, cwd=None) -> dict[str, str]` | Query package metadata and import declared modules in the selected interpreter; absent packages return `"missing"`. |
| `verify_venv(venv, expected, *, imports=(), env=None, cwd=None) -> None` | Check exact versions or PEP 440 ranges and imports in that environment; raise on failure. |

For example, a Python backend can keep readiness validation native while reusing
the HTTP and verification helpers:

```python
from pathlib import Path

from inference_manager.backends import BackendPluginError, native_request
from inference_manager.dependencies import project_dependencies, requirement_versions, verify_venv


def model_names(base_url, headers, record):
    payload = native_request("GET", base_url, "/health", headers).json()
    if not isinstance(payload, dict) or payload.get("ready") is not True:
        raise BackendPluginError("native server is not ready")
    return [record["name"]]


def verify_runtime(runtime, source, env):
    requirements = project_dependencies(Path(__file__).with_name("pyproject.toml"))
    verify_venv(runtime, requirement_versions(requirements), env=env)
```

Add native module names to `imports` when verification needs an import check.
Those modules load in the backend interpreter, never in the manager.

## Requests and lifecycle

`classify_request(method, path)` returns `inference`, `job`, `observation`, or
`control`. Observing a UI or WebSocket does not itself reserve inference memory.
`prepare_request` adapts LLM payloads; `prepare_native_request` can snapshot native
jobs before admission waits.

For asynchronous native jobs, implement both `submitted_job(payload)` and
`job_status(base_url, headers, job_id)`. Job status is `queued`, `running`,
`succeeded`, `failed`, or `unknown`. Submission acknowledgement, client
disconnect, and an unavailable status endpoint do not prove work has finished.

| Hook | Contract |
| --- | --- |
| `offload_modes(record, status)` | Return `OffloadMode` entries with retained GPU/host allocation, resume requirements, and any eligibility reason. |
| `offload(base_url, headers, record, mode)` | Return only after release is confirmed; otherwise raise. |
| `resume_offload(base_url, headers, record, mode)` | Restore valid weights/state; otherwise raise. |
| `busy(base_url, headers)` | Report native queued/running work that prevents release or stop. |

Memory values are per GPU; `None` is unknown and zero is explicit. Include host
backup requirements and reload peaks. Reject unsupported state restoration
inside the plugin. vLLM sleep compatibility, native KV offloading restrictions,
and speculative reload rules belong in the vLLM package. llama.cpp can omit
release hooks and rely on stop/reload. ComfyUI waits for completed native release
and reloads graph models on demand.

Declaring `OFFLOAD_MODES` or any offload hook requires all three hooks:
`offload_modes`, `offload`, and `resume_offload`. The manager checks host RAM
against each mode's resource requirements. Plugins need no separate parking
controller or numbered parking API.

Import `OffloadMode` and `Resources` from `inference_manager.contracts` for release
requirements. The same module exports `mutable_copy` for an editable copy of
nested configuration snapshots.

Public native lifecycle endpoints must appear in `INTERNAL_ROUTES` so clients
cannot bypass ownership and scheduling. Request and lifecycle events from
`inference_manager.contracts` drive profiling and scheduling; plugins use the shared
process manager and scheduler.

## Profiling

`PROFILE_CONCURRENCY_ARG` names the native concurrency flag. A backend can replace
the default OpenAI profiling path with `profile_requests(*, base_url, model,
tokenizer, mode, runs, pp_tokens, tg_tokens, temperature, concurrent, headers)`.
The hook owns warmup and measurement, returning profile fields including
`runs_ok`, `wall_seconds`, `phases`, and `speculative`.

`profile_metadata(record, load_args, current_record=None)` supplies native result
fields. `PROFILE_COLUMNS` maps argument names to `(field, label)` pairs;
`PROFILE_DEFAULT_COLUMNS` selects visible columns. `profile_skip_reason` can
explain why a previous load failure rules out another configuration.

## Patches

vLLM selections use `monkey_patches` in defaults, entries, or variants:

```yaml
monkey_patches:
  - sm120
  - qwen
```

Paths resolve against the selected configuration's top-level `monkey_patches/`.
Directories discover `patch_*.py` recursively. Each leaf patch directory represents
one logical patch; its entrypoints are alternative implementations:

```text
monkey_patches/nvfp4/
├── kv_cache/
│   ├── patch_028.py
│   └── patch_029.py
└── workspace_fence/
    └── patch_default.py
```

Selecting `nvfp4` enables both logical patches. Selecting `nvfp4/kv_cache` enables
only that patch. An explicit filename such as `nvfp4/kv_cache/patch_028.py` selects
that implementation and still checks compatibility. A directory must not contain
both patch entrypoints and descendant patch directories. Helper-only directories
are allowed. No `PATCH_ID` or version setting in the model catalog is needed.

The registry binds the patch root before
launch; plugins can use `validate_selections`, `patch_files`, and `fingerprints`
from `inference_manager.monkey_patches` for shared validation, discovery and identity.
Inherited selections append in order; resolved files execute once even when
selected directly and through a directory. Name aliases and filename completion
are migration-only. Existing explicit external bundles remain supported.

The canonical groups are `sm120`, `nvfp4`, and `qwen`. Cross-group helpers live
once at the shared root.

Each entrypoint exposes `apply()`. All selected modules validate before any patch
runs. `APPLY_LAST = True` orders an entrypoint after ordinary patches across all
selected bundles. Relative helper imports use isolated bundle namespaces.
Each patch declares literal compatibility metadata, read before any selected patch
module is imported:

```python
TARGET_PACKAGES = {"vllm": ">=0.28,<0.29", "torch": ">=2.13,<=2.13.1"}
PATCH_VERSION = "1"
```

An opt-in patch can also declare `DEPENDENCY_OVERRIDES`, a literal mapping
of package names to version requirements. Each entry must match the same
entry in `TARGET_PACKAGES`. Include required extras in the override key
(for example `"nvidia-cutlass-dsl[cu13]": "4.7.1"`); uv replaces upstream
extras as well as version pins. The installer writes these into the staged
recipe's `tool.uv.override-dependencies` and records them in `resolution.json`.
These replace upstream dependency pins, not other patches' compatibility
requirements or the backend's supported-version policy. Conflicting patch
requirements still fail. Recipes already declaring overrides require explicit
merging rather than silent replacement. Overrides affect the backend installation,
not just the model selecting the patch; install again to apply them.
This is an explicit compatibility experiment, not proof that an upstream pin
can safely be ignored. `compatibility/vllm_029_cutedsl_471` is an opt-in example
for FlashInfer/B12x; it does not include the upstream FA4 revision update.

Selection first filters by all installed package versions, then prefers strictly
narrower requirements using PEP 440 set containment. An exact version beats a
containing range; constraints on additional packages also count. Among remaining
equally specific or incomparable matches, the highest `PATCH_VERSION` wins.
Ties and missing matches are errors; required patches are never silently skipped.
Revisions are version strings, independent of filenames and file timestamps.
Omitting `PATCH_VERSION` means `"1"` for existing single-implementation patches.
Shared selection uses `packaging>=26.3` in the manager and patch-executing runtime.
After updating backend plugin code, migrate an older catalog with
`inference-manager migrate-config`. Existing vLLM runtimes also need
`inference-manager install vllm` to refresh their copied adapter before using
multiple implementations of a patch.

A bare `"0.28.0"` remains shorthand for `"==0.28.0"`. Keep shipped exact pins
until the patch has been checked with newer versions; range support does not
establish native source compatibility. Native source/architecture guards remain
inside the patch. The manager uses this metadata for installation and rollback;
vLLM's loader uses the same evaluator before activation. Other patch-capable
plugins can call `apply_patches(bundles, base)` inside their runtime. For separate
inspection, pass that runtime's package versions to `patch_files(..., installed=versions)`.

Entry code, imported helpers, and bundle assets contribute to fingerprints.
The shipped source-editing patches use `from ..._rewrite import rewrite_function`.
The declared root keeps helper imports stable for both file and group selections.
If bundles overlap, shared entrypoints use the broadest declared root and run once.
vLLM patches load from the selected configuration's shared `monkey_patches/` directory.
Installation seeds missing files and preserves existing source edits.
`migrate_assets(config_dir)` returns an old-path → `(new_path, bytes)` mapping.
The core stages those changes, validates configuration, backs up originals and
publishes or restores them through the existing migration transaction. Hooks
must not modify live files. vLLM uses this for the former flat shipped-patch layout.
`migrate_environment` and
`convert_record_patches(record, config_dir, *, base=None, inherited=())` preserve existing
paths and selections. vLLM migration retains custom patches, helpers, and assets
in place and backs up the changed catalogs. See the [configuration reference](configuration.md)
for migration and reset commands.

`relocate_config_assets(config_dir) -> dict[Path, Path]` moves backend-owned assets
inside a staged configuration during home-directory relocation. Return old-to-new
absolute directory mappings so the manager can update catalog paths before
validation and activation. vLLM uses it to move legacy `bugfixes/` and its helpers
together into `monkey_patches/custom/`.

## Validation

Test plugin discovery without GPU libraries, native command/environment isolation,
failed installation and rollback, busy-work rejection, confirmed offload/resume,
and unknown telemetry. Fake native processes exercise the shared scheduler and
HTTP path without requiring a GPU. Keep hardware-specific inference checks
separate from portable package and control-path checks.
