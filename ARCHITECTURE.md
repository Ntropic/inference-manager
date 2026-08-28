# Architecture

`llm-control` is one host manager plus at most one inference child. The manager
owns model state, downloads, request rewriting, and backend lifecycle. vLLM and
llama.cpp remain native child processes.

```mermaid
flowchart LR
    client[OpenAI client or CLI] -->|optional public bearer| manager[llm-control manager]
    manager --> control[Lifecycle and job handlers]
    manager --> proxy[OpenAI-compatible proxy]
    proxy --> vision[Optional CPU vision encoder]
    proxy -->|private backend bearer| backend[vLLM or llama.cpp child]
    config[Selected .llm-control directory] --> manager
    control --> cache[Managed HF cache and checkpoint manifests]
    control --> backend
    backend --> status[Runtime status and logs]
```

## Config flow

The process-only `LLM_CONTROL_CONFIG_DIR` has first choice, followed by
`~/.llm-control/` and repository `.llm-control/`. A candidate is valid when it
contains `models.yaml`.

After selection, keys present in that directory's `.env` replace inherited
process values, including with an empty string. Remaining process values replace
built-in defaults. Relative paths in `.env`, `models.yaml`, benchmark config,
and patch selection resolve from the selected config directory.

`models.yaml` is human-owned. `pull` and API requests never rewrite it. Registry
records merge backend defaults, model settings, and temporary load overrides in
that order. Backend-native argument names pass through unchanged after rejecting
manager-owned host, port, target, served-name, and credential options.

## Process flow

The installer resolves checkout, `.venv`, config, cache, status, CUDA, and
compiler paths and writes a systemd user unit. That unit runs
`python -m llm_control.app`. On startup the manager validates config and may load
`default_model`.

A load request resolves the registry record and config-relative target, applies
only its selected patch modules, then starts either:

- vLLM through `python -m llm_control.vllm_entrypoint serve`; or
- the pinned managed `llama-server` binary.

Only one child is active. A management load replaces it without restarting the
manager. Status, state, and log paths resolve from config. A manager restart
reloads `default_model`; profiling restores the exact pre-run model, or returns
to unloaded state when none was active.

An identical load keeps the healthy child. For a restarted vLLM child, the
upstream startup-plan cache reuses KV sizing and skips memory profiling only
when llm-control's effective launch fingerprint and vLLM's hardware/config
fingerprint both match.

## Request and authentication flow

The manager exposes `/v1/*` and `/control/*` on `LLM_CONTROL_HOST` and
`LLM_CONTROL_PORT`. If `LLM_CONTROL_PUBLIC_API_KEY` exists and is non-empty, all
these routes require its bearer token and failures return JSON `401`. If absent,
the listener is unauthenticated and warns when bound beyond loopback.

The inference child binds its own port and always receives
`LLM_CONTROL_BACKEND_API_KEY`. The proxy strips any caller `Authorization`
header and injects this backend bearer, so public credentials and arbitrary
caller credentials never reach the child.

By default, `/v1/*` requests use the active backend and cannot switch models.
With `LLM_CONTROL_API_MODEL_SWITCHING=1`, the manager serves `/v1/models` from
the selected `models.yaml`, listing every configured model and each
`MODEL:PROFILE` entry under `request_profiles`. An inference request naming a
different entry synchronously loads its base model before forwarding it.

The proxy applies configured request defaults and can convert supported Qwen
image inputs to CPU-generated embeds. It then forwards the request and streams
the response. `/control/*` stays in the manager and exposes reads, load/unload,
pull, jobs, and overhead—not registry mutation.

## Cache boundary

Hugging Face repository IDs are downloaded under `LLM_CONTROL_HF_CACHE_DIR`.
Each completed managed cache contains `hf_checkpoint_manifest.json`; snapshot
and file paths are relative and file sizes are verified. GGUF manifests also
identify the selected file.

Explicit local targets remain user-owned. Deletion is allowed only for a
resolved path inside the managed cache; absolute-path injection, `..`, and
symlink escape are rejected. Missing remote cache is an ordinary “not
downloaded” state. Missing explicit local targets and corrupt/incomplete managed
caches are reported by `cleanup`.
