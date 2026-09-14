# Architecture

Inference Manager separates policy from backend-specific execution. One manager
process owns the public API, request queue, GPU accounting, and every native
backend process. Backend plugins own native installation, launch arguments,
readiness checks, request adaptation, and offload behavior.

## Components

| Component | Owner |
| --- | --- |
| HTTP, WebSocket, and CLI adapters | `inference_manager.app`, `proxy`, and `cli` |
| Catalog loading and resolved configurations | `config`, `catalog`, and `registry` |
| Request ownership and lifecycle execution | `admission` and `backend` |
| Pure scheduling decisions | `scheduler` |
| GPU inventory, reservations, and learned memory | `gpu`, `resources`, and `memory` |
| Runtime generations and plugin installation | `runtime`, `dependencies`, and `plugins` |
| Managed model downloads | `downloader` and `cache` |

The scheduler receives an immutable resource snapshot and returns a decision. It
does not start processes or mutate state. Admission executes the decision and
only releases a reservation after the backend confirms completion, offload, or
shutdown.

## Configuration layout

The first valid selected configuration directory is normally
`~/.inference-manager/`. The repository's `.inference-manager/` directory is the
installation template:

```text
.inference-manager/
├── config.yaml
├── models/
├── monkey_patches/
└── backends/
```

Model fragments are collected recursively. Each entry names a backend. Patch
selections are paths relative to `monkey_patches/`; backend code and dependency
manifests stay under `backends/`. Shared, backend-independent Python code lives in
`inference_manager/`.

## Request flow

1. An API or CLI adapter resolves a selector into one immutable configuration.
2. Admission records request ownership and asks the scheduler for a decision.
3. The scheduler may reuse, load, resume, offload, stop, wait, or reject based on
   GPU scope and measured or configured memory.
4. The resident executor performs the lifecycle action through the selected
   plugin and confirms the resulting state.
5. The proxy forwards accepted work to that exact resident. Disconnecting a
   client does not pretend already-started native work has finished.

Backend runtimes are isolated generations. Installation verifies a staged
generation before selecting it; rollback selects a previously verified one.
Model caches and runtime data are external to the source checkout by default.

Configuration, API behavior, and extension boundaries are documented in
[Configuration](docs/configuration.md), [API](docs/api.md), and
[Backend plugins](docs/plugins.md).
