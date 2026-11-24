# API

[Configuration](configuration.md) · [Plugins](plugins.md) · [Overview](../README.md)

Backend and patch files are installed locally with
`inference-manager add-plugin GITHUB_URL [--ref REF]`; there is no HTTP route
for installing or updating executable plugin code. Imported models use the
existing model-selection API after the manager is restarted. See
[GitHub bundles](plugins.md#github-bundles) and [version selection](configuration.md#installation-versions-and-upgrades).

## Connections and authentication

The shared API listens on `INFERENCE_MANAGER_HOST` and `INFERENCE_MANAGER_PORT` (defaults:
`127.0.0.1:8000`). Backend gateway ports expose native HTTP interfaces and
WebSockets through the same manager. Each backend process uses a separate private
loopback port.

When `INFERENCE_MANAGER_PUBLIC_API_KEY` is non-empty, send
`Authorization: Bearer <key>`. Browser clients can sign in at `/control/login`;
the session cookie works across configured gateway ports on the same host.
Cross-origin requests are limited to configured manager/gateway origins.
`GET /control/connection` supplies the shared API origin and selected gateway
entry to browser integrations.

Public credentials are stripped before forwarding. The manager supplies backend
credentials separately and blocks internal lifecycle routes on every public
listener.

## LLM requests

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $INFERENCE_MANAGER_PUBLIC_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"chat","messages":[{"role":"user","content":"Hello"}],"stream":true}'
```

`GET /v1/models` lists available selectors. With `api_model_switching: true`, a
request can load its named configuration on demand. When disabled, explicitly
load the selected entry first. `chat@short` selects a configured variant;
`chat:precise` selects a request profile on its base configuration. Native LLM
endpoints are forwarded when the selected backend supports them.

Configured request defaults fill missing fields. Matching conditional defaults
can specialize them; explicit request values take precedence. Request-profile
`request_overrides` deliberately replace specified values. Profiles can also
append stop strings or validate fill-in-the-middle prompts.

Waiting requests cancel on disconnect. Once upstream work has started, the
manager retains ownership until completion is confirmed, including after a
streaming client disconnects. Requests on independent GPUs can proceed while a
conflicting request waits.

## Replay one Open WebUI model invocation

From the repository, `tools/replay_last_call.py` prepares the continuation after
the selected assistant turn's last complete tool round. It walks only that
turn's parent branch, retains prior tool results as input, and excludes the
trailing failed answer/reasoning. Earlier tool calls are **not executed**.

Export the chat as JSON, then prepare without sending:

```sh
python tools/replay_last_call.py chat.json \
  --model 'qwen3.8:27b-quasar-pruned@mtp3' --out replay-preview.json
```

After checking the reconstruction and loading the intended model, send one call:

```sh
python tools/replay_last_call.py chat.json \
  --model 'qwen3.8:27b-quasar-pruned@mtp3' --out replay-run.json \
  --send --allow-reconstructed
```

Use `--chat-id` for a multi-chat export and `--message-id` for a different
assistant turn; otherwise `history.currentId` is selected. Text-only structured
`output` records are supported, following Open WebUI's
[output-to-message conversion](https://github.com/open-webui/open-webui/blob/main/backend/open_webui/utils/misc.py).
Incomplete tool batches, rendered-only tool history, and attachments/RAG are
rejected rather than silently omitted. A supplied backend completion request
body can also be replayed directly, without reconstructing or trimming it.

**An export is not an exact request capture:** global/model system prompts,
tool definitions, filters, compaction, reasoning policy, and sampling settings
may be missing. `--params original-params.json` can supply known generation
settings/tool schemas; do not invent missing tool definitions. Stored reasoning
display blocks are omitted from reconstruction. Exact reproduction requires the
original backend request body. Prefill must run again; GPU state is not restored.

The endpoint defaults to `http://127.0.0.1:8000/v1/chat/completions`, not Open
WebUI. Authentication uses `INFERENCE_MANAGER_PUBLIC_API_KEY` from the environment.
The script makes one POST, with no retries or tool execution, and records raw
output in `replay-run.json.response.sse`. Payload/response files are created with
mode 0600 and never overwritten. A failed stream is preserved and reported.
Nothing is sent without `--send`; tests use only an isolated fake HTTP server:

```sh
python -m unittest tests.test_replay_last_call
```

## Management routes

All bodies below are JSON objects. `name` is a configuration selector;
`instance_id` identifies one resident from `/control/status`.

| Method and route | Body / behavior |
| --- | --- |
| `GET /control/models` | Catalog, cache state, and selected/loaded entry. |
| `GET /control/models/current` | Selected entry, loaded entry, and backend status. |
| `GET /control/status` | All residents, GPU assignments, allocations, offload states, calibration, running requests, queue reasons, and reservations. |
| `POST /control/models/load` | `{"name":"chat"}`; wait for readiness and select it. Resumes an offloaded instance when compatible. |
| `POST /control/models/load-async` | Same body; return a load job with HTTP 202. |
| `POST /control/models/unload` | `{"name":"chat"}` or `{"instance_id":"…"}`; stop that resident. Empty body targets the selected resident. |
| `POST /control/models/offload` | `{"name":"chat","mode":"sleep-1"}`; `instance_id` may replace `name`. Mode defaults to the first configured mode. |
| `POST /control/models/pull` | `{"name":"chat"}`; download missing model/dependency content, return a job with HTTP 202. |
| `GET /control/jobs/ID` | Load/download progress and final result or error. |
| `GET /control/memory` | Profiles and static capacity comparison for configured entries. |
| `POST /control/memory` | `{"names":["chat","images"]}`; compare selected entries. |
| `POST /control/memory/recalibrate` | `{"name":"chat"}`; reset learned memory for that exact configuration. |
| `GET /control/overhead` | Available selected-backend memory breakdown. |

Load bodies can include `extra_args`, using native argument names without `--`:

```json
{"name":"chat@short","extra_args":{"max-model-len":4096}}
```

Overrides apply to that loaded configuration and do not rewrite the catalog.
Backend-specific load options are validated by the plugin. Duplicate in-flight
load jobs for the same effective record share a job. A failed load leaves
unrelated residents intact.

Synchronous load requests cancel their queued admission on disconnect. Background
load jobs continue after the requesting client leaves. Unload and offload reject
active inference, unfinished native jobs, or conflicting transitions with HTTP
409. A name matching multiple residents requires `instance_id`.

Recalibration also requires an idle resident with no pending transition. For an
unloaded configuration it clears the stored profile. Reload to measure startup
again. Memory responses expose estimates and margins separately; `fits: null`
means the static comparison cannot prove fit. Status reads do not recalibrate.

Errors use `{"error":"message"}`. Invalid input returns 400, failed authentication
401, disallowed origins 403, missing control targets 404, and busy controls 409.
Backend/installation failures reported through HTTP generally return 502.

## ComfyUI

Configure a model-less ComfyUI entry such as `images`; the workflow chooses its
checkpoints and nodes. Open its configured gateway port for the native UI.
Native routes are also available at `/backends/images/…` on the shared API.
The bundled browser bridge sends workflow submissions through shared admission;
uploads, results, UI assets, and WebSockets retain native behavior.

| Request | Purpose |
| --- | --- |
| `POST /backends/images/prompt` with `{"prompt": API_GRAPH}` | Submit an inline ComfyUI API graph. |
| `POST /backends/images/prompt` with `{"workflow":"portrait.json"}` | Submit a saved workflow. |
| `GET /backends/images/workflows` | List saved workflows in the selected native user store. |
| `POST /backends/images/upload/image` | Native multipart upload with an `image` field. |
| `GET /backends/images/history/PROMPT_ID` | Native execution history and outputs. |
| `GET /backends/images/view?filename=IMAGE.png&type=output` | Fetch an output image; native query parameters pass through. |
| `GET /backends/images/queue` | Native queue state. |
| `/backends/images/ws` | Native WebSocket connection. |

Supply exactly one of `prompt` or `workflow`. Other native prompt fields, such
as `client_id`, pass through. Native `/api/prompt` and `/api/workflows` aliases
are supported. Forward `Comfy-User` to select the appropriate native user store.

Saved names are relative JSON paths inside ComfyUI's user workflow store;
arbitrary filesystem paths and escaping symlinks are rejected. No custom
registration UI is required. API-format files are accepted directly. Editor
workflow files are converted using the installed ComfyUI node schemas and
`comfy-cli`; unsupported nodes or lossy conversion are rejected. Export API
format when a custom frontend extension cannot be converted.

Each saved graph is read and converted once before queueing. Editing its source
file later cannot change the waiting request. A returned `prompt_id` acknowledges
submission; ownership remains until native execution finishes. Closing the
browser or WebSocket does not free an unfinished workflow's allocation.

## CLI equivalents

```sh
inference-manager load chat@short --max-model-len 4096
inference-manager offload chat@short --mode sleep-1
inference-manager unload chat@short
inference-manager info --watch
inference-manager info --memory chat images
inference-manager info --recalibrate chat
```

Use `--instance-id` with `offload` or `unload` when multiple instances share a
name. `info --json` exposes the full status response. `info --watch --interval 2`
refreshes it every two seconds without triggering profiling.

For explicit performance measurements, use `inference-manager profile --help` or
`inference-manager benchmark --help`. Evaluation adapters are listed by
`inference-manager eval --help`. Measurement tools use separate environments. Published
[benchmark results](../README.md#benchmarks) are in the README.
