"""Native ComfyUI hooks, imported only by its custom-node loader.

The worker consumes /free flags after execution and performs collection before
its next queue read. Acknowledging that read confirms the release has finished.
"""

import asyncio
import json
import logging
import threading
from pathlib import Path, PurePosixPath, PureWindowsPath

from aiohttp import web
from server import PromptServer

NODE_CLASS_MAPPINGS = {}
WEB_DIRECTORY = "./web"
_conversion_lock = threading.Lock()


# audit: purpose=workflow.resolve; effects=filesystem; role=internal
def workflow_root(server, request):
    try:
        path = server.user_manager.get_request_user_filepath(
            request, "workflows", create_dir=False
        )
    except KeyError as exc:
        raise web.HTTPForbidden(text="unknown ComfyUI user") from exc
    if not path:
        raise web.HTTPForbidden(text="workflow store is unavailable")
    return Path(path).resolve()


# audit: purpose=workflow.resolve; effects=filesystem; role=internal
def workflow_path(root, name):
    if (
        not isinstance(name, str)
        or not name.strip()
        or "\\" in name
        or "\0" in name
        or PurePosixPath(name).is_absolute()
        or PureWindowsPath(name).drive
        or any(part in {"", ".", ".."} for part in name.split("/"))
    ):
        raise web.HTTPBadRequest(
            text="workflow must be a name within the workflow store"
        )
    if not name.endswith(".json"):
        name += ".json"
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise web.HTTPForbidden(text="workflow leaves the selected workflow store")
    return path, name


# audit: purpose=request.prepare; effects=pure; role=internal
def api_graph(graph):
    return (
        isinstance(graph, dict)
        and bool(graph)
        and all(
            isinstance(node, dict)
            and isinstance(node.get("class_type"), str)
            and bool(node["class_type"])
            and isinstance(node.get("inputs"), dict)
            for node in graph.values()
        )
    )


# audit: purpose=workflow.convert; effects=state,unknown; role=adapter
def convert_workflow(workflow, object_info):
    try:
        from comfy_cli.workflow_to_api import convert_ui_to_api
    except ImportError as exc:
        raise web.HTTPServiceUnavailable(
            text="saved editor workflows require comfy-cli 1.20.0 in the ComfyUI runtime"
        ) from exc
    definitions = workflow.get("definitions") or {}
    subgraphs = (
        definitions.get("subgraphs", []) if isinstance(definitions, dict) else None
    )
    if not isinstance(subgraphs, list):
        raise web.HTTPBadRequest(text="invalid saved workflow subgraphs")
    for graph in [workflow, *subgraphs]:
        if (
            not isinstance(graph, dict)
            or not isinstance(graph.get("nodes"), list)
            or any(
                not isinstance(node, dict)
                or not isinstance(node.get("id"), (str, int))
                or not isinstance(node.get("type"), str)
                or not node["type"]
                for node in graph["nodes"]
            )
        ):
            raise web.HTTPBadRequest(text="invalid saved workflow nodes")
        if not isinstance(graph.get("links"), list):
            raise web.HTTPBadRequest(text="invalid saved workflow links")
        node_ids = [str(node["id"]) for node in graph["nodes"]]
        if len(set(node_ids)) != len(node_ids):
            raise web.HTTPBadRequest(text="duplicate saved workflow node IDs")
        link_ids = []
        for link in graph["links"]:
            if graph is workflow:
                valid = isinstance(link, list) and len(link) >= 6
                identifier = link[0] if valid else None
            else:
                valid = (
                    isinstance(link, dict)
                    and {"id", "origin_id", "origin_slot", "target_id", "target_slot"}
                    <= link.keys()
                )
                identifier = link.get("id") if valid else None
            if not valid or type(identifier) is not int:
                raise web.HTTPBadRequest(text="invalid saved workflow link")
            link_ids.append(identifier)
        if len(set(link_ids)) != len(link_ids):
            raise web.HTTPBadRequest(text="duplicate saved workflow link IDs")
    # Conversion may randomize dynamic prompts. Run once, then retain the result.
    diagnostics = []
    handler = logging.Handler(logging.WARNING)
    thread_id = threading.get_ident()
    handler.emit = lambda record: (
        diagnostics.append(record.getMessage()) if record.thread == thread_id else None
    )
    logger = logging.getLogger("comfy_cli.workflow_to_api")
    with _conversion_lock:
        previous_level = logger.level
        logger.setLevel(logging.WARNING)
        logger.addHandler(handler)
        try:
            prompt = convert_ui_to_api(workflow, object_info)
        except Exception as exc:
            raise web.HTTPBadRequest(
                text=f"saved workflow conversion failed: {exc}"
            ) from exc
        finally:
            logger.removeHandler(handler)
            logger.setLevel(previous_level)
    if diagnostics:
        raise web.HTTPBadRequest(
            text="saved workflow conversion would lose data; export API format instead: "
            + "; ".join(diagnostics)
        )
    if not api_graph(prompt) or any(
        node["class_type"] not in object_info for node in prompt.values()
    ):
        raise web.HTTPBadRequest(
            text="saved workflow has missing or unsupported node types"
        )
    return prompt


# audit: purpose=patch.apply,http.route; effects=state; role=internal
def install(server):
    queue = server.prompt_queue
    native_get, native_flags = queue.get, queue.get_flags
    pending = None
    consumed = False

    # audit: purpose=lifecycle.offload; effects=state,unknown; role=callback
    def flags(reset=True):
        nonlocal consumed
        result = native_flags(reset)
        if reset and result.pop("inference_manager_release", False):
            consumed = True
        return result

    # audit: purpose=lifecycle.offload; effects=state,unknown; role=callback
    def get(*args, **kwargs):
        nonlocal pending, consumed
        with queue.mutex:
            if consumed:
                future, pending, consumed = pending, None, False
                if future is not None:
                    server.loop.call_soon_threadsafe(future.set_result, True)
        return native_get(*args, **kwargs)

    queue.get_flags, queue.get = flags, get

    # audit: purpose=lifecycle.offload; effects=network,state,gpu; role=entrypoint
    @server.routes.post("/inference-manager/offload")
    async def release(request):
        nonlocal pending
        payload = await request.json()
        mode = payload.get("mode") if isinstance(payload, dict) else None
        if mode not in {"unload-models", "free-memory"}:
            raise web.HTTPBadRequest(text="unsupported offload mode")
        with queue.mutex:
            running, waiting = queue.get_current_queue()
            if running or waiting or pending is not None:
                raise web.HTTPConflict(
                    text="ComfyUI work or memory release is still running"
                )
            pending = server.loop.create_future()
            completed = pending
            queue.set_flag("unload_models", True)
            queue.set_flag("free_memory", mode == "free-memory")
            queue.set_flag("inference_manager_release", True)
        try:
            await asyncio.wait_for(asyncio.shield(completed), timeout=60)
        except TimeoutError as exc:
            raise web.HTTPGatewayTimeout(
                text="memory release was not confirmed"
            ) from exc
        return web.json_response({"completed": True, "mode": mode})

    # audit: purpose=workflow.resolve; effects=filesystem; role=entrypoint
    @server.routes.get("/inference-manager/workflows")
    async def workflows(request):
        root = workflow_root(server, request)
        entries = []
        for path in sorted(root.rglob("*.json")):
            relative = path.relative_to(root)
            if any(part.startswith(".") for part in relative.parts):
                continue
            if not path.resolve().is_relative_to(root) or not path.is_file():
                continue
            stat = path.stat()
            entries.append(
                {
                    "name": relative.as_posix(),
                    "size": stat.st_size,
                    "modified": int(stat.st_mtime * 1000),
                }
            )
        return web.json_response({"workflows": entries})

    # audit: purpose=workflow.resolve,workflow.convert; effects=filesystem,network,state,unknown; role=entrypoint
    @server.routes.post("/inference-manager/workflows/prepare")
    async def prepare_workflow(request):
        payload = await request.json()
        path, name = workflow_path(
            workflow_root(server, request),
            payload.get("workflow") if isinstance(payload, dict) else None,
        )
        try:
            workflow = json.loads(await asyncio.to_thread(path.read_bytes))
        except (FileNotFoundError, IsADirectoryError) as exc:
            raise web.HTTPNotFound(text="saved workflow not found") from exc
        except (ValueError, UnicodeError) as exc:
            raise web.HTTPBadRequest(text="saved workflow is not valid JSON") from exc
        if not isinstance(workflow, dict):
            raise web.HTTPBadRequest(text="saved workflow must be a JSON object")
        prompt = workflow
        if not api_graph(workflow):
            # Use the native schema route; INPUT_TYPES/V3 details stay native.
            object_info = next(
                (
                    route.handler
                    for route in server.routes
                    if route.method == "GET" and route.path == "/object_info"
                ),
                None,
            )
            if object_info is None:
                raise web.HTTPServiceUnavailable(
                    text="ComfyUI node schemas are unavailable"
                )
            response = await object_info(request)
            if response.status != 200:
                raise web.HTTPServiceUnavailable(
                    text="ComfyUI node schemas are unavailable"
                )
            schemas = json.loads(response.body)
            if not isinstance(schemas, dict):
                raise web.HTTPServiceUnavailable(
                    text="ComfyUI node schemas are invalid"
                )
            prompt = await asyncio.to_thread(convert_workflow, workflow, schemas)
        return web.json_response({"name": name, "workflow": workflow, "prompt": prompt})


install(PromptServer.instance)
