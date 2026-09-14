"""Snapshot native ComfyUI graphs before request admission can wait."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from urllib.parse import urlsplit

from .. import BackendPluginError, native_request


# audit: purpose=workflow.resolve; effects=network; role=plugin-hook
def list_workflows(base_url, headers, configuration) -> dict:
    del configuration
    payload = native_request(
        "GET", base_url, "/inference-manager/workflows", headers, timeout=10
    ).json()
    if not isinstance(payload, dict) or not isinstance(payload.get("workflows"), list):
        raise BackendPluginError("ComfyUI returned an invalid workflow listing")
    return payload


# audit: purpose=request.prepare,workflow.resolve; effects=network; role=plugin-hook
def prepare_native_request(
    method, path, payload, base_url, headers, configuration
) -> dict:
    del configuration
    route = urlsplit(path).path.removeprefix("/api")
    if method.upper() != "POST" or route != "/prompt":
        return deepcopy(payload)
    if not isinstance(payload, Mapping):
        raise BackendPluginError("ComfyUI prompt body must be a JSON object")
    if ("prompt" in payload) == ("workflow" in payload):
        raise BackendPluginError("provide exactly one of prompt or workflow")
    prepared = deepcopy(dict(payload))
    if "prompt" in prepared:
        _validate_prompt(prepared["prompt"])
        return prepared
    name = prepared.pop("workflow")
    if not isinstance(name, str) or not name.strip():
        raise BackendPluginError("workflow must be a saved workflow name")
    snapshot = native_request(
        "POST", base_url, "/inference-manager/workflows/prepare", headers,
        json={"workflow": name},
        timeout=60,
    ).json()
    if not isinstance(snapshot, dict) or not isinstance(snapshot.get("workflow"), dict):
        raise BackendPluginError("ComfyUI returned an invalid workflow snapshot")
    _validate_prompt(snapshot.get("prompt"))
    prepared["prompt"] = snapshot["prompt"]
    extra = prepared.setdefault("extra_data", {})
    if not isinstance(extra, dict):
        raise BackendPluginError("extra_data must be a JSON object")
    png = extra.setdefault("extra_pnginfo", {})
    if not isinstance(png, dict):
        raise BackendPluginError("extra_data.extra_pnginfo must be a JSON object")
    png.setdefault("workflow", snapshot["workflow"])
    return prepared


# audit: purpose=request.prepare; effects=pure; role=internal
def _validate_prompt(prompt) -> None:
    if (
        not isinstance(prompt, dict)
        or not prompt
        or any(
            not isinstance(node, dict)
            or not isinstance(node.get("class_type"), str)
            or not node["class_type"]
            or not isinstance(node.get("inputs"), dict)
            for node in prompt.values()
        )
    ):
        raise BackendPluginError("prompt must contain a non-empty ComfyUI API graph")
