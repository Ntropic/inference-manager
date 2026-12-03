from __future__ import annotations

import base64
import io
import json
import subprocess
import sys
import threading
from pathlib import Path
from urllib.parse import unquote_to_bytes

import requests


_LOCK = threading.Lock()
_ENCODERS: dict[str, tuple[object, object]] = {}
_MAX_IMAGE_BYTES = 32 * 1024 * 1024
_INKLING_WORKER: tuple[str, subprocess.Popen] | None = None


# audit: purpose=request.prepare; effects=network; role=internal
def _read_image(url: str) -> bytes:
    if url.startswith("data:image/"):
        try:
            header, data = url.split(",", 1)
            raw = (
                base64.b64decode(data, validate=True)
                if ";base64" in header
                else unquote_to_bytes(data)
            )
        except (ValueError, base64.binascii.Error) as exc:
            raise ValueError("invalid image data URL") from exc
    elif url.startswith(("http://", "https://")):
        try:
            response = requests.get(url, stream=True, timeout=30)
            response.raise_for_status()
            raw = bytearray()
            for chunk in response.iter_content(65536):
                raw.extend(chunk)
                if len(raw) > _MAX_IMAGE_BYTES:
                    raise ValueError("image exceeds 32 MiB")
            raw = bytes(raw)
        except requests.RequestException as exc:
            raise ValueError(f"could not fetch image: {exc}") from exc
    else:
        raise ValueError("CPU vision accepts HTTP(S) and data image URLs")
    if len(raw) > _MAX_IMAGE_BYTES:
        raise ValueError("image exceeds 32 MiB")
    return raw


# audit: purpose=model.resolve; effects=filesystem,state; role=internal
def _load_encoder(model_path: str):
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig, AutoProcessor, Qwen3_5VisionModel

    path = Path(model_path)
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    if getattr(config.vision_config, "deepstack_visual_indexes", []):
        raise ValueError("CPU vision does not support Qwen DeepStack checkpoints")

    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        model = Qwen3_5VisionModel(config.vision_config)
    finally:
        torch.set_default_dtype(previous_dtype)

    index_path = path / "model.safetensors.index.json"
    files = {"model.safetensors"}
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        files = {
            filename
            for key, filename in index["weight_map"].items()
            if key.startswith("model.visual.")
        }
    state = {}
    for filename in files:
        with safe_open(path / filename, framework="pt", device="cpu") as weights:
            state.update(
                (key.removeprefix("model.visual."), weights.get_tensor(key))
                for key in weights.keys()
                if key.startswith("model.visual.")
            )
    model.load_state_dict(state, strict=True, assign=True)
    processor = AutoProcessor.from_pretrained(
        path, local_files_only=True
    ).image_processor
    return model.eval(), processor


# audit: purpose=data.transform; effects=gpu; role=internal
def _encode_tensor(tensor) -> str:
    import torch

    output = io.BytesIO()
    torch.save(tensor.detach().cpu().contiguous(), output)
    return base64.b64encode(output.getvalue()).decode("ascii")


# audit: purpose=request.prepare; effects=filesystem,network,state; role=adapter
def _inkling_image(model_path: str, raw: bytes) -> str:
    global _INKLING_WORKER
    from inference_manager.config import config_environment, find_config_dir
    from inference_manager.runtime import python_executable, runtime_environment

    config_dir = find_config_dir()
    env = config_environment(config_dir)
    env = runtime_environment(sys.modules[__package__], config_dir, env)
    runtime = Path(env["INFERENCE_MANAGER_VLLM_RUNTIME_DIR"])
    if _INKLING_WORKER is None or _INKLING_WORKER[0] != model_path or _INKLING_WORKER[1].poll() is not None:
        if _INKLING_WORKER is not None and _INKLING_WORKER[1].poll() is None:
            _INKLING_WORKER[1].terminate()
        env["CUDA_VISIBLE_DEVICES"] = ""
        worker = subprocess.Popen(
            [str(python_executable(runtime)), str(Path(__file__).with_name("inkling_vision_worker.py")), model_path],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env,
        )
        _INKLING_WORKER = (model_path, worker)
    worker = _INKLING_WORKER[1]
    assert worker.stdin is not None and worker.stdout is not None
    worker.stdin.write(json.dumps(base64.b64encode(raw).decode()) + "\n")
    worker.stdin.flush()
    line = worker.stdout.readline()
    if not line:
        raise RuntimeError(f"Inkling CPU vision worker exited ({worker.poll()})")
    response = json.loads(line)
    if "error" in response:
        raise ValueError(f"Inkling CPU vision failed: {response['error']}")
    return response["embedding"]


# audit: purpose=request.prepare; effects=filesystem,network,process; role=shared-helper
def encode_image(model_path: str, url: str) -> dict[str, str] | str:
    path = Path(model_path)
    if not path.is_dir():
        from huggingface_hub import snapshot_download
        path = Path(snapshot_download(model_path, local_files_only=True))
    config = json.loads((path / "config.json").read_text())
    raw = _read_image(url)
    if str(config.get("model_type", "")).startswith("inkling2"):
        with _LOCK:
            return _inkling_image(str(path), raw)

    import torch
    from PIL import Image

    try:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except OSError as exc:
        raise ValueError(f"invalid image: {exc}") from exc

    # ponytail: one CPU encoder lock; use a worker pool if image throughput matters.
    with _LOCK:
        if str(path) not in _ENCODERS:
            _ENCODERS[str(path)] = _load_encoder(str(path))
        model, processor = _ENCODERS[str(path)]
        inputs = processor(images=[image], return_tensors="pt")
        with torch.inference_mode():
            output = model(
                inputs["pixel_values"].to(dtype=next(model.parameters()).dtype),
                grid_thw=inputs["image_grid_thw"],
                return_dict=True,
            )
    return {
        "image_embeds": _encode_tensor(output.pooler_output),
        "image_grid_thw": _encode_tensor(inputs["image_grid_thw"].squeeze(0)),
    }
