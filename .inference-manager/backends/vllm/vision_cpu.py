from __future__ import annotations

import base64
import io
import json
import threading
from pathlib import Path
from urllib.parse import unquote_to_bytes

import requests


_LOCK = threading.Lock()
_ENCODERS: dict[str, tuple[object, object]] = {}
_MAX_IMAGE_BYTES = 32 * 1024 * 1024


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
def encode_image(model_path: str, url: str) -> dict[str, str]:
    import torch
    from PIL import Image

    try:
        image = Image.open(io.BytesIO(_read_image(url))).convert("RGB")
    except OSError as exc:
        raise ValueError(f"invalid image: {exc}") from exc

    # ponytail: one CPU encoder lock; use a worker pool if image throughput matters.
    with _LOCK:
        if model_path not in _ENCODERS:
            _ENCODERS[model_path] = _load_encoder(model_path)
        model, processor = _ENCODERS[model_path]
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
