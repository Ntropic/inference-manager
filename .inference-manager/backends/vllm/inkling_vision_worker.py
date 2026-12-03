"""CPU-only Inkling2 vision encoder, running in the vLLM runtime."""
from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from safetensors import safe_open
from transformers import Inkling2ImageProcessor, Inkling2VisionConfig, Inkling2VisionModel


# audit: purpose=data.transform; effects=pure; role=internal
def _vision_key(key: str) -> str:
    key = key.removeprefix("model.visual.")
    for source, target in (
        ("backbone.embeddings.", "embeddings."),
        ("backbone.ln_pre.", "pre_layernorm."),
        ("backbone.layers.", "layers."),
        ("proj_in.", "merger.linear_1."),
        ("proj_out.", "merger.linear_2."),
        (".ln_1.", ".layernorm_before."),
        (".ln_2.", ".layernorm_after."),
        (".mlp.c_fc.", ".mlp.fc1."),
        (".mlp.c_proj.", ".mlp.fc2."),
        (".ls_1.gamma", ".lambda_1"),
        (".ls_2.gamma", ".lambda_2"),
    ):
        key = key.replace(source, target)
    if key == "embeddings.position_embedding":
        key += ".weight"
    return key


# audit: purpose=model.resolve; effects=filesystem,state; role=internal
def load_encoder(path: Path):
    config = json.loads((path / "config.json").read_text())
    vision_config = Inkling2VisionConfig(**config["vision_config"])
    with torch.device("meta"):
        model = Inkling2VisionModel(vision_config)
    model.rotary_emb = type(model.rotary_emb)(vision_config)
    index = json.loads((path / "model.safetensors.index.json").read_text())
    files = {value for key, value in index["weight_map"].items() if key.startswith("model.visual.")}
    state = {}
    for filename in files:
        with safe_open(path / filename, framework="pt", device="cpu") as weights:
            state.update((_vision_key(key), weights.get_tensor(key)) for key in weights.keys()
                         if key.startswith("model.visual."))
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval(), Inkling2ImageProcessor()


# audit: purpose=request.prepare; effects=filesystem,terminal; role=entrypoint
def main():
    model, processor = load_encoder(Path(sys.argv[1]))
    for line in sys.stdin:
        try:
            image = Image.open(io.BytesIO(base64.b64decode(json.loads(line), validate=True)))
            inputs = processor(images=[image], return_tensors="pt")
            with torch.inference_mode():
                output = model(**inputs).pooler_output
            result = io.BytesIO()
            torch.save(output.detach().cpu().contiguous(), result)
            print(json.dumps({"embedding": base64.b64encode(result.getvalue()).decode()}), flush=True)
        except Exception as exc:
            print(json.dumps({"error": str(exc)}), flush=True)


if __name__ == "__main__":
    main()
