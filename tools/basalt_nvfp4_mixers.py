"""Pack only Flash-Next mixer matrices using the upstream QUASAR NVFP4 lattice."""
import argparse
import shutil
from pathlib import Path

import torch
from quasar.export.nvfp4 import pack
from quasar.quant import FakeQuantizer, QuantConfig
from safetensors import safe_open
from safetensors.torch import save_file


@torch.no_grad()
def convert(source, dest, method="quasar"):
    if method != "quasar":
        raise ValueError("Only QUASAR NVFP4 is supported")
    if dest.exists() or dest.with_suffix(".json").exists():
        raise FileExistsError(dest)
    with safe_open(source, framework="pt", device="cpu") as f:
        weights = {k: f.get_tensor(k) for k in f.keys()}
        metadata = f.metadata()
    keys = [k for k in weights if k.endswith((".mixer.mix_a", ".mixer.mix_b"))]
    if len(keys) != 32:
        raise ValueError("Expected the 16 Flash-Next mixer pairs")
    for key in keys:
        q = FakeQuantizer(QuantConfig(method=method, format="nvfp4")).eval()
        original = weights[key]
        quantized = q(original.bfloat16())
        scale = (q.last_tensor_ref / 448).float()
        codes, scales = pack(quantized, scale)
        groups = codes.reshape(*scales.shape, 8)
        weights[key] = torch.cat([groups, scales.view(torch.uint8).unsqueeze(-1)], -1).flatten(1)
        weights[key + ".scale"] = scale.reshape(1)
    save_file(weights, dest, metadata=metadata)
    shutil.copyfile(source.with_suffix(".json"), dest.with_suffix(".json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["quasar"])
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    convert(args.source, args.destination, args.method)
