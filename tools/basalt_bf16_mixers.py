"""Write a Flash-Next loop adapter with only its mixer projection pairs in BF16."""

import argparse
from pathlib import Path
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def convert(source: Path, destination: Path) -> None:
    config = source.with_suffix(".json")
    if not config.is_file() or destination.exists() or destination.with_suffix(".json").exists():
        raise ValueError("Supply the original adapter and sidecar, and a fresh output path")
    with safe_open(source, framework="pt", device="cpu") as checkpoint:
        metadata = checkpoint.metadata()
        tensors = {key: checkpoint.get_tensor(key) for key in checkpoint.keys()}
    pairs = [key[:-5] for key in tensors if key.endswith(".mixer.mix_a")]
    if not pairs or {key[:-5] for key in tensors if key.endswith(".mixer.mix_b")} != set(pairs):
        raise ValueError("Expected matched mixer projection pairs")
    for prefix in pairs:
        for suffix in ("mix_a", "mix_b"):
            key = prefix + suffix
            tensors[key] = tensors[key].to(torch.bfloat16)
    save_file(tensors, destination, metadata=metadata)
    shutil.copyfile(config, destination.with_suffix(".json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    convert(args.source, args.destination)
