"""Pack the Flash-Next mixer pairs as symmetric group-32 INT3 or INT4."""
import argparse
import shutil
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file


def pack(weight, bits):
    grouped = weight.reshape(weight.shape[0], -1, 32)
    limit = (1 << (bits - 1)) - 1
    scale = (np.max(np.abs(grouped), axis=-1) / limit).astype("<f2")
    divisor = np.where(scale == 0, 1, scale).astype(np.float32)
    values = np.clip(np.rint(grouped / divisor[..., None]), -limit, limit)
    codes = (values + limit).astype(np.uint8)
    planes = ((codes[..., None] >> np.arange(bits, dtype=np.uint8)) & 1)
    packed = np.packbits(planes.reshape(*scale.shape, -1), axis=-1, bitorder="little")
    scale_bytes = np.ascontiguousarray(scale).view(np.uint8).reshape(*scale.shape, 2)
    return np.concatenate([packed, scale_bytes], axis=-1).reshape(weight.shape[0], -1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bits", type=int, choices=(3, 4))
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.destination.exists() or args.destination.with_suffix(".json").exists():
        raise FileExistsError(args.destination)
    tensors = load_file(args.source)
    keys = [k for k in tensors if k.endswith((".mixer.mix_a", ".mixer.mix_b"))]
    if len(keys) != 32:
        raise ValueError("Expected 32 Flash-Next mixer matrices")
    for key in keys:
        tensors[f"{key}.int{args.bits}"] = pack(tensors.pop(key), args.bits)
    save_file(tensors, args.destination)
    shutil.copyfile(args.source.with_suffix(".json"), args.destination.with_suffix(".json"))
