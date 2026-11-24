#!/usr/bin/env python3
"""Read-only source inventory. Never imports CUDA, modifies packages or launches a GPU.

An adapter match is not proof of activation, runtime use or complete protection.
Binary code and inline/device descriptor construction remain explicitly unknown.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

ROOTS = ('flashinfer', 'triton/backends/nvidia', 'vllm', 'nvidia_cutlass_dsl')
SUFFIXES = {'.py', '.c', '.cpp', '.h', '.hpp', '.cu', '.cuh'}
PATTERNS = {
    'host_encode': re.compile(r'\b(?:_?cuTensorMapEncode(?:Tiled|Im2col(?:Wide)?))\s*\)?\s*\('),
    'dsl_construction': re.compile(r'\bmake_(?:tiled|im2col)_tma_atom\s*\('),
    'device_update': re.compile(r'tensormap\.replace|\bupdate_tma_descriptor\s*\('),
}
ADAPTERS = {
    'triton/backends/nvidia/driver.c': 'triton (tiled + im2col)',
    'flashinfer/data/csrc/xqa/tensorMap.cpp': 'flashinfer (SM90 XQA source only)',
    'flashinfer/data/cutlass/include/cute/atom/copy_traits_sm90_tma.hpp': 'cutlass (tiled)',
    'flashinfer/data/cutlass/include/cute/atom/copy_traits_sm90_im2col.hpp': 'cutlass (im2col)',
}


def inventory(site):
    records, binaries = [], []
    for root in ROOTS:
        for path in sorted((site / root).rglob('*')):
            if not path.is_file() or path.is_symlink():
                continue
            relative = path.relative_to(site).as_posix()
            if '.so' in path.suffixes or path.suffix in {'.cubin', '.fatbin', '.a'}:
                binaries.append(relative)
            if path.suffix not in SUFFIXES:
                continue
            # CUDA SDK declarations are not implementation call sites.
            if path.name in {'cuda.h', 'cudaTypedefs.h', 'generated_cuda_meta.h',
                             'cupti_driver_cbid.h'}:
                continue
            source = path.read_text(errors='replace')
            hits = {name: len(pattern.findall(source)) for name, pattern in PATTERNS.items()}
            hits = {name: count for name, count in hits.items() if count}
            if hits:
                records.append(dict(path=relative, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                    matches=hits, adapter=ADAPTERS.get(relative),
                                    runtime_coverage='unknown'))
    return {'scope': 'static source candidates, including definitions/comments; not live coverage',
            'missing_roots': [root for root in ROOTS if not (site / root).is_dir()],
            'sources': records, 'opaque_binaries': binaries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--site-packages', type=Path, required=True)
    args = parser.parse_args()
    if not (args.site_packages / 'vllm').is_dir():
        parser.error('--site-packages must contain the installed vllm package')
    print(json.dumps(inventory(args.site_packages), indent=2))


if __name__ == '__main__':
    main()
