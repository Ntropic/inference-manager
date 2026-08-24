#!/usr/bin/env python3
"""Isolated validation for the SM12x native NVFP4 attention module.

GPU stages run in a fresh process, require an unloaded vLLM backend, and prove
that the native entry point ran by checking its launch counters.  There is no
fallback path in this program.
"""

from __future__ import annotations

import argparse
import datetime
import importlib.metadata
import json
import math
import os
import runpy
import signal
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence


MODULE_NAME = "nvfp4_native_attention_sm120"
A4Q_MODULE_NAME = "nvfp4_a4q_sm120"
EXPORTS = (
    "prefill",
    "decode",
    "get_launch_counters",
    "reset_launch_counters",
)
PAGE_SIZE = 32
NUM_Q_HEADS = 24
NUM_KV_HEADS = 4
HEAD_DIM = 256
DECODE_SPLITS = 64
SF_COLS = HEAD_DIM // 16
DATA_COLS = HEAD_DIM // 2
K_SCALE = 0.75
V_SCALE = 1.25
CASE_SEED = 0
GPU_STAGE_TIMEOUTS = {
    "compile": 600.0,
    "smoke": 30.0,
    "memcheck": 300.0,
    "synccheck": 300.0,
    "diagnostic": 30.0,
    "correctness": 900.0,
    "bench": 900.0,
}
SANITIZER_STAGES = frozenset(("memcheck", "synccheck"))
BASELINE_WORKSPACE_BYTES = 394 * 1024 * 1024
QUALITY_CASES = (
    ("prefill_page_minus", "prefill", (16,), (31,)),
    ("prefill_page", "prefill", (32,), (32,)),
    ("prefill_ragged_page_plus", "prefill", (2, 17), (33, 65)),
    ("prefill_q4096", "prefill", (4096,), (4096,)),
    ("prefill_kv16k", "prefill", (16,), (16384,)),
    ("decode_page_minus", "decode", (1,), (31,)),
    ("decode_page", "decode", (1,), (32,)),
    ("decode_ragged_page_plus", "decode", (1, 1, 1), (33, 65, 97)),
    ("decode_kv16k", "decode", (1,), (16384,)),
)
PERFORMANCE_CASES = (
    ("prefill_c1_short", "prefill", (128,), (512,)),
    ("prefill_c4_short", "prefill", (128,) * 4, (512,) * 4),
    ("prefill_c1_long", "prefill", (512,), (8192,)),
    ("prefill_c4_long", "prefill", (128,) * 4, (8192,) * 4),
    ("decode_c1_short", "decode", (1,), (512,)),
    ("decode_c4_short", "decode", (1,) * 4, (512,) * 4),
    ("decode_c1_long", "decode", (1,), (16384,)),
    ("decode_c4_long", "decode", (1,) * 4, (16384,) * 4),
)
A4Q_QUALITY_CASES = (
    ("prefill_q16_kv31", "prefill", (16,), (31,)),
    ("prefill_q32_kv32", "prefill", (32,), (32,)),
    (
        "prefill_c4_ragged",
        "prefill",
        (1, 2, 17, 33),
        (31, 32, 33, 65),
    ),
    ("prefill_q4096_kv4096", "prefill", (4096,), (4096,)),
    ("prefill_q16_kv16384", "prefill", (16,), (16384,)),
)
A4Q_PERFORMANCE_CASES = tuple(
    (
        f"prefill_c{concurrency}_q{q_len}_kv{kv_len}",
        "prefill",
        (q_len,) * concurrency,
        (kv_len,) * concurrency,
    )
    for concurrency in (1, 4)
    for q_len in (128, 512)
    for kv_len in (512, 8192)
)
# ponytail: synthetic tensors do not cover vLLM's combined-cache view strides;
# the model-level integration gate must exercise those strides before promotion.
SPECIALIZATION_FIELDS = {
    "module": MODULE_NAME,
    "q_dtype": "bfloat16",
    "o_dtype": "bfloat16",
    "kv_dtype": "uint8",
    "sf_dtype": "float8_e4m3fn",
    "index_dtype": "int32",
    "layout": "HND",
    "head_dim": HEAD_DIM,
    "num_q_heads": NUM_Q_HEADS,
    "num_kv_heads": NUM_KV_HEADS,
    "gqa_ratio": NUM_Q_HEADS // NUM_KV_HEADS,
    "page_size": PAGE_SIZE,
    "decode_splits": DECODE_SPLITS,
    "causal": True,
}


class ValidationError(RuntimeError):
    pass


def specialization_identity(capability: tuple[int, int], **overrides: Any) -> str:
    if capability != (12, 0):
        raise ValidationError(f"native kernel requires SM120, got SM{capability[0]}{capability[1]}")
    unknown = set(overrides) - set(SPECIALIZATION_FIELDS)
    if unknown:
        raise ValidationError(f"unknown specialization fields: {sorted(unknown)}")
    actual = {**SPECIALIZATION_FIELDS, **overrides}
    differences = {
        key: (SPECIALIZATION_FIELDS[key], actual.get(key))
        for key in SPECIALIZATION_FIELDS
        if actual.get(key) != SPECIALIZATION_FIELDS[key]
    }
    if differences:
        raise ValidationError(f"unsupported specialization: {differences}")
    return (
        f"{MODULE_NAME}:sm{capability[0]}{capability[1]}:bf16-u8-e4m3:i32:"
        f"hnd:d{HEAD_DIM}:h{NUM_Q_HEADS}/{NUM_KV_HEADS}:p{PAGE_SIZE}:causal"
    )


def normalize_counters(value: Any) -> tuple[int, int]:
    try:
        counters = tuple(int(item) for item in value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"launch counters are not an integer array: {value!r}") from exc
    if len(counters) != 2 or min(counters) < 0:
        raise ValidationError(f"launch counters must be [prefill, decode], got {counters!r}")
    return counters


def require_native_launch(
    before: Any,
    after: Any,
    operation: str,
    expected_calls: int = 1,
) -> None:
    if operation not in ("prefill", "decode") or expected_calls < 1:
        raise ValueError("invalid launch-counter expectation")
    previous = normalize_counters(before)
    current = normalize_counters(after)
    expected = list(previous)
    expected[0 if operation == "prefill" else 1] += expected_calls
    if current != tuple(expected):
        raise ValidationError(
            f"native {operation} did not run exactly {expected_calls} time(s): "
            f"before={previous}, after={current}; fallback is forbidden"
        )


def require_a4q_launch(before: Any, after: Any, expected_calls: int = 1) -> None:
    try:
        previous = int(before)
        current = int(after)
    except (TypeError, ValueError) as exc:
        raise ValidationError("A4Q native_prefill_calls is not an integer") from exc
    if expected_calls < 1 or current != previous + expected_calls:
        raise ValidationError(
            f"A4Q native prefill did not run exactly {expected_calls} time(s): "
            f"before={previous}, after={current}; fallback is forbidden"
        )


def v_scale_storage_coords(token: int, sf_col: int) -> tuple[int, int]:
    if not 0 <= token < PAGE_SIZE or not 0 <= sf_col < SF_COLS:
        raise ValueError("V-scale coordinate is outside one specialization page")
    groups = SF_COLS // 4
    return (token & ~3) + sf_col // groups, (sf_col % groups) * 4 + token % 4


def scale_flat_offset(
    page: int,
    head: int,
    token: int,
    sf_col: int,
    *,
    value: bool,
) -> int:
    if page < 0 or not 0 <= head < NUM_KV_HEADS:
        raise ValueError("invalid page/head")
    row, col = v_scale_storage_coords(token, sf_col) if value else (token, sf_col)
    return ((page * NUM_KV_HEADS + head) * PAGE_SIZE + row) * SF_COLS + col


def validate_page_metadata(
    q_indptr: Sequence[int],
    kv_indptr: Sequence[int],
    kv_indices: Sequence[int],
    kv_last_page_len: Sequence[int],
) -> None:
    if len(q_indptr) != len(kv_indptr) or len(q_indptr) != len(kv_last_page_len) + 1:
        raise ValidationError("indptr and last-page arrays disagree on batch size")
    if not q_indptr or q_indptr[0] != 0 or kv_indptr[0] != 0:
        raise ValidationError("indptr arrays must start at zero")
    if any(a >= b for a, b in zip(q_indptr, q_indptr[1:])):
        raise ValidationError("each request must contain at least one query token")
    if any(a >= b for a, b in zip(kv_indptr, kv_indptr[1:])):
        raise ValidationError("each request must contain at least one KV page")
    if kv_indptr[-1] != len(kv_indices):
        raise ValidationError("kv_indptr does not cover kv_indices")
    if any(index < 0 for index in kv_indices):
        raise ValidationError("KV page indices must be non-negative")
    if any(not 1 <= length <= PAGE_SIZE for length in kv_last_page_len):
        raise ValidationError(f"last-page lengths must be in [1, {PAGE_SIZE}]")


def cpu_self_check() -> dict[str, Any]:
    seen: set[tuple[int, int]] = set()
    for token in range(PAGE_SIZE):
        for sf_col in range(SF_COLS):
            physical = v_scale_storage_coords(token, sf_col)
            if physical in seen:
                raise ValidationError(f"V-scale swizzle aliases {physical}")
            seen.add(physical)
    if len(seen) != PAGE_SIZE * SF_COLS:
        raise ValidationError("V-scale swizzle is not bijective")

    last = scale_flat_offset(0, NUM_KV_HEADS - 1, PAGE_SIZE - 1, SF_COLS - 1, value=False)
    first = scale_flat_offset(1, 0, 0, 0, value=False)
    if first - last != 1:
        raise ValidationError("linear K scales cross a page boundary incorrectly")
    for page in range(3):
        offsets = {
            scale_flat_offset(page, head, token, col, value=True)
            for head in range(NUM_KV_HEADS)
            for token in range(PAGE_SIZE)
            for col in range(SF_COLS)
        }
        base = page * NUM_KV_HEADS * PAGE_SIZE * SF_COLS
        if offsets != set(range(base, base + NUM_KV_HEADS * PAGE_SIZE * SF_COLS)):
            raise ValidationError(f"V-scale swizzle escapes page {page}")

    atom = {
        (
            lane // 4 + (8 if register >= 2 else 0),
            (lane & 3) * 2 + (register & 1),
        )
        for lane in range(32)
        for register in range(4)
    }
    if atom != {(row, col) for row in range(16) for col in range(8)}:
        raise ValidationError("native m16n8 accumulator mapping is not bijective")
    decode_outputs = {
        (dim_group * 16 + row, head)
        for dim_group in range(HEAD_DIM // 16)
        for row, head in atom
        if head < NUM_Q_HEADS // NUM_KV_HEADS
    }
    if len(decode_outputs) != HEAD_DIM * (NUM_Q_HEADS // NUM_KV_HEADS):
        raise ValidationError("flipped decode PV mapping aliases output coordinates")
    prefill_outputs = {
        (row_group * 8 + col, dim_group * 16 + row)
        for row_group in range(6)
        for dim_group in range(HEAD_DIM // 16)
        for row, col in atom
    }
    if len(prefill_outputs) != 48 * HEAD_DIM:
        raise ValidationError("flipped BlockQ8 prefill mapping aliases output coordinates")

    validate_page_metadata([0, 31, 64], [0, 1, 3], [2, 0, 5], [31, 1])
    root = Path(__file__).resolve().parents[1]
    patch = runpy.run_path(str(root / "monkey-patches" / f"{MODULE_NAME}.py"))
    manifest = json.loads(
        (root / "monkey-patches" / MODULE_NAME / "manifest.json").read_text()
    )
    if patch["DECODE_SPLITS"] != DECODE_SPLITS:
        raise ValidationError("Python router and validation split counts differ")
    expected_decode_buffers = ("split_counts", "partial_out", "partial_lse")
    if tuple(patch["DECODE_ABI"])[8:11] != expected_decode_buffers:
        raise ValidationError("Python decode ABI does not contain split/scratch arguments")
    if tuple(manifest["abi"]["decode"])[8:11] != expected_decode_buffers:
        raise ValidationError("manifest decode ABI does not contain split/scratch arguments")
    if manifest.get("decode_scratch") != {
        "owner": "caller",
        "dtype": "float32",
        "splits": DECODE_SPLITS,
        "partial_out": "[batch,24,64,256]",
        "partial_lse": "[batch,24,64]",
    }:
        raise ValidationError("manifest decode scratch contract is not exact")
    if max(max(q_lens) for _, _, q_lens, _ in QUALITY_CASES) != 4096 or max(
        max(kv_lens) for _, _, _, kv_lens in QUALITY_CASES
    ) != 16384:
        raise ValidationError("quality matrix lost its Q4096/KV16K coverage")
    if {
        (phase, len(q_lens)) for _, phase, q_lens, _ in PERFORMANCE_CASES
    } != {("prefill", 1), ("prefill", 4), ("decode", 1), ("decode", 4)}:
        raise ValidationError("performance matrix must cover concurrency 1/4 per phase")
    if [(q, kv) for _, _, q, kv in A4Q_QUALITY_CASES] != [
        ((16,), (31,)),
        ((32,), (32,)),
        ((1, 2, 17, 33), (31, 32, 33, 65)),
        ((4096,), (4096,)),
        ((16,), (16384,)),
    ]:
        raise ValidationError("A4Q quality matrix changed")
    if {
        (len(q_lens), q_lens[0], kv_lens[0])
        for _, _, q_lens, kv_lens in A4Q_PERFORMANCE_CASES
    } != {
        (concurrency, q_len, kv_len)
        for concurrency in (1, 4)
        for q_len in (128, 512)
        for kv_len in (512, 8192)
    }:
        raise ValidationError("A4Q performance matrix is not the full cross-product")
    quality_probe = {
        "native": {"cases": {"probe": {"phase": "decode", "rmse": 1.05}}},
        "current_nvfp4": {"cases": {"probe": {"phase": "decode", "rmse": 1.0}}},
    }
    performance_probe = {
        "native": {"cases": {"probe": {"phase": "decode", "tokens_per_second": 90}}},
        "current_nvfp4": {
            "cases": {"probe": {"phase": "decode", "tokens_per_second": 80}}
        },
        "fp8": {"cases": {"probe": {"phase": "decode", "tokens_per_second": 100}}},
    }
    combine_quality(quality_probe)
    combine_performance(performance_probe)
    a4q_probe_metadata = {"seed": CASE_SEED, "k_scale": 1.0, "v_scale": 1.0}
    combine_a4q_quality(
        {
            "a4q": {"cases": {"probe": {
                **a4q_probe_metadata, "rmse": 1.05, "kernel_rmse": 1.05,
                "q_quantization_rmse": 0.1, "total_cosine": 0.99,
            }}},
            "current_nvfp4": {"cases": {"probe": {
                **a4q_probe_metadata, "rmse": 1.0,
            }}},
            "fp8": {"cases": {"probe": {
                **a4q_probe_metadata, "rmse": 0.9,
            }}},
        }
    )
    combine_a4q_performance(
        {
            "a4q": {"cases": {"probe": {
                **a4q_probe_metadata, "tokens_per_second": 90,
            }}},
            "current_nvfp4": {"cases": {"probe": {
                **a4q_probe_metadata, "tokens_per_second": 80,
            }}},
            "fp8": {"cases": {"probe": {
                **a4q_probe_metadata, "tokens_per_second": 100,
            }}},
        }
    )
    if "CUDA_LAUNCH_BLOCKING" in child_environment(
        {"CUDA_LAUNCH_BLOCKING": "1"}, launch_blocking=False
    ):
        raise ValidationError("performance children must not force launch blocking")
    return {
        "status": "ok",
        "stage": "cpu",
        "v_scale_coordinates": len(seen),
        "page_size": PAGE_SIZE,
        "decode_splits": DECODE_SPLITS,
        "quality_cases": len(QUALITY_CASES),
        "performance_cases": len(PERFORMANCE_CASES),
        "a4q_quality_cases": len(A4Q_QUALITY_CASES),
        "a4q_performance_cases": len(A4Q_PERFORMANCE_CASES),
        "native_output_coordinates": len(decode_outputs) + len(prefill_outputs),
    }


def child_environment(
    source: dict[str, str] | None = None, *, launch_blocking: bool = True
) -> dict[str, str]:
    env = dict(os.environ if source is None else source)
    env.update(
        {
            "PYTORCH_NO_CUDA_MEMORY_CACHING": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "_NVFP4_VALIDATION_CHILD": "1",
        }
    )
    if launch_blocking:
        env["CUDA_LAUNCH_BLOCKING"] = "1"
    else:
        env.pop("CUDA_LAUNCH_BLOCKING", None)
    return env


def run_process_group(
    command: list[str],
    timeout: float,
    env: dict[str, str],
) -> str:
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        os.killpg(process.pid, signal.SIGKILL)
        stdout, stderr = process.communicate()
        raise ValidationError(
            f"isolated stage timed out after {timeout:g}s; process group killed; no retry\n"
            f"{stderr.strip()}"
        ) from exc
    if process.returncode:
        raise ValidationError(
            f"isolated stage exited {process.returncode}\n{stderr.strip()}\n{stdout.strip()}"
        )
    return stdout.strip()


def backend_must_be_unloaded(root: Path) -> None:
    status_path = root / "run" / "backend-status.json"
    try:
        status = json.loads(status_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValidationError(f"cannot prove backend is unloaded: {status_path}") from exc
    if status.get("state") != "unloaded" or status.get("pid") is not None:
        raise ValidationError(
            f"refusing GPU validation while backend is active: "
            f"state={status.get('state')!r}, pid={status.get('pid')!r}"
        )


def gpu_health() -> str:
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,uuid",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    if completed.returncode or not completed.stdout.strip():
        raise ValidationError(f"GPU health check failed: {completed.stderr.strip()}")
    return completed.stdout.strip()


def kernel_gpu_errors(since: datetime.datetime) -> str:
    completed = subprocess.run(
        [
            "journalctl",
            "--dmesg",
            "--since",
            since.isoformat(),
            "--output=cat",
            "--no-pager",
        ],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    if completed.returncode:
        raise ValidationError(
            f"cannot inspect kernel health after GPU validation: {completed.stderr.strip()}"
        )
    errors = [
        line
        for line in completed.stdout.splitlines()
        if any(marker in line.lower() for marker in ("xid", "nvrm", "fallen off the bus"))
    ]
    return "\n".join(errors)


def require_library(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_file() or resolved.name != f"{MODULE_NAME}.so":
        raise ValidationError(
            f"--library must name the exact {MODULE_NAME}.so artifact, got {resolved}"
        )
    return resolved


def load_module(library: Path) -> Any:
    import tvm_ffi

    module = tvm_ffi.load_module(library)
    missing = [name for name in EXPORTS if not module.implements_function(name)]
    if missing:
        raise ValidationError(f"{library} is missing required exports: {missing}")
    for name in EXPORTS:
        if not callable(module.get_function(name)):
            raise ValidationError(f"{library}:{name} is not callable")
    return module


def _torch_metadata(torch: Any, q_lens: Sequence[int], kv_lens: Sequence[int], device: Any):
    q_indptr = [0]
    kv_indptr = [0]
    indices: list[int] = []
    last_page_len: list[int] = []
    for q_len, kv_len in zip(q_lens, kv_lens, strict=True):
        q_indptr.append(q_indptr[-1] + q_len)
        pages = math.ceil(kv_len / PAGE_SIZE)
        kv_indptr.append(kv_indptr[-1] + pages)
        indices.extend(range(len(indices), len(indices) + pages))
        last_page_len.append((kv_len - 1) % PAGE_SIZE + 1)
    validate_page_metadata(q_indptr, kv_indptr, indices, last_page_len)
    return tuple(
        torch.tensor(value, dtype=torch.int32, device=device)
        for value in (q_indptr, kv_indptr, indices, last_page_len)
    )


def _swizzle_v_scales(torch: Any, linear: Any) -> Any:
    storage = torch.empty_like(linear)
    for token in range(PAGE_SIZE):
        for col in range(SF_COLS):
            row, physical_col = v_scale_storage_coords(token, col)
            storage[:, :, row, physical_col] = linear[:, :, token, col]
    return storage


def _unswizzle_v_scales(torch: Any, storage: Any) -> Any:
    linear = torch.empty_like(storage)
    for token in range(PAGE_SIZE):
        for col in range(SF_COLS):
            row, physical_col = v_scale_storage_coords(token, col)
            linear[:, :, token, col] = storage[:, :, row, physical_col]
    return linear


def make_case(torch: Any, q_lens: Sequence[int], kv_lens: Sequence[int], *, zeros: bool):
    device = torch.device("cuda:0")
    generator = torch.Generator(device=device).manual_seed(CASE_SEED)
    q_indptr, kv_indptr, kv_indices, last_page_len = _torch_metadata(
        torch, q_lens, kv_lens, device
    )
    target = math.ceil(
        2 * torch.cuda.get_device_properties(device).multi_processor_count
        / (len(kv_lens) * NUM_KV_HEADS)
    )
    split_counts = torch.tensor(
        [
            min(DECODE_SPLITS, target, max(1, math.ceil(kv_len / 256)))
            for kv_len in kv_lens
        ],
        dtype=torch.int32,
        device=device,
    )
    pages = int(kv_indices.numel())
    if not zeros:
        kv_indices.copy_(torch.randperm(pages, device=device, generator=generator))
    q_shape = (sum(q_lens), NUM_Q_HEADS, HEAD_DIM)
    data_shape = (pages, NUM_KV_HEADS, PAGE_SIZE, DATA_COLS)
    sf_shape = (pages, NUM_KV_HEADS, PAGE_SIZE, SF_COLS)
    q = torch.zeros(q_shape, dtype=torch.bfloat16, device=device) if zeros else (
        torch.randn(q_shape, dtype=torch.bfloat16, device=device, generator=generator) * 0.5
    )
    if zeros:
        k_data = torch.zeros(data_shape, dtype=torch.uint8, device=device)
        v_data = torch.zeros_like(k_data)
        k_sf = torch.ones(sf_shape, dtype=torch.float8_e4m3fn, device=device)
        v_sf = torch.ones_like(k_sf)
        k_scale, v_scale = K_SCALE, V_SCALE
    else:
        import flashinfer

        full_shape = (*data_shape[:-1], HEAD_DIM)
        k = torch.randn(
            full_shape, dtype=torch.bfloat16, device=device, generator=generator
        ) * 0.5
        v = torch.randn(
            full_shape, dtype=torch.bfloat16, device=device, generator=generator
        ) * 0.5
        for request, last_len in enumerate(last_page_len.tolist()):
            physical_page = int(kv_indices[int(kv_indptr[request + 1]) - 1].item())
            k[physical_page, :, last_len:] = 0
            v[physical_page, :, last_len:] = 0
        (k_data, v_data), (k_sf, v_sf), k_scale, v_scale = (
            flashinfer.nvfp4_quantize_paged_kv_cache(k, v, kv_layout="HND")
        )
    return {
        "q": q,
        "k_data": k_data,
        "v_data": v_data,
        "k_sf": k_sf,
        "v_sf": v_sf,
        "q_indptr": q_indptr,
        "kv_indptr": kv_indptr,
        "kv_indices": kv_indices,
        "last_page_len": last_page_len,
        "split_counts": split_counts,
        "q_lens": tuple(q_lens),
        "kv_lens": tuple(kv_lens),
        "seed": CASE_SEED,
        "k_scale": float(k_scale),
        "v_scale": float(v_scale),
    }


def _set_e2m1_code(data: Any, head: int, token: int, dim: int, code: int) -> None:
    byte = dim // 2
    shift = 4 * (dim & 1)
    data[0, head, token, byte] = int(data[0, head, token, byte].item()) | (code << shift)


def make_structured_cases(torch: Any):
    """Exact probes for QK data/scales, PV data, and V-scale B2 swizzling."""
    device = torch.device("cuda:0")
    probes = []

    case = make_case(torch, [1], [1], zeros=True)
    for kv_head, marker in enumerate((0, 63, 64, 255)):
        _set_e2m1_code(case["k_data"], kv_head, 0, marker, 7)
        base = kv_head * (NUM_Q_HEADS // NUM_KV_HEADS)
        case["q"][0, base, marker] = 6
        case["q"][0, base + 1, marker] = -6
        case["q"][0, base + 2, marker ^ 1] = 6
        case["q"][0, base + 4, marker] = 3
        case["q"][0, base + 5, marker] = 1.5
    probes.append((
        "qk_data",
        case,
        torch.zeros_like(case["q"], dtype=torch.float32),
        torch.tensor(
            [1.6875, -1.6875, 0, 0, 0.84375, 0.421875] * NUM_KV_HEADS,
            dtype=torch.float32,
            device=device,
        ).reshape(1, NUM_Q_HEADS),
    ))

    case = make_case(torch, [1], [1], zeros=True)
    case["k_data"].fill_(0x22)
    scale_pattern = torch.tensor(
        [0.5, 0.75, 1, 1.5, 2, 3, 4, 6] * 2,
        dtype=torch.float32,
        device=device,
    ).to(torch.float8_e4m3fn)
    case["k_sf"].copy_(scale_pattern.reshape(1, 1, 1, SF_COLS).expand_as(case["k_sf"]))
    for kv_head in range(NUM_KV_HEADS):
        base = kv_head * (NUM_Q_HEADS // NUM_KV_HEADS)
        for row, block in enumerate((0, 3, 4, 7, 8, 15)):
            case["q"][0, base + row, block * 16 : (block + 1) * 16] = 6
    probes.append((
        "qk_scales",
        case,
        torch.zeros_like(case["q"], dtype=torch.float32),
        torch.tensor(
            [2.25, 6.75, 9, 27, 2.25, 27] * NUM_KV_HEADS,
            dtype=torch.float32,
            device=device,
        ).reshape(1, NUM_Q_HEADS),
    ))

    case = make_case(torch, [1], [1], zeros=True)
    case["v_sf"].copy_(_swizzle_v_scales(torch, torch.full_like(case["v_sf"], 1.5)))
    expected = torch.zeros_like(case["q"], dtype=torch.float32)
    for kv_head, (marker, code, value) in enumerate(
        zip((0, 7, 8, 255), (1, 2, 4, 6), (0.9375, 1.875, 3.75, 7.5), strict=True)
    ):
        _set_e2m1_code(case["v_data"], kv_head, 0, marker, code)
        base = kv_head * (NUM_Q_HEADS // NUM_KV_HEADS)
        expected[0, base : base + NUM_Q_HEADS // NUM_KV_HEADS, marker] = value
    probes.append(("pv_data", case, expected, torch.zeros((1, NUM_Q_HEADS), device=device)))

    case = make_case(torch, [1], [4], zeros=True)
    logical_v_sf = torch.full_like(case["v_sf"], 1.5)
    logical_v_sf[0, :, :4, 0] = torch.tensor(
        [0.5, 0.75, 1, 1.5], dtype=torch.float8_e4m3fn, device=device
    )
    case["v_sf"].copy_(_swizzle_v_scales(torch, logical_v_sf))
    for kv_head in range(NUM_KV_HEADS):
        for token, code in enumerate((1, 2, 4, 6)):
            _set_e2m1_code(case["v_data"], kv_head, token, 0, code)
    expected = torch.zeros_like(case["q"], dtype=torch.float32)
    expected[:, :, 0] = 2.8125
    probes.append((
        "v_scale_b2",
        case,
        expected,
        torch.full((1, NUM_Q_HEADS), math.log(4), dtype=torch.float32, device=device),
    ))
    return probes


def _guarded_output(torch: Any, shape: tuple[int, ...], dtype: Any):
    guard = 256
    sentinel = 57.0
    count = math.prod(shape)
    storage = torch.full((count + 2 * guard,), sentinel, dtype=dtype, device="cuda:0")
    output = storage[guard : guard + count].view(shape)
    output.fill_(float("nan"))
    return output, storage, guard, sentinel


def _assert_guards(torch: Any, storage: Any, guard: int, sentinel: float) -> None:
    expected = torch.full((guard,), sentinel, dtype=storage.dtype, device=storage.device)
    if not torch.equal(storage[:guard], expected) or not torch.equal(storage[-guard:], expected):
        raise ValidationError("kernel wrote outside its output tensor")


def make_decode_scratch(torch: Any, capacity: int) -> dict[str, Any]:
    if capacity < 1:
        raise ValueError("decode scratch capacity must be positive")
    partial_out = _guarded_output(
        torch, (capacity, NUM_Q_HEADS, DECODE_SPLITS, HEAD_DIM), torch.float32
    )
    partial_lse = _guarded_output(
        torch, (capacity, NUM_Q_HEADS, DECODE_SPLITS), torch.float32
    )
    return {"capacity": capacity, "partial_out": partial_out, "partial_lse": partial_lse}


def _decode_scratch_views(torch: Any, scratch: dict[str, Any], batch: int):
    if not 0 < batch <= scratch["capacity"]:
        raise ValidationError("decode batch exceeds persistent scratch capacity")
    result = []
    for name in ("partial_out", "partial_lse"):
        tensor, _storage, _guard, sentinel = scratch[name]
        tensor.fill_(sentinel)
        view = tensor[:batch]
        if view.dtype != torch.float32 or not view.is_contiguous():
            raise ValidationError(f"{name} scratch view must be contiguous FP32")
        result.append(view)
    expected = (
        (batch, NUM_Q_HEADS, DECODE_SPLITS, HEAD_DIM),
        (batch, NUM_Q_HEADS, DECODE_SPLITS),
    )
    if tuple(result[0].shape) != expected[0] or tuple(result[1].shape) != expected[1]:
        raise ValidationError("decode scratch views have the wrong fixed-split shape")
    return tuple(result)


def _assert_decode_scratch_guards(
    torch: Any, scratch: dict[str, Any], batch: int
) -> None:
    for name in ("partial_out", "partial_lse"):
        tensor, storage, guard, sentinel = scratch[name]
        _assert_guards(torch, storage, guard, sentinel)
        if batch < scratch["capacity"]:
            tail = tensor[batch:]
            if not torch.all(tail == sentinel).item():
                raise ValidationError(f"native decode wrote beyond its {name} scratch view")


def call_prefill(module: Any, case: dict[str, Any], torch: Any) -> tuple[Any, Any]:
    import tvm_ffi

    shape = tuple(case["q"].shape)
    out, out_storage, guard, sentinel = _guarded_output(torch, shape, torch.bfloat16)
    lse, lse_storage, lse_guard, lse_sentinel = _guarded_output(
        torch, shape[:-1], torch.float32
    )
    with tvm_ffi.use_torch_stream():
        module.prefill(
            case["q"], case["k_data"], case["v_data"], case["k_sf"], case["v_sf"],
            case["q_indptr"], case["kv_indptr"], case["kv_indices"],
            case["last_page_len"], out, lse, 1.0 / math.sqrt(HEAD_DIM),
            case["k_scale"], case["v_scale"],
        )
    torch.cuda.synchronize()
    _assert_guards(torch, out_storage, guard, sentinel)
    _assert_guards(torch, lse_storage, lse_guard, lse_sentinel)
    return out, lse


def call_decode(
    module: Any, case: dict[str, Any], torch: Any, scratch: dict[str, Any]
) -> tuple[Any, Any]:
    import tvm_ffi

    shape = tuple(case["q"].shape)
    out, out_storage, guard, sentinel = _guarded_output(torch, shape, torch.bfloat16)
    lse, lse_storage, lse_guard, lse_sentinel = _guarded_output(
        torch, shape[:-1], torch.float32
    )
    partial_out, partial_lse = _decode_scratch_views(torch, scratch, shape[0])
    with tvm_ffi.use_torch_stream():
        module.decode(
            case["q"], case["k_data"], case["v_data"], case["k_sf"], case["v_sf"],
            case["kv_indptr"], case["kv_indices"], case["last_page_len"],
            case["split_counts"], partial_out, partial_lse,
            out, lse, 1.0 / math.sqrt(HEAD_DIM), case["k_scale"], case["v_scale"],
        )
    torch.cuda.synchronize()
    _assert_guards(torch, out_storage, guard, sentinel)
    _assert_guards(torch, lse_storage, lse_guard, lse_sentinel)
    _assert_decode_scratch_guards(torch, scratch, shape[0])
    return out, lse


def _e2m1_table(torch: Any, device: Any) -> Any:
    return torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
        dtype=torch.float32,
        device=device,
    )


def _unpack_e2m1(torch: Any, data: Any) -> Any:
    nibbles = torch.stack((data & 0x0F, data >> 4), dim=-1).reshape(
        *data.shape[:-1], HEAD_DIM
    )
    return _e2m1_table(torch, data.device)[nibbles.long()]


def _dequant(torch: Any, data: Any, scales: Any) -> Any:
    return _unpack_e2m1(torch, data) * scales.float().repeat_interleave(16, dim=-1)


def _paged_sequence(tensor: Any, page_ids: Any, length: int) -> Any:
    return tensor[page_ids].permute(0, 2, 1, 3).reshape(
        -1, tensor.shape[1], tensor.shape[3]
    )[:length]


def reference_fp32_sampled(
    torch: Any, case: dict[str, Any], q_override: Any = None
) -> tuple[Any, Any]:
    """FP32 gold, sampling large-Q cases so the score matrix stays small."""
    k = _dequant(torch, case["k_data"], case["k_sf"]) * case["k_scale"]
    v = (
        _dequant(torch, case["v_data"], _unswizzle_v_scales(torch, case["v_sf"]))
        * case["v_scale"]
    )
    outputs, indices = [], []
    q_start = 0
    for batch, (q_len, kv_len) in enumerate(zip(case["q_lens"], case["kv_lens"], strict=True)):
        page_start = int(case["kv_indptr"][batch].item())
        page_end = int(case["kv_indptr"][batch + 1].item())
        page_ids = case["kv_indices"][page_start:page_end].long()
        k_seq = _paged_sequence(k, page_ids, kv_len)
        v_seq = _paged_sequence(v, page_ids, kv_len)
        k_seq = k_seq.repeat_interleave(NUM_Q_HEADS // NUM_KV_HEADS, dim=1)
        v_seq = v_seq.repeat_interleave(NUM_Q_HEADS // NUM_KV_HEADS, dim=1)
        local = list(range(q_len)) if q_len <= 64 else [0, q_len // 2, q_len - 1]
        q_source = case["q"] if q_override is None else q_override
        q = q_source[
            torch.tensor(
                [q_start + item for item in local], device=case["q"].device
            )
        ].float()
        scores = torch.einsum("qhd,khd->qhk", q, k_seq) / math.sqrt(HEAD_DIM)
        context = kv_len - q_len
        visible = torch.arange(kv_len, device=q.device)[None, :] <= (
            context + torch.tensor(local, device=q.device)[:, None]
        )
        scores.masked_fill_(~visible[:, None, :], float("-inf"))
        outputs.append(torch.einsum("qhk,khd->qhd", scores.softmax(dim=-1), v_seq))
        indices.extend(q_start + item for item in local)
        q_start += q_len
    return torch.cat(outputs), torch.tensor(indices, dtype=torch.long, device=k.device)


def run_smoke(module: Any, torch: Any) -> dict[str, Any]:
    module.reset_launch_counters()
    before = module.get_launch_counters()
    prefill = make_case(torch, [2], [2], zeros=True)
    out, lse = call_prefill(module, prefill, torch)
    middle = module.get_launch_counters()
    require_native_launch(before, middle, "prefill")
    decode = make_case(torch, [1], [32], zeros=True)
    scratch = make_decode_scratch(torch, 1)
    decode_out, decode_lse = call_decode(module, decode, torch, scratch)
    after = module.get_launch_counters()
    require_native_launch(middle, after, "decode")
    for name, tensor in (("prefill out", out), ("prefill lse", lse), ("decode out", decode_out), ("decode lse", decode_lse)):
        if not torch.isfinite(tensor).all().item():
            raise ValidationError(f"{name} contains NaN/Inf")
    if torch.count_nonzero(out).item() or torch.count_nonzero(decode_out).item():
        raise ValidationError("zero K/V smoke case produced nonzero output")
    return {"status": "ok", "stage": "smoke", "counters": normalize_counters(after)}


def run_structured_diagnostic(module: Any, torch: Any) -> dict[str, Any]:
    probes = make_structured_cases(torch)
    scratch = make_decode_scratch(torch, 1)
    module.reset_launch_counters()
    before = module.get_launch_counters()
    worst_out = 0.0
    worst_lse = 0.0

    def check(phase: str, name: str, out: Any, lse: Any, expected: Any, expected_lse: Any):
        nonlocal worst_out, worst_lse
        worst_out = max(worst_out, float((out.float() - expected).abs().max().item()))
        worst_lse = max(worst_lse, float((lse - expected_lse).abs().max().item()))
        try:
            torch.testing.assert_close(out.float(), expected, atol=1e-6, rtol=0)
            torch.testing.assert_close(lse, expected_lse, atol=1e-6, rtol=0)
        except AssertionError as exc:
            raise ValidationError(f"{phase}/{name} structured probe failed: {exc}") from exc

    for name, case, expected, expected_lse in probes:
        check("prefill", name, *call_prefill(module, case, torch), expected, expected_lse)
    middle = module.get_launch_counters()
    require_native_launch(before, middle, "prefill", len(probes))

    for name, case, expected, expected_lse in probes:
        check(
            "decode",
            name,
            *call_decode(module, case, torch, scratch),
            expected,
            expected_lse,
        )
    after = module.get_launch_counters()
    require_native_launch(middle, after, "decode", len(probes))
    return {
        "status": "ok",
        "stage": "diagnostic",
        "probes": [name for name, *_ in probes],
        "phases": ("prefill", "decode"),
        "max_output_error": worst_out,
        "max_lse_error": worst_lse,
        "counters": normalize_counters(after),
    }


def _quality_metrics(
    torch: Any, name: str, first: Any, repeated: Any, reference: Any, sampled: Any
) -> dict[str, Any]:
    if not torch.isfinite(first).all().item() or not torch.isfinite(repeated).all().item():
        raise ValidationError(f"{name} produced NaN/Inf")
    if not torch.equal(first, repeated):
        raise ValidationError(f"{name} is not repeatable for identical inputs")
    error = first.float()[sampled] - reference
    return {
        "sampled_queries": int(sampled.numel()),
        "rmse": float(error.square().mean().sqrt().item()),
        "max_abs": float(error.abs().max().item()),
    }


def _block_tables(torch: Any, case: dict[str, Any]) -> Any:
    batch = len(case["kv_lens"])
    pages = [
        int(case["kv_indptr"][item + 1].item() - case["kv_indptr"][item].item())
        for item in range(batch)
    ]
    tables = torch.zeros(
        (batch, max(pages)), dtype=torch.int32, device=case["q"].device
    )
    for item, count in enumerate(pages):
        begin = int(case["kv_indptr"][item].item())
        tables[item, :count] = case["kv_indices"][begin : begin + count]
    return tables.contiguous()


def _load_flashinfer_baseline(torch: Any) -> tuple[Any, Any]:
    patch = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "monkey-patches/nvfp4_kv_sm120.py")
    )
    patch["_install_flashinfer_overlay"]()
    import flashinfer

    workspace = torch.zeros(
        BASELINE_WORKSPACE_BYTES, dtype=torch.uint8, device="cuda:0"
    )
    return flashinfer, workspace


def _load_flashinfer_a4q(torch: Any) -> tuple[Any, Any, Any, Any]:
    patch = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "monkey-patches/nvfp4_a4q_sm120.py")
    )
    patch["apply"]()
    import flashinfer

    workspace = torch.zeros(
        BASELINE_WORKSPACE_BYTES, dtype=torch.uint8, device="cuda:0"
    )
    return flashinfer, workspace, patch["status"], patch["_quantize_q"]


def _baseline_cache(
    torch: Any, case: dict[str, Any], implementation: str
) -> tuple[tuple[Any, Any], tuple[Any, Any] | None, Any, Any, Any]:
    if implementation in ("current_nvfp4", "a4q"):
        return (
            (case["k_data"], case["v_data"]),
            (case["k_sf"], case["v_sf"]),
            case["k_scale"],
            case["v_scale"],
            torch.uint8,
        )
    if implementation != "fp8":
        raise ValidationError(f"unsupported baseline implementation: {implementation}")
    limit = torch.finfo(torch.float8_e4m3fn).max
    k = _dequant(torch, case["k_data"], case["k_sf"]) * case["k_scale"]
    v = _dequant(
        torch, case["v_data"], _unswizzle_v_scales(torch, case["v_sf"])
    ) * case["v_scale"]
    tiny = torch.finfo(torch.float32).tiny
    k_scale = float((k.abs().amax() / limit).clamp_min(tiny).item())
    v_scale = float((v.abs().amax() / limit).clamp_min(tiny).item())
    cache = (
        (k / k_scale).clamp(-limit, limit).to(torch.float8_e4m3fn),
        (v / v_scale).clamp(-limit, limit).to(torch.float8_e4m3fn),
    )
    return cache, None, k_scale, v_scale, torch.float8_e4m3fn


def _baseline_runner(
    torch: Any,
    flashinfer: Any,
    workspace: Any,
    case: dict[str, Any],
    phase: str,
    implementation: str,
) -> tuple[Any, Any, Any | None]:
    cache, cache_sf, k_scale, v_scale, cache_dtype = _baseline_cache(
        torch, case, implementation
    )
    out = torch.empty_like(case["q"])
    if phase == "prefill":
        wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            workspace, "HND", backend="fa2"
        )
        wrapper.plan(
            case["q_indptr"],
            case["kv_indptr"],
            case["kv_indices"],
            case["last_page_len"],
            NUM_Q_HEADS,
            NUM_KV_HEADS,
            HEAD_DIM,
            PAGE_SIZE,
            causal=True,
            pos_encoding_mode="NONE",
            sm_scale=1.0 / math.sqrt(HEAD_DIM),
            window_left=-1,
            logits_soft_cap=0.0,
            q_data_type=torch.bfloat16,
            kv_data_type=cache_dtype,
            o_data_type=torch.bfloat16,
        )
        def run() -> None:
            wrapper.run(
                case["q"],
                cache,
                q_scale=None,
                k_scale=k_scale,
                v_scale=v_scale,
                out=out,
                return_lse=False,
                kv_cache_sf=cache_sf,
            )

        return run, out, None

    if phase != "decode" or any(length != 1 for length in case["q_lens"]):
        raise ValidationError("XQA baseline only supports one decode query per request")
    from flashinfer.decode import trtllm_batch_decode_with_kv_cache

    workspace.zero_()  # XQA requires a zeroed workspace on each first use.
    block_tables = _block_tables(torch, case)
    seq_lens = torch.tensor(
        case["kv_lens"], dtype=torch.int32, device=case["q"].device
    )

    def run() -> None:
        trtllm_batch_decode_with_kv_cache(
            query=case["q"],
            kv_cache=cache,
            workspace_buffer=workspace,
            block_tables=block_tables,
            seq_lens=seq_lens,
            max_seq_len=max(case["kv_lens"]),
            bmm1_scale=(1.0 / math.sqrt(HEAD_DIM)) * k_scale,
            bmm2_scale=v_scale,
            window_left=-1,
            out=out,
            kv_layout="HND",
            backend="xqa",
            q_len_per_req=1,
            o_scale=1.0,
            kv_cache_sf=cache_sf,
            return_lse=False,
        )

    return run, out, None


def run_quality_native(module: Any, torch: Any) -> dict[str, Any]:
    scratch = make_decode_scratch(
        torch,
        max(len(q_lens) for _, phase, q_lens, _ in QUALITY_CASES if phase == "decode"),
    )
    scratch_ptrs = tuple(
        scratch[name][0].data_ptr() for name in ("partial_out", "partial_lse")
    )
    module.reset_launch_counters()
    cases = {}
    for name, phase, q_lens, kv_lens in QUALITY_CASES:
        case = make_case(torch, q_lens, kv_lens, zeros=False)
        before = module.get_launch_counters()
        first, first_lse = (
            call_prefill(module, case, torch)
            if phase == "prefill"
            else call_decode(module, case, torch, scratch)
        )
        repeated, repeated_lse = (
            call_prefill(module, case, torch)
            if phase == "prefill"
            else call_decode(module, case, torch, scratch)
        )
        require_native_launch(before, module.get_launch_counters(), phase, 2)
        if not torch.isfinite(first_lse).all().item() or not torch.equal(
            first_lse, repeated_lse
        ):
            raise ValidationError(f"native {name} LSE is non-finite or non-repeatable")
        reference, sampled = reference_fp32_sampled(torch, case)
        cases[name] = {
            "phase": phase,
            "q_lens": q_lens,
            "kv_lens": kv_lens,
            **_quality_metrics(torch, f"native {name}", first, repeated, reference, sampled),
        }
    if scratch_ptrs != tuple(
        scratch[name][0].data_ptr() for name in ("partial_out", "partial_lse")
    ):
        raise ValidationError("decode scratch was reallocated during validation")
    return {
        "status": "ok",
        "stage": "correctness",
        "implementation": "native",
        "cases": cases,
        "counters": normalize_counters(module.get_launch_counters()),
    }


def run_quality_baseline(
    torch: Any,
    implementation: str,
    quality_cases: Sequence[tuple[str, str, Sequence[int], Sequence[int]]],
) -> dict[str, Any]:
    a4q_status = None
    a4q_quantize = None
    if implementation == "a4q":
        flashinfer, workspace, a4q_status, a4q_quantize = _load_flashinfer_a4q(
            torch
        )
    else:
        flashinfer, workspace = _load_flashinfer_baseline(torch)
    cases = {}
    for name, phase, q_lens, kv_lens in quality_cases:
        case = make_case(torch, q_lens, kv_lens, zeros=False)
        runner, out, _lse = _baseline_runner(
            torch, flashinfer, workspace, case, phase, implementation
        )
        before = a4q_status()["native_prefill_calls"] if a4q_status else None
        runner()
        torch.cuda.synchronize()
        if a4q_status:
            middle = a4q_status()["native_prefill_calls"]
            require_a4q_launch(before, middle)
        first = out.clone()
        runner()
        torch.cuda.synchronize()
        if a4q_status:
            require_a4q_launch(middle, a4q_status()["native_prefill_calls"])
        repeated = out.clone()
        reference, sampled = reference_fp32_sampled(torch, case)
        metrics = _quality_metrics(
            torch, f"{implementation} {name}", first, repeated, reference, sampled
        )
        if a4q_quantize is not None:
            q_data, q_sf = a4q_quantize(case["q"])
            q_dequant = _dequant(
                torch, q_data, q_sf.view(torch.float8_e4m3fn)
            ).reshape_as(case["q"])
            quantized_reference, quantized_sampled = reference_fp32_sampled(
                torch, case, q_dequant
            )
            if not torch.equal(sampled, quantized_sampled):
                raise ValidationError("BF16-Q and NVFP4-Q references sampled differently")
            kernel_error = first.float()[sampled] - quantized_reference
            quantization_error = quantized_reference - reference
            metrics.update(
                {
                    "kernel_rmse": float(
                        kernel_error.square().mean().sqrt().item()
                    ),
                    "q_quantization_rmse": float(
                        quantization_error.square().mean().sqrt().item()
                    ),
                    "total_cosine": float(
                        torch.nn.functional.cosine_similarity(
                            first.float()[sampled].flatten(),
                            reference.flatten(),
                            dim=0,
                        ).item()
                    ),
                }
            )
        cases[name] = {
            "phase": phase,
            "q_lens": q_lens,
            "kv_lens": kv_lens,
            "seed": case["seed"],
            "k_scale": case["k_scale"],
            "v_scale": case["v_scale"],
            **metrics,
        }
    result = {
        "status": "ok",
        "stage": "correctness",
        "implementation": implementation,
        "backends": (
            {"prefill": "native_nvfp4_qk+fa2_bf16_pv"}
            if implementation == "a4q"
            else {"prefill": "fa2", "decode": "xqa"}
        ),
        "cases": cases,
    }
    if a4q_status:
        result["native_prefill_calls"] = a4q_status()["native_prefill_calls"]
    return result


def run_a4q_smoke(torch: Any) -> dict[str, Any]:
    flashinfer, workspace, status, _ = _load_flashinfer_a4q(torch)
    case = make_case(torch, (16,), (31,), zeros=False)
    runner, out, _ = _baseline_runner(
        torch, flashinfer, workspace, case, "prefill", "a4q"
    )
    before = status()["native_prefill_calls"]
    runner()
    torch.cuda.synchronize()
    require_a4q_launch(before, status()["native_prefill_calls"])
    if not torch.isfinite(out).all().item():
        raise ValidationError("A4Q smoke produced NaN/Inf")
    return {
        "status": "ok",
        "stage": "smoke",
        "implementation": "a4q",
        "native_prefill_calls": status()["native_prefill_calls"],
    }


def run_quality_current(torch: Any) -> dict[str, Any]:
    return run_quality_baseline(torch, "current_nvfp4", QUALITY_CASES)


def _native_runner(
    module: Any, torch: Any, case: dict[str, Any], phase: str
) -> tuple[Any, Any]:
    out = torch.empty_like(case["q"])
    lse = torch.empty(
        case["q"].shape[:-1], dtype=torch.float32, device=case["q"].device
    )
    if phase == "prefill":

        def run() -> None:
            module.prefill(
                case["q"], case["k_data"], case["v_data"],
                case["k_sf"], case["v_sf"], case["q_indptr"],
                case["kv_indptr"], case["kv_indices"], case["last_page_len"],
                out, lse, 1.0 / math.sqrt(HEAD_DIM),
                case["k_scale"], case["v_scale"],
            )

        return run, out

    scratch = make_decode_scratch(torch, len(case["q_lens"]))
    partial_out, partial_lse = _decode_scratch_views(
        torch, scratch, len(case["q_lens"])
    )

    def run() -> None:
        module.decode(
            case["q"], case["k_data"], case["v_data"],
            case["k_sf"], case["v_sf"], case["kv_indptr"],
            case["kv_indices"], case["last_page_len"], case["split_counts"],
            partial_out, partial_lse,
            out, lse, 1.0 / math.sqrt(HEAD_DIM),
            case["k_scale"], case["v_scale"],
        )

    return run, out


def _time_runner(
    torch: Any, runner: Any, tokens: int, warmup: int, iterations: int
) -> dict[str, float]:
    for _ in range(warmup):
        runner()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
    for start, end in zip(starts, ends, strict=True):
        start.record()
        runner()
        end.record()
    torch.cuda.synchronize()
    elapsed = sorted(start.elapsed_time(end) for start, end in zip(starts, ends, strict=True))
    median = statistics.median(elapsed)
    return {
        "median_ms": median,
        "p95_ms": elapsed[min(len(elapsed) - 1, math.ceil(0.95 * len(elapsed)) - 1)],
        "tokens_per_second": tokens * 1000.0 / median,
    }


def run_performance_native(
    module: Any, torch: Any, warmup: int, iterations: int
) -> dict[str, Any]:
    import tvm_ffi

    module.reset_launch_counters()
    cases = {}
    for name, phase, q_lens, kv_lens in PERFORMANCE_CASES:
        case = make_case(torch, q_lens, kv_lens, zeros=False)
        runner, out = _native_runner(module, torch, case, phase)
        before = module.get_launch_counters()
        with tvm_ffi.use_torch_stream():
            result = _time_runner(torch, runner, sum(q_lens), warmup, iterations)
        require_native_launch(
            before, module.get_launch_counters(), phase, warmup + iterations
        )
        if not torch.isfinite(out).all().item():
            raise ValidationError(f"native {name} produced NaN/Inf")
        cases[name] = {"phase": phase, "concurrency": len(q_lens), **result}
    return {
        "status": "ok",
        "stage": "bench",
        "implementation": "native",
        "iterations": iterations,
        "cases": cases,
        "counters": normalize_counters(module.get_launch_counters()),
    }


def run_performance_baseline(
    torch: Any,
    implementation: str,
    warmup: int,
    iterations: int,
    performance_cases: Sequence[tuple[str, str, Sequence[int], Sequence[int]]] = PERFORMANCE_CASES,
) -> dict[str, Any]:
    a4q_status = None
    if implementation == "a4q":
        flashinfer, workspace, a4q_status, _a4q_quantize = _load_flashinfer_a4q(
            torch
        )
    else:
        flashinfer, workspace = _load_flashinfer_baseline(torch)
    cases = {}
    for name, phase, q_lens, kv_lens in performance_cases:
        case = make_case(torch, q_lens, kv_lens, zeros=False)
        runner, out, _lse = _baseline_runner(
            torch, flashinfer, workspace, case, phase, implementation
        )
        before = a4q_status()["native_prefill_calls"] if a4q_status else None
        result = _time_runner(torch, runner, sum(q_lens), warmup, iterations)
        if a4q_status:
            require_a4q_launch(
                before,
                a4q_status()["native_prefill_calls"],
                warmup + iterations,
            )
        if not torch.isfinite(out).all().item():
            raise ValidationError(f"{implementation} {name} produced NaN/Inf")
        cases[name] = {
            "phase": phase,
            "concurrency": len(q_lens),
            "seed": case["seed"],
            "k_scale": case["k_scale"],
            "v_scale": case["v_scale"],
            **result,
        }
    result = {
        "status": "ok",
        "stage": "bench",
        "implementation": implementation,
        "backends": (
            {"prefill": "native_nvfp4_qk+fa2_bf16_pv"}
            if implementation == "a4q"
            else {"prefill": "fa2", "decode": "xqa"}
        ),
        "iterations": iterations,
        "cases": cases,
    }
    if a4q_status:
        result["native_prefill_calls"] = a4q_status()["native_prefill_calls"]
    return result


def compile_native_module(torch: Any) -> dict[str, Any]:
    capability = torch.cuda.get_device_capability(0)
    identity = specialization_identity(capability)
    patch = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "monkey-patches" / f"{MODULE_NAME}.py")
    )
    specialization = {
        "compute_capability": f"{capability[0]}.{capability[1]}",
        "cuda": str(torch.version.cuda),
        "flashinfer": importlib.metadata.version("flashinfer-python"),
        "q_dtype": "bfloat16",
        "o_dtype": "bfloat16",
        "lse_dtype": "float32",
        "kv_data_dtype": "uint8_packed_e2m1",
        "kv_scale_dtype": "float8_e4m3fn",
        "head_dim": HEAD_DIM,
        "num_q_heads": NUM_Q_HEADS,
        "num_kv_heads": NUM_KV_HEADS,
        "gqa_ratio": NUM_Q_HEADS // NUM_KV_HEADS,
        "page_size": PAGE_SIZE,
        "decode_splits": DECODE_SPLITS,
        "layout": "HND",
        "mask": "causal",
        "phase": "prefill+decode",
    }
    ops, key = patch["_load_native_ops"](specialization)
    if ops.counters() != (0, 0):
        raise ValidationError("compile-only stage observed a native kernel launch")
    library = (
        Path(__file__).resolve().parents[2]
        / "run"
        / f"{MODULE_NAME}-{key}"
        / "cached_ops"
        / MODULE_NAME
        / f"{MODULE_NAME}.so"
    )
    if not library.is_file():
        raise ValidationError(f"compiled native module is missing: {library}")
    return {
        "status": "ok",
        "stage": "compile",
        "specialization": identity,
        "cache_key": key,
        "library": str(library),
        "counters": (0, 0),
    }


def run_gpu_child(
    stage: str,
    library: Path | None,
    warmup: int,
    iterations: int,
    implementation: str,
    a4q: bool,
) -> dict[str, Any]:
    if os.environ.get("_NVFP4_VALIDATION_CHILD") != "1":
        raise ValidationError("GPU stages may only run through the subprocess supervisor")
    import torch

    if not torch.cuda.is_available():
        raise ValidationError("CUDA is unavailable")
    if a4q and stage not in ("smoke", "correctness", "bench"):
        raise ValidationError("A4Q mode only supports smoke, correctness, and bench")
    if stage == "compile":
        if implementation != "native":
            raise ValidationError("compile stage only supports the native implementation")
        return compile_native_module(torch)
    if stage == "smoke" and implementation not in (("a4q",) if a4q else ("native",)):
        raise ValidationError(f"{stage} does not support {implementation}")
    if stage == "diagnostic" and implementation != "native":
        raise ValidationError(f"{stage} only supports the native implementation")
    correctness_implementations = (
        ("a4q", "current_nvfp4", "fp8")
        if a4q
        else ("native", "current_nvfp4")
    )
    if stage == "correctness" and implementation not in correctness_implementations:
        raise ValidationError(
            f"correctness implementation is not valid for this matrix: {implementation}"
        )
    bench_implementations = (
        ("a4q", "current_nvfp4", "fp8")
        if a4q
        else ("native", "current_nvfp4", "fp8")
    )
    if stage == "bench" and implementation not in bench_implementations:
        raise ValidationError(
            f"bench implementation is not valid for this matrix: {implementation}"
        )
    capability = torch.cuda.get_device_capability(0)
    identity = specialization_identity(capability)
    module = load_module(library) if implementation == "native" and library else None
    if implementation == "native" and module is None:
        raise ValidationError(f"native {stage} requires --library")
    if stage == "smoke":
        result = run_a4q_smoke(torch) if a4q else run_smoke(module, torch)
    elif stage == "diagnostic":
        result = run_structured_diagnostic(module, torch)
    elif stage == "correctness":
        if a4q:
            result = run_quality_baseline(
                torch, implementation, A4Q_QUALITY_CASES
            )
        else:
            result = (
                run_quality_native(module, torch)
                if implementation == "native"
                else run_quality_current(torch)
            )
    elif stage == "bench":
        if a4q:
            result = run_performance_baseline(
                torch,
                implementation,
                warmup,
                iterations,
                A4Q_PERFORMANCE_CASES,
            )
        else:
            result = (
                run_performance_native(module, torch, warmup, iterations)
                if implementation == "native"
                else run_performance_baseline(
                    torch, implementation, warmup, iterations
                )
            )
    else:
        raise ValidationError(f"unknown child stage: {stage}")
    result["specialization"] = (
        identity.replace(MODULE_NAME, A4Q_MODULE_NAME, 1) if a4q else identity
    )
    return result


def child_command(
    script: Path,
    stage: str,
    library: Path | None,
    warmup: int,
    iterations: int,
    implementation: str = "native",
    a4q: bool = False,
) -> list[str]:
    command = [
        sys.executable,
        str(script),
        "--_child",
        "--stage",
        stage,
        "--warmup",
        str(warmup),
        "--iterations",
        str(iterations),
        "--implementation",
        implementation,
    ]
    if library is not None:
        command.extend(("--library", str(library)))
    if a4q:
        command.append("--a4q")
    return command


def supervised_command(
    script: Path,
    stage: str,
    library: Path | None,
    warmup: int,
    iterations: int,
    implementation: str = "native",
    a4q: bool = False,
) -> list[str]:
    child_stage = "smoke" if stage in SANITIZER_STAGES else stage
    command = child_command(
        script, child_stage, library, warmup, iterations, implementation, a4q
    )
    if stage not in SANITIZER_STAGES:
        return command
    sanitizer = Path("/opt/cuda/bin/compute-sanitizer")
    if not sanitizer.is_file():
        raise ValidationError(f"Compute Sanitizer is unavailable: {sanitizer}")
    return [
        str(sanitizer),
        "--tool",
        stage,
        "--error-exitcode",
        "99",
        "--destroy-on-device-error",
        "context",
        *command,
    ]


def parse_child_result(output: str) -> dict[str, Any]:
    for line in reversed(output.splitlines()):
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValidationError(f"child did not emit a JSON result:\n{output}")


def combine_quality(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    native = results["native"]["cases"]
    current = results["current_nvfp4"]["cases"]
    if set(native) != set(current):
        raise ValidationError("native and current quality children ran different cases")
    cases = {}
    failures = []
    for name in native:
        native_rmse = float(native[name]["rmse"])
        current_rmse = float(current[name]["rmse"])
        limit = current_rmse * 1.10 + 1e-6
        passed = native_rmse <= limit
        cases[name] = {
            "phase": native[name]["phase"],
            "native_rmse": native_rmse,
            "current_rmse": current_rmse,
            "limit": limit,
            "passed": passed,
        }
        if not passed:
            failures.append(name)
    if failures:
        raise ValidationError(
            "native RMSE exceeded 110% of current FA2/XQA for: "
            + ", ".join(failures)
            + f"; cases={json.dumps(cases, sort_keys=True)}"
        )
    return {
        "status": "ok",
        "stage": "correctness",
        "acceptance": "native_rmse <= 1.10 * current_rmse + 1e-6",
        "cases": cases,
    }


def combine_a4q_quality(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    keys = {name: set(result["cases"]) for name, result in results.items()}
    if set(keys) != {"a4q", "current_nvfp4", "fp8"} or len(
        {frozenset(value) for value in keys.values()}
    ) != 1:
        raise ValidationError(f"A4Q quality children ran different cases: {keys}")
    cases = {}
    failures = []
    for name in results["a4q"]["cases"]:
        metadata = {
            implementation: tuple(
                results[implementation]["cases"][name][field]
                for field in ("seed", "k_scale", "v_scale")
            )
            for implementation in results
        }
        if len(set(metadata.values())) != 1:
            raise ValidationError(f"A4Q quality inputs differ for {name}: {metadata}")
        a4q = float(results["a4q"]["cases"][name]["rmse"])
        kernel = float(results["a4q"]["cases"][name]["kernel_rmse"])
        current = float(results["current_nvfp4"]["cases"][name]["rmse"])
        fp8 = float(results["fp8"]["cases"][name]["rmse"])
        limit = current * 1.10 + 1e-6
        passed = kernel <= limit
        cases[name] = {
            "phase": "prefill",
            "a4q_kernel_rmse": kernel,
            "a4q_total_rmse": a4q,
            "a4q_q_quantization_rmse": float(
                results["a4q"]["cases"][name]["q_quantization_rmse"]
            ),
            "a4q_total_cosine": float(
                results["a4q"]["cases"][name]["total_cosine"]
            ),
            "current_nvfp4_rmse": current,
            "fp8_rmse": fp8,
            "limit": limit,
            "passed": passed,
        }
        if not passed:
            failures.append(name)
    if failures:
        raise ValidationError(
            "A4Q kernel RMSE exceeded 110% of current NVFP4 for: "
            + ", ".join(failures)
            + f"; cases={json.dumps(cases, sort_keys=True)}"
        )
    return {
        "status": "ok",
        "stage": "correctness",
        "acceptance": "a4q_kernel_rmse <= 1.10 * current_nvfp4_rmse + 1e-6; "
        "Q-quantization error reported separately",
        "cases": cases,
    }


def combine_performance(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    keys = {name: set(result["cases"]) for name, result in results.items()}
    if len({frozenset(value) for value in keys.values()}) != 1:
        raise ValidationError(f"performance children ran different cases: {keys}")
    cases = {}
    failures = []
    for name in results["native"]["cases"]:
        native = float(results["native"]["cases"][name]["tokens_per_second"])
        current = float(
            results["current_nvfp4"]["cases"][name]["tokens_per_second"]
        )
        fp8 = float(results["fp8"]["cases"][name]["tokens_per_second"])
        passed = native > current and native >= 0.80 * fp8
        cases[name] = {
            "phase": results["native"]["cases"][name]["phase"],
            "native_tokens_per_second": native,
            "current_nvfp4_tokens_per_second": current,
            "fp8_tokens_per_second": fp8,
            "native_over_fp8": native / fp8,
            "native_over_current": native / current,
            "passed": passed,
        }
        if not passed:
            failures.append(name)
    if failures:
        raise ValidationError(
            "native failed to beat current NVFP4 and reach 80% of FP8 for: "
            + ", ".join(failures)
            + f"; cases={json.dumps(cases, sort_keys=True)}"
        )
    return {
        "status": "ok",
        "stage": "bench",
        "acceptance": "native > current_nvfp4 and native >= 0.80 * fp8 per case",
        "cases": cases,
    }


def combine_a4q_performance(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    keys = {name: set(result["cases"]) for name, result in results.items()}
    if set(keys) != {"a4q", "current_nvfp4", "fp8"} or len(
        {frozenset(value) for value in keys.values()}
    ) != 1:
        raise ValidationError(f"A4Q performance children ran different cases: {keys}")
    cases = {}
    failures = []
    for name in results["a4q"]["cases"]:
        metadata = {
            implementation: tuple(
                results[implementation]["cases"][name][field]
                for field in ("seed", "k_scale", "v_scale")
            )
            for implementation in results
        }
        if len(set(metadata.values())) != 1:
            raise ValidationError(
                f"A4Q performance inputs differ for {name}: {metadata}"
            )
        a4q = float(results["a4q"]["cases"][name]["tokens_per_second"])
        current = float(
            results["current_nvfp4"]["cases"][name]["tokens_per_second"]
        )
        fp8 = float(results["fp8"]["cases"][name]["tokens_per_second"])
        passed = a4q > current and a4q >= 0.80 * fp8
        cases[name] = {
            "phase": "prefill",
            "a4q_tokens_per_second": a4q,
            "current_nvfp4_tokens_per_second": current,
            "fp8_tokens_per_second": fp8,
            "a4q_over_fp8": a4q / fp8,
            "a4q_over_current": a4q / current,
            "passed": passed,
        }
        if not passed:
            failures.append(name)
    if failures:
        raise ValidationError(
            "A4Q failed to beat current NVFP4 and reach 80% of FP8 for: "
            + ", ".join(failures)
            + f"; cases={json.dumps(cases, sort_keys=True)}"
        )
    return {
        "status": "ok",
        "stage": "bench",
        "acceptance": "a4q > current_nvfp4 and a4q >= 0.80 * fp8 per case",
        "cases": cases,
    }


def supervise_process(
    command: list[str], timeout: float, *, launch_blocking: bool = True
) -> str:
    before = gpu_health()
    started = datetime.datetime.now(datetime.timezone.utc)
    try:
        output = run_process_group(
            command, timeout, child_environment(launch_blocking=launch_blocking)
        )
    except ValidationError as error:
        try:
            after = gpu_health()
            kernel_errors = kernel_gpu_errors(started)
        except ValidationError as health_error:
            raise ValidationError(
                f"{error}\npost-failure health check failed: {health_error}"
            ) from error
        if before != after or kernel_errors:
            raise ValidationError(
                f"{error}\nGPU became unhealthy; stop without retry:\n"
                f"{kernel_errors or after}"
            ) from error
        raise
    after = gpu_health()
    kernel_errors = kernel_gpu_errors(started)
    if before != after:
        raise ValidationError(
            f"GPU identity changed across isolated stage: {before!r} -> {after!r}"
        )
    if kernel_errors:
        raise ValidationError(
            f"kernel reported a GPU error; stop without retry:\n{kernel_errors}"
        )
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("cpu", *GPU_STAGE_TIMEOUTS), default="cpu")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument(
        "--a4q",
        action="store_true",
        help="compare A4Q NVFP4 prefill with current NVFP4 and FP8",
    )
    parser.add_argument(
        "--implementation",
        choices=("native", "a4q", "current_nvfp4", "fp8"),
        default="native",
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--_child", action="store_true", help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.warmup < 1 or args.iterations < 1:
        raise ValidationError("warmup and iterations must be positive")
    if args.stage == "cpu":
        if args._child:
            raise ValidationError("CPU checks do not need a child process")
        print(json.dumps(cpu_self_check(), sort_keys=True))
        return 0
    if args.a4q and args.stage not in (
        "smoke",
        *SANITIZER_STAGES,
        "correctness",
        "bench",
    ):
        raise ValidationError("--a4q only supports smoke, sanitizer, correctness, and bench stages")
    needs_native = not args.a4q and (
        not args._child or args.implementation == "native"
    )
    if needs_native and args.stage != "compile" and args.library is None:
        raise ValidationError("GPU stages require --library")
    library = require_library(args.library) if args.library is not None else None
    if args._child:
        if args.stage in SANITIZER_STAGES:
            raise ValidationError("sanitizer stages may only run through the supervisor")
        print(
            json.dumps(
                run_gpu_child(
                    args.stage,
                    library,
                    args.warmup,
                    args.iterations,
                    args.implementation,
                    args.a4q,
                ),
                sort_keys=True,
            )
        )
        return 0

    root = Path(__file__).resolve().parents[2]
    backend_must_be_unloaded(root)
    implementations = (
        ("a4q",)
        if args.a4q and args.stage in SANITIZER_STAGES
        else ("a4q", "current_nvfp4", "fp8")
        if args.a4q
        else ("native", "current_nvfp4")
        if args.stage == "correctness"
        else ("native", "current_nvfp4", "fp8")
        if args.stage == "bench"
        else (args.implementation,)
    )
    results = {}
    for implementation in implementations:
        output = supervise_process(
            supervised_command(
                Path(__file__).resolve(),
                args.stage,
                library,
                args.warmup,
                args.iterations,
                implementation,
                args.a4q,
            ),
            GPU_STAGE_TIMEOUTS[args.stage],
            launch_blocking=args.stage != "bench",
        )
        results[implementation] = parse_child_result(output)
    if args.stage == "correctness":
        combined = combine_a4q_quality(results) if args.a4q else combine_quality(results)
        print(json.dumps(combined, sort_keys=True))
    elif args.stage == "bench":
        combined = (
            combine_a4q_performance(results)
            if args.a4q
            else combine_performance(results)
        )
        print(json.dumps(combined, sort_keys=True))
    else:
        print(output)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ValidationError as exc:
        raise SystemExit(f"validation failed: {exc}") from exc
