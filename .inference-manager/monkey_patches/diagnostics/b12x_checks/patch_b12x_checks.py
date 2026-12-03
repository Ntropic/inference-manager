"""Automatic, failure-only B12x down-projection validation; no tensor dumps.

Local diagnostics, not an upstream fix. Preserve the original operators/tactics.
Host checks validate tensor contracts, not arbitrary addresses computed inside
the GPU kernel; use filtered Compute Sanitizer for those accesses.
"""
from contextvars import ContextVar
from functools import wraps
import itertools
import json
import os
from pathlib import Path
import sys


TARGET_PACKAGES = {"vllm": "0.32.0", "flashinfer-python": "0.7.0.post1"}
PATCH_VERSION = "3"
APPLY_LAST = True
_ACTIVE = ContextVar("b12x_checks", default=None)
_MARKER = "_inference_manager_b12x_checks"


class CheckFailure(RuntimeError):
    # audit: purpose=patch.transform; effects=pure; role=internal
    def __init__(self, reason, **details):
        super().__init__(reason)
        self.details = details


# audit: purpose=patch.transform; effects=pure; role=internal
def check_tensor(name, tensor, *, device=None, dtypes=None, shape=None,
                 compact=False, alignment=1, required_bytes=None):
    """Check the view AND the raw-pointer span against its owning Torch storage."""
    storage = tensor.untyped_storage()
    base, size, pointer = storage.data_ptr(), storage.nbytes(), tensor.data_ptr()
    sizes, strides, itemsize = tuple(tensor.shape), tuple(tensor.stride()), tensor.element_size()
    span = (1 + sum((n - 1) * s for n, s in zip(sizes, strides))) * itemsize
    metadata = {"shape": sizes, "stride": strides, "dtype": str(tensor.dtype),
                "device": str(tensor.device), "pointer": hex(pointer),
                "storage_begin": hex(base), "storage_end": hex(base + size),
                "view_end": hex(pointer + span), "alignment": alignment,
                "required_bytes": required_bytes}
    call = _ACTIVE.get()
    if call is not None:
        call["tensors"][name] = metadata
    problems = []
    if tensor.numel() == 0 or any(s < 0 for s in strides):
        problems.append("empty tensor or negative stride")
    if device is not None and tensor.device != device:
        problems.append("wrong device")
    if dtypes is not None and tensor.dtype not in dtypes:
        problems.append("wrong dtype")
    if shape is not None and sizes != tuple(shape):
        problems.append(f"expected shape {tuple(shape)}")
    if compact and not tensor.is_contiguous():
        problems.append("kernel requires compact row-major storage")
    if pointer % alignment:
        problems.append("misaligned pointer")
    if (pointer != base + tensor.storage_offset() * itemsize
            or pointer < base or pointer + span > base + size):
        problems.append("view lies outside its storage")
    if required_bytes is not None and (
        required_bytes < 0 or pointer + required_bytes > base + size
        or required_bytes > tensor.numel() * itemsize
    ):
        problems.append("raw-pointer kernel span exceeds tensor/storage capacity")
    if problems:
        raise CheckFailure(f"invalid {name}: " + "; ".join(problems), tensor=name, **metadata)
    return metadata


# audit: purpose=patch.transform; effects=pure; role=internal
def check_values(name, tensor, *, nonnegative=False, positive=False,
                 logical_scale_shape=None):
    """Bound temporary GPU work; copy only up to eight bad values on failure."""
    import torch

    rows = max(1, tensor.shape[0]) if tensor.ndim else 1
    step = max(1, 262144 // max(1, tensor.numel() // rows))
    chunks = tensor.split(step, dim=0) if tensor.ndim else (tensor,)
    offset = 0
    for chunk in chunks:
        values = chunk.float()
        bad = ~torch.isfinite(values)
        if nonnegative:
            bad |= values < 0
        if positive:
            bad |= values <= 0
        if logical_scale_shape is not None:
            # Physical scale order is (row//128, col//4, row%32,
            # row%128//32, col%4), not ordinary row-major. Padding is not
            # mathematical input and may be uninitialized: do not flag it.
            logical_rows, logical_cols = logical_scale_shape
            k_blocks = (logical_cols + 3) // 4
            positions = torch.arange(offset, offset + chunk.numel(), device=tensor.device)
            row = positions // (512 * k_blocks) * 128 + positions // 4 % 4 * 32 + positions // 16 % 32
            col = positions // 512 % k_blocks * 4 + positions % 4
            bad &= (row < logical_rows) & (col < logical_cols)
        if bad.any().item():
            examples = []
            for index in bad.nonzero()[:8].cpu().tolist():
                position = list(index)
                if position:
                    position[0] += offset
                address = tensor.data_ptr() + sum(
                    i * stride for i, stride in zip(position, tensor.stride())) * tensor.element_size()
                examples.append({"index": position, "address": hex(address),
                                 "value": str(values[tuple(index)].item())})
            raise CheckFailure(f"invalid values in {name}", tensor=name,
                               examples=examples, positive=positive, nonnegative=nonnegative)
        offset += chunk.shape[0] if chunk.ndim else 1


# audit: purpose=patch.transform; effects=pure; role=internal
def validate_gemm(inputs):
    import torch

    a, b, a_scale, b_scale, alpha, dtype, out, block, nvfp4, _ = inputs
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise CheckFailure("GEMM contraction dimensions do not match",
                           a_shape=tuple(a.shape), b_shape=tuple(b.shape))
    m, packed_k, n = a.shape[0], a.shape[1], b.shape[1]
    k = packed_k * 2
    if _ACTIVE.get() is not None:
        _ACTIVE.get()["dimensions"] = {"m": m, "n": n, "k": k}
    if k % 32 or block != 16 or not nvfp4:
        raise CheckFailure("expected NVFP4 K divisible by 32 and block size 16", k=k, block=block)
    if dtype not in (torch.bfloat16, torch.float16):
        raise CheckFailure("invalid output dtype", dtype=str(dtype))
    check_tensor("a", a, dtypes=(torch.uint8,), compact=True, alignment=32)
    check_tensor("b", b.T, device=a.device, dtypes=(torch.uint8,), compact=True, alignment=32)
    check_tensor("out", out, device=a.device, dtypes=(dtype,), shape=(m, n),
                 compact=True, alignment=16)
    for name, scale, rows in (("a_scale", a_scale, m), ("b_scale", b_scale.T, n)):
        required = ((rows + 127) // 128 * 128) * ((k // 16 + 3) // 4 * 4)
        check_tensor(name, scale, device=a.device, dtypes=(torch.float8_e4m3fn,),
                     compact=True, alignment=16, required_bytes=required)
        # Zero block scales are valid. Every packed FP4 nibble is finite.
        check_values(name, scale.view(-1)[:required], nonnegative=True,
                     logical_scale_shape=(rows, k // 16))
    check_tensor("alpha", alpha, device=a.device, dtypes=(torch.float32,),
                 compact=True, alignment=4)
    if alpha.numel() != 1:
        raise CheckFailure("alpha must be scalar", shape=tuple(alpha.shape))
    check_values("alpha", alpha, positive=True)


# audit: purpose=patch.transform; effects=filesystem,state; role=internal
def _install(linear, gemm):
    cls = linear.FlashInferB12xNvFp4LinearKernel
    if getattr(cls.apply_weights, _MARKER, False):
        return
    sequence = itertools.count(1)
    original_apply = cls.apply_weights
    original_quant = linear.scaled_fp4_quant
    original_mm = linear.flashinfer_scaled_fp4_mm
    original_factory = gemm._b12x_gemm_fp4_runner
    original_compile = gemm._compile_block_scaled_gemm
    marker = os.environ.get("INFERENCE_MANAGER_B12X_CHECKS_MARKER")

    # audit: purpose=patch.transform; effects=filesystem,state; role=internal
    @wraps(original_apply)
    def apply_weights(self, layer, x, bias=None):
        if marker and not Path(marker).exists():
            return original_apply(self, layer, x, bias)
        if not getattr(layer, "prefix", "").endswith(".mlp.down_proj"):
            return original_apply(self, layer, x, bias)
        call = {"sequence": next(sequence), "layer": layer.prefix,
                "stage": "entry_sync", "tensors": {}, "launches": 0}
        token = _ACTIVE.set(call)
        try:
            linear.torch.cuda.synchronize(x.device)
            result = original_apply(self, layer, x, bias)
            call["stage"] = "return_sync"
            linear.torch.cuda.synchronize(x.device)
            if not call["launches"]:
                raise CheckFailure("diagnostic did not intercept the expected B12x launch")
            call["stage"] = "output_values"
            check_values("output", result)
            return result
        except BaseException as exc:
            report = {key: call[key] for key in ("sequence", "layer", "stage", "tensors", "launches")}
            report.update(pid=os.getpid(), tactic=call.get("tactic"),
                          dimensions=call.get("dimensions"),
                          kernel_symbols=call.get("kernel_symbols"),
                          error=f"{type(exc).__name__}: {exc}",
                          details=getattr(exc, "details", {}))
            print("[b12x-checks] " + json.dumps(report, default=str), file=sys.stderr, flush=True)
            raise
        finally:
            _ACTIVE.reset(token)

    # audit: purpose=patch.transform; effects=unknown; role=internal
    @wraps(original_quant)
    def quant(x, scale, *args, **kwargs):
        call = _ACTIVE.get()
        if call is None:
            return original_quant(x, scale, *args, **kwargs)
        call["stage"] = "quant_input_checks"
        check_tensor("raw_activation", x, dtypes=(linear.torch.bfloat16, linear.torch.float16))
        check_tensor("input_global_scale_inv", scale, device=x.device,
                     dtypes=(linear.torch.float32,), compact=True, alignment=4)
        if scale.numel() != 1:
            raise CheckFailure("input_global_scale_inv must be scalar")
        check_values("raw_activation", x)
        check_values("input_global_scale_inv", scale, positive=True)
        call["stage"] = "quant_launch"
        result = original_quant(x, scale, *args, **kwargs)
        call["stage"] = "quant_sync"
        linear.torch.cuda.synchronize(x.device)
        return result

    # audit: purpose=patch.transform; effects=unknown; role=internal
    @wraps(original_mm)
    def mm(*args, **kwargs):
        call = _ACTIVE.get()
        if call is None:
            return original_mm(*args, **kwargs)
        call["stage"] = "gemm_entry_sync"
        linear.torch.cuda.synchronize(args[0].device)
        if gemm.AutoTuner.get().is_tuning_mode:
            raise CheckFailure("targeted checks require autotuning off; profiling uses synthetic inputs")
        call["stage"] = "gemm_dispatch"
        return original_mm(*args, **kwargs)

    # audit: purpose=patch.transform; effects=unknown; role=internal
    @wraps(original_factory)
    def factory(*args, **kwargs):
        runner = original_factory(*args, **kwargs)
        if _ACTIVE.get() is None:
            return runner
        original_forward = type(runner).forward

        # audit: purpose=patch.transform; effects=unknown; role=internal
        @wraps(original_forward)
        def forward(self, inputs, tactic=None, do_preparation=False, **kwargs):
            call = _ACTIVE.get()
            if call is not None:
                if do_preparation:
                    raise CheckFailure("cannot validate preparation/profiling as real model inputs")
                call["stage"] = "gemm_input_checks"
                validate_gemm(inputs)
                call["operands"] = inputs
                call["stage"] = "gemm_prepare"
            return original_forward(self, inputs, tactic=tactic,
                                    do_preparation=do_preparation, **kwargs)

        # Keep runner.__dict__ untouched: it participates in the autotuner hash.
        type(runner).forward = forward
        return runner

    # audit: purpose=patch.transform; effects=unknown; role=internal
    @wraps(original_compile)
    def compile_kernel(cache, key, *args, **kwargs):
        call = _ACTIVE.get()
        if call is None or cache is not gemm._B12X_MM_FP4_KERNEL_CACHE:
            return original_compile(cache, key, *args, **kwargs)
        call["tactic"] = key
        call["stage"] = "gemm_compile"
        compiled, extra = original_compile(cache, key, *args, **kwargs)
        call["kernel_symbols"] = list(getattr(compiled, "kernel_info", {}))[:8]

        # audit: purpose=patch.transform; effects=unknown; role=internal
        def launch(a, b, out, sf_m, sf_n, sf_k, a_sf_ptr, b_sf_ptr, alpha):
            call["stage"] = "kernel_argument_checks"
            operands = call["operands"]
            m, n, k = a.shape[0], b.shape[0], a.shape[1] * 2
            expected = ((m + 127) // 128, (n + 127) // 128, (k // 16 + 3) // 4)
            if (sf_m, sf_n, sf_k) != expected:
                raise CheckFailure("invalid scale layout dimensions", expected=expected,
                                   actual=(sf_m, sf_n, sf_k))
            if (a.data_ptr(), b.data_ptr(), out.data_ptr(), a_sf_ptr, b_sf_ptr,
                alpha.data_ptr()) != (
                operands[0].data_ptr(), operands[1].data_ptr(), operands[6].data_ptr(),
                operands[2].data_ptr(), operands[3].data_ptr(), operands[4].data_ptr()
            ):
                raise CheckFailure("compiled launch pointers differ from validated operands")
            # Value validation itself launches GPU kernels. Flush those before
            # attributing any later failure to the B12x GEMM being investigated.
            call["stage"] = "kernel_entry_sync"
            linear.torch.cuda.synchronize(a.device)
            call["launches"] += 1
            call["stage"] = "kernel_launch"
            result = compiled(a, b, out, sf_m, sf_n, sf_k, a_sf_ptr, b_sf_ptr, alpha)
            call["stage"] = "kernel_sync"
            linear.torch.cuda.synchronize(a.device)
            call["stage"] = "kernel_output_values"
            check_values("gemm_output", out)
            return result

        return launch, extra

    setattr(apply_weights, _MARKER, True)
    cls.apply_weights = apply_weights
    linear.scaled_fp4_quant = quant
    linear.flashinfer_scaled_fp4_mm = mm
    gemm._b12x_gemm_fp4_runner = factory
    gemm._compile_block_scaled_gemm = compile_kernel


# audit: purpose=patch.transform; effects=state; role=entrypoint
def apply():
    import vllm.model_executor.kernels.linear.nvfp4.flashinfer as linear
    import flashinfer.gemm.gemm_base as gemm

    _install(linear, gemm)
    print("[b12x-checks] automatic down_proj checks installed; no tensor recording", flush=True)
