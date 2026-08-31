# Writer-side SM120 port of https://github.com/vllm-project/vllm/pull/46329.
"""Route SM120 NVFP4 KV through a pinned FlashInfer FA2 backport.

Requires the matching vLLM cache-writer binary, which stores V scales linearly
on SM120. The paged-prefill backport combines the relevant header changes from
FlashInfer PRs 4346 and 2720; unrelated files from those PRs are not changed.
"""

from __future__ import annotations

import fcntl
import hashlib
import inspect
import os
import shutil
import subprocess
import tempfile
import textwrap
from functools import wraps
from importlib.util import find_spec
from importlib.metadata import version
from pathlib import Path


_VLLM_VERSION = "0.27.1"
_VLLM_COMMIT = "g6e448d0ea"
_FLASHINFER_VERSION = "0.6.16.post3"
_WRITER_SHA256 = "d80c8204c84b98cfb3faf71f4fcdba4e7aba12d9d522dc4f840698bf6b7b1319"
_FLASHINFER_PREFILL_BEFORE_SHA256 = (
    "2e5927bdc0d36ddb393cb4fab68c2e958d65d5b4b0085c969f7cfa777ecdfb5b"
)
_FLASHINFER_PREFILL_AFTER_SHA256 = (
    "f57b25d292c146a809d0faa3c19cb075a9ab003639b3896493e35c9ecd8f06de"
)
_FLASHINFER_BACKPORT_SHA256 = (
    "7cfb3a77ce2d58a856556b84c8cd3ef9bc5a9be822c8a9cd37a8761c507b2463"
)
_FLASHINFER_PREFILL = Path("include/flashinfer/attention/prefill.cuh")


def _digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _writer_digest() -> str:
    import vllm

    library = Path(vllm.__file__).with_name("_C_stable_libtorch.abi3.so")
    return _digest(library)


def _install_flashinfer_backport(header: Path | None = None) -> None:
    patch = Path(__file__).with_name("flashinfer_sm120_prefill.patch")
    if _digest(patch) != _FLASHINFER_BACKPORT_SHA256:
        raise RuntimeError(f"unexpected FlashInfer backport: {patch}")
    if header is None:
        package = find_spec("flashinfer")
        if package is None or package.submodule_search_locations is None:
            raise ModuleNotFoundError("flashinfer")
        header = (
            Path(next(iter(package.submodule_search_locations)))
            / "data"
            / _FLASHINFER_PREFILL
        )

    # Both the API server and engine worker apply managed patches. Serialize
    # their one-time source update and publish it atomically before JIT import.
    with header.with_name(f".{header.name}.llm-control.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        found = _digest(header)
        if found == _FLASHINFER_PREFILL_AFTER_SHA256:
            return
        if found != _FLASHINFER_PREFILL_BEFORE_SHA256:
            raise RuntimeError(
                "SM120 NVFP4 prefill backport requires FlashInfer header "
                f"{_FLASHINFER_PREFILL_BEFORE_SHA256}, found {found}"
            )
        with tempfile.TemporaryDirectory(dir=header.parent) as directory:
            staged = Path(directory) / _FLASHINFER_PREFILL
            staged.parent.mkdir(parents=True)
            shutil.copy2(header, staged)
            subprocess.run(
                [
                    "patch",
                    "--batch",
                    "--forward",
                    "--strip=1",
                    f"--directory={directory}",
                    f"--input={patch}",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            found = _digest(staged)
            if found != _FLASHINFER_PREFILL_AFTER_SHA256:
                raise RuntimeError(
                    f"SM120 NVFP4 prefill backport produced unexpected header {found}"
                )
            os.replace(staged, header)


def _validate_runtime() -> None:
    from vllm._version import __commit_id__

    found = (version("vllm"), __commit_id__, version("flashinfer-python"))
    expected = (_VLLM_VERSION, _VLLM_COMMIT, _FLASHINFER_VERSION)
    if found != expected:
        raise RuntimeError(f"SM120 NVFP4 patch requires {expected}, found {found}")
    digest = _writer_digest()
    if digest != _WRITER_SHA256:
        raise RuntimeError(
            "SM120 NVFP4 patch requires the linear-scale cache writer "
            f"{_WRITER_SHA256}, found {digest}"
        )


def _rewrite(function, replacements):
    source = getattr(function, "_llm_control_patch_source", None)
    if source is None:
        source = textwrap.dedent(inspect.getsource(function))
    for old, new, expected in replacements:
        count = source.count(old)
        if count != expected:
            raise RuntimeError(
                "SM120 NVFP4 patch does not support this vLLM source: "
                f"expected {expected} occurrence(s), found {count}: {old!r}"
            )
        source = source.replace(old, new)
    namespace = dict(function.__globals__)
    exec(source, namespace)
    replacement = namespace[function.__name__]
    replacement.__module__ = function.__module__
    replacement.__qualname__ = function.__qualname__
    replacement._llm_control_patch_source = source
    return replacement


def _required_kv_cache_layout(enabled: bool, original) -> str | None:
    return "HND" if enabled else original()


def _filter_explicit_b12x_backend(backend, kernels, b12x_kernel, original):
    if backend == "flashinfer_b12x":
        return [b12x_kernel]
    return original(backend, kernels)


def _install_vllm_wiring(module, fi_utils) -> None:
    backend = module.FlashInferBackend
    builder = module.FlashInferMetadataBuilder
    impl = module.FlashInferImpl
    if getattr(impl, "_llm_control_nvfp4_native", False):
        return

    def is_sm120() -> bool:
        return module.current_platform.is_device_capability_family(120)

    def enabled() -> bool:
        config = module.get_current_vllm_config_or_none()
        return (
            is_sm120()
            and config is not None
            and config.cache_config is not None
            and config.cache_config.cache_dtype == "nvfp4"
        )

    original_trtllm = fi_utils.supports_trtllm_attention

    @wraps(original_trtllm)
    def supports_trtllm_attention(is_prefill: bool = False) -> bool:
        # NVFP4 on SM120 is served entirely by FA2. XQA/trtllm-gen cannot
        # consume this paged-cache representation.
        return False if enabled() else original_trtllm(is_prefill=is_prefill)

    fi_utils.supports_trtllm_attention = supports_trtllm_attention
    module.supports_trtllm_attention = supports_trtllm_attention
    module.can_use_trtllm_attention = fi_utils.can_use_trtllm_attention
    module.use_trtllm_attention = fi_utils.use_trtllm_attention

    # vLLM intentionally omits B12x from automatic NVFP4 selection, but its
    # generic filter also makes the documented explicit backend unreachable.
    import vllm.model_executor.kernels.linear as linear
    from vllm.model_executor.kernels.linear.nvfp4.flashinfer import (
        FlashInferB12xNvFp4LinearKernel,
    )

    original_filter = linear._filter_kernels_by_backend

    @wraps(original_filter)
    def filter_kernels_by_backend(backend, kernels):
        return _filter_explicit_b12x_backend(
            backend, kernels, FlashInferB12xNvFp4LinearKernel, original_filter
        )

    linear._filter_kernels_by_backend = filter_kernels_by_backend

    original_dtype = backend.supports_kv_cache_dtype
    original_layout = backend.get_required_kv_cache_layout

    @classmethod
    def supports_kv_cache_dtype(cls, dtype):
        return True if dtype == "nvfp4" and is_sm120() else original_dtype(dtype)

    @classmethod
    def get_required_kv_cache_layout(cls):
        return _required_kv_cache_layout(enabled(), original_layout)

    backend.supports_kv_cache_dtype = supports_kv_cache_dtype
    backend.get_required_kv_cache_layout = get_required_kv_cache_layout

    original_init = builder.__init__

    @wraps(original_init)
    def builder_init(self, *args, **kwargs):
        old = module.supports_trtllm_attention
        if enabled():
            module.supports_trtllm_attention = lambda is_prefill=False: True
        try:
            original_init(self, *args, **kwargs)
        finally:
            module.supports_trtllm_attention = old
        if is_sm120() and self.is_kvcache_nvfp4:
            if module.get_kv_cache_layout() != "HND":
                raise RuntimeError("SM120 NVFP4 KV cache requires HND layout")
            self.kv_cache_dtype = module.torch.uint8
            self.use_trtllm_decode_attention = False
            self.flashinfer_trtllm_api_decode_kernel = None

    original_q_dtype = builder.get_q_data_type

    @wraps(original_q_dtype)
    def get_q_data_type(self, is_prefill: bool):
        if is_sm120() and self.cache_dtype == "nvfp4":
            return self.model_config.dtype
        return original_q_dtype(self, is_prefill)

    builder.__init__ = builder_init
    builder.get_q_data_type = get_q_data_type

    original_cudagraph_support = builder.get_cudagraph_support

    @classmethod
    def get_cudagraph_support(cls, vllm_config, kv_cache_spec):
        cache = getattr(vllm_config, "cache_config", None)
        dtype = getattr(cache, "cache_dtype", None)
        dtype = getattr(dtype, "value", dtype)
        if is_sm120() and dtype == "nvfp4":
            return module.AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
        return original_cudagraph_support(vllm_config, kv_cache_spec)

    builder.get_cudagraph_support = get_cudagraph_support
    builder.build = _rewrite(
        builder.build,
        [
            (
                "FP8_DTYPE if self.is_kvcache_nvfp4 else self.model_config.dtype",
                "FP8_DTYPE if self.is_kvcache_nvfp4 "
                "and not current_platform.is_device_capability_family(120) "
                "else self.model_config.dtype",
                2,
            ),
        ],
    )
    backend_replacement = (
        '"fa2" if current_platform.is_device_capability_family(120) '
        'and self.is_kvcache_nvfp4 else "trtllm-gen" '
        'if self.is_kvcache_nvfp4 else "auto"'
    )
    builder._get_prefill_wrapper = _rewrite(
        builder._get_prefill_wrapper,
        [
            (
                '"trtllm-gen" if self.is_kvcache_nvfp4 else "auto"',
                backend_replacement,
                1,
            )
        ],
    )
    builder._get_decode_wrapper = _rewrite(
        builder._get_decode_wrapper,
        [
            (
                '"trtllm-gen" if self.is_kvcache_nvfp4 else "auto"',
                backend_replacement,
                1,
            )
        ],
    )

    original_impl_init = impl.__init__

    @wraps(original_impl_init)
    def impl_init(self, *args, **kwargs):
        original_impl_init(self, *args, **kwargs)
        if is_sm120() and self.is_kvcache_nvfp4:
            self._nvfp4_fp8_out = None

    impl.__init__ = impl_init
    module.nvfp4_split_data_scale = module.torch._dynamo.disable(
        module.nvfp4_split_data_scale
    )
    impl.forward = _rewrite(
        impl.forward,
        [
            (
                "self.is_kvcache_nvfp4 and output.dtype != FP8_DTYPE",
                "self.is_kvcache_nvfp4 "
                "and not current_platform.is_device_capability_family(120) "
                "and output.dtype != FP8_DTYPE",
                4,
            ),
            (
                "nvfp4_kv_block_scales = (k_sf, v_sf)",
                "nvfp4_kv_block_scales = ("
                "k_sf.view(torch.float8_e4m3fn), "
                "v_sf.view(torch.float8_e4m3fn))",
                1,
            ),
            (
                "q_scale=layer._q_scale_float",
                "q_scale=(None if current_platform.is_device_capability_family(120) "
                "and self.is_kvcache_nvfp4 else layer._q_scale_float)",
                3,
            ),
        ],
    )
    # The rebuilt cache writer stores linear V scales for the FA2 kernel.
    impl._llm_control_nvfp4_native = True


def apply() -> None:
    _validate_runtime()
    _install_flashinfer_backport()
    import vllm.utils.flashinfer as fi_utils
    import vllm.v1.attention.backends.flashinfer as module

    _install_vllm_wiring(module, fi_utils)
