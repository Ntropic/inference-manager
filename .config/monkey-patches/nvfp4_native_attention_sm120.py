# No upstream PR; https://github.com/flashinfer-ai/flashinfer/pull/3640 is only the SM120 MMA reference; local implementation is strict D256/H24/KV4/page32 paged causal prefill plus split decode with no fallback.
"""Strict SM120 native-NVFP4 paged attention for the pinned vLLM runtime.

The sibling ``nvfp4_native_attention_sm120/`` directory owns the CUDA sources.
This patch compiles them in an isolated content-addressed FlashInfer JIT cache
and routes every SM120 NVFP4 prefill/decode launch through that module.  A
missing asset, unsupported shape, failed compile, or missing native launch is
fatal; this patch never falls back to FA2, XQA, or TRTLLM attention.

SM120 block-scaled MMA reference:
https://github.com/flashinfer-ai/flashinfer/pull/3640
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import subprocess
import sys
import tempfile
from functools import wraps
from pathlib import Path


NATIVE_NAMESPACE = "nvfp4_native_attention_sm120"
DECODE_SPLITS = 64
NATIVE_EXPORTS = (
    "prefill",
    "decode",
    "get_launch_counters",
    "reset_launch_counters",
)
PREFILL_ABI = (
    "q",
    "k_data",
    "v_data",
    "k_sf",
    "v_sf",
    "q_indptr",
    "kv_indptr",
    "kv_indices",
    "kv_last_page_len",
    "out",
    "lse",
    "sm_scale",
    "k_scale",
    "v_scale",
)
DECODE_ABI = (
    "q",
    "k_data",
    "v_data",
    "k_sf",
    "v_sf",
    "kv_indptr",
    "kv_indices",
    "kv_last_page_len",
    "split_counts",
    "partial_out",
    "partial_lse",
    "out",
    "lse",
    "sm_scale",
    "k_scale",
    "v_scale",
)

_COMPILE_SUFFIXES = frozenset((".cu", ".cc", ".cpp", ".cxx"))
_HASH_SUFFIXES = _COMPILE_SUFFIXES | frozenset(
    (".cuh", ".h", ".hh", ".hpp", ".inl", ".inc")
)
_MANIFESTS = ("manifest.json", "sources.txt")
_JIT_REVISION = "native-paged-v2-split64-sm120a"


def _asset_dir() -> Path:
    return Path(__file__).with_suffix("")


def _checked_asset(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as error:
        raise RuntimeError(f"native NVFP4 asset escapes its directory: {relative!r}") from error
    if not path.is_file() or path.suffix.lower() not in _COMPILE_SUFFIXES:
        raise RuntimeError(f"invalid native NVFP4 source asset: {relative!r}")
    return path


def _discover_sources(root: Path) -> tuple[Path, ...]:
    if not root.is_dir():
        raise RuntimeError(f"native NVFP4 source directory is missing: {root}")
    manifests = [root / name for name in _MANIFESTS if (root / name).exists()]
    if len(manifests) > 1:
        raise RuntimeError("native NVFP4 assets contain multiple source manifests")
    if manifests and manifests[0].name == "manifest.json":
        try:
            document = json.loads(manifests[0].read_text(encoding="utf-8"))
            names = document["sources"]
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
            raise RuntimeError("invalid native NVFP4 manifest.json") from error
        if not isinstance(names, list) or not names or any(
            not isinstance(name, str) for name in names
        ):
            raise RuntimeError("native NVFP4 manifest sources must be a non-empty list")
        sources = tuple(_checked_asset(root, name) for name in names)
    elif manifests:
        names = [
            line.strip()
            for line in manifests[0].read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        if not names:
            raise RuntimeError("native NVFP4 sources.txt is empty")
        sources = tuple(_checked_asset(root, name) for name in names)
    else:
        sources = tuple(
            sorted(
                path.resolve()
                for path in root.rglob("*")
                if path.is_file() and path.suffix.lower() in _COMPILE_SUFFIXES
            )
        )
    if not sources or len(set(sources)) != len(sources):
        raise RuntimeError("native NVFP4 sources are missing or duplicated")
    return sources


def _content_key(
    root: Path, sources: tuple[Path, ...], specialization: dict[str, object] | None = None
) -> str:
    digest = hashlib.sha256()
    digest.update(_JIT_REVISION.encode())
    digest.update(json.dumps(specialization or {}, sort_keys=True).encode())
    source_set = set(sources)
    assets = sorted(
        path.resolve()
        for path in root.rglob("*")
        if path.is_file()
        and (path.suffix.lower() in _HASH_SUFFIXES or path.name in _MANIFESTS)
    )
    if not source_set.issubset(assets):
        raise RuntimeError("native NVFP4 manifest contains an unhashed source")
    for path in assets:
        relative = path.relative_to(root.resolve()).as_posix().encode()
        data = path.read_bytes()
        digest.update(len(relative).to_bytes(4, "little"))
        digest.update(relative)
        digest.update(len(data).to_bytes(8, "little"))
        digest.update(data)
    return digest.hexdigest()[:16]


class _NativeOps:
    def __init__(self, module):
        missing = [name for name in NATIVE_EXPORTS if not callable(getattr(module, name, None))]
        if missing:
            raise RuntimeError(f"native NVFP4 module is missing exports: {', '.join(missing)}")
        self._module = module
        module.reset_launch_counters()
        if self.counters() != (0, 0):
            raise RuntimeError("native NVFP4 launch counters did not reset to zero")

    def counters(self) -> tuple[int, int]:
        values = tuple(int(value) for value in self._module.get_launch_counters())
        if len(values) != 2 or any(value < 0 for value in values):
            raise RuntimeError(f"invalid native NVFP4 launch counters: {values!r}")
        return values  # type: ignore[return-value]

    def call(self, phase: str, *args) -> None:
        if phase not in ("prefill", "decode"):
            raise RuntimeError(f"invalid native NVFP4 phase: {phase!r}")
        from tvm_ffi import use_torch_stream

        with use_torch_stream():
            getattr(self._module, phase)(*args)


def _manifest(root: Path) -> dict[str, object]:
    try:
        value = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError("invalid native NVFP4 manifest") from error
    if not isinstance(value, dict):
        raise RuntimeError("native NVFP4 manifest must be an object")
    return value


def _specialization(module, builder) -> dict[str, object]:
    capability = module.current_platform.get_device_capability()
    if capability is None:
        raise RuntimeError("cannot resolve CUDA capability for native NVFP4 attention")
    value = {
        "compute_capability": f"{capability.major}.{capability.minor}",
        "cuda": str(module.torch.version.cuda),
        "flashinfer": importlib.metadata.version("flashinfer-python"),
        "q_dtype": str(builder.model_config.dtype).removeprefix("torch."),
        "o_dtype": "bfloat16",
        "lse_dtype": "float32",
        "kv_data_dtype": "uint8_packed_e2m1",
        "kv_scale_dtype": "float8_e4m3fn",
        "head_dim": builder.head_dim,
        "num_q_heads": builder.num_qo_heads,
        "num_kv_heads": builder.num_kv_heads,
        "gqa_ratio": builder.num_qo_heads // builder.num_kv_heads,
        "page_size": builder.page_size,
        "decode_splits": DECODE_SPLITS,
        "layout": module.get_kv_cache_layout(),
        "mask": "causal",
        "phase": "prefill+decode",
    }
    expected = _manifest(_asset_dir())["specialization"]
    if not isinstance(expected, dict):
        raise RuntimeError("native NVFP4 manifest specialization must be an object")
    differences = {
        name: (wanted, value.get(name))
        for name, wanted in expected.items()
        if (
            value.get(name) not in wanted
            if name == "compute_capability" and isinstance(wanted, list)
            else value.get(name) != wanted
        )
    }
    if differences:
        raise RuntimeError(f"unsupported native NVFP4 specialization: {differences}")
    return value


def _load_native_ops(specialization: dict[str, object]) -> tuple[_NativeOps, str]:
    root = _asset_dir().resolve()
    sources = _discover_sources(root)
    key = _content_key(root, sources, specialization)
    cache = Path(__file__).resolve().parents[2] / "run" / f"{NATIVE_NAMESPACE}-{key}"

    try:
        import flashinfer.jit.env as jit_env
        from flashinfer.jit.core import gen_jit_spec, sm120a_nvcc_flags

        cache.mkdir(parents=True, exist_ok=True)
        names = (
            "FLASHINFER_WORKSPACE_DIR",
            "FLASHINFER_JIT_DIR",
            "FLASHINFER_GEN_SRC_DIR",
        )
        previous = {name: getattr(jit_env, name) for name in names}
        try:
            jit_env.FLASHINFER_WORKSPACE_DIR = cache
            jit_env.FLASHINFER_JIT_DIR = cache / "cached_ops"
            jit_env.FLASHINFER_GEN_SRC_DIR = cache / "generated"
            spec = gen_jit_spec(
                NATIVE_NAMESPACE,
                sources,
                extra_cuda_cflags=sm120a_nvcc_flags
                + [
                    "-U__CUDA_NO_HALF_OPERATORS__",
                    "-U__CUDA_NO_HALF_CONVERSIONS__",
                    "-U__CUDA_NO_BFLOAT16_OPERATORS__",
                    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                    "-U__CUDA_NO_BFLOAT162_OPERATORS__",
                    "-U__CUDA_NO_BFLOAT162_CONVERSIONS__",
                    "-U__CUDA_NO_NVFP4_OPERATORS__",
                    "-U__CUDA_NO_NVFP4_CONVERSIONS__",
                    "-DCUTLASS_DEBUG_TRACE_LEVEL=0",
                    f"-DNATIVE_HEAD_DIM={specialization['head_dim']}",
                    f"-DNATIVE_NUM_Q_HEADS={specialization['num_q_heads']}",
                    f"-DNATIVE_NUM_KV_HEADS={specialization['num_kv_heads']}",
                    f"-DNATIVE_PAGE_SIZE={specialization['page_size']}",
                    "--expt-relaxed-constexpr",
                    "--expt-extended-lambda",
                    "-lineinfo",
                ],
                extra_include_paths=[root],
            )
            spec.build(need_lock=True)
            library = spec.get_library_path()
            verification = subprocess.run(
                [sys.executable, str(root / "verify_native_binary.py"), str(library)],
                check=False,
                capture_output=True,
                text=True,
            )
            if verification.returncode:
                detail = verification.stderr.strip() or verification.stdout.strip()
                raise RuntimeError(f"native NVFP4 SASS verification failed: {detail}")
            native = _NativeOps(spec.load(library))
        finally:
            for name, value in previous.items():
                setattr(jit_env, name, value)
        return native, key
    except Exception as error:
        raise RuntimeError(
            f"failed to compile/load native SM120 NVFP4 attention ({key})"
        ) from error


class _NativeManager:
    def __init__(self):
        self.ops: _NativeOps | None = None
        self.specialization: dict[str, object] | None = None
        self.key: str | None = None
        self._partial_out = None
        self._partial_lse = None
        self._split_counts = None
        self._decode_target_blocks = None

    def configure(self, module, builder) -> None:
        specialization = _specialization(module, builder)
        if self.specialization is not None:
            if specialization != self.specialization:
                raise RuntimeError("one worker cannot mix native NVFP4 specializations")
            return
        self.ops, self.key = _load_native_ops(specialization)
        self.specialization = specialization
        max_batch = builder.vllm_config.scheduler_config.max_num_seqs
        self._partial_out = module.torch.empty(
            (max_batch, 24, DECODE_SPLITS, 256),
            dtype=module.torch.float32,
            device=builder.device,
        )
        self._partial_lse = module.torch.empty(
            (max_batch, 24, DECODE_SPLITS),
            dtype=module.torch.float32,
            device=builder.device,
        )
        self._split_counts = module.torch.empty(
            max_batch,
            dtype=module.torch.int32,
            device=builder.device,
        )
        properties = module.torch.cuda.get_device_properties(builder.device)
        self._decode_target_blocks = 2 * properties.multi_processor_count
        module.logger.info_once(
            "Native SM120 NVFP4 attention loaded: specialization=%s cache_key=%s; "
            "FA2/XQA/TRTLLM fallback disabled",
            specialization,
            self.key,
        )

    def call(self, phase: str, *args) -> None:
        if self.ops is None:
            raise RuntimeError("native NVFP4 attention was not compiled for this model")
        self.ops.call(phase, *args)

    def decode_scratch(self, batch: int):
        if self._partial_out is None or self._partial_lse is None:
            raise RuntimeError("native NVFP4 decode scratch is not initialized")
        if not 0 < batch <= self._partial_out.shape[0]:
            raise RuntimeError(f"native NVFP4 decode batch exceeds scratch capacity: {batch}")
        partial_out = self._partial_out[:batch]
        partial_lse = self._partial_lse[:batch]
        if (
            not partial_out.is_contiguous()
            or not partial_lse.is_contiguous()
            or tuple(partial_out.shape) != (batch, 24, DECODE_SPLITS, 256)
            or tuple(partial_lse.shape) != (batch, 24, DECODE_SPLITS)
        ):
            raise RuntimeError("native NVFP4 decode scratch layout is invalid")
        return partial_out, partial_lse

    def plan_decode_splits(self, torch, indptr, last_page_len):
        if self._split_counts is None or self._decode_target_blocks is None:
            raise RuntimeError("native NVFP4 decode split planner is not initialized")
        if indptr.device.type != "cpu" or last_page_len.device.type != "cpu":
            raise RuntimeError("native NVFP4 decode planning requires CPU metadata")
        pages = (indptr[1:] - indptr[:-1]).tolist()
        tails = last_page_len.tolist()
        batch = len(tails)
        values = _decode_split_plan(pages, tails, self._decode_target_blocks)
        source = torch.tensor(values, dtype=torch.int32, pin_memory=True)
        target_tensor = self._split_counts[:batch]
        target_tensor.copy_(source, non_blocking=True)
        return target_tensor

    def status(self) -> dict[str, object]:
        return {
            "compiled": self.ops is not None,
            "cache_key": self.key,
            "specialization": self.specialization,
            "launches": self.ops.counters() if self.ops is not None else (0, 0),
            "decode_splits": DECODE_SPLITS,
            "decode_target_blocks": self._decode_target_blocks,
        }


def _copy_metadata(torch, source, device, buffer=None):
    if source.dtype != torch.int32 or source.ndim != 1:
        raise RuntimeError("native NVFP4 metadata must be one-dimensional int32")
    if buffer is not None:
        if buffer.numel() < source.numel():
            raise RuntimeError("native NVFP4 persistent metadata buffer is too small")
        target = buffer[: source.numel()]
        target.copy_(source, non_blocking=True)
        return target
    return source.to(device=device, non_blocking=True).contiguous()


def _decode_split_plan(page_counts, last_page_lengths, target_blocks):
    batch = len(last_page_lengths)
    if batch < 1 or len(page_counts) != batch or target_blocks < 1:
        raise RuntimeError("invalid native NVFP4 decode split metadata")
    lengths = []
    for count, tail in zip(page_counts, last_page_lengths, strict=True):
        if (
            not isinstance(count, int)
            or not isinstance(tail, int)
            or count < 0
            or (count == 0 and tail != 0)
            or (count > 0 and not 1 <= tail <= 32)
        ):
            raise RuntimeError("invalid native NVFP4 decode page metadata")
        lengths.append(0 if count == 0 else (count - 1) * 32 + tail)
    live_requests = max(1, sum(length > 0 for length in lengths))
    target = max(1, math.ceil(target_blocks / (live_requests * 4)))
    values = [
        min(DECODE_SPLITS, target, max(1, math.ceil(length / 256)))
        for length in lengths
    ]
    if any(not 1 <= value <= DECODE_SPLITS for value in values):
        raise RuntimeError(f"invalid native NVFP4 split plan: {values}")
    return values


def _required_kv_cache_layout(module, original) -> str | None:
    return "HND" if module.current_platform.is_device_capability(120) else original()


def _install(module, native: _NativeManager) -> None:
    backend = module.FlashInferBackend
    builder = module.FlashInferMetadataBuilder
    impl = module.FlashInferImpl
    if getattr(impl, "_control_nvfp4_native_sm120", False):
        return
    if getattr(impl, "_control_nvfp4_b2", False):
        raise RuntimeError(
            "native NVFP4 patch cannot be combined with nvfp4_kv_sm120; "
            "select only nvfp4_native_attention_sm120"
        )

    BasePrefill = module.BatchPrefillWithPagedKVCacheWrapper
    BaseDecode = module.BatchDecodeWithPagedKVCacheWrapper

    def require_sm120() -> None:
        if not module.current_platform.is_device_capability(120):
            raise RuntimeError("native NVFP4 attention requires exactly SM120")

    class NativePrefill(BasePrefill):
        def __init__(self, *_args, **_kwargs):
            self._window_left = -1
            self._logits_soft_cap = 0.0
            self._sm_scale = None
            self._causal = True

        def plan(
            self,
            qo_indptr,
            paged_kv_indptr,
            paged_kv_indices,
            paged_kv_last_page_len,
            *,
            num_qo_heads,
            num_kv_heads,
            head_dim_qk,
            page_size,
            causal,
            sm_scale,
            window_left,
            logits_soft_cap,
            **_kwargs,
        ):
            if (num_qo_heads, num_kv_heads, head_dim_qk, page_size) != (24, 4, 256, 32):
                raise RuntimeError("native NVFP4 prefill supports only H24/KV4/D256/page32")
            if not causal or window_left != -1 or (logits_soft_cap or 0.0) != 0.0:
                raise RuntimeError("native NVFP4 prefill supports only plain causal attention")
            device = paged_kv_indices.device
            self.q_indptr = _copy_metadata(module.torch, qo_indptr, device)
            self.kv_indptr = _copy_metadata(module.torch, paged_kv_indptr, device)
            self.kv_indices = paged_kv_indices.contiguous()
            self.kv_last_page_len = _copy_metadata(
                module.torch, paged_kv_last_page_len, device
            )
            self._sm_scale = float(sm_scale)

    class NativeDecode(BaseDecode):
        def __init__(
            self,
            *_args,
            paged_kv_indptr_buffer=None,
            paged_kv_indices_buffer=None,
            paged_kv_last_page_len_buffer=None,
            **_kwargs,
        ):
            self._indptr_buffer = paged_kv_indptr_buffer
            self._indices_buffer = paged_kv_indices_buffer
            self._last_page_buffer = paged_kv_last_page_len_buffer
            self.is_cuda_graph_enabled = paged_kv_indptr_buffer is not None
            self._window_left = -1
            self._logits_soft_cap = 0.0
            self._sm_scale = None

        @property
        def vllm_first_call(self):
            # vLLM's fast path requires BaseDecode internals this wrapper does not own.
            return True

        @vllm_first_call.setter
        def vllm_first_call(self, _value):
            pass

        def plan(
            self,
            indptr,
            indices,
            last_page_len,
            *,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            page_size,
            pos_encoding_mode,
            window_left,
            logits_soft_cap,
            sm_scale,
            **_kwargs,
        ):
            if (num_qo_heads, num_kv_heads, head_dim, page_size) != (24, 4, 256, 32):
                raise RuntimeError("native NVFP4 decode supports only H24/KV4/D256/page32")
            if pos_encoding_mode != "NONE" or window_left != -1 or (
                logits_soft_cap or 0.0
            ) != 0.0:
                raise RuntimeError("native NVFP4 decode supports only external RoPE and no window")
            device = indices.device
            self.kv_indptr = _copy_metadata(
                module.torch, indptr, device, self._indptr_buffer
            )
            self.kv_indices = _copy_metadata(
                module.torch, indices, device, self._indices_buffer
            )
            self.kv_last_page_len = _copy_metadata(
                module.torch, last_page_len, device, self._last_page_buffer
            )
            self.split_counts = native.plan_decode_splits(
                module.torch, indptr, last_page_len
            )
            self._sm_scale = float(sm_scale)

    original_dtype = backend.supports_kv_cache_dtype
    original_layout = backend.get_required_kv_cache_layout

    @classmethod
    def supports_kv_cache_dtype(cls, dtype):
        if dtype == "nvfp4":
            require_sm120()
            return True
        return original_dtype(dtype)

    @classmethod
    def get_required_kv_cache_layout(cls):
        return _required_kv_cache_layout(module, original_layout)

    original_get_q_dtype = builder.get_q_data_type

    def get_q_data_type(self, is_prefill: bool):
        if getattr(self, "cache_dtype", None) == "nvfp4":
            require_sm120()
            return self.model_config.dtype
        return original_get_q_dtype(self, is_prefill)

    original_builder_init = builder.__init__

    @wraps(original_builder_init)
    def builder_init(self, *args, **kwargs):
        old_support = module.supports_trtllm_attention
        old_force = module.force_use_trtllm_attention
        module.supports_trtllm_attention = lambda is_prefill=False: True
        module.force_use_trtllm_attention = lambda: None
        try:
            original_builder_init(self, *args, **kwargs)
        finally:
            module.supports_trtllm_attention = old_support
            module.force_use_trtllm_attention = old_force
        if not self.is_kvcache_nvfp4:
            return
        require_sm120()
        if module.get_kv_cache_layout() != "HND":
            raise RuntimeError("native NVFP4 attention requires VLLM_KV_CACHE_LAYOUT=HND")
        if self.model_config.dtype != module.torch.bfloat16:
            raise RuntimeError("native NVFP4 attention requires BF16 model/query dtype")
        if self.use_dcp or self.has_sinks or self.window_left != -1 or self.logits_soft_cap:
            raise RuntimeError("native NVFP4 attention does not support DCP, sinks, or windows")
        if (self.num_qo_heads, self.num_kv_heads, self.head_dim, self.page_size) != (
            24,
            4,
            256,
            32,
        ):
            raise RuntimeError("native NVFP4 attention supports only H24/KV4/D256/page32")
        native.configure(module, self)
        self.use_trtllm_decode_attention = False
        self.flashinfer_trtllm_api_decode_kernel = None

    original_prefill_wrapper = builder._get_prefill_wrapper

    def get_prefill_wrapper(self, causal: bool = True):
        if not self.is_kvcache_nvfp4:
            return original_prefill_wrapper(self, causal)
        if not causal or self.use_dcp:
            raise RuntimeError("native NVFP4 attention requires causal non-DCP prefill")
        if self._prefill_wrapper is None:
            self._prefill_wrapper = NativePrefill()
        return self._prefill_wrapper

    original_decode_wrapper = builder._get_decode_wrapper

    def get_decode_wrapper(self, batch_size: int, use_cudagraph: bool = False):
        if not self.is_kvcache_nvfp4:
            return original_decode_wrapper(self, batch_size, use_cudagraph)
        wrapper = (
            self._decode_wrappers_cudagraph.get(batch_size)
            if use_cudagraph
            else self._decode_wrapper
        )
        if wrapper is None:
            wrapper = NativeDecode(
                paged_kv_indptr_buffer=(
                    self.paged_kv_indptr.gpu[: batch_size + 1] if use_cudagraph else None
                ),
                paged_kv_indices_buffer=(
                    self.paged_kv_indices.gpu if use_cudagraph else None
                ),
                paged_kv_last_page_len_buffer=(
                    self.paged_kv_last_page_len.gpu[:batch_size]
                    if use_cudagraph
                    else None
                ),
            )
            if use_cudagraph:
                self._decode_wrappers_cudagraph[batch_size] = wrapper
            else:
                self._decode_wrapper = wrapper
        return wrapper

    original_impl_init = impl.__init__

    @wraps(original_impl_init)
    def impl_init(self, *args, **kwargs):
        original_impl_init(self, *args, **kwargs)
        if not self.is_kvcache_nvfp4:
            return
        require_sm120()
        if (self.num_heads, self.num_kv_heads, self.head_size) != (24, 4, 256):
            raise RuntimeError("native NVFP4 attention supports only H24/KV4/D256")
        config = module.get_current_vllm_config_or_none()
        if config is None:
            raise RuntimeError("native NVFP4 attention requires an active vLLM config")
        try:
            self._native_dcp_world_size = module.get_dcp_group().world_size
        except AssertionError:
            self._native_dcp_world_size = 1
        if self._native_dcp_world_size != 1:
            raise RuntimeError("native NVFP4 attention does not support DCP")
        self._nvfp4_fp8_out = None
        self._native_lse = module.torch.empty(
            (config.scheduler_config.max_num_batched_tokens, self.num_heads),
            dtype=module.torch.float32,
            device="cuda",
        )

    original_forward = impl.forward

    @wraps(original_forward)
    def forward(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        output_scale=None,
        output_block_scale=None,
    ):
        if not self.is_kvcache_nvfp4:
            return original_forward(
                self,
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                output_scale,
                output_block_scale,
            )
        require_sm120()
        if attn_metadata is None:
            return output.fill_(0)
        if output_scale is not None or output_block_scale is not None:
            raise RuntimeError("native NVFP4 attention does not support fused output quantization")
        if (
            not attn_metadata.causal
            or attn_metadata.use_cascade
            or self._native_dcp_world_size != 1
        ):
            raise RuntimeError("native NVFP4 attention received unsupported metadata")
        num_tokens = attn_metadata.num_actual_tokens
        query = query[:num_tokens]
        output_padded = output
        output = output[:num_tokens]
        expected_tail = (24, 256)
        if (
            query.dtype != module.torch.bfloat16
            or output.dtype != module.torch.bfloat16
            or tuple(query.shape[1:]) != expected_tail
            or tuple(output.shape) != tuple(query.shape)
            or not query.is_contiguous()
            or not output.is_contiguous()
        ):
            raise RuntimeError("native NVFP4 attention requires contiguous BF16 [tokens,24,256]")

        stride_order = backend.get_kv_cache_stride_order()
        k_cache, v_cache = kv_cache.split(self.num_kv_heads, dim=1)
        k_side = module.canonicalize_singleton_dim_strides(k_cache.permute(*stride_order))
        v_side = module.canonicalize_singleton_dim_strides(v_cache.permute(*stride_order))
        k_data, k_sf = module.nvfp4_split_data_scale(k_side)
        v_data, v_sf = module.nvfp4_split_data_scale(v_side)
        expected_data = (4, 32, 128)
        expected_sf = (4, 32, 16)
        if (
            tuple(k_data.shape[1:]) != expected_data
            or tuple(v_data.shape[1:]) != expected_data
            or tuple(k_sf.shape[1:]) != expected_sf
            or tuple(v_sf.shape[1:]) != expected_sf
        ):
            raise RuntimeError("native NVFP4 cache must be HND page32 with D256")

        def scale(name):
            value = getattr(layer, name, None)
            if value is None or not math.isfinite(float(value)) or float(value) <= 0:
                raise RuntimeError(f"native NVFP4 attention requires positive {name}")
            return float(value)

        k_scale = scale("_k_scale_float")
        v_scale = scale("_v_scale_float")
        num_decode = attn_metadata.num_decode_tokens
        num_prefill = attn_metadata.num_prefill_tokens
        if num_prefill:
            metadata = attn_metadata.prefill
            if not isinstance(metadata, module.FIPrefill) or not isinstance(
                metadata.wrapper, NativePrefill
            ):
                raise RuntimeError("native NVFP4 prefill metadata was not routed natively")
            q = query[num_decode : num_decode + num_prefill]
            out = output[num_decode : num_decode + num_prefill]
            lse = self._native_lse[num_decode : num_decode + num_prefill]
            wrapper = metadata.wrapper
            native.call(
                "prefill",
                q,
                k_data,
                v_data,
                k_sf,
                v_sf,
                wrapper.q_indptr,
                wrapper.kv_indptr,
                wrapper.kv_indices,
                wrapper.kv_last_page_len,
                out,
                lse,
                float(self.scale),
                k_scale,
                v_scale,
            )
        if num_decode:
            if num_decode != attn_metadata.num_decodes:
                raise RuntimeError("native NVFP4 decode supports one query token per request")
            metadata = attn_metadata.decode
            if not isinstance(metadata, module.FIDecode) or not isinstance(
                metadata.wrapper, NativeDecode
            ):
                raise RuntimeError("native NVFP4 decode metadata was not routed natively")
            q = query[:num_decode]
            out = output[:num_decode]
            lse = self._native_lse[:num_decode]
            partial_out, partial_lse = native.decode_scratch(num_decode)
            wrapper = metadata.wrapper
            native.call(
                "decode",
                q,
                k_data,
                v_data,
                k_sf,
                v_sf,
                wrapper.kv_indptr,
                wrapper.kv_indices,
                wrapper.kv_last_page_len,
                wrapper.split_counts,
                partial_out,
                partial_lse,
                out,
                lse,
                float(self.scale),
                k_scale,
                v_scale,
            )
        return output_padded

    backend.supports_kv_cache_dtype = supports_kv_cache_dtype
    backend.get_required_kv_cache_layout = get_required_kv_cache_layout
    builder.get_q_data_type = get_q_data_type
    builder.__init__ = builder_init
    builder._get_prefill_wrapper = get_prefill_wrapper
    builder._get_decode_wrapper = get_decode_wrapper
    impl.__init__ = impl_init
    impl.forward = forward
    impl._control_nvfp4_native_sm120 = True
    module.nvfp4_native_attention_sm120_status = native.status


_MANAGER = _NativeManager()


def get_status() -> dict[str, object]:
    """Return the compiled specialization and native prefill/decode counters."""
    return _MANAGER.status()


def apply() -> None:
    import vllm.v1.attention.backends.flashinfer as module

    if getattr(module.FlashInferImpl, "_control_nvfp4_native_sm120", False):
        return
    _install(module, _MANAGER)


def _self_check() -> None:
    assert len(PREFILL_ABI) == 14 and len(DECODE_ABI) == 16
    assert DECODE_ABI[8:11] == ("split_counts", "partial_out", "partial_lse")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "binding.cu").write_text("// binding\n", encoding="utf-8")
        (root / "kernel.cuh").write_text("// kernel\n", encoding="utf-8")
        (root / "sources.txt").write_text("binding.cu\n", encoding="utf-8")
        sources = _discover_sources(root)
        before = _content_key(root, sources)
        (root / "kernel.cuh").write_text("// changed\n", encoding="utf-8")
        assert before != _content_key(root, sources)

    class FakeModule:
        def __init__(self):
            self.values = [4, 7]

        def reset_launch_counters(self):
            self.values[:] = [0, 0]

        def get_launch_counters(self):
            return self.values

        def prefill(self):
            self.values[0] += 1

        def decode(self):
            self.values[1] += 1

    ops = _NativeOps(FakeModule())
    ops.call("prefill")
    ops.call("decode")
    assert ops.counters() == (1, 1)


if __name__ == "__main__":
    _self_check()
