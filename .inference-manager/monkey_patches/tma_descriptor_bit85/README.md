# Blackwell TMA descriptor bit-85 workaround

Select the directory in a model's `monkey_patches` to discover its four members:

```yaml
monkey_patches:
  - tma_descriptor_bit85
```

The model catalog selects this group under `backend_defaults.vllm.monkey_patches`
in `models/vllm/models.yaml`, in both package and home copies. Model and variant
overrides retain their normal semantics. The experimental CuTe DSL member also
requires `INFERENCE_MANAGER_B12X_TMA_BIT85=1`; the current diagnostic variant sets it.
No hard-coded backend selection is used. No driver or dependency
is installed or modified. These are source-tested workarounds, not GPU-validated
fixes for the reported crash.

| Member | Coverage | Implementation |
| --- | --- | --- |
| `cutlass` | FlashInfer's bundled CUTLASS tiled + im2col constructors | Header overlay adapting CUTLASS #3551's contiguous-prefix check |
| `flashinfer` | FlashInfer's two XQA KV descriptor constructors | Local application of NVIDIA's workaround with the same layout check |
| `triton` | Triton 3.7.1 tiled + im2col descriptor constructors | Layout guard after successful encoding; no driver-version gate |
| `cutedsl` | CuTe DSL 4.7.1 CUDA13 host tiled-map constructor | Opt-in checked JIT symbol redirection to a forwarding/layout-guard helper |

The source adapters run only on SM100/SM120 families. They conservatively clear
bit 85 unless the tensor layout proves a contiguous 128-KiB prefix. They do not
infer allocation safety from the reported CUDA driver API version. Unknown source
layouts fail rather than silently applying part of a fix.

FlashInfer uses separate content- and selection-keyed JIT directories, disables
AOT lookup for those patched processes, and leaves package sources and old caches
untouched. Initial compilation is required. Triton's changed source changes its
compiled-helper cache key. Apply before Triton CUDA initialization.

**B12x/CuTe DSL coverage is experimental and opt-in.** The new `cutedsl` member
forwards the reviewed native encode helper and applies the same layout guard
after successful encoding, without the native helper's <=13.1 driver gate.
It does NOT establish protection for B12x's inline descriptor construction,
including output stores in the cp.async experiment. Bypassing the host helper
does not itself prove vulnerability to a bug in that helper or the driver API.
See [the member README](cutedsl/README.md) for ABI and coverage limits.

Limits: this does not patch native precompiled vLLM CUTLASS kernels, FlashInfer
MoE/Mamba/SM100 tinygemm constructors, precompiled cubins, or device-side updates.
It is not a universal interception of CUDA APIs. The XQA tensorMap.cpp helper is
included by FlashInfer's SM90-target build path; it is not proof of protection for
the SM120 XQA path. CPU source/descriptor tests do not prove
that this workaround fixes the observed GPU crashes.

Sources:
- NVIDIA R615 known issues: https://docs.nvidia.com/datacenter/tesla/tesla-release-notes-615-71-09/index.html#known-issues
- CUTLASS #3551, commit `cdcf8d86daa9`: https://github.com/NVIDIA/cutlass/pull/3551
- CUTLASS 4.7 release (C++ fix, not evidence of a DSL fix): https://github.com/NVIDIA/cutlass/discussions/3455
- Triton original workaround #9235: https://github.com/triton-lang/triton/pull/9235
- Triton proposed version extension #11011 (not merged; our layout adaptation is not that PR verbatim): https://github.com/triton-lang/triton/pull/11011

CPU check: `python -m unittest discover -s tests -p test_tma_descriptor_bit85.py`

## Coverage audit (2026-10-15)

Run `python tools/audit_tma_coverage.py --site-packages /path/to/runtime/site-packages`
from the repository. It only reads sources and lists opaque binaries; it does not
import the runtime, initialize CUDA, or change installed packages. JSON records
include source hashes, candidate constructor/update counts and known adapters.
Definitions/comments may match too. An available adapter is NOT proof that it is
selected, executed, or protects inline/precompiled code. Every static record
therefore retains `runtime_coverage: unknown`.

Set `INFERENCE_MANAGER_TMA_COVERAGE=1` before launching a patched process for
bounded host counters. Each translation unit logs at powers of two, at most 21
lines, with call/correction counts and its source path. There are no addresses,
tensor contents, device reads, or synchronizations. CuTe separately reports JIT
modules with/without the redirected host symbol and observed inline TMA IR
operations (also at most 21 lines). Zero
corrections is not proof of safety; absent calls may mean a bypass or an unused
path. Counters are snapshots, not final totals after a process/GPU crash.

The current test variant previously selected only CuTe. Triton tiled and im2col
can now be selected alongside it without enabling unrelated FlashInfer overlays
and recompiling their kernels. Full parent-directory selection still discovers
all four adapters, but is not universal CUDA coverage.

Remaining gaps: establish the inline B12x descriptor fields and any device-side
updates; establish which attention/GDN constructor paths actually execute; inspect
opaque native paths before claiming full coverage. The inline counter is only an
inventory signal: it does not claim that the descriptor was vulnerable or fixed.
Do not mutate opaque descriptor bytes without a reviewed format and test. No
successful GPU replay is claimed by these CPU/source checks.
